// Copyright (C) 2026 Jorge Andre Castro
// GPL-2.0-or-later
//! # Backend Embarqué (Native ML)
//!
//! Fournit une implémentation locale du trait [`InferenceBackend`] basée sur la librairie `candle`.
//! Ce backend supporte dynamiquement tout modèle au format GGUF (Llama, Mistral, Phi, Qwen...)
//! sans dépendre d'une architecture hardcodée.

use async_trait::async_trait;
use std::fs::File;
use std::path::PathBuf;

use candle_core::quantized::gguf_file;
use candle_core::Device;
use candle_transformers::generation::LogitsProcessor;
use candle_transformers::models::quantized_llama::ModelWeights as LlamaWeights;
use candle_transformers::models::quantized_phi3::ModelWeights as Phi3Weights;
use tokenizers::Tokenizer;

use crate::backend::{InferenceBackend, TextStream};
use crate::errors::KernelError;

/// Représentation interne d'un modèle quantifié générique.
enum GenericModel {
    Llama(LlamaWeights),
    Phi3(Phi3Weights),
}

impl GenericModel {
    /// Effectue la passe avant de manière agnostique.
    fn forward(&mut self, x: &candle_core::Tensor, index_pos: usize) -> candle_core::Result<candle_core::Tensor> {
        match self {
            Self::Llama(m) => m.forward(x, index_pos),
            Self::Phi3(m) => m.forward(x, index_pos),
        }
    }
}

/// Dynamic Prompt Formatter pour éviter d'imposer le format Phi-3.
pub enum PromptStyle {
    /// Chaîne brute sans formatage particulier
    Raw,
    /// Format ChatML (<|im_start|>system... <|im_start|>user...)
    ChatML,
    /// Format Phi-3 (<|system|>... <|user|>)
    Phi3,
    /// Format Llama 2/3 `([INST] ... [/INST])`
    Llama,
}

/// Moteur d'inférence autonome agnostique du modèle GGUF utilisé.
pub struct EmbeddedBackend {
    model_path: PathBuf,
    tokenizer_path: PathBuf,
    prompt_style: PromptStyle,
}

impl EmbeddedBackend {
    /// Crée une nouvelle instance de `EmbeddedBackend`.
    pub fn new(model_path: PathBuf, tokenizer_path: PathBuf) -> Self {
        Self {
            model_path,
            tokenizer_path,
            prompt_style: PromptStyle::Raw,
        }
    }

    /// Configure le style de prompt pour correspondre à la famille du modèle.
    pub fn with_prompt_style(mut self, style: PromptStyle) -> Self {
        self.prompt_style = style;
        self
    }

    /// Formate la requête selon le style sélectionné.
    fn format_prompt(&self, system_prompt: &str, input_data: &str) -> String {
        match self.prompt_style {
            PromptStyle::Raw => {
                if system_prompt.is_empty() {
                    input_data.to_string()
                } else {
                    format!("{}\n\n{}", system_prompt, input_data)
                }
            }
            PromptStyle::ChatML => format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
                system_prompt, input_data
            ),
            PromptStyle::Phi3 => format!(
                "<|system|>\n{}<|end|>\n<|user|>\n{}<|end|>\n<|assistant|>",
                system_prompt, input_data
            ),
            PromptStyle::Llama => format!(
                "[INST] <<SYS>>\n{}\n<</SYS>>\n\n{} [/INST]",
                system_prompt, input_data
            ),
        }
    }
}

#[async_trait]
impl InferenceBackend for EmbeddedBackend {
    async fn execute(&self, system_prompt: &str, input_data: &str) -> Result<String, KernelError> {
        if !self.model_path.exists() {
            return Err(KernelError::InferenceError(format!(
                "Fichier modèle introuvable : {:?}",
                self.model_path
            )));
        }

        if !self.tokenizer_path.exists() {
            return Err(KernelError::InferenceError(format!(
                "Fichier tokenizer introuvable : {:?}",
                self.tokenizer_path
            )));
        }

        let device = Device::Cpu;

        let tokenizer = Tokenizer::from_file(&self.tokenizer_path)
            .map_err(|e| KernelError::InferenceError(format!("Erreur Tokenizer: {}", e)))?;

        // 1. Détection automatique de l'architecture depuis le fichier GGUF
        let mut file = File::open(&self.model_path)
            .map_err(|e| KernelError::InferenceError(format!("Impossible d'ouvrir le modèle: {}", e)))?;

        let content = gguf_file::Content::read(&mut file)
            .map_err(|e| KernelError::InferenceError(format!("Erreur lecture en-tête GGUF: {}", e)))?;

        // Extraction du champ "general.architecture" des métadonnées GGUF
        let arch = content
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok());

        let arch_str = arch.map(|s| s.as_str()).unwrap_or("llama");

        // 2. Dispatch dynamique de la création du modèle selon l'architecture
        let mut model: GenericModel = match arch_str {
            "phi3" => {
                let m = Phi3Weights::from_gguf(false, content, &mut file, &device)
                    .map_err(|e| KernelError::InferenceError(format!("Erreur chargement Phi3: {}", e)))?;
                GenericModel::Phi3(m)
            }
            // "llama", "mistral", "qwen2", "gemma" partagent la structure Llama dans candle
            _ => {
                let m = LlamaWeights::from_gguf(content, &mut file, &device)
                    .map_err(|e| KernelError::InferenceError(format!("Erreur chargement Llama: {}", e)))?;
                GenericModel::Llama(m)
            }
        };

        // 3. Construction du prompt de façon dynamique
        let prompt_str = self.format_prompt(system_prompt, input_data);

        let tokens = tokenizer
            .encode(prompt_str, true)
            .map_err(|e| KernelError::InferenceError(e.to_string()))?
            .get_ids()
            .to_vec();

        let mut logits_processor = LogitsProcessor::new(299792458, Some(0.7), Some(0.9));
        let mut generated_tokens = Vec::new();
        let mut current_tokens = tokens;
        let mut index_pos = 0;

        // Récupération dynamique de l'ensemble des jetons de fin de séquence potentiels
        let mut eos_tokens = Vec::new();
        if let Some(id) = tokenizer.token_to_id("<|endoftext|>") { eos_tokens.push(id); }
        if let Some(id) = tokenizer.token_to_id("<|end|>") { eos_tokens.push(id); }
        if let Some(id) = tokenizer.token_to_id("<|im_end|>") { eos_tokens.push(id); }
        if let Some(id) = tokenizer.token_to_id("</s>") { eos_tokens.push(id); }
        if let Some(id) = tokenizer.token_to_id("<EOT>") { eos_tokens.push(id); }

        if eos_tokens.is_empty() {
            eos_tokens.push(2);
        }

        // 4. Boucle d'inférence générique
        for _ in 0..150 {
            let context_tokens = if current_tokens.len() > 1 {
                &current_tokens[index_pos..]
            } else {
                &current_tokens[..]
            };

            let input_tensor = candle_core::Tensor::new(context_tokens, &device)
                .map_err(|e| KernelError::InferenceError(e.to_string()))?
                .unsqueeze(0)
                .map_err(|e| KernelError::InferenceError(e.to_string()))?;

            let logits = model
                .forward(&input_tensor, index_pos)
                .map_err(|e| KernelError::InferenceError(e.to_string()))?;

            let logits = logits
                .squeeze(0)
                .map_err(|e| KernelError::InferenceError(e.to_string()))?;

            let next_token = logits_processor
                .sample(&logits)
                .map_err(|e| KernelError::InferenceError(e.to_string()))?;

            index_pos += context_tokens.len();
            current_tokens = vec![next_token];

            // Arrêt si le token correspond à l'un des jetons EOS connus du modèle
            if eos_tokens.contains(&next_token) {
                break;
            }

            generated_tokens.push(next_token);
        }

        let output_text = tokenizer
            .decode(&generated_tokens, true)
            .map_err(|e| KernelError::InferenceError(e.to_string()))?;

        Ok(output_text)
    }

    async fn execute_stream(
        &self,
        _system_prompt: &str,
        _input_data: &str,
    ) -> Result<TextStream, KernelError> {
        Err(KernelError::InferenceError(
            "Streaming non disponible pour ce backend.".to_string(),
        ))
    }
}