// Copyright (C) 2026 Jorge Andre Castro
// GPL-2.0-or-later
//! # Backend Ollama
//!
//! Implémentation du trait [`InferenceBackend`] communiquant avec un démon Ollama local.

use async_trait::async_trait;
use ollama_rs::{generation::completion::request::GenerationRequest, Ollama};
use tokio_stream::StreamExt;

use crate::backend::{InferenceBackend, TextStream};
use crate::errors::KernelError;

/// Moteur d'inférence basé sur le démon local Ollama (`localhost:11434`).
pub struct OllamaBackend {
    ollama: Ollama,
    model: String,
}

impl OllamaBackend {
    /// Crée un nouveau backend Ollama ciblant un modèle spécifique.
    ///
    /// # Arguments
    /// * `model` - L'identifiant du modèle (ex: `"llama3.2"`, `"deepseek-r1:8b"`).
    pub fn new(model: &str) -> Self {
        Self {
            ollama: Ollama::default(),
            model: model.to_string(),
        }
    }
}

#[async_trait]
impl InferenceBackend for OllamaBackend {
    async fn execute(&self, system_prompt: &str, input_data: &str) -> Result<String, KernelError> {
        let final_prompt = format!("System:\n{}\n\nInput:\n{}", system_prompt, input_data);
        let request = GenerationRequest::new(self.model.clone(), final_prompt);

        let response = self
            .ollama
            .generate(request)
            .await
            .map_err(|e| KernelError::InferenceError(e.to_string()))?;

        Ok(response.response)
    }

    async fn execute_stream(
        &self,
        system_prompt: &str,
        input_data: &str,
    ) -> Result<TextStream, KernelError> {
        let final_prompt = format!("System:\n{}\n\nInput:\n{}", system_prompt, input_data);
        let request = GenerationRequest::new(self.model.clone(), final_prompt);

        let stream = self
            .ollama
            .generate_stream(request)
            .await
            .map_err(|e| KernelError::InferenceError(e.to_string()))?;

        let mapped_stream = stream.map(|res| {
            res.map(|chunks| {
                chunks
                    .iter()
                    .map(|chunk| chunk.response.clone())
                    .collect::<String>()
            })
            .map_err(|e| KernelError::InferenceError(e.to_string()))
        });

        Ok(Box::pin(mapped_stream))
    }
}