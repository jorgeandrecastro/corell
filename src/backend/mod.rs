// Copyright (C) 2026 Jorge Andre Castro
// GPL-2.0-or-later
//! # Module Backend
//!
//! Ce module définit le trait [`InferenceBackend`] et ses implémentations concrètes
//! permettant d'exécuter des modèles soit via des services externes locaux (ex: Ollama),
//! soit directement de manière embarquée (ex: modèles Phi ou Mistral au format GGUF/Safetensors).

pub mod embedded;
pub mod ollama;

pub use embedded::EmbeddedBackend;
pub use ollama::OllamaBackend;

use async_trait::async_trait;
use futures::Stream;
use std::pin::Pin;
use crate::errors::KernelError;

/// Type représentant un flux de réponse token-par-token généré de manière asynchrone.
pub type TextStream = Pin<Box<dyn Stream<Item = Result<String, KernelError>> + Send>>;

/// Contrat d'abstraction pour tout moteur d'inférence supporté par `corell`.
///
/// Toute structure implémentant ce trait doit être réutilisable dans des contextes multi-threads (`Send + Sync`).
#[async_trait]
pub trait InferenceBackend: Send + Sync {
    /// Exécute une requête d'inférence complète de manière bloquante / synchrone (awaitable).
    async fn execute(&self, system_prompt: &str, input_data: &str) -> Result<String, KernelError>;

    /// Exécute une requête d'inférence en renvoyant un flux continu ([`TextStream`]).
    async fn execute_stream(
        &self,
        system_prompt: &str,
        input_data: &str,
    ) -> Result<TextStream, KernelError>;
}