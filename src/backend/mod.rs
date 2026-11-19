// Copyright (C) 2026 Jorge Andre Castro
// GPL-2.0-or-later
//! # Module Backend
//!
//! This module defines the [`InferenceBackend`] trait and its concrete implementations,
//! allowing models to run either through local external services (for example, Ollama)
//! or directly in embedded mode (for example, Phi or Mistral models in GGUF/Safetensors format).

pub mod embedded;
pub mod ollama;

pub use embedded::EmbeddedBackend;
pub use ollama::OllamaBackend;

use async_trait::async_trait;
use futures::Stream;
use std::pin::Pin;
use crate::errors::KernelError;

/// A type representing an asynchronously generated token-by-token response stream.
pub type TextStream = Pin<Box<dyn Stream<Item = Result<String, KernelError>> + Send>>;

/// Abstraction contract for every inference engine supported by `corell`.
///
/// Every structure implementing this trait must be reusable in multithreaded contexts (`Send + Sync`).
#[async_trait]
pub trait InferenceBackend: Send + Sync {
    /// Executes a complete inference request in blocking/synchronous (awaitable) mode.
    async fn execute(&self, system_prompt: &str, input_data: &str) -> Result<String, KernelError>;

    /// Executes an inference request and returns a continuous [`TextStream`] stream.
    async fn execute_stream(
        &self,
        system_prompt: &str,
        input_data: &str,
    ) -> Result<TextStream, KernelError>;
}