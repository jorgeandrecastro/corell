// Copyright (C) 2026 Jorge Andre Castro
// GPL-2.0-or-later
//! # Corell Kernel
//!
//! `corell` is a universal, local-first (network-free), asynchronous AI inference
//! kernel, backend-agnostic and designed in Rust to guarantee complete digital sovereignty.
//!
//! This framework abstracts communication with LLMs (through daemons such as Ollama
//! or native embedded Candle/GGUF backends for Phi or Mistral) and secures state
//! persistence through an embedded Key-Value engine (`sled`).
//!
//! ## Philosophy and Security
//! - **Zero network:** No byte leaves the host machine. Ideal for medical and legal environments.
//! - **Backend-agnostic:** Switch between inference engines or models through the [`InferenceBackend`] trait.
//! - **GPL-2.0-or-later:** Guaranteed as a permanent commons for free software.

pub mod backend;
pub mod errors;

use std::path::PathBuf;
use backend::{InferenceBackend, TextStream};
use errors::KernelError;

/// Corell's main infrastructure kernel.
///
/// This structure encapsulates a polymorphic [`InferenceBackend`] and the local
/// persistent storage manager. It is designed to be thread-safe (`Send + Sync`).
pub struct CorellKernel {
    backend: Box<dyn InferenceBackend>,
    storage: sled::Db,
}

impl CorellKernel {
    /// Initializes a new Corell Kernel instance with a specific backend.
    ///
    /// Creates or opens a Key-Value database at the specified path and injects
    /// the supplied inference engine.
    ///
    /// # Arguments
    /// * `backend` - An implementation of [`InferenceBackend`] (for example, [`OllamaBackend`](backend::OllamaBackend) or [`EmbeddedBackend`](backend::EmbeddedBackend)).
    /// * `storage_path` - A `PathBuf` pointing to the local data storage directory.
    ///
    /// # Errors
    /// Returns [`KernelError::StorageInitError`] if the storage directory cannot be opened or created.
    ///
    /// # Examples
    /// ```no_run
    /// use corell::{CorellKernel, backend::OllamaBackend};
    /// use std::path::PathBuf;
    ///
    /// let backend = Box::new(OllamaBackend::new("llama3.2"));
    /// let storage = PathBuf::from("./vault");
    /// let kernel = CorellKernel::new(backend, storage).unwrap();
    /// ```
    pub fn new(
        backend: Box<dyn InferenceBackend>,
        storage_path: PathBuf,
    ) -> Result<Self, KernelError> {
        let storage = sled::open(storage_path)
            .map_err(|e| KernelError::StorageInitError(e.to_string()))?;

        Ok(Self { backend, storage })
    }

    /// Persistently saves text data in the embedded local storage.
    ///
    /// Changes are immediately pushed to disk synchronously through a `flush` operation.
    ///
    /// # Errors
    /// Returns [`KernelError::StorageOperationError`] if a hardware failure or index corruption occurs.
    pub fn save_data(&self, key: &str, value: &str) -> Result<(), KernelError> {
        self.storage
            .insert(key, value)
            .map_err(|e| KernelError::StorageOperationError(e.to_string()))?;
        self.storage
            .flush()
            .map_err(|e| KernelError::StorageOperationError(e.to_string()))?;
        Ok(())
    }

    /// Retrieves a locally stored string by key.
    ///
    /// # Errors
    /// Returns [`KernelError::StorageOperationError`] if the read fails or the retrieved bytes do not form a valid UTF-8 string.
    pub fn get_data(&self, key: &str) -> Result<Option<String>, KernelError> {
        let result = self
            .storage
            .get(key)
            .map_err(|e| KernelError::StorageOperationError(e.to_string()))?;

        match result {
            Some(ivec) => String::from_utf8(ivec.to_vec())
                .map(Some)
                .map_err(|e| KernelError::StorageOperationError(e.to_string())),
            None => Ok(None),
        }
    }

    /// Runs universal synchronous inference and returns the complete generated text block.
    ///
    /// # Arguments
    /// * `system_prompt` - Business instructions that define the AI role.
    /// * `input_data` - Raw text to process or analyze.
    ///
    /// # Errors
    /// Returns [`KernelError::InferenceError`] if the underlying inference backend fails.
    pub async fn execute(&self, system_prompt: &str, input_data: &str) -> Result<String, KernelError> {
        self.backend.execute(system_prompt, input_data).await
    }

    /// Runs universal asynchronous inference in **streaming** mode (token by token).
    ///
    /// # Errors
    /// Returns [`KernelError::InferenceError`] during stream initialization if the connection to the local engine fails.
    pub async fn execute_stream(
        &self,
        system_prompt: &str,
        input_data: &str,
    ) -> Result<TextStream, KernelError> {
        self.backend.execute_stream(system_prompt, input_data).await
    }
}