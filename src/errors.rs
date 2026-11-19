// Copyright (C) 2026 Jorge Andre Castro
// GPL-2.0-or-later
//! # System Error Management for the Corell Kernel
//!
//! This module centralizes and formalizes all failures and anomalies that may
//! occur during the inference kernel lifecycle. It uses the `thiserror` crate
//! to generate clear, typed, and explicit error messages.

use thiserror::Error;

/// Descriptive enumeration of Corell Kernel infrastructure errors.
#[derive(Error, Debug)]
pub enum KernelError {
    /// Raised when the persistent storage subsystem cannot initialize.
    /// This usually occurs because of insufficient permissions or a nonexistent directory.
    #[error("Critical embedded Sled storage initialization error: {0}")]
    StorageInitError(String),

    /// Raised when a local database write (`insert`), read (`get`), or synchronous synchronization (`flush`) fails.
    #[error("Local storage operation error: {0}")]
    StorageOperationError(String),

    /// Raised when an inference engine fails (for example, Ollama is unreachable, a GGUF/Safetensors file is missing or corrupted, or generation fails).
    #[error("Inference engine communication or execution failed: {0}")]
    InferenceError(String),

    /// Generic I/O error returned by the host operating system.
    #[error("System I/O error: {0}")]
    IoError(#[from] std::io::Error),
}