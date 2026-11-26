# corell

[![Crates.io](https://img.shields.io/crates/v/corell.svg)](https://crates.io/crates/corell)
[![Documentation](https://docs.rs/corell/badge.svg)](https://docs.rs/corell)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20or%20Apache--2.0-blue.svg)](https://opensource.org/licenses/MIT)
[![Rust Edition](https://img.shields.io/badge/rust-2024-orange.svg)](https://doc.rust-lang.org/edition-guide/rust-2024/index.html)

> A universal, asynchronous, backend-agnostic, local-first AI inference kernel for Rust, with no network access.

--------------------------------------------------------------------------------

## Philosophy

Corell is built around one imperative: no byte leaves your machine.

In environments where data sovereignty is non-negotiable (medical records, legal documents, and industrial intellectual property), cloud solutions are not an option. Corell abstracts local inference through interchangeable backends (the Ollama daemon or native embedded GGUF model execution) and secures state persistence through an embedded Key-Value engine (sled), with no external network dependency.

Three core guarantees:

- Zero network: Designed for air-gapped environments. No telemetry and no outgoing calls.
- Engine and model agnosticism: Switch from a local daemon (Ollama with llama3.2 or deepseek-r1) to a self-contained embedded model (Llama, Mistral, Qwen, Phi-3, Gemma) through the unified InferenceBackend trait.
- Public commons: Licensed under GPL-2.0-or-later. Permanently free.

--------------------------------------------------------------------------------

## What's new in v0.2.0

- Multi-backend architecture: Complete decoupling of the inference engine through the InferenceBackend trait.
- Universal Embedded Backend (EmbeddedBackend): Direct local GGUF inference with automatic architecture detection (Llama, Mistral, Phi, Qwen, Gemma...) and no third-party server.
- Dynamic prompt management: Added PromptStyle (ChatML, Phi3, Llama, Raw) to adapt formatting to the loaded model.
- Ollama backend (OllamaBackend): Clean wrapper around the local Ollama driver.
- Enhanced error handling: Expanded KernelError::InferenceError to cover all inference engines.

--------------------------------------------------------------------------------

## Requirements

1. Rust >= 1.85 (2024 edition required)
2. For the optional Ollama backend:
   - Ollama (https://ollama.com/download) installed and running on localhost:11434
   - Target model downloaded (`ollama pull llama3.2` or `ollama pull deepseek-r1:8b`)
3. For the optional embedded backend:
   - Local model file (for example, `qwen2.5-1.5b-instruct.gguf`) and tokenizer file (`tokenizer.json`)

--------------------------------------------------------------------------------

## Installation

Add Corell to your Cargo.toml:

[dependencies]
corell = "0.2"
tokio = { version = "1", features = ["full"] }
tokio-stream = "0.1"

--------------------------------------------------------------------------------

## Quick Start

### 1. Inference through Ollama (OllamaBackend)
```rust

use corell::{CorellKernel, backend::OllamaBackend};
use std::path::PathBuf;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = Box::new(OllamaBackend::new("llama3.2"));
    let kernel = CorellKernel::new(backend, PathBuf::from("./vault"))?;

    let response = kernel
        .execute(
            "You are an expert in legal summarization.",
            "Analyze this contract: [...]",
        )
        .await?;

    println!("{}", response);
    Ok(())
}
```

### 2. Inference through an embedded/self-contained model (EmbeddedBackend)

Run any GGUF model (Llama-3, Mistral, Qwen, Phi-3...) directly without a local server. The backend automatically detects the `.gguf` file architecture.

```rust
use corell::{CorellKernel, backend::{EmbeddedBackend, PromptStyle}};
use std::path::PathBuf;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = Box::new(
        EmbeddedBackend::new(
            PathBuf::from("./models/qwen2.5-1.5b-instruct.gguf"),
            PathBuf::from("./models/tokenizer.json"),
        )
        .with_prompt_style(PromptStyle::ChatML)
    );

    let kernel = CorellKernel::new(backend, PathBuf::from("./vault"))?;

    let response = kernel
        .execute(
            "You are a medical assistant. Do not provide a diagnosis.",
            "What are the common symptoms of vitamin D deficiency?",
        )
        .await?;

    println!("{}", response);
    Ok(())
}
```

### 3. Streaming inference (token by token)
```rust

use corell::{CorellKernel, backend::OllamaBackend};
use std::path::PathBuf;
use tokio_stream::StreamExt;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = Box::new(OllamaBackend::new("deepseek-r1:8b"));
    let kernel = CorellKernel::new(backend, PathBuf::from("./vault"))?;

    let mut stream = kernel
        .execute_stream(
            "You are a Rust expert.",
            "Explain the difference between Rc and Arc.",
        )
        .await?;

    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(text) => print!("{}", text),
            Err(e) => eprintln!("Streaming error: {}", e),
        }
    }
    Ok(())
}
```

### 4. Local persistence (Key-Value)
```rust

use corell::{CorellKernel, backend::OllamaBackend};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = Box::new(OllamaBackend::new("llama3.2"));
    let kernel = CorellKernel::new(backend, PathBuf::from("./vault"))?;

    // Write
    kernel.save_data("session:001:context", "Summary of the previous session...")?;

    // Read
    if let Some(value) = kernel.get_data("session:001:context")? {
        println!("Retrieved context: {}", value);
    }

    Ok(())
}
```

--------------------------------------------------------------------------------

## Architecture

corell/
├── src/
│   ├── lib.rs          # CorellKernel: public entry point
│   ├── errors.rs       # KernelError: typed error enumeration
│   └── backend/        # Abstraction and inference engines
│       ├── mod.rs      # InferenceBackend trait and TextStream
│       ├── ollama.rs   # OllamaBackend implementation
│       └── embedded.rs # EmbeddedBackend implementation (native ML)
├── Cargo.toml
└── README.md

--------------------------------------------------------------------------------

## CorellKernel

Method                      Description
--------------------------------------------------------------------------------
new(backend, path)          Initializes the kernel with an inference backend and opens or creates local storage
execute(system, input)      Runs blocking inference through the configured backend and returns the complete text
execute_stream(system, in)  Runs streaming inference and returns a TextStream
save_data(key, value)       Persists a value with a synchronous disk flush
get_data(key)               Retrieves a value by key (Option<String>)

--------------------------------------------------------------------------------

## Available Backends

Backend           Description                                         External dependencies
-------------------------------------------------------------------------------------------------------------
OllamaBackend     Delegates inference to a local Ollama instance     Ollama running on localhost:11434
EmbeddedBackend   Universal in-memory self-contained inference (GGUF) Local files (.gguf + tokenizer.json)

--------------------------------------------------------------------------------

## KernelError

Variant                Cause
--------------------------------------------------------------------------------
StorageInitError       Insufficient permissions or failure to open the sled directory
StorageOperationError  Failed sled read, write, or flush
InferenceError         Inference engine inaccessible, model file missing, or generation failure
IoError                System I/O error (through #[from] std::io::Error)

--------------------------------------------------------------------------------

## Supported Models

### Via OllamaBackend

Model            Pull command                  Recommended use
--------------------------------------------------------------------------------
llama3.2         ollama pull llama3.2          General use, long context
deepseek-r1:8b   ollama pull deepseek-r1:8b    Reasoning, analysis
mistral          ollama pull mistral           Versatile, fast
phi4             ollama pull phi4              Limited resources

### Via EmbeddedBackend

Automatic architecture detection from the GGUF file:

Model                   Format   Recommended prompt style    Ideal use cases
-----------------------------------------------------------------------------------------------
Llama 3 / 3.2           GGUF     PromptStyle::Llama          General use, reasoning
Mistral / Mixtral       GGUF     PromptStyle::Llama or Raw   Complex tasks, code
Qwen 2.5 (0.5B–7B)      GGUF     PromptStyle::ChatML         Ultra-fast, multilingual inference
Phi-3 / Phi-4           GGUF     PromptStyle::Phi3           Embedded use, low RAM footprint
Gemma                   GGUF     PromptStyle::Raw            Text analysis, edge

--------------------------------------------------------------------------------

## Use Cases

Corell is particularly well suited for:

- Healthcare systems: Clinical record analysis without leaving the hospital information system.
- Legal practices: Contract summarization and information extraction within a closed environment.
- Industry and R&D: Processing sensitive data covered by confidentiality agreements.
- Public administration: Compliance with data localization regulations (GDPR, HDS).
- Embedded and edge applications: Autonomous execution of small LLMs without an external server.

--------------------------------------------------------------------------------

## Contributing

Contributions are welcome. This project follows free-software principles.
```bash
git clone https://github.com/jorgeandrecastro/corell
cd corell
cargo build
cargo test

```

Please open an issue before a substantial PR to discuss its scope.

--------------------------------------------------------------------------------
## 🛡️ License

Licensed under either of:

    MIT license (http://opensource.org/licenses/MIT)

    Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

at your option.

## 🦅 About

Developed by Jorge Andre Castro.