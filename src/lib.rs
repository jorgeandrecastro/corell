// Copyright (C) 2026 Jorge Andre Castro
// GPL-2.0-or-later
//! # Corell Kernel
//!
//! `corell` est un noyau d'inférence IA universel, local-first (0 réseau), asynchrone
//! et agnostique des moteurs, conçu spécifiquement en Rust pour garantir une souveraineté numérique absolue.
//!
//! Ce framework abstrait la plomberie liée à la communication avec les LLM (via des daemons comme Ollama
//! ou des backends embarqués natifs type Candle/GGUF pour Phi ou Mistral) et sécurise la persistance des données
//! d'état via un moteur Key-Value embarqué (`sled`).
//!
//! ## Philosophie et Sécurité
//! - **Zéro Réseau :** Aucun octet ne quitte la machine hôte. Idéal pour les environnements médicaux ou juridiques.
//! - **Agnostique :** Basculez d'un moteur d'inférence ou d'un modèle à un autre via le trait [`InferenceBackend`].
//! - **GPL-2.0-or-later :** Garanti comme un bien commun immuable pour le logiciel libre.

pub mod backend;
pub mod errors;

use std::path::PathBuf;
use backend::{InferenceBackend, TextStream};
use errors::KernelError;

/// Le noyau d'infrastructure principal de Corell.
///
/// Cette structure encapsule un backend d'inférence polymorphe [`InferenceBackend`]
/// et le gestionnaire de stockage persistant local. Elle est conçue pour être thread-safe (`Send + Sync`).
pub struct CorellKernel {
    backend: Box<dyn InferenceBackend>,
    storage: sled::Db,
}

impl CorellKernel {
    /// Initialise une nouvelle instance du Kernel Corell avec un backend spécifique.
    ///
    /// Crée ou ouvre une base de données Key-Value au chemin spécifié et injecte
    /// le moteur d'inférence fourni.
    ///
    /// # Arguments
    /// * `backend` - Une instance implémentant le trait [`InferenceBackend`] (ex: [`OllamaBackend`](backend::OllamaBackend) ou [`EmbeddedBackend`](backend::EmbeddedBackend)).
    /// * `storage_path` - Un `PathBuf` pointant vers le répertoire de stockage des données locales.
    ///
    /// # Errors
    /// Renvoie une erreur [`KernelError::StorageInitError`] si le répertoire de stockage ne peut pas être ouvert ou créé.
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

    /// Sauvegarde une donnée textuelle de manière persistante dans le stockage local embarqué.
    ///
    /// Les modifications sont immédiatement poussées sur le disque de manière synchrone via une opération `flush`.
    ///
    /// # Errors
    /// Renvoie une erreur [`KernelError::StorageOperationError`] en cas de défaillance matérielle ou de corruption de l'index.
    pub fn save_data(&self, key: &str, value: &str) -> Result<(), KernelError> {
        self.storage
            .insert(key, value)
            .map_err(|e| KernelError::StorageOperationError(e.to_string()))?;
        self.storage
            .flush()
            .map_err(|e| KernelError::StorageOperationError(e.to_string()))?;
        Ok(())
    }

    /// Récupère une chaîne de caractères stockée localement à partir de sa clé.
    ///
    /// # Errors
    /// Renvoie une erreur [`KernelError::StorageOperationError`] si la lecture échoue ou si les octets récupérés ne forment pas une chaîne UTF-8 valide.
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

    /// Exécute une inférence universelle synchrone et renvoie le bloc de texte complet généré.
    ///
    /// # Arguments
    /// * `system_prompt` - Les consignes métiers définissant le rôle de l'IA.
    /// * `input_data` - Le contenu textuel brut à traiter ou analyser.
    ///
    /// # Errors
    /// Renvoie une erreur [`KernelError::InferenceError`] si le backend d'inférence sous-jacent échoue.
    pub async fn execute(&self, system_prompt: &str, input_data: &str) -> Result<String, KernelError> {
        self.backend.execute(system_prompt, input_data).await
    }

    /// Exécute une inférence universelle asynchrone en mode **Streaming** (Token-by-Token).
    ///
    /// # Errors
    /// Renvoie une erreur [`KernelError::InferenceError`] dès l'initialisation du flux si la connexion avec le moteur local échoue.
    pub async fn execute_stream(
        &self,
        system_prompt: &str,
        input_data: &str,
    ) -> Result<TextStream, KernelError> {
        self.backend.execute_stream(system_prompt, input_data).await
    }
}