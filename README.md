# corell

> Un kernel d'inférence IA universel, asynchrone, agnostique et local-first (0 réseau) en Rust.

https://crates.io/crates/corell
https://docs.rs/corell
License: GPL-2.0-or-later
Rust Edition 2024

--------------------------------------------------------------------------------

## Philosophie

corell est conçu pour un seul impératif : aucun octet ne quitte votre machine.

Dans les environnements où la souveraineté des données est non négociable (dossiers médicaux, documents juridiques, propriété intellectuelle industrielle), les solutions cloud ne sont pas une option. corell abstrait la plomberie d'inférence locale via des backends interchangeables (démon Ollama ou exécution embarquée native de modèles GGUF) et sécurise la persistance d'état via un moteur Key-Value embarqué (sled), le tout sans aucune dépendance réseau externe.

Trois garanties fondamentales :

- Zéro réseau : Conçu pour des environnements air-gapped. Aucune télémétrie, aucun appel sortant.
- Agnosticisme moteur & modèle : Basculez d'un démon local (Ollama avec llama3.2 ou deepseek-r1) à un modèle autonome embarqué (Llama, Mistral, Qwen, Phi-3, Gemma) via le trait unifié InferenceBackend.
- Bien commun : Licencié GPL-2.0-or-later. Immuablement libre.

--------------------------------------------------------------------------------

## Nouveautés de la v0.2.0

- Architecture Multi-Backend : Découplage complet du moteur d'inférence via le trait InferenceBackend.
- Backend Embarqué Universel (EmbeddedBackend) : Inférence locale directe au format GGUF avec détection automatique d'architecture (Llama, Mistral, Phi, Qwen, Gemma...) sans serveur tiers.
- Gestion Dynamique des Prompts : Ajout de PromptStyle (ChatML, Phi3, Llama, Raw) pour adapter le formatage au modèle chargé.
- Backend Ollama (OllamaBackend) : Encapsulation propre du pilote Ollama local.
- Gestion des erreurs enrichie : Clarification de KernelError::InferenceError pour couvrir l'ensemble des moteurs d'inférence.

--------------------------------------------------------------------------------

## Prérequis

1. Rust >= 1.85 (édition 2024 requise)
2. Pour le backend Ollama (optionnel) :
   - Ollama (https://ollama.com/download) installé et exécuté sur localhost:11434
   - Modèle cible téléchargé (ollama pull llama3.2 ou ollama pull deepseek-r1:8b)
3. Pour le backend embarqué (optionnel) :
   - Fichiers locaux du modèle (ex: qwen2.5-1.5b-instruct.gguf) et de son tokenizer (tokenizer.json)

--------------------------------------------------------------------------------

## Installation

Ajoutez corell à votre Cargo.toml :

[dependencies]
corell = "0.2"
tokio = { version = "1", features = ["full"] }
tokio-stream = "0.1"

--------------------------------------------------------------------------------

## Démarrage rapide

### 1. Inférence via Ollama (OllamaBackend)
```rust

use corell::{CorellKernel, backend::OllamaBackend};
use std::path::PathBuf;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = Box::new(OllamaBackend::new("llama3.2"));
    let kernel = CorellKernel::new(backend, PathBuf::from("./vault"))?;

    let response = kernel
        .execute(
            "Tu es un expert en résumé juridique. Réponds en français.",
            "Analyse ce contrat : [...]",
        )
        .await?;

    println!("{}", response);
    Ok(())
}
```

### 2. Inférence via Modèle Embarqué / Autonome (EmbeddedBackend)

Exécution directe de tout modèle GGUF (Llama-3, Mistral, Qwen, Phi-3...) sans serveur local. Le backend détecte automatiquement l'architecture du fichier .gguf.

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
            "Tu es un assistant médical. Ne fournis pas de diagnostic.",
            "Quels sont les symptômes courants d'une carence en vitamine D ?",
        )
        .await?;

    println!("{}", response);
    Ok(())
}
```

### 3. Inférence en streaming (Token-by-Token)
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
            "Tu es un expert en Rust.",
            "Explique la différence entre Rc et Arc.",
        )
        .await?;

    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(text) => print!("{}", text),
            Err(e) => eprintln!("Erreur de streaming : {}", e),
        }
    }
    Ok(())
}
```

### 4. Persistance locale (Key-Value)
```rust

use corell::{CorellKernel, backend::OllamaBackend};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let backend = Box::new(OllamaBackend::new("llama3.2"));
    let kernel = CorellKernel::new(backend, PathBuf::from("./vault"))?;

    // Écriture
    kernel.save_data("session:001:context", "Résumé de la session précédente...")?;

    // Lecture
    if let Some(value) = kernel.get_data("session:001:context")? {
        println!("Contexte récupéré : {}", value);
    }

    Ok(())
}
```

--------------------------------------------------------------------------------

## Architecture

corell/
├── src/
│   ├── lib.rs          # CorellKernel : point d'entrée public
│   ├── errors.rs       # KernelError  : énumération d'erreurs typées
│   └── backend/        # Abstraction et moteurs d'inférence
│       ├── mod.rs      # Trait InferenceBackend & TextStream
│       ├── ollama.rs   # Implémentation OllamaBackend
│       └── embedded.rs # Implémentation EmbeddedBackend (Native ML)
├── Cargo.toml
└── README.md

--------------------------------------------------------------------------------

## CorellKernel

Méthode                     Description
--------------------------------------------------------------------------------
new(backend, path)          Initialise le kernel avec un backend d'inférence et ouvre/crée le stockage local
execute(system, input)      Inférence bloquante via le backend configuré, retourne le texte complet
execute_stream(system, in)  Inférence en streaming, retourne un TextStream
save_data(key, value)       Persiste une valeur avec flush synchrone sur disque
get_data(key)               Récupère une valeur par clé (Option<String>)

--------------------------------------------------------------------------------

## Backends Disponibles

Backend           Description                                         Dépendances externes
-------------------------------------------------------------------------------------------------------------
OllamaBackend     Délègue l'inférence à une instance d'Ollama locale  Ollama s'exécutant sur localhost:11434
EmbeddedBackend   Inférence autonome universelle en mémoire (GGUF)   Fichiers locaux (.gguf + tokenizer.json)

--------------------------------------------------------------------------------

## KernelError

Variante               Cause
--------------------------------------------------------------------------------
StorageInitError       Droits insuffisants ou problème d'ouverture du répertoire sled
StorageOperationError  Échec de lecture/écriture/flush dans sled
InferenceError         Moteur d'inférence inaccessible, fichier modèle introuvable ou erreur de génération
IoError                Erreur d'E/S système (via #[from] std::io::Error)

--------------------------------------------------------------------------------

## Modèles supportés

### Via OllamaBackend

Modèle           Commande pull                 Usage recommandé
--------------------------------------------------------------------------------
llama3.2         ollama pull llama3.2          Usage général, contexte long
deepseek-r1:8b   ollama pull deepseek-r1:8b    Raisonnement, analyse
mistral          ollama pull mistral           Polyvalent, rapide
phi4             ollama pull phi4              Ressources limitées

### Via EmbeddedBackend

Détection d'architecture automatique à la lecture du fichier GGUF :

Modèle                  Format   Style de prompt recommandé   Contextes idéaux
-----------------------------------------------------------------------------------------------
Llama 3 / 3.2           GGUF     PromptStyle::Llama           Polyvalent, raisonnement
Mistral / Mixtral       GGUF     PromptStyle::Llama ou Raw    Tâches complexes, code
Qwen 2.5 (0.5B à 7B)    GGUF     PromptStyle::ChatML          Inférence ultra-rapide, multilingue
Phi-3 / Phi-4           GGUF     PromptStyle::Phi3            Embarqué, faible empreinte RAM
Gemma                   GGUF     PromptStyle::Raw             Analyse de texte, edge

--------------------------------------------------------------------------------

## Cas d'usage

corell est particulièrement adapté pour :

- Systèmes de santé : Analyse de dossiers cliniques sans quitter le SI hospitalier.
- Cabinets juridiques : Résumé et extraction d'informations contractuelles en circuit fermé.
- Industrie et R&D : Traitement de données sensibles soumises à des accords de confidentialité.
- Administrations : Respect des réglementations sur la localisation des données (RGPD, HDS).
- Applications embarquées / Edge : Exécution autonome de petits LLM sans serveur externe.

--------------------------------------------------------------------------------

## Contribution

Les contributions sont les bienvenues. Ce projet suit les principes du logiciel libre.
```bash
git clone https://github.com/jorgeandrecastro/corell
cd corell
cargo build
cargo test

```

Merci d'ouvrir une issue avant toute PR substantielle afin d'en discuter le périmètre.

--------------------------------------------------------------------------------

## Licence

corell est distribué sous licence GPL-2.0-or-later.

Vous êtes libre de l'utiliser, le modifier et le redistribuer, à condition que tout travail dérivé reste sous la même licence. Voir LICENSE pour le texte complet.

Développé par Jorge Andre Castro.