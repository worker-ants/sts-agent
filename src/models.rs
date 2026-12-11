//! Model downloads from the Hugging Face Hub (standard HF cache).

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// CosyVoice3 weights converted for Candle (LLM, Flow, ONNX frontends,
/// default voice features).
pub const COSYVOICE_REPO: &str = "spensercai/CosyVoice3-0.5B-Candle";
pub const COSYVOICE_REV: &str = "ccdf65f11d4352c13692e700560076bd61a531e3";
/// HiFT re-imported from the official checkpoint with the F64 F0 path,
/// plus the matching config and full tokenizer, for the vendored crate.
pub const COSYVOICE_RES_REPO: &str = "yexiyue/talechime-resources";
pub const COSYVOICE_RES_REV: &str = "1ae47e4998c45f60c8c62bb4090136b6554e17d0";
pub const COSYVOICE_RES_DIR: &str = "native/cosyvoice3-v3";

pub const SILERO_REPO: &str = "onnx-community/silero-vad";
pub const SILERO_REV: &str = "e71cae966052b992a7eca6b17738916ce0eca4ec";

pub struct Hub {
    client: hf_hub::HFClient,
}

impl Hub {
    pub fn new() -> Result<Self> {
        Ok(Self {
            client: hf_hub::HFClient::new().context("create Hugging Face client")?,
        })
    }

    /// Download (or reuse from cache) one file and return its local path.
    pub async fn file(&self, repo: &str, revision: Option<&str>, filename: &str) -> Result<PathBuf> {
        let (owner, name) = repo
            .split_once('/')
            .with_context(|| format!("repo id must be owner/name: {repo}"))?;
        tracing::info!("model file {repo}/{filename} (first run downloads it; this can take a while)");
        let path = self
            .client
            .model(owner, name)
            .download_file()
            .filename(filename)
            .maybe_revision(revision.map(str::to_string))
            .send()
            .await
            .with_context(|| format!("download {repo}/{filename}"))?;
        Ok(path)
    }

    /// Assemble the directory layout `cosyvoice3::CosyVoice3::load` expects
    /// (`llm/flow/hift.safetensors`, `config.json`, `tokenizer/`) from
    /// symlinks into the HF cache.
    pub async fn cosyvoice_dir(&self, data_dir: &Path) -> Result<PathBuf> {
        let dir = data_dir.join("cosyvoice3");
        std::fs::create_dir_all(dir.join("tokenizer"))?;
        let files: [(&str, Option<&str>, String, &str); 5] = [
            (COSYVOICE_REPO, Some(COSYVOICE_REV), "llm.safetensors".into(), "llm.safetensors"),
            (COSYVOICE_REPO, Some(COSYVOICE_REV), "flow.safetensors".into(), "flow.safetensors"),
            (
                COSYVOICE_RES_REPO,
                Some(COSYVOICE_RES_REV),
                format!("{COSYVOICE_RES_DIR}/hift.safetensors"),
                "hift.safetensors",
            ),
            (
                COSYVOICE_RES_REPO,
                Some(COSYVOICE_RES_REV),
                format!("{COSYVOICE_RES_DIR}/config.json"),
                "config.json",
            ),
            (
                COSYVOICE_RES_REPO,
                Some(COSYVOICE_RES_REV),
                format!("{COSYVOICE_RES_DIR}/tokenizer/tokenizer.json"),
                "tokenizer/tokenizer.json",
            ),
        ];
        for (repo, rev, remote, local) in files {
            let src = self.file(repo, rev, &remote).await?;
            link(&src, &dir.join(local))?;
        }
        Ok(dir)
    }

    /// Directory with `campplus.onnx` and `speech_tokenizer_v3.onnx`
    /// (only needed to extract features from a custom voice WAV).
    pub async fn cosyvoice_frontend_dir(&self, data_dir: &Path) -> Result<PathBuf> {
        let dir = data_dir.join("cosyvoice3-frontend");
        std::fs::create_dir_all(&dir)?;
        for f in ["campplus.onnx", "speech_tokenizer_v3.onnx"] {
            let src = self.file(COSYVOICE_REPO, Some(COSYVOICE_REV), f).await?;
            link(&src, &dir.join(f))?;
        }
        Ok(dir)
    }
}

fn link(src: &Path, dst: &Path) -> Result<()> {
    let src = std::fs::canonicalize(src)?;
    if let Ok(existing) = std::fs::read_link(dst) {
        if existing == src {
            return Ok(());
        }
    }
    if dst.symlink_metadata().is_ok() {
        std::fs::remove_file(dst)?;
    }
    #[cfg(unix)]
    std::os::unix::fs::symlink(&src, dst)?;
    #[cfg(not(unix))]
    std::fs::copy(&src, dst).map(|_| ())?;
    Ok(())
}
