//! Fetch and integrity-check the third-party artifacts used by the real router.
//!
//! No model weights are redistributed by FuguFork. This module downloads them
//! from their original licensed sources and verifies pinned SHA-256 digests.

use std::path::{Path, PathBuf};

use futures::StreamExt;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use crate::error::{FuguError, Result};

const QWEN_BASE: &str = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main";
const TRINITY_BASE: &str = "https://huggingface.co/datasets/nshkrdotcom/trinity-coordinator-adapted-qwen3-0.6b/resolve/main";

#[derive(Debug, Clone, Copy)]
struct ArtifactSpec {
    relative_path: &'static str,
    url: &'static str,
    sha256: &'static str,
    backbone: bool,
}

const ARTIFACTS: &[ArtifactSpec] = &[
    ArtifactSpec {
        relative_path: "qwen3-0.6b/config.json",
        url: "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/config.json",
        sha256: "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
        backbone: true,
    },
    ArtifactSpec {
        relative_path: "qwen3-0.6b/tokenizer.json",
        url: "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/tokenizer.json",
        sha256: "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
        backbone: true,
    },
    ArtifactSpec {
        relative_path: "qwen3-0.6b/model.safetensors",
        url: "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors",
        sha256: "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
        backbone: true,
    },
    ArtifactSpec {
        relative_path: "router_head.safetensors",
        url: "https://huggingface.co/datasets/nshkrdotcom/trinity-coordinator-adapted-qwen3-0.6b/resolve/main/router_head.safetensors",
        sha256: "7ff2db0e6659cac4dd68c5fff47a112768042b31321127aeb1412a6d8e6c09be",
        backbone: false,
    },
    ArtifactSpec {
        relative_path: "qwen_router_prompt_eval_cases.json",
        url: "https://raw.githubusercontent.com/nshkrdotcom/trinity_coordinator/main/examples/fixtures/qwen_router_prompt_eval_cases.json",
        sha256: "e70b62de76f4ae510f6b1b7a0e925c3a7feddc2fbc04df514958f502e7eac2b4",
        backbone: false,
    },
    ArtifactSpec {
        relative_path: "checkpoints/embed.safetensors",
        url: "https://huggingface.co/datasets/nshkrdotcom/trinity-coordinator-adapted-qwen3-0.6b/resolve/main/checkpoints/0001_embedder.token_embedding.kernel.safetensors",
        sha256: "09332ee11836e23b583a5336cbaf22b4d292527cbdb1adce245fa908f60a166c",
        backbone: false,
    },
    ArtifactSpec {
        relative_path: "checkpoints/0002_query.kernel.safetensors",
        url: "https://huggingface.co/datasets/nshkrdotcom/trinity-coordinator-adapted-qwen3-0.6b/resolve/main/checkpoints/0002_decoder.blocks.26.self_attention.query.kernel.safetensors",
        sha256: "2a7c181903bae8013a083dfc46df563b795a283dd26a48fcc04bae50876b8eb7",
        backbone: false,
    },
    ArtifactSpec {
        relative_path: "checkpoints/key.safetensors",
        url: "https://huggingface.co/datasets/nshkrdotcom/trinity-coordinator-adapted-qwen3-0.6b/resolve/main/checkpoints/0003_decoder.blocks.26.self_attention.key.kernel.safetensors",
        sha256: "25b731084ffa3ef12bc94fcb7c9805c689d361fd051185ab9dbe35049c0437c8",
        backbone: false,
    },
    ArtifactSpec {
        relative_path: "checkpoints/value.safetensors",
        url: "https://huggingface.co/datasets/nshkrdotcom/trinity-coordinator-adapted-qwen3-0.6b/resolve/main/checkpoints/0004_decoder.blocks.26.self_attention.value.kernel.safetensors",
        sha256: "c8238f211f6a733472ce2bd56729c358898427b05135436b3a04bc21c030166c",
        backbone: false,
    },
    ArtifactSpec {
        relative_path: "checkpoints/output.safetensors",
        url: "https://huggingface.co/datasets/nshkrdotcom/trinity-coordinator-adapted-qwen3-0.6b/resolve/main/checkpoints/0005_decoder.blocks.26.self_attention.output.kernel.safetensors",
        sha256: "0736a3b878757ba594d19b5e283a5d35a6516249aa544e17456ae4fc1615074b",
        backbone: false,
    },
    ArtifactSpec {
        relative_path: "checkpoints/gate.safetensors",
        url: "https://huggingface.co/datasets/nshkrdotcom/trinity-coordinator-adapted-qwen3-0.6b/resolve/main/checkpoints/0006_decoder.blocks.26.ffn.gate.kernel.safetensors",
        sha256: "9ab06340d145dcf28aa6eb8f0c07d48562749e573f61da68f0e49b4c4ee897a2",
        backbone: false,
    },
    ArtifactSpec {
        relative_path: "checkpoints/intermediate.safetensors",
        url: "https://huggingface.co/datasets/nshkrdotcom/trinity-coordinator-adapted-qwen3-0.6b/resolve/main/checkpoints/0007_decoder.blocks.26.ffn.intermediate.kernel.safetensors",
        sha256: "88ee9f710c5eb4d0596be3da140c8ecbd6c40616727c3a6e43a2e71b0b9e07df",
        backbone: false,
    },
    ArtifactSpec {
        relative_path: "checkpoints/ffn_output.safetensors",
        url: "https://huggingface.co/datasets/nshkrdotcom/trinity-coordinator-adapted-qwen3-0.6b/resolve/main/checkpoints/0008_decoder.blocks.26.ffn.output.kernel.safetensors",
        sha256: "07e112aa3778d010ede26f3eb2da5605035c3be79efb3e8e5d0facaf0f07853e",
        backbone: false,
    },
];

/// Summary returned by [`fetch_all`].
#[derive(Debug, Clone, Copy, Default)]
pub struct FetchSummary {
    pub downloaded: usize,
    pub reused: usize,
}

/// Download every required artifact below `root`.
///
/// Existing files are reused only after their SHA-256 digest matches. Each new
/// file is streamed to a `.part` path, verified, and atomically renamed.
pub async fn fetch_all(root: &Path, skip_backbone: bool) -> Result<FetchSummary> {
    let client = reqwest::Client::builder()
        .connect_timeout(std::time::Duration::from_secs(30))
        .timeout(std::time::Duration::from_secs(60 * 60))
        .build()?;
    let mut summary = FetchSummary::default();

    for spec in ARTIFACTS {
        if skip_backbone && spec.backbone {
            continue;
        }
        let destination = root.join(spec.relative_path);
        if destination.is_file() && sha256_file(&destination).await? == spec.sha256 {
            tracing::info!(path = %destination.display(), "Artifact already verified");
            summary.reused += 1;
            continue;
        }
        if let Some(parent) = destination.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        download_one(&client, spec, &destination).await?;
        summary.downloaded += 1;
    }
    Ok(summary)
}

async fn download_one(
    client: &reqwest::Client,
    spec: &ArtifactSpec,
    destination: &Path,
) -> Result<()> {
    let part = part_path(destination);
    if part.exists() {
        tokio::fs::remove_file(&part).await?;
    }
    tracing::info!(path = %destination.display(), "Downloading artifact");
    let response = client.get(spec.url).send().await?.error_for_status()?;
    let mut stream = response.bytes_stream();
    let mut file = tokio::fs::File::create(&part).await?;
    let mut hasher = Sha256::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        hasher.update(&chunk);
        file.write_all(&chunk).await?;
    }
    file.flush().await?;
    file.sync_all().await?;
    drop(file);

    let actual = format!("{:x}", hasher.finalize());
    if actual != spec.sha256 {
        tokio::fs::remove_file(&part).await?;
        return Err(FuguError::Config(format!(
            "artifact {} failed SHA-256 verification: expected {}, got {}",
            spec.relative_path, spec.sha256, actual
        )));
    }
    if destination.exists() {
        tokio::fs::remove_file(destination).await?;
    }
    tokio::fs::rename(&part, destination).await?;
    Ok(())
}

async fn sha256_file(path: &Path) -> Result<String> {
    let mut file = tokio::fs::File::open(path).await?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = tokio::io::AsyncReadExt::read(&mut file, &mut buffer).await?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn part_path(destination: &Path) -> PathBuf {
    let name = destination
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("artifact");
    destination.with_file_name(format!("{name}.part"))
}

/// Artifact-source roots, exposed for diagnostics.
pub fn source_roots() -> (&'static str, &'static str) {
    (QWEN_BASE, TRINITY_BASE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn artifact_paths_and_hashes_are_unique_and_well_formed() {
        let mut paths = std::collections::HashSet::new();
        for artifact in ARTIFACTS {
            assert!(paths.insert(artifact.relative_path));
            assert_eq!(artifact.sha256.len(), 64, "{}", artifact.relative_path);
            assert!(artifact.sha256.bytes().all(|byte| byte.is_ascii_hexdigit()));
            assert!(artifact.url.starts_with("https://"));
        }
    }

    #[test]
    fn source_roots_are_https() {
        let (qwen, trinity) = source_roots();
        assert!(qwen.starts_with("https://"));
        assert!(trinity.starts_with("https://"));
    }
}
