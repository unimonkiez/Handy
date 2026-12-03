//! Searching the Hugging Face Hub for models Handy can run.
//!
//! transcribe-cpp loads GGUF files and legacy whisper.cpp GGML `.bin` files, so
//! a repository is offered when it has at least one such file at its root (the
//! HF-cache discovery only reads snapshot roots). Anything else — CTranslate2,
//! safetensors, ONNX, PyTorch checkpoints — is not offered.
//!
//! Only the Hub's public, unauthenticated API is used, matching how the
//! downloader fetches files: private and gated repositories are reported as
//! such rather than attempted.

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use specta::Type;
use std::time::Duration;

const HF_API: &str = "https://huggingface.co/api";
const HF_SITE: &str = "https://huggingface.co/";
const SEARCH_LIMIT: u32 = 40;
const REQUEST_TIMEOUT: Duration = Duration::from_secs(20);

/// Words in a repo id, tag or pipeline that mark a speech model. A `.gguf`
/// alone could be an LLM, so GGUF repos also need one of these.
const SPEECH_HINTS: &[&str] = &[
    "whisper",
    "parakeet",
    "moonshine",
    "canary",
    "voxtral",
    "sensevoice",
    "nemotron",
    "asr",
    "speech",
    "stt",
    "transcri",
];

/// `.bin` names that are PyTorch/trainer checkpoints, never GGML.
const NON_GGML_BIN_PREFIXES: &[&str] = &[
    "pytorch_model",
    "training_args",
    "optimizer",
    "scheduler",
    "rng_state",
    "flax_model",
    "tf_model",
];

/// One repository in a search, with the files Handy could run from it.
#[derive(Debug, Clone, Serialize, Type)]
pub struct HfRepoResult {
    pub repo_id: String,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: Option<String>,
    /// Root-level files transcribe-cpp can load; empty when the repo was
    /// looked up directly but holds none (e.g. a CTranslate2 conversion).
    pub files: Vec<String>,
    /// Gated or private: the public API can't download from it.
    pub restricted: bool,
    /// A short hint about what the repo holds when it has no loadable files.
    pub format_hint: Option<String>,
}

/// A loadable file in a repo, with its size, ready to register.
#[derive(Debug, Clone, Serialize, Type)]
pub struct HfRepoFile {
    pub filename: String,
    pub size_mb: u64,
}

/// A repo's loadable files at a pinned commit.
#[derive(Debug, Clone, Serialize, Type)]
pub struct HfRepoFiles {
    pub repo_id: String,
    /// Commit the files were listed at; downloads pin to it.
    pub revision: String,
    pub files: Vec<HfRepoFile>,
}

#[derive(Deserialize)]
struct ApiSibling {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<ApiLfs>,
}

#[derive(Deserialize)]
struct ApiLfs {
    size: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ApiModel {
    id: String,
    #[serde(default)]
    sha: Option<String>,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(default)]
    last_modified: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default, rename = "pipeline_tag")]
    pipeline_tag: Option<String>,
    #[serde(default)]
    library_name: Option<String>,
    /// `false`, or `"auto"` / `"manual"` when gated.
    #[serde(default)]
    gated: serde_json::Value,
    #[serde(default)]
    private: bool,
    #[serde(default)]
    siblings: Vec<ApiSibling>,
}

impl ApiModel {
    fn restricted(&self) -> bool {
        self.private
            || !matches!(
                self.gated,
                serde_json::Value::Bool(false) | serde_json::Value::Null
            )
    }

    fn loadable_files(&self) -> Vec<&ApiSibling> {
        self.siblings
            .iter()
            .filter(|s| is_loadable_file(&self.id, &s.rfilename))
            .collect()
    }

    fn looks_like_speech(&self) -> bool {
        let haystacks = std::iter::once(self.id.as_str())
            .chain(self.tags.iter().map(String::as_str))
            .chain(self.pipeline_tag.as_deref());
        haystacks.map(str::to_lowercase).any(|h| {
            h == "automatic-speech-recognition" || SPEECH_HINTS.iter().any(|w| h.contains(w))
        })
    }

    /// What a repo with nothing loadable holds, to explain why.
    fn format_hint(&self) -> Option<String> {
        let has = |pred: &dyn Fn(&str) -> bool| self.siblings.iter().any(|s| pred(&s.rfilename));
        let tagged = |t: &str| {
            self.tags.iter().any(|x| x.eq_ignore_ascii_case(t))
                || self
                    .library_name
                    .as_deref()
                    .is_some_and(|l| l.eq_ignore_ascii_case(t))
        };
        let hint = if tagged("ctranslate2")
            || has(&|f| {
                f == "model.bin"
                    && self.siblings.iter().any(|s| {
                        s.rfilename == "vocabulary.json" || s.rfilename == "vocabulary.txt"
                    })
            }) {
            "CTranslate2 (faster-whisper)"
        } else if has(&|f| f.ends_with(".onnx")) {
            "ONNX"
        } else if has(&|f| f.ends_with(".safetensors")) {
            "safetensors (Transformers)"
        } else if has(&|f| f.ends_with(".gguf") || f.ends_with(".bin")) {
            "files in subfolders or unrecognised .bin"
        } else {
            return None;
        };
        Some(hint.to_string())
    }
}

/// Whether transcribe-cpp can load `filename` from `repo_id`: a root-level
/// `.gguf`, or a root-level whisper.cpp GGML `.bin`.
pub fn is_loadable_file(repo_id: &str, filename: &str) -> bool {
    if filename.contains('/') || filename.starts_with('.') {
        return false;
    }
    let lower = filename.to_lowercase();
    if lower.ends_with(".gguf") {
        // Multimodal projectors and VAD-only files aren't transcription models.
        return !lower.contains("mmproj");
    }
    if let Some(stem) = lower.strip_suffix(".bin") {
        if NON_GGML_BIN_PREFIXES.iter().any(|p| stem.starts_with(p)) {
            return false;
        }
        // CTranslate2's weights are also `model.bin`; GGML files say so.
        return stem.contains("ggml") || repo_id.to_lowercase().contains("ggml");
    }
    false
}

/// A display name for a Hub file: the file's own stem when it is distinctive
/// (`ggml-large-v3-turbo.bin`), else the repo's name (`ggml-model.bin`, GGUF
/// quants — the table shows a GGUF's quant separately).
pub fn display_name(repo_id: &str, filename: &str) -> String {
    let repo_name = repo_id.rsplit('/').next().unwrap_or(repo_id).to_string();
    match filename.strip_suffix(".bin") {
        Some(stem) if !matches!(stem, "ggml-model" | "model" | "ggml_model") => stem.to_string(),
        _ => repo_name,
    }
}

/// `owner/name` from a repo id or a Hub URL (`https://huggingface.co/owner/name/...`).
pub fn parse_repo_ref(input: &str) -> Option<String> {
    let trimmed = input.trim();
    let path = trimmed
        .strip_prefix(HF_SITE)
        .or_else(|| trimmed.strip_prefix("http://huggingface.co/"))
        .or_else(|| trimmed.strip_prefix("huggingface.co/"))
        .or_else(|| trimmed.strip_prefix("hf.co/"))
        .unwrap_or(trimmed);
    let mut parts = path.split('/').filter(|p| !p.is_empty());
    let (owner, name) = (parts.next()?, parts.next()?);
    let valid = |s: &str| {
        !s.is_empty()
            && s.chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    };
    // A bare `a/b` is a repo id; a URL may carry more path (`/tree/main`).
    let is_url = path.len() != trimmed.len();
    if valid(owner) && valid(name) && (is_url || parts.next().is_none()) {
        Some(format!("{owner}/{name}"))
    } else {
        None
    }
}

fn client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .user_agent(concat!("Handy/", env!("CARGO_PKG_VERSION")))
        .timeout(REQUEST_TIMEOUT)
        .build()
        .context("Failed to build HTTP client")
}

async fn fetch_model(client: &reqwest::Client, repo_id: &str) -> Result<Option<ApiModel>> {
    let response = client
        .get(format!("{HF_API}/models/{repo_id}"))
        .query(&[("blobs", "true")])
        .send()
        .await
        .context("Couldn't reach Hugging Face")?;
    match response.status() {
        s if s.is_success() => Ok(Some(
            response
                .json()
                .await
                .context("Unexpected Hugging Face response")?,
        )),
        reqwest::StatusCode::NOT_FOUND | reqwest::StatusCode::UNAUTHORIZED => Ok(None),
        s => Err(anyhow!("Hugging Face returned {s}")),
    }
}

/// Repos matching `query`, most downloaded first, that hold a loadable speech
/// model. A repo id or Hub URL is looked up directly and listed first even if
/// it holds nothing loadable, so the UI can say why.
pub async fn search(query: &str) -> Result<Vec<HfRepoResult>> {
    let query = query.trim();
    if query.is_empty() {
        return Ok(Vec::new());
    }
    let client = client()?;
    let mut results = Vec::new();

    let direct = parse_repo_ref(query);
    if let Some(repo_id) = &direct {
        if let Some(model) = fetch_model(&client, repo_id).await? {
            results.push(to_result(&model));
        }
    }

    // A pasted URL searches by the repo's name.
    let term = direct
        .as_deref()
        .map(|r| r.rsplit('/').next().unwrap_or(r))
        .unwrap_or(query);
    let response = client
        .get(format!("{HF_API}/models"))
        .query(&[
            ("search", term),
            ("sort", "downloads"),
            ("direction", "-1"),
            ("full", "true"),
            ("limit", &SEARCH_LIMIT.to_string()),
        ])
        .send()
        .await
        .context("Couldn't reach Hugging Face")?
        .error_for_status()
        .context("Hugging Face search failed")?;
    let models: Vec<ApiModel> = response
        .json()
        .await
        .context("Unexpected Hugging Face response")?;

    for model in models {
        if results.iter().any(|r| r.repo_id == model.id) {
            continue;
        }
        let files = model.loadable_files();
        if files.is_empty() {
            continue;
        }
        // GGML `.bin` is whisper.cpp's format; a GGUF could be anything.
        let has_ggml_bin = files.iter().any(|f| f.rfilename.ends_with(".bin"));
        if !has_ggml_bin && !model.looks_like_speech() {
            continue;
        }
        results.push(to_result(&model));
    }
    Ok(results)
}

fn to_result(model: &ApiModel) -> HfRepoResult {
    let files: Vec<String> = model
        .loadable_files()
        .into_iter()
        .map(|s| s.rfilename.clone())
        .collect();
    HfRepoResult {
        repo_id: model.id.clone(),
        downloads: model.downloads,
        likes: model.likes,
        last_modified: model.last_modified.clone(),
        format_hint: if files.is_empty() {
            model.format_hint()
        } else {
            None
        },
        files,
        restricted: model.restricted(),
    }
}

/// A repo's loadable files with sizes, largest first, at its current commit.
pub async fn repo_files(repo_id: &str) -> Result<HfRepoFiles> {
    let repo_id =
        parse_repo_ref(repo_id).ok_or_else(|| anyhow!("Not a repository id: {repo_id}"))?;
    let client = client()?;
    let model = fetch_model(&client, &repo_id)
        .await?
        .ok_or_else(|| anyhow!("{repo_id} wasn't found on Hugging Face"))?;
    if model.restricted() {
        return Err(anyhow!(
            "{repo_id} is gated or private; Handy only downloads public repositories"
        ));
    }
    let revision = model
        .sha
        .clone()
        .ok_or_else(|| anyhow!("Hugging Face didn't report a commit for {repo_id}"))?;
    let mut files: Vec<HfRepoFile> = model
        .loadable_files()
        .into_iter()
        .map(|s| HfRepoFile {
            filename: s.rfilename.clone(),
            size_mb: s.lfs.as_ref().map(|l| l.size).or(s.size).unwrap_or(0) / (1024 * 1024),
        })
        .collect();
    files.sort_by_key(|f| std::cmp::Reverse(f.size_mb));
    Ok(HfRepoFiles {
        repo_id,
        revision,
        files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loadable_files() {
        let ggml = "ivrit-ai/whisper-large-v3-turbo-ggml";
        assert!(is_loadable_file(ggml, "ggml-model.bin"));
        assert!(is_loadable_file(
            "ggerganov/whisper.cpp",
            "ggml-large-v3-turbo.bin"
        ));
        assert!(is_loadable_file(
            "x/whisper-small-gguf",
            "whisper-small-Q8_0.gguf"
        ));
        // CTranslate2 and PyTorch weights share the extension.
        assert!(!is_loadable_file(
            "ivrit-ai/whisper-large-v3-turbo-ct2",
            "model.bin"
        ));
        assert!(!is_loadable_file(ggml, "pytorch_model.bin"));
        assert!(!is_loadable_file("x/y", "sub/ggml-model.bin"));
        assert!(!is_loadable_file("x/y", "mmproj-f16.gguf"));
        assert!(!is_loadable_file("x/y", "model.safetensors"));
    }

    #[test]
    fn display_names() {
        assert_eq!(
            display_name("ivrit-ai/whisper-large-v3-turbo-ggml", "ggml-model.bin"),
            "whisper-large-v3-turbo-ggml"
        );
        assert_eq!(
            display_name("ggerganov/whisper.cpp", "ggml-large-v3-turbo.bin"),
            "ggml-large-v3-turbo"
        );
        assert_eq!(
            display_name("a/whisper-gguf", "w-Q8_0.gguf"),
            "whisper-gguf"
        );
    }

    #[test]
    fn repo_refs() {
        let id = Some("ivrit-ai/whisper-large-v3-turbo-ct2".to_string());
        assert_eq!(parse_repo_ref("ivrit-ai/whisper-large-v3-turbo-ct2"), id);
        assert_eq!(
            parse_repo_ref("https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2"),
            id
        );
        assert_eq!(
            parse_repo_ref("https://huggingface.co/ivrit-ai/whisper-large-v3-turbo-ct2/tree/main"),
            id
        );
        assert_eq!(parse_repo_ref("ivrit"), None);
        assert_eq!(parse_repo_ref("hebrew whisper"), None);
        assert_eq!(parse_repo_ref("a/b/c"), None);
    }

    #[test]
    fn ct2_repo_is_explained() {
        let model: ApiModel = serde_json::from_str(
            r#"{"id":"ivrit-ai/whisper-large-v3-turbo-ct2","tags":["ctranslate2"],
                "gated":false,"siblings":[{"rfilename":"model.bin"},{"rfilename":"vocabulary.json"}]}"#,
        )
        .unwrap();
        let result = to_result(&model);
        assert!(result.files.is_empty());
        assert_eq!(
            result.format_hint.as_deref(),
            Some("CTranslate2 (faster-whisper)")
        );
        assert!(!result.restricted);
    }
}
