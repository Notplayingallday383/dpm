use async_trait::async_trait;
use base64::{
    Engine,
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
use semver::{Version, VersionReq};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha1::{Digest as Sha1Digest, Sha1};
use sha2::{Sha256, Sha512};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::rc::Rc;

#[cfg(target_arch = "wasm32")]
mod wasm;

#[derive(Serialize)]
pub struct CommandResult {
    pub status: u8,
    pub stdout: String,
    pub stderr: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan: Option<ExecutionPlan>,
}

#[derive(Serialize)]
pub struct ExecutionPlan {
    pub command: String,
    pub args: Vec<String>,
    pub env: std::collections::BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stdin: Option<Vec<u8>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
}

#[derive(Deserialize, Default)]
pub struct ExecutionContext {
    #[serde(default)]
    pub env: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    pub stdin: Option<Vec<u8>>,
}

#[derive(Clone, Deserialize)]
pub struct HttpResponse {
    pub status: u16,
    #[serde(rename = "statusText")]
    pub status_text: String,
    pub headers: std::collections::BTreeMap<String, String>,
    pub body: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum FileType {
    File,
    Directory,
    Symlink,
}

#[async_trait(?Send)]
pub trait HostCapabilities {
    async fn read(&self, path: &str) -> Result<String, String>;
    async fn atomic_write(&self, path: &str, content: &str) -> Result<(), String>;
    async fn remove(&self, path: &str) -> Result<(), String>;
    async fn exists(&self, path: &str) -> Result<bool, String>;
    async fn mkdir(&self, path: &str) -> Result<(), String>;
    async fn fetch(&self, url: &str) -> Result<HttpResponse, String>;
    async fn fetch_bytes(&self, _: &str) -> Result<Vec<u8>, String> {
        Err("binary network capability is unavailable".to_owned())
    }
    async fn read_bytes(&self, _: &str) -> Result<Vec<u8>, String> {
        Err("binary filesystem capability is unavailable".to_owned())
    }
    async fn read_dir(&self, _: &str) -> Result<Vec<String>, String> {
        Err("directory filesystem capability is unavailable".to_owned())
    }
    async fn stat(&self, _: &str) -> Result<FileType, String> {
        Err("filesystem stat capability is unavailable".to_owned())
    }
    async fn atomic_write_bytes(&self, _: &str, _: &[u8]) -> Result<(), String> {
        Err("binary filesystem capability is unavailable".to_owned())
    }
    async fn stdout(&self, content: &str) -> Result<(), String>;
    async fn stderr(&self, content: &str) -> Result<(), String>;
    async fn status(&self, _: &str) -> Result<(), String> {
        Ok(())
    }
    async fn finish_status(&self, line: &str) -> Result<(), String> {
        self.stderr(&format!("{line}\n")).await
    }
    fn now_ms(&self) -> Option<f64> {
        None
    }
}

fn sri_matches(bytes: &[u8], integrity: &str) -> bool {
    integrity.split_whitespace().any(|candidate| {
        let Some((algorithm, expected)) = candidate.split_once('-') else {
            return false;
        };
        let actual = match algorithm {
            "sha512" => STANDARD.encode(Sha512::digest(bytes)),
            "sha256" => STANDARD.encode(Sha256::digest(bytes)),
            "sha1" => STANDARD.encode(Sha1::digest(bytes)),
            _ => return false,
        };
        actual == expected
    })
}

fn legacy_sha1_matches(bytes: &[u8], expected: &str) -> bool {
    expected.len() == 40
        && expected.bytes().all(|byte| byte.is_ascii_hexdigit())
        && format!("{:x}", Sha1::digest(bytes)) == expected.to_ascii_lowercase()
}

fn cache_path(cwd: &str, integrity: &str) -> String {
    format!(
        "{}/.dpm-cache/{}",
        normalized_cwd(cwd),
        URL_SAFE_NO_PAD.encode(integrity)
    )
}

async fn read_cached_tarball<H: HostCapabilities>(
    host: &H,
    cwd: &str,
    integrity: &str,
    name: &str,
    version: &str,
) -> Result<Vec<u8>, String> {
    let path = cache_path(cwd, integrity);
    if !host.exists(&path).await? {
        return Err(format!("offline cache miss for {name}@{version}"));
    }
    let bytes = host.read_bytes(&path).await?;
    if !sri_matches(&bytes, integrity) {
        return Err(format!("cached integrity mismatch for {name}@{version}"));
    }
    Ok(bytes)
}

async fn cache_tarball<H: HostCapabilities>(
    host: &H,
    cwd: &str,
    integrity: &str,
    bytes: &[u8],
) -> Result<(), String> {
    host.mkdir(&format!("{}/.dpm-cache", normalized_cwd(cwd)))
        .await?;
    host.atomic_write_bytes(&cache_path(cwd, integrity), bytes)
        .await
}

fn archive_path(path: &std::path::Path, expected_root: Option<&str>) -> Result<String, String> {
    use std::path::Component;
    let mut parts = path.components();
    let Some(Component::Normal(root)) = parts.next() else {
        return Err("tarball entry has an unsafe path".to_owned());
    };
    if expected_root.is_some_and(|expected| root != std::ffi::OsStr::new(expected)) {
        return Err("tarball entry is outside expected archive root".to_owned());
    }
    let mut output = Vec::new();
    for part in parts {
        match part {
            Component::Normal(part) => output.push(part.to_string_lossy().into_owned()),
            _ => return Err("tarball entry has an unsafe path".to_owned()),
        }
    }
    if output.is_empty() {
        return Err("tarball entry has no package path".to_owned());
    }
    Ok(output.join("/"))
}

// Methods take &self so that concurrent extraction can share one transaction. Each
// path is snapshotted once, before its first write, and the snapshot is recorded
// only if no earlier snapshot exists, so rollback restores the original content.
struct InstallTransaction<'a, H: HostCapabilities> {
    host: &'a H,
    snapshots: RefCell<Vec<MetadataSnapshot>>,
}

impl<'a, H: HostCapabilities> InstallTransaction<'a, H> {
    fn new(host: &'a H) -> Self {
        Self {
            host,
            snapshots: RefCell::new(Vec::new()),
        }
    }

    async fn snapshot(&self, path: &str) -> Result<(), String> {
        if self.snapshots.borrow().iter().any(|snapshot| snapshot.path == path) {
            return Ok(());
        }
        let snapshot = snapshot(self.host, path.to_owned()).await?;
        let mut snapshots = self.snapshots.borrow_mut();
        if !snapshots.iter().any(|existing| existing.path == path) {
            snapshots.push(snapshot);
        }
        Ok(())
    }

    async fn write(&self, path: &str, content: &str) -> Result<(), String> {
        self.snapshot(path).await?;
        self.host.atomic_write(path, content).await
    }

    async fn write_bytes(&self, path: &str, content: &[u8]) -> Result<(), String> {
        self.snapshot(path).await?;
        self.host.atomic_write_bytes(path, content).await
    }

    async fn rollback(&self) {
        let snapshots = std::mem::take(&mut *self.snapshots.borrow_mut());
        for snapshot in snapshots.iter().rev() {
            match &snapshot.content {
                Some(content) => {
                    let _ = self.host.atomic_write(&snapshot.path, content).await;
                }
                None => {
                    let _ = self.host.remove(&snapshot.path).await;
                }
            }
        }
    }
}

// A command may install several roots. Keep one host-level undo log around the
// existing per-package transactions so an error in a later root restores every
// file touched by the command.
const SPINNER_FRAMES: [char; 4] = ['/', '-', '\\', '|'];

struct Spinner {
    frame: usize,
    width: usize,
}

struct BatchHost<'a, H: HostCapabilities> {
    host: &'a H,
    snapshots: RefCell<BTreeMap<String, Option<Vec<u8>>>>,
    spinner: RefCell<Spinner>,
    started: Option<f64>,
}

impl<'a, H: HostCapabilities> BatchHost<'a, H> {
    fn new(host: &'a H) -> Self {
        Self {
            host,
            snapshots: RefCell::new(BTreeMap::new()),
            spinner: RefCell::new(Spinner { frame: 0, width: 0 }),
            started: host.now_ms(),
        }
    }

    fn elapsed_label(&self) -> String {
        match (self.started, self.host.now_ms()) {
            (Some(started), Some(now)) => format!(" in {}s", ((now - started) / 1000.0).round() as u64),
            _ => String::new(),
        }
    }

    // Rewrites the single status line in place. `\r` returns to the start of the line,
    // and trailing spaces erase whatever a longer previous line left behind.
    async fn draw(&self, text: &str, newline: bool) -> Result<(), String> {
        let len = text.chars().count();
        let padding = {
            let mut spinner = self.spinner.borrow_mut();
            let padding = spinner.width.saturating_sub(len);
            spinner.width = if newline { 0 } else { len };
            padding
        };
        let end = if newline { "\n" } else { "" };
        self.host.stderr(&format!("\r{text}{}{end}", " ".repeat(padding))).await
    }

    async fn clear_status(&self) {
        let width = self.spinner.borrow().width;
        if width > 0 {
            let _ = self.host.stderr(&format!("\r{}\r", " ".repeat(width))).await;
            self.spinner.borrow_mut().width = 0;
        }
    }

    async fn snapshot(&self, path: &str) -> Result<(), String> {
        if self.snapshots.borrow().contains_key(path) {
            return Ok(());
        }
        let content = if self.host.exists(path).await? {
            match self.host.read_bytes(path).await {
                Ok(bytes) => Some(bytes),
                Err(_) => Some(self.host.read(path).await?.into_bytes()),
            }
        } else {
            None
        };
        self.snapshots.borrow_mut().entry(path.to_owned()).or_insert(content);
        Ok(())
    }

    async fn rollback(&self) {
        let snapshots = std::mem::take(&mut *self.snapshots.borrow_mut());
        for (path, content) in snapshots.into_iter().rev() {
            match content {
                Some(content) => {
                    let _ = self.host.atomic_write_bytes(&path, &content).await;
                }
                None => {
                    let _ = self.host.remove(&path).await;
                }
            }
        }
    }
}

#[async_trait(?Send)]
impl<H: HostCapabilities> HostCapabilities for BatchHost<'_, H> {
    async fn read(&self, path: &str) -> Result<String, String> { self.host.read(path).await }
    async fn atomic_write(&self, path: &str, content: &str) -> Result<(), String> {
        self.snapshot(path).await?;
        self.host.atomic_write(path, content).await
    }
    async fn remove(&self, path: &str) -> Result<(), String> {
        self.snapshot(path).await?;
        self.host.remove(path).await
    }
    async fn exists(&self, path: &str) -> Result<bool, String> { self.host.exists(path).await }
    async fn mkdir(&self, path: &str) -> Result<(), String> { self.host.mkdir(path).await }
    async fn fetch(&self, url: &str) -> Result<HttpResponse, String> { self.host.fetch(url).await }
    async fn fetch_bytes(&self, url: &str) -> Result<Vec<u8>, String> { self.host.fetch_bytes(url).await }
    async fn read_bytes(&self, path: &str) -> Result<Vec<u8>, String> { self.host.read_bytes(path).await }
    async fn read_dir(&self, path: &str) -> Result<Vec<String>, String> { self.host.read_dir(path).await }
    async fn stat(&self, path: &str) -> Result<FileType, String> { self.host.stat(path).await }
    async fn atomic_write_bytes(&self, path: &str, content: &[u8]) -> Result<(), String> {
        self.snapshot(path).await?;
        self.host.atomic_write_bytes(path, content).await
    }
    async fn stdout(&self, content: &str) -> Result<(), String> { self.host.stdout(content).await }
    async fn stderr(&self, content: &str) -> Result<(), String> { self.host.stderr(content).await }
    async fn status(&self, line: &str) -> Result<(), String> {
        let done = !(line.starts_with("resolving") || line.starts_with("fetching"));
        let frame = {
            let mut spinner = self.spinner.borrow_mut();
            if done {
                spinner.frame = spinner.frame.wrapping_add(1);
            }
            SPINNER_FRAMES[spinner.frame % SPINNER_FRAMES.len()]
        };
        self.draw(&format!("[ {frame} ] reify: {line}"), false).await
    }
    async fn finish_status(&self, line: &str) -> Result<(), String> {
        self.draw(line, true).await
    }
}

struct TarballEntry {
    path: String,
    contents: Option<Vec<u8>>,
}

fn stage_tarball_with_root(bytes: &[u8], expected_root: Option<&str>) -> Result<Vec<TarballEntry>, String> {
    const MAX_COMPRESSED_BYTES: usize = 32 * 1024 * 1024;
    const MAX_DECOMPRESSED_BYTES: usize = 128 * 1024 * 1024;
    const MAX_ENTRIES: usize = 10_000;
    if bytes.len() > MAX_COMPRESSED_BYTES {
        return Err("tarball exceeds compressed size limit".to_owned());
    }
    let mut decoder = flate2::read::GzDecoder::new(bytes);
    let mut tarball = Vec::new();
    match decoder
        .by_ref()
        .take((MAX_DECOMPRESSED_BYTES + 1) as u64)
        .read_to_end(&mut tarball)
    {
        Ok(_) => {}
        Err(_) => tarball.extend_from_slice(bytes),
    }
    if tarball.len() > MAX_DECOMPRESSED_BYTES {
        return Err("tarball exceeds decompressed size limit".to_owned());
    }
    let mut archive = tar::Archive::new(tarball.as_slice());
    let mut files = Vec::new();
    let mut inferred_root: Option<String> = None;
    for (index, entry) in archive
        .entries()
        .map_err(|error| format!("invalid tarball: {error}"))?
        .enumerate()
    {
        if index >= MAX_ENTRIES {
            return Err("tarball exceeds entry count limit".to_owned());
        }
        let mut entry = entry.map_err(|error| format!("invalid tarball entry: {error}"))?;
        let entry_path = entry
            .path()
            .map_err(|error| format!("invalid tarball path: {error}"))?;
        if expected_root.is_none() {
            use std::path::Component;
            let Some(Component::Normal(root)) = entry_path.components().next() else {
                return Err("tarball entry has an unsafe path".to_owned());
            };
            let root = root.to_string_lossy().into_owned();
            if let Some(expected) = &inferred_root {
                if expected != &root {
                    return Err("git archive has multiple top-level directories".to_owned());
                }
            } else {
                inferred_root = Some(root);
            }
        }
        let path = archive_path(&entry_path, expected_root.or(inferred_root.as_deref()))?;
        let kind = entry.header().entry_type();
        if kind.is_symlink() || kind.is_hard_link() {
            return Err("tarball links are not supported".to_owned());
        }
        if kind.is_file() {
            let mut contents = Vec::new();
            entry
                .read_to_end(&mut contents)
                .map_err(|error| format!("cannot read tarball entry: {error}"))?;
            files.push(TarballEntry {
                path,
                contents: Some(contents),
            });
        } else if kind.is_dir() {
            files.push(TarballEntry {
                path,
                contents: None,
            });
        } else {
            return Err("tarball contains an unsupported entry type".to_owned());
        }
    }
    Ok(files)
}

fn stage_tarball(bytes: &[u8]) -> Result<Vec<TarballEntry>, String> {
    stage_tarball_with_root(bytes, Some("package"))
}

fn stage_git_archive(bytes: &[u8]) -> Result<Vec<TarballEntry>, String> {
    let files = stage_tarball_with_root(bytes, None)?;
    if files.iter().any(|entry| entry.path == ".gitmodules") {
        return Err("git archive contains submodules".to_owned());
    }
    Ok(files)
}

async fn extract_staged_tarball<H: HostCapabilities>(
    transaction: &InstallTransaction<'_, H>,
    files: &[TarballEntry],
    directory: &str,
) -> Result<(), String> {
    for entry in files {
        let destination = format!("{directory}/{}", entry.path);
        if let Some(contents) = &entry.contents {
            let mut parent = directory.to_owned();
            let mut segments = entry.path.split('/').peekable();
            while let Some(segment) = segments.next() {
                if segments.peek().is_none() {
                    break;
                }
                parent.push('/');
                parent.push_str(segment);
                transaction.host.mkdir(&parent).await?;
            }
            transaction.write_bytes(&destination, &contents).await?;
        } else {
            transaction.host.mkdir(&destination).await?;
        }
    }
    Ok(())
}

async fn extract_tarball<H: HostCapabilities>(
    transaction: &InstallTransaction<'_, H>,
    bytes: &[u8],
    directory: &str,
) -> Result<(), String> {
    let files = stage_tarball(bytes)?;
    extract_staged_tarball(transaction, &files, directory).await
}

enum RootTarballSource {
    Https(String),
    GitArchive { archive: String, resolved: String },
    File(String),
    Directory(String),
}

fn git_archive_source(request: &str) -> Result<RootTarballSource, String> {
    let Some(url) = request.strip_prefix("git+https://") else {
        return Err("git sources must use git+https with an immutable commit".to_owned());
    };
    let Some((repository, commit)) = url.split_once('#') else {
        return Err("git sources must include an immutable 40 or 64 hex commit".to_owned());
    };
    if repository.contains('#') || repository.contains('?') || commit.len() != 40 && commit.len() != 64 || !commit.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("git sources must include an immutable 40 or 64 hex commit".to_owned());
    }
    let Some((authority, path)) = repository.split_once('/') else {
        return Err("git source must include a supported HTTPS repository path".to_owned());
    };
    if authority.is_empty() || authority.contains(['@', ':']) {
        return Err("git source credentials and ports are not supported".to_owned());
    }
    let host = authority.to_ascii_lowercase();
    if host != "github.com" && host != "gitlab.com" {
        return Err("git source host is not supported".to_owned());
    }
    let path = path.strip_suffix(".git").unwrap_or(path);
    let segments: Vec<&str> = path.split('/').collect();
    if (host == "github.com" && segments.len() != 2) || (host == "gitlab.com" && segments.len() < 2) || segments.iter().any(|segment| segment.is_empty() || !segment.bytes().all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))) {
        return Err("git source must name a supported HTTPS repository".to_owned());
    }
    let commit = commit.to_ascii_lowercase();
    let canonical = format!("git+https://{host}/{path}.git#{commit}");
    let archive = if host == "github.com" {
        format!("https://github.com/{path}/archive/{commit}.tar.gz")
    } else {
        format!(
            "https://gitlab.com/{path}/-/archive/{commit}/{}-{commit}.tar.gz",
            segments.last().unwrap()
        )
    };
    Ok(RootTarballSource::GitArchive { archive, resolved: canonical })
}

fn root_tarball_source(request: &str, cwd: &str) -> Result<Option<RootTarballSource>, String> {
    if request.starts_with("git+") {
        return git_archive_source(request).map(Some);
    }
    if request.starts_with("https://") {
        if !request
            .split(['?', '#'])
            .next()
            .is_some_and(|url| url.ends_with(".tgz"))
        {
            return Err("direct HTTPS sources must reference a .tgz tarball".to_owned());
        }
        return Ok(Some(RootTarballSource::Https(request.to_owned())));
    }
    let Some(path) = request.strip_prefix("file:") else {
        return Ok(None);
    };
    if path.is_empty() {
        return Err("file: source is empty".to_owned());
    }
    let absolute = if path.starts_with('/') {
        normalized_cwd(path)
    } else {
        normalized_cwd(&format!("{}/{}", normalized_cwd(cwd), path))
    };
    Ok(Some(if absolute.ends_with(".tgz") {
        RootTarballSource::File(absolute)
    } else {
        RootTarballSource::Directory(absolute)
    }))
}

struct RootTarball {
    name: String,
    version: String,
    resolved: String,
    integrity: String,
    files: Vec<TarballEntry>,
    dependencies: serde_json::Map<String, Value>,
    manifest: Value,
}

struct RootPackage {
    tarball: RootTarball,
    link: bool,
    workspace: bool,
}

async fn load_root_tarball<H: HostCapabilities>(
    host: &H,
    source: RootTarballSource,
    cwd: &str,
) -> Result<RootTarball, String> {
    let (bytes, resolved) = match source {
        RootTarballSource::Https(url) => (
            host.fetch_bytes(&url)
                .await
                .map_err(|error| format!("cannot download {url}: {error}"))?,
            url,
        ),
        RootTarballSource::GitArchive { archive, resolved } => {
            let bytes = host
                .fetch_bytes(&archive)
                .await
                .map_err(|error| format!("cannot download {archive}: {error}"))?;
            let files = stage_git_archive(&bytes)?;
            let package = root_package_from_files(files, resolved, Some(&bytes))?;
            cache_tarball(host, cwd, &package.integrity, &bytes).await?;
            return Ok(package);
        }
        RootTarballSource::File(path) => (
            host.read_bytes(&path)
                .await
                .map_err(|error| format!("cannot read file:{path}: {error}"))?,
            format!("file:{path}"),
        ),
        RootTarballSource::Directory(path) => {
            let files = stage_local_directory(host, &path).await?;
            return root_package_from_files(files, format!("file:{path}"), None);
        }
    };
    let files = stage_tarball(&bytes)?;
    let package = root_package_from_files(files, resolved, Some(&bytes))?;
    cache_tarball(host, cwd, &package.integrity, &bytes).await?;
    Ok(package)
}

fn root_package_from_files(
    files: Vec<TarballEntry>,
    resolved: String,
    source_bytes: Option<&[u8]>,
) -> Result<RootTarball, String> {
    let manifest = files
        .iter()
        .find(|entry| entry.path == "package.json")
        .and_then(|entry| entry.contents.as_deref())
        .ok_or_else(|| "tarball has no package.json".to_owned())?;
    let manifest: Value = serde_json::from_slice(manifest)
        .map_err(|error| format!("invalid tarball package.json: {error}"))?;
    let name = manifest
        .get("name")
        .and_then(Value::as_str)
        .filter(|name| valid_package_name(name))
        .ok_or_else(|| "tarball package.json has an invalid name".to_owned())?
        .to_owned();
    let version = manifest
        .get("version")
        .and_then(Value::as_str)
        .filter(|version| Version::parse(version).is_ok())
        .ok_or_else(|| "tarball package.json has an invalid version".to_owned())?
        .to_owned();
    let dependencies = manifest.get("dependencies").map_or_else(
        || Ok(serde_json::Map::new()),
        |dependencies| {
            dependencies
                .as_object()
                .cloned()
                .ok_or_else(|| "tarball package.json dependencies must be an object".to_owned())
        },
    )?;
    let integrity_bytes = source_bytes.map_or_else(|| directory_fingerprint(&files), Vec::from);
    Ok(RootTarball {
        name,
        version,
        resolved,
        integrity: format!(
            "sha512-{}",
            STANDARD.encode(Sha512::digest(&integrity_bytes))
        ),
        files,
        dependencies,
        manifest,
    })
}

fn safe_directory_entry(name: &str) -> bool {
    !name.is_empty() && name != "." && name != ".." && !name.contains(['/', '\\', '\0'])
}

const INSTALL_CONCURRENCY: usize = 12;

// Directories that never belong in a `file:` package. `.dpm-cache` grows during an
// install, so copying it would make every later install restage the whole tree.
const LOCAL_DIRECTORY_SKIPPED: [&str; 3] = ["node_modules", ".dpm-cache", ".git"];

// Runs `f` over `items` with at most INSTALL_CONCURRENCY calls in flight and returns
// the results in input order. After the first error no new calls start, but calls
// already in flight are awaited so nothing writes after this returns.
async fn map_concurrent<T, U, E, F, Fut>(items: Vec<T>, f: F) -> Result<Vec<U>, E>
where
    F: Fn(T) -> Fut,
    Fut: std::future::Future<Output = Result<U, E>>,
{
    let len = items.len();
    let mut queue = items.into_iter().enumerate();
    let mut running = futures::stream::FuturesUnordered::new();
    let mut results: Vec<Option<U>> = (0..len).map(|_| None).collect();
    let mut first_error = None;
    loop {
        while running.len() < INSTALL_CONCURRENCY && first_error.is_none() {
            let Some((index, item)) = queue.next() else {
                break;
            };
            let future = f(item);
            running.push(async move { (index, future.await) });
        }
        match futures::StreamExt::next(&mut running).await {
            Some((index, Ok(value))) => results[index] = Some(value),
            Some((_, Err(error))) => {
                if first_error.is_none() {
                    first_error = Some(error);
                }
            }
            None => break,
        }
    }
    match first_error {
        Some(error) => Err(error),
        None => Ok(results.into_iter().flatten().collect()),
    }
}

enum LocalEntry {
    File(TarballEntry),
    Directory { entry: TarballEntry, path: String },
}

async fn read_local_directory<H: HostCapabilities>(
    host: &H,
    source: &str,
    relative: &str,
) -> Result<Vec<LocalEntry>, String> {
    let mut names = host.read_dir(source).await?;
    names.sort();
    let mut entries = Vec::new();
    for name in names {
        if !safe_directory_entry(&name) {
            return Err("local directory has an unsafe path".to_owned());
        }
        if LOCAL_DIRECTORY_SKIPPED.contains(&name.as_str()) {
            continue;
        }
        let path = format!("{source}/{name}");
        let entry_path = if relative.is_empty() {
            name.clone()
        } else {
            format!("{relative}/{name}")
        };
        match host.stat(&path).await? {
            FileType::File => entries.push(LocalEntry::File(TarballEntry {
                path: entry_path,
                contents: Some(host.read_bytes(&path).await?),
            })),
            FileType::Directory => entries.push(LocalEntry::Directory {
                entry: TarballEntry {
                    path: entry_path,
                    contents: None,
                },
                path,
            }),
            FileType::Symlink => return Err("local directory links are not supported".to_owned()),
        }
    }
    Ok(entries)
}

// Walks the tree one directory level at a time. Directories within a level are read
// concurrently, and results are joined in sorted order so the staged list is stable.
async fn stage_local_directory<H: HostCapabilities>(
    host: &H,
    source: &str,
) -> Result<Vec<TarballEntry>, String> {
    match host.stat(source).await? {
        FileType::Directory => {}
        FileType::Symlink => return Err("local directory links are not supported".to_owned()),
        FileType::File => {
            return Err("file: source must reference a directory or .tgz tarball".to_owned());
        }
    }
    let mut files = Vec::new();
    let mut level = vec![(source.to_owned(), String::new())];
    while !level.is_empty() {
        let listings = map_concurrent(level, |(path, relative)| async move {
            read_local_directory(host, &path, &relative).await
        })
        .await?;
        level = Vec::new();
        for listing in listings {
            for item in listing {
                match item {
                    LocalEntry::File(entry) => files.push(entry),
                    LocalEntry::Directory { entry, path } => {
                        level.push((path, entry.path.clone()));
                        files.push(entry);
                    }
                }
            }
        }
    }
    Ok(files)
}

fn workspace_path(cwd: &str, entry: &str) -> Result<(String, bool), String> {
    if entry.is_empty() || entry.contains('\0') || entry.contains("**") {
        return Err(format!("unsupported workspace entry: {entry}"));
    }
    let (path, glob) = entry
        .strip_suffix("/*")
        .map_or((entry, false), |path| (path, true));
    if path.is_empty() || path.contains('*') {
        return Err(format!("unsupported workspace entry: {entry}"));
    }
    Ok((
        if path.starts_with('/') {
            normalized_cwd(path)
        } else {
            normalized_cwd(&format!("{}/{}", normalized_cwd(cwd), path))
        },
        glob,
    ))
}

async fn load_workspace_package<H: HostCapabilities>(
    host: &H,
    cwd: &str,
    manifest: &Value,
    name: &str,
    selector: &str,
) -> Result<RootPackage, String> {
    if selector != "workspace:*" && selector != "workspace:^" {
        return Err(format!(
            "unsupported workspace selector for {name}: {selector}"
        ));
    }
    let entries = manifest
        .get("workspaces")
        .and_then(Value::as_array)
        .ok_or_else(|| "package.json workspaces must be an array".to_owned())?;
    let mut candidates = std::collections::BTreeSet::new();
    for entry in entries {
        let entry = entry
            .as_str()
            .ok_or_else(|| "package.json workspaces must contain strings".to_owned())?;
        let (source, glob) = workspace_path(cwd, entry)?;
        match host.stat(&source).await? {
            FileType::Symlink => {
                return Err(format!("workspace package is a symbolic link: {source}"));
            }
            FileType::File => return Err(format!("workspace entry is not a directory: {source}")),
            FileType::Directory => {}
        }
        if glob {
            for child in host.read_dir(&source).await? {
                if !safe_directory_entry(&child) {
                    return Err("workspace directory has an unsafe path".to_owned());
                }
                let child = format!("{source}/{child}");
                match host.stat(&child).await? {
                    FileType::Directory => {
                        candidates.insert(child);
                    }
                    FileType::Symlink => {
                        return Err(format!("workspace package is a symbolic link: {child}"));
                    }
                    FileType::File => {}
                }
            }
        } else {
            candidates.insert(source);
        }
    }
    let mut matches = Vec::new();
    for source in candidates {
        let files = stage_local_directory(host, &source).await?;
        let tarball = root_package_from_files(files, format!("workspace:{source}"), None)?;
        if tarball.name == name {
            matches.push(tarball);
        }
    }
    match matches.len() {
        0 => Err(format!("workspace package not found: {name}")),
        1 => Ok(RootPackage {
            tarball: matches.pop().unwrap(),
            link: false,
            workspace: true,
        }),
        _ => Err(format!("workspace package is ambiguous: {name}")),
    }
}

fn directory_fingerprint(files: &[TarballEntry]) -> Vec<u8> {
    let mut files: Vec<&TarballEntry> = files.iter().collect();
    files.sort_by(|left, right| left.path.cmp(&right.path));
    let mut fingerprint = Vec::new();
    for entry in files {
        fingerprint.extend_from_slice(if entry.contents.is_some() {
            b"F\0"
        } else {
            b"D\0"
        });
        fingerprint.extend_from_slice(entry.path.as_bytes());
        fingerprint.push(0);
        if let Some(contents) = &entry.contents {
            fingerprint.extend_from_slice(&(contents.len() as u64).to_be_bytes());
            fingerprint.extend_from_slice(contents);
        }
    }
    fingerprint
}

fn npm_version_requirements(request: &str) -> Result<Vec<VersionReq>, ()> {
    request
        .split("||")
        .map(|clause| {
            let mut comparators = Vec::new();
            let mut tokens = clause.split_whitespace();
            while let Some(token) = tokens.next() {
                let comparator = match token {
                    ">" | ">=" | "<" | "<=" | "=" | "~" | "^" => {
                        let version = tokens.next().ok_or(())?;
                        format!("{token}{version}")
                    }
                    _ => token.to_owned(),
                };
                comparators.push(comparator);
            }
            if comparators.is_empty() {
                return Err(());
            }
            VersionReq::parse(&comparators.join(", ")).map_err(|_| ())
        })
        .collect()
}

fn selected_version(packument: &Value, requested: Option<&str>) -> Result<String, String> {
    let versions = packument
        .pointer("/versions")
        .and_then(Value::as_object)
        .ok_or_else(|| "packument has no versions".to_owned())?;
    if let Some(request) = requested {
        if versions.contains_key(request) {
            return Ok(request.to_owned());
        }
        if let Some(tag) = packument
            .pointer(&format!("/dist-tags/{request}"))
            .and_then(Value::as_str)
        {
            return Ok(tag.to_owned());
        }
        let requirements = npm_version_requirements(request)
            .map_err(|_| format!("unsupported version spec: {request}"))?;
        return versions
            .keys()
            .filter_map(|version| Version::parse(version).ok())
            .filter(|version| requirements.iter().any(|requirement| requirement.matches(version)))
            .max()
            .map(|version| version.to_string())
            .ok_or_else(|| format!("no version satisfies {request}"));
    }
    packument
        .pointer("/dist-tags/latest")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| "packument has no latest dist-tag".to_owned())
}

const DPM_REGISTRY: &str = "https://registry.dusk.night-x.com/";
const NPM_REGISTRY: &str = "https://registry.npmjs.org/";

fn registry_base(value: &str) -> Result<&str, String> {
    if !value.starts_with("https://") || !value.ends_with('/') || value.contains(['?', '#']) {
        return Err("registry must be an HTTPS base URL ending in /".to_owned());
    }
    let authority = &value["https://".len()..value.len() - 1];
    if authority.is_empty() || authority.starts_with('/') || authority.contains("//") {
        return Err("registry must be an HTTPS base URL ending in /".to_owned());
    }
    Ok(value)
}

fn registry_package_path(name: &str) -> String {
    name.replace('@', "%40").replace('/', "%2F")
}

fn resolve_tarball_url(registry: &str, tarball: &str) -> String {
    if tarball.starts_with("https://") || tarball.starts_with("http://") {
        return tarball.to_owned();
    }
    format!("{}{}", registry, tarball.trim_start_matches('/'))
}

// Packuments fetched during one install, keyed by URL. Each URL is requested once
// even when several packages depend on the same name.
type Packuments = RefCell<BTreeMap<String, HttpResponse>>;

async fn fetch_packument<H: HostCapabilities>(
    host: &H,
    packuments: &Packuments,
    url: &str,
) -> Result<HttpResponse, String> {
    if let Some(response) = packuments.borrow().get(url) {
        return Ok(response.clone());
    }
    let response = host.fetch(url).await?;
    packuments.borrow_mut().insert(url.to_owned(), response.clone());
    Ok(response)
}

async fn resolve_registry_package<H: HostCapabilities>(
    host: &H,
    packuments: &Packuments,
    registry: &str,
    fallback_registry: Option<&str>,
    name: &str,
    requested: Option<&str>,
) -> Result<(String, Value), String> {
    let url = format!("{registry}{}", registry_package_path(name));
    let response = fetch_packument(host, packuments, &url).await?;
    if response.status == 404 {
        if let Some(fallback_registry) = fallback_registry {
            let fallback_url = format!("{fallback_registry}{}", registry_package_path(name));
            let fallback_response = fetch_packument(host, packuments, &fallback_url).await?;
            return resolve_packument_response(fallback_registry, &fallback_url, fallback_response, name, requested);
        }
    }
    resolve_packument_response(registry, &url, response, name, requested)
}

// Fetches the packuments a dependency tree will need, one breadth-first level at a
// time, so the sequential planning walk mostly finds its metadata already cached.
// Failures are ignored here; the planning walk reports them with full context.
async fn warm_packuments<H: HostCapabilities>(
    host: &H,
    packuments: &Packuments,
    registry: &str,
    fallback_registry: Option<&str>,
    roots: Vec<(String, Option<String>)>,
) {
    let mut seen = BTreeSet::new();
    let mut level = roots;
    while !level.is_empty() {
        level.retain(|(name, requested)| {
            seen.insert(format!("{name}@{}", requested.as_deref().unwrap_or("")))
        });
        let results = map_concurrent(level, |(name, requested)| async move {
            let resolved = resolve_registry_package(
                host,
                packuments,
                registry,
                fallback_registry,
                &name,
                requested.as_deref(),
            )
            .await;
            Ok::<_, String>(
                resolved
                    .map(|(_, manifest)| child_requests(&manifest))
                    .unwrap_or_default(),
            )
        })
        .await
        .unwrap_or_default();
        level = results.into_iter().flatten().collect();
    }
}

fn child_requests(manifest: &Value) -> Vec<(String, Option<String>)> {
    manifest
        .pointer("/dependencies")
        .and_then(Value::as_object)
        .map(|dependencies| {
            dependencies
                .iter()
                .filter_map(|(name, range)| {
                    range.as_str().map(|range| (name.clone(), Some(range.to_owned())))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn resolve_packument_response(
    registry: &str,
    url: &str,
    response: HttpResponse,
    name: &str,
    requested: Option<&str>,
) -> Result<(String, Value), String> {
    if !(200..300).contains(&response.status) {
        return Err(format!(
            "registry returned {} {} for {name}",
            response.status, response.status_text
        ));
    }
    if response.body.is_empty() {
        return Err(format!(
            "empty packument for {name}: url={url} status={} body_length={}",
            response.status,
            response.body.len()
        ));
    }
    let packument: Value = serde_json::from_str(&response.body)
        .map_err(|error| format!("invalid packument for {name}: {error}"))?;
    let version = selected_version(&packument, requested)?;
    let mut package = packument
        .pointer(&format!("/versions/{version}"))
        .cloned()
        .ok_or_else(|| format!("{name}@{version} is not available"))?;
    if let Some(tarball) = package
        .pointer("/dist/tarball")
        .and_then(Value::as_str)
        .map(str::to_owned)
    {
        if let Some(dist) = package.get_mut("dist").and_then(Value::as_object_mut) {
            dist.insert(
                "tarball".to_owned(),
                Value::String(resolve_tarball_url(registry, &tarball)),
            );
        }
    }
    Ok((version, package))
}

fn lock_entry(
    name: &str,
    version: &str,
    tarball: &str,
    integrity: Value,
    package: &Value,
) -> Value {
    let mut entry =
        json!({ "name": name, "version": version, "resolved": tarball, "integrity": integrity });
    for field in ["peerDependencies", "peerDependenciesMeta"] {
        if let Some(value) = package.get(field) {
            entry[field] = value.clone();
        }
    }
    entry
}

async fn root_peer_version<H: HostCapabilities>(
    host: &H,
    project_dir: &str,
    name: &str,
    lock: &Value,
) -> Result<Option<String>, String> {
    let manifest_path = format!("{project_dir}/node_modules/{name}/package.json");
    if host.exists(&manifest_path).await? {
        let manifest: Value = serde_json::from_str(&host.read(&manifest_path).await?)
            .map_err(|error| format!("invalid root peer manifest for {name}: {error}"))?;
        return Ok(manifest
            .get("version")
            .and_then(Value::as_str)
            .map(str::to_owned));
    }
    Ok(lock["packages"]
        .get(format!("node_modules/{name}"))
        .and_then(|entry| entry.get("version"))
        .and_then(Value::as_str)
        .map(str::to_owned))
}

#[async_recursion::async_recursion(?Send)]
async fn plan_required_peers<H: HostCapabilities>(
    host: &H,
    project_dir: &str,
    plan: &mut InstallPlan<'_>,
    package: &Value,
) -> Result<(), String> {
    let Some(peers) = package.get("peerDependencies") else {
        return Ok(());
    };
    let peers = peers
        .as_object()
        .ok_or_else(|| "peerDependencies must be an object".to_owned())?;
    let metadata = package
        .get("peerDependenciesMeta")
        .map_or(Ok(None), |metadata| {
            metadata
                .as_object()
                .map(Some)
                .ok_or_else(|| "peerDependenciesMeta must be an object".to_owned())
        })?;
    let package_name = package
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("package");
    let package_version = package
        .get("version")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    for (name, range) in peers {
        if !valid_package_name(name) {
            return Err(format!("invalid peer dependency name: {name}"));
        }
        let range = range
            .as_str()
            .ok_or_else(|| format!("invalid peer dependency spec for {name}"))?;
        let requirements = npm_version_requirements(range)
            .map_err(|_| format!("unsupported peer dependency spec for {name}: {range}"))?;
        if metadata
            .and_then(|metadata| metadata.get(name))
            .is_some_and(|metadata| metadata.get("optional").and_then(Value::as_bool) == Some(true))
        {
            continue;
        }
        let root_lock_path = format!("node_modules/{name}");
        let root_version = if plan.placed.contains(&root_lock_path) {
            plan.lock["packages"]
                .get(&root_lock_path)
                .and_then(|entry| entry.get("version"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        } else {
            root_peer_version(host, project_dir, name, &*plan.lock).await?
        };
        if let Some(version) = root_version {
            let version = Version::parse(&version)
                .map_err(|_| format!("invalid root peer version for {name}: {version}"))?;
            if !requirements.iter().any(|requirement| requirement.matches(&version)) {
                return Err(format!(
                    "incompatible root peer {name}@{version} for {package_name}@{package_version}: requires {range}"
                ));
            }
            continue;
        }
        let directory = format!("{project_dir}/node_modules/{name}");
        plan_registry_package(host, project_dir, plan, name, Some(range), &directory).await?;
        plan.lock["packages"][root_lock_path.as_str()]["peer"] = json!(true);
    }
    Ok(())
}

#[async_recursion::async_recursion(?Send)]
async fn write_bin_shims<H: HostCapabilities>(
    transaction: &InstallTransaction<'_, H>,
    cwd: &str,
    name: &str,
    version: &str,
    package_dir: &str,
    manifest: &Value,
) -> Result<(), String> {
    let Some(bin) = manifest.pointer("/bin") else {
        return Ok(());
    };
    let bins: Vec<(String, String)> = match bin {
        Value::String(path) => vec![(name.rsplit('/').next().unwrap_or(name).to_owned(), path.to_owned())],
        Value::Object(entries) => {
            let mut bins = Vec::new();
            for (bin, path) in entries {
                let Some(path) = path.as_str() else { return Err(format!("invalid bin metadata for {name}@{version}")); };
                bins.push((bin.clone(), path.to_owned()));
            }
            bins
        },
        _ => return Err(format!("invalid bin metadata for {name}@{version}")),
    };
    for (bin, path) in bins {
        let path = path.trim_start_matches("./");
        if bin.is_empty() || bin == "." || bin == ".." || bin.contains(['/', '\\']) || bin.bytes().any(|byte| byte.is_ascii_control()) || path.split('/').any(|part| part.is_empty() || part == "." || part == "..") { return Err(format!("invalid bin metadata for {name}@{version}")); }
        let shim = format!("#!/usr/bin/env node\nglobalThis.__duskBinTarget = {:?};\n", format!("{package_dir}/{path}"));
        transaction.host.mkdir(&format!("{cwd}/node_modules/.bin")).await.map_err(|error| format!("cannot create bin directory: {error}"))?;
        transaction.write(&format!("{cwd}/node_modules/.bin/{bin}"), &shim).await.map_err(|error| format!("cannot write bin shim: {error}"))?;
    }
    Ok(())
}

// A package found by the planning walk. Planning only reads the host and updates the
// in-memory lock; execution does the downloads and writes in one batch.
struct PlannedPackage {
    name: String,
    version: String,
    manifest: Value,
    directory: String,
    source: PlannedSource,
}

enum PlannedSource {
    Registry {
        tarball: String,
        dist: Value,
        lock_path: String,
    },
    Locked {
        bytes: Rc<Vec<u8>>,
    },
}

struct InstallPlan<'a> {
    registry: &'a str,
    fallback_registry: Option<&'a str>,
    packuments: &'a Packuments,
    lock: &'a mut Value,
    active: BTreeSet<String>,
    placed: BTreeSet<String>,
    packages: Vec<PlannedPackage>,
}

impl<'a> InstallPlan<'a> {
    fn new(
        registry: &'a str,
        fallback_registry: Option<&'a str>,
        packuments: &'a Packuments,
        lock: &'a mut Value,
    ) -> Self {
        Self {
            registry,
            fallback_registry,
            packuments,
            lock,
            active: BTreeSet::new(),
            placed: BTreeSet::new(),
            packages: Vec::new(),
        }
    }

    fn finish(self) -> Vec<PlannedPackage> {
        self.packages
    }
}

fn lock_path_for(directory: &str) -> &str {
    directory
        .find("/node_modules/")
        .map(|index| &directory[index + 1..])
        .unwrap_or_else(|| directory.strip_prefix('/').unwrap_or(directory))
}

#[async_recursion::async_recursion(?Send)]
async fn plan_registry_package<H: HostCapabilities>(
    host: &H,
    project_dir: &str,
    plan: &mut InstallPlan<'_>,
    name: &str,
    requested: Option<&str>,
    directory: &str,
) -> Result<(), String> {
    let spec = requested.map_or_else(|| name.to_owned(), |range| format!("{name}@{range}"));
    let _ = host.status(&format!("resolving {spec}")).await;
    let (version, package) = resolve_registry_package(
        host,
        plan.packuments,
        plan.registry,
        plan.fallback_registry,
        name,
        requested,
    )
    .await?;
    let identity = format!("{name}@{version}");
    if !plan.active.insert(identity.clone()) {
        return Err(format!("dependency cycle detected: {identity}"));
    }
    let root_directory = format!("{project_dir}/node_modules/{name}");
    let directory = if directory == root_directory {
        directory.to_owned()
    } else {
        let root_lock_path = format!("node_modules/{name}");
        let root_version = plan.lock["packages"]
            .get(&root_lock_path)
            .and_then(|entry| entry.get("version"))
            .and_then(Value::as_str);
        let compatible = root_version.is_some_and(|root_version| {
            root_version == version
                || requested
                    .and_then(|range| npm_version_requirements(range).ok())
                    .and_then(|requirements| {
                        Version::parse(root_version)
                            .ok()
                            .map(|root_version| requirements.iter().any(|requirement| requirement.matches(&root_version)))
                    })
                    .unwrap_or(false)
        });
        if compatible {
            plan.active.remove(&identity);
            return Ok(());
        }
        directory.to_owned()
    };
    let dist = package
        .pointer("/dist")
        .ok_or_else(|| format!("{name}@{version} has no dist metadata"))?;
    let tarball = dist
        .pointer("/tarball")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("{name}@{version} has no tarball"))?
        .to_owned();
    if dist.pointer("/integrity").and_then(Value::as_str).is_none()
        && dist.pointer("/shasum").and_then(Value::as_str).is_none()
    {
        return Err(format!("registry did not provide integrity for {name}@{version}"));
    }
    let lock_path = lock_path_for(&directory).to_owned();
    let integrity = dist.get("integrity").cloned().unwrap_or(Value::Null);
    plan.lock["packages"][lock_path.as_str()] = lock_entry(name, &version, &tarball, integrity, &package);
    plan.placed.insert(lock_path.clone());
    plan.packages.push(PlannedPackage {
        name: name.to_owned(),
        version: version.clone(),
        manifest: package.clone(),
        directory: directory.clone(),
        source: PlannedSource::Registry {
            tarball,
            dist: dist.clone(),
            lock_path,
        },
    });
    plan_required_peers(host, project_dir, plan, &package).await?;
    if let Some(dependencies) = package.pointer("/dependencies").and_then(Value::as_object) {
        for (dependency, range) in dependencies {
            if !valid_package_name(dependency) {
                return Err(format!("invalid dependency name: {dependency}"));
            }
            let range = range
                .as_str()
                .ok_or_else(|| format!("invalid dependency spec for {dependency}"))?;
            if range.starts_with("git+")
                || range.starts_with("file:")
                || range.starts_with("workspace:")
                || range.contains('/')
            {
                return Err(format!(
                    "unsupported dependency spec for {dependency}: {range}"
                ));
            }
            plan_registry_package(
                host,
                project_dir,
                plan,
                dependency,
                Some(range),
                &format!("{directory}/node_modules/{dependency}"),
            )
            .await?;
        }
    }
    plan.active.remove(&identity);
    Ok(())
}

async fn install_package<H: HostCapabilities>(
    transaction: &InstallTransaction<'_, H>,
    project_dir: &str,
    registry: &str,
    fallback_registry: Option<&str>,
    name: &str,
    requested: Option<&str>,
    directory: &str,
    lock: &mut Value,
    packuments: &Packuments,
) -> Result<(), String> {
    let host = transaction.host;
    warm_packuments(
        host,
        packuments,
        registry,
        fallback_registry,
        vec![(name.to_owned(), requested.map(str::to_owned))],
    )
    .await;
    let mut plan = InstallPlan::new(registry, fallback_registry, packuments, &mut *lock);
    plan_registry_package(host, project_dir, &mut plan, name, requested, directory).await?;
    let packages = plan.finish();
    let fills = execute_plan(transaction, project_dir, packages).await?;
    apply_lock_fills(lock, fills);
    Ok(())
}

fn apply_lock_fills(lock: &mut Value, fills: Vec<(String, String)>) {
    for (path, integrity) in fills {
        lock["packages"][path.as_str()]["integrity"] = json!(integrity);
    }
}

struct PackageJob {
    package: PlannedPackage,
    bytes: Rc<Vec<u8>>,
    cache_integrity: Option<String>,
}

// Downloads each distinct tarball once, verifies it, caches it, and extracts the
// packages concurrently. Bin shims are written afterwards in plan order so that
// name collisions resolve the same way on every run. Returns lock integrity values
// that are only known after download.
async fn execute_plan<H: HostCapabilities>(
    transaction: &InstallTransaction<'_, H>,
    project_dir: &str,
    packages: Vec<PlannedPackage>,
) -> Result<Vec<(String, String)>, String> {
    let host = transaction.host;
    let mut downloads = BTreeMap::new();
    for package in &packages {
        if let PlannedSource::Registry { tarball, .. } = &package.source {
            downloads
                .entry(tarball.clone())
                .or_insert_with(|| format!("{}@{}", package.name, package.version));
        }
    }
    let downloads: Vec<(String, String)> = downloads.into_iter().collect();
    let urls: Vec<String> = downloads.iter().map(|(url, _)| url.clone()).collect();
    let fetched = map_concurrent(downloads, |(url, label)| async move {
        let _ = host.status(&format!("fetching {label}")).await;
        let bytes = host
            .fetch_bytes(&url)
            .await
            .map_err(|error| format!("cannot download {label}: {error}"))?;
        let _ = host.status(&format!("fetched {label}")).await;
        Ok::<_, String>(Rc::new(bytes))
    })
    .await?;
    let bytes_by_url: BTreeMap<String, Rc<Vec<u8>>> = urls.into_iter().zip(fetched).collect();

    let mut lock_fills = Vec::new();
    let mut jobs = Vec::new();
    for package in packages {
        let (bytes, cache_integrity) = match &package.source {
            PlannedSource::Registry { tarball, dist, lock_path } => {
                let label = format!("{}@{}", package.name, package.version);
                let bytes = bytes_by_url
                    .get(tarball)
                    .cloned()
                    .ok_or_else(|| format!("missing download for {label}"))?;
                if let Some(integrity) = dist.pointer("/integrity").and_then(Value::as_str) {
                    if !sri_matches(&bytes, integrity) {
                        return Err(format!("integrity mismatch for {label}"));
                    }
                } else if let Some(shasum) = dist.pointer("/shasum").and_then(Value::as_str) {
                    if !legacy_sha1_matches(&bytes, shasum) {
                        return Err(format!("integrity mismatch for {label}"));
                    }
                }
                let cache_integrity = dist
                    .get("integrity")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("sha1-{}", STANDARD.encode(Sha1::digest(bytes.as_slice()))));
                if dist.get("integrity").and_then(Value::as_str).is_none() {
                    lock_fills.push((lock_path.clone(), cache_integrity.clone()));
                }
                (bytes, Some(cache_integrity))
            }
            PlannedSource::Locked { bytes } => (bytes.clone(), None),
        };
        jobs.push(PackageJob {
            package,
            bytes,
            cache_integrity,
        });
    }

    let caches: BTreeMap<String, Rc<Vec<u8>>> = jobs
        .iter()
        .filter_map(|job| job.cache_integrity.clone().map(|integrity| (integrity, job.bytes.clone())))
        .collect();
    cache_tarballs(host, project_dir, caches.into_iter().collect()).await?;

    let job_refs: Vec<&PackageJob> = jobs.iter().collect();
    map_concurrent(job_refs, |job| async move {
        host.mkdir(&job.package.directory).await?;
        extract_tarball(transaction, &job.bytes, &job.package.directory).await?;
        let _ = host
            .status(&format!("extracted {}@{}", job.package.name, job.package.version))
            .await;
        Ok::<(), String>(())
    })
    .await?;

    for job in &jobs {
        write_bin_shims(
            transaction,
            project_dir,
            &job.package.name,
            &job.package.version,
            &job.package.directory,
            &job.package.manifest,
        )
        .await?;
    }
    Ok(lock_fills)
}

async fn cache_tarballs<H: HostCapabilities>(
    host: &H,
    cwd: &str,
    tarballs: Vec<(String, Rc<Vec<u8>>)>,
) -> Result<(), String> {
    if tarballs.is_empty() {
        return Ok(());
    }
    host.mkdir(&format!("{}/.dpm-cache", normalized_cwd(cwd))).await?;
    map_concurrent(tarballs, |(integrity, bytes)| async move {
        host.atomic_write_bytes(&cache_path(cwd, &integrity), &bytes).await
    })
    .await?;
    Ok(())
}

async fn lock_package_keys<H: HostCapabilities>(host: &H, cwd: &str) -> BTreeSet<String> {
    host.read(&format!("{cwd}/package-lock.json"))
        .await
        .ok()
        .and_then(|body| serde_json::from_str::<Value>(&body).ok())
        .and_then(|lock| {
            lock.get("packages").and_then(Value::as_object).map(|packages| {
                packages.keys().filter(|key| !key.is_empty()).cloned().collect()
            })
        })
        .unwrap_or_default()
}

async fn report_summary<H: HostCapabilities>(
    batch: &BatchHost<'_, H>,
    cwd: &str,
    before: &BTreeSet<String>,
    frozen: bool,
) {
    let after = lock_package_keys(batch, cwd).await;
    let added = if frozen { after.len() } else { after.difference(before).count() };
    let count = match added {
        0 => "up to date".to_owned(),
        1 => "added 1 package".to_owned(),
        count => format!("added {count} packages"),
    };
    let _ = batch.finish_status(&format!("{count}{}", batch.elapsed_label())).await;
}

fn failure(message: impl Into<String>) -> CommandResult {
    CommandResult {
        status: 1,
        stdout: String::new(),
        stderr: format!("dpm npm: {}\n", message.into()),
        plan: None,
    }
}

#[derive(Deserialize, Serialize)]
struct MetadataSnapshot {
    path: String,
    content: Option<String>,
}

#[derive(Deserialize, Serialize)]
struct MetadataTransaction {
    files: Vec<MetadataSnapshot>,
}

fn metadata_transaction_path(cwd: &str) -> String {
    format!("{}/.dpm-metadata-transaction.json", normalized_cwd(cwd))
}

fn normalized_cwd(cwd: &str) -> String {
    let mut parts = Vec::new();
    for part in cwd.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            _ => parts.push(part),
        }
    }
    format!("/{}", parts.join("/"))
}

fn valid_package_part(part: &str) -> bool {
    !part.is_empty()
        && !part.starts_with('.')
        && part.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')
        })
}

fn valid_package_name(name: &str) -> bool {
    if let Some(scoped) = name.strip_prefix('@') {
        let Some((scope, package)) = scoped.split_once('/') else {
            return false;
        };
        !package.contains('/') && valid_package_part(scope) && valid_package_part(package)
    } else {
        !name.contains('/') && valid_package_part(name)
    }
}

fn valid_transaction_paths(transaction: &MetadataTransaction, cwd: &str) -> bool {
    let cwd = normalized_cwd(cwd);
    let manifest = format!("{cwd}/package.json");
    let lock = format!("{cwd}/package-lock.json");
    let package_prefix = format!("{cwd}/node_modules/");
    let mut manifest_seen = false;
    let mut lock_seen = false;
    let mut package_seen = false;
    if !(transaction.files.len() == 2 || transaction.files.len() == 3) {
        return false;
    }
    for snapshot in &transaction.files {
        if snapshot.path == manifest && !manifest_seen {
            manifest_seen = true;
        } else if snapshot.path == lock && !lock_seen {
            lock_seen = true;
        } else if transaction.files.len() == 3
            && !package_seen
            && snapshot
                .path
                .strip_prefix(&package_prefix)
                .and_then(|path| path.strip_suffix("/package.json"))
                .is_some_and(valid_package_name)
        {
            package_seen = true;
        } else {
            return false;
        }
    }
    manifest_seen && lock_seen && (transaction.files.len() == 2 || package_seen)
}

async fn snapshot<H: HostCapabilities>(host: &H, path: String) -> Result<MetadataSnapshot, String> {
    let content = if host.exists(&path).await? {
        Some(host.read(&path).await?)
    } else {
        None
    };
    Ok(MetadataSnapshot { path, content })
}

async fn recover_metadata_transaction<H: HostCapabilities>(
    host: &H,
    cwd: &str,
) -> Result<(), String> {
    let journal_path = metadata_transaction_path(cwd);
    if !host.exists(&journal_path).await? {
        return Ok(());
    }
    let transaction: MetadataTransaction =
        serde_json::from_str(&host.read(&journal_path).await?)
            .map_err(|error| format!("invalid metadata transaction journal: {error}"))?;
    if !valid_transaction_paths(&transaction, cwd) {
        return Err("invalid metadata transaction journal paths".to_owned());
    }
    for snapshot in transaction.files.iter().rev() {
        match &snapshot.content {
            Some(content) => host.atomic_write(&snapshot.path, content).await?,
            None if host.exists(&snapshot.path).await? => host.remove(&snapshot.path).await?,
            None => {}
        }
    }
    host.remove(&journal_path).await
}

fn package_request(request: &str) -> (&str, Option<&str>) {
    if !request.starts_with('@') {
        return request
            .rsplit_once('@')
            .map_or((request, None), |(name, version)| (name, Some(version)));
    }
    let Some(index) = request[1..].rfind('@') else {
        return (request, None);
    };
    let index = index + 1;
    (&request[..index], Some(&request[index + 1..]))
}

fn frozen_lock_entry<'a>(lock: &'a Value, path: &str, name: &str) -> Result<&'a Value, String> {
    lock.pointer("/packages")
        .and_then(Value::as_object)
        .and_then(|packages| packages.get(path))
        .filter(|entry| entry.get("name").and_then(Value::as_str) == Some(name))
        .ok_or_else(|| format!("frozen lockfile divergence: missing lock entry for {name}"))
}

async fn plan_locked_packages<H: HostCapabilities>(
    host: &H,
    cwd: &str,
    lock: &Value,
    name: &str,
    directory: &str,
) -> Result<Vec<PlannedPackage>, String> {
    let mut packages = Vec::new();
    let mut frontier = vec![(name.to_owned(), directory.to_owned())];
    while !frontier.is_empty() {
        let wave = map_concurrent(std::mem::take(&mut frontier), |(name, directory)| async move {
            let entry = frozen_lock_entry(lock, lock_path_for(&directory), &name)?;
            let version = entry
                .get("version")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("frozen lockfile divergence: missing version for {name}"))?
                .to_owned();
            let integrity = entry
                .get("integrity")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    format!("frozen lockfile divergence: missing integrity for {name}@{version}")
                })?
                .to_owned();
            let bytes = read_cached_tarball(host, cwd, &integrity, &name, &version).await?;
            let files = stage_tarball(&bytes)?;
            let contents = files
                .iter()
                .find(|entry| entry.path == "package.json")
                .and_then(|entry| entry.contents.as_deref())
                .ok_or_else(|| {
                    format!("invalid installed package manifest for {name}@{version}: no package.json")
                })?;
            let manifest: Value = serde_json::from_slice(contents).map_err(|error| {
                format!("invalid installed package manifest for {name}@{version}: {error}")
            })?;
            let _ = host.status(&format!("restored {name}@{version}")).await;
            Ok::<_, String>(PlannedPackage {
                name,
                version,
                manifest,
                directory,
                source: PlannedSource::Locked {
                    bytes: Rc::new(bytes),
                },
            })
        })
        .await?;
        let mut next = Vec::new();
        for package in &wave {
            if let Some(dependencies) = package.manifest.get("dependencies").and_then(Value::as_object) {
                for dependency in dependencies.keys() {
                    next.push((
                        dependency.clone(),
                        format!("{}/node_modules/{dependency}", package.directory),
                    ));
                }
            }
        }
        frontier = next;
        packages.extend(wave);
    }
    Ok(packages)
}

async fn install_from_lock<H: HostCapabilities>(
    host: &H,
    cwd: &str,
    request: &str,
    frozen: bool,
) -> CommandResult {
    let (name, _) = package_request(request);
    if !valid_package_name(name) {
        return failure(format!("invalid package name: {name}"));
    }
    let manifest_path = format!("{cwd}/package.json");
    let manifest: Value = match host
        .read(&manifest_path)
        .await
        .and_then(|body| serde_json::from_str(&body).map_err(|error| error.to_string()))
    {
        Ok(manifest) => manifest,
        Err(error) => return failure(format!("cannot read {manifest_path}: {error}")),
    };
    let lock_path = format!("{cwd}/package-lock.json");
    let lock: Value = match host
        .read(&lock_path)
        .await
        .and_then(|body| serde_json::from_str(&body).map_err(|error| error.to_string()))
    {
        Ok(lock) => lock,
        Err(_) => {
            return failure(format!(
                "offline cache miss for {name}: lockfile is required"
            ));
        }
    };
    let entry = match frozen_lock_entry(&lock, &format!("node_modules/{name}"), name) {
        Ok(entry) => entry,
        Err(error) => return failure(error),
    };
    let version = match entry.get("version").and_then(Value::as_str) {
        Some(version) => version,
        None => {
            return failure(format!(
                "frozen lockfile divergence: missing version for {name}"
            ));
        }
    };
    let dependency = manifest
        .get("dependencies")
        .and_then(|dependencies| dependencies.get(name))
        .or_else(|| manifest.get("devDependencies").and_then(|dependencies| dependencies.get(name)))
        .and_then(Value::as_str);
    let valid_dependency = dependency
        .and_then(|range| npm_version_requirements(range).ok())
        .and_then(|requirements| {
            Version::parse(version)
                .ok()
                .map(|version| requirements.iter().any(|requirement| requirement.matches(&version)))
        })
        .unwrap_or_else(|| {
            dependency.is_some_and(|source| {
                source.starts_with("file:")
                    && entry
                        .get("resolved")
                        .and_then(Value::as_str)
                        .is_some_and(|resolved| resolved.starts_with("file:"))
            })
        });
    if frozen && !valid_dependency {
        return failure(format!(
            "frozen lockfile divergence: {name}@{version} does not satisfy the manifest"
        ));
    }
    let transaction = InstallTransaction::new(host);
    let result: Result<(), String> = async {
        let packages = plan_locked_packages(
            host,
            cwd,
            &lock,
            name,
            &format!("{cwd}/node_modules/{name}"),
        )
        .await?;
        execute_plan(&transaction, cwd, packages).await?;
        Ok(())
    }
    .await;
    if let Err(error) = result {
        transaction.rollback().await;
        return failure(error);
    }
    let stdout = format!("installed {name}@{version}\n");
    let _ = host.stdout(&stdout).await;
    CommandResult {
        status: 0,
        stdout,
        stderr: String::new(),
        plan: None,
    }
}

async fn install_one<H: HostCapabilities>(
    host: &H,
    cwd: &str,
    registry: &str,
    fallback_registry: Option<&str>,
    request: &str,
    preserve_spec: bool,
) -> CommandResult {
    let mut root_package = match root_tarball_source(request, cwd) {
        Ok(Some(source)) => match load_root_tarball(host, source, cwd).await {
            Ok(tarball) => Some(RootPackage {
                tarball,
                link: false,
                workspace: false,
            }),
            Err(error) => return failure(error),
        },
        Ok(None) => None,
        Err(error) => return failure(error),
    };
    let manifest_path = format!("{cwd}/package.json");
    let mut manifest = match host.exists(&manifest_path).await {
        Ok(true) => match host.read(&manifest_path).await {
            Ok(body) => match serde_json::from_str(&body) {
                Ok(manifest) => manifest,
                Err(error) => return failure(format!("invalid {manifest_path}: {error}")),
            },
            Err(error) => return failure(format!("cannot read {manifest_path}: {error}")),
        },
        Ok(false) => json!({}),
        Err(error) => return failure(format!("cannot inspect {manifest_path}: {error}")),
    };
    if !manifest.is_object() {
        return failure(format!("invalid {manifest_path}: expected JSON object"));
    }
    if !manifest.get("dependencies").map_or(true, Value::is_object) {
        return failure(format!(
            "invalid {manifest_path}: dependencies must be an object"
        ));
    }
    let packuments = Packuments::default();
    let (_, requested) = package_request(request);
    let (name, version, package) = if let Some(root) = &root_package {
        (
            root.tarball.name.clone(),
            root.tarball.version.clone(),
            json!({}),
        )
    } else {
        let (name, requested) = package_request(request);
        if !valid_package_name(name) {
            return failure(format!("invalid package name: {name}"));
        }
        if requested.is_some_and(|range| range.starts_with("workspace:")) {
            match load_workspace_package(host, cwd, &manifest, name, requested.unwrap()).await {
                Ok(root) => {
                    let version = root.tarball.version.clone();
                    root_package = Some(root);
                    (name.to_owned(), version, json!({}))
                }
                Err(error) => return failure(error),
            }
        } else {
            match resolve_registry_package(host, &packuments, registry, fallback_registry, name, requested).await {
                Ok((version, package)) => (name.to_owned(), version, package),
                Err(error) => return failure(error),
            }
        }
    };
    if !preserve_spec {
    manifest["dependencies"][&name] = Value::String(root_package.as_ref().map_or_else(
        || format!("^{version}"),
        |root| {
            if root.workspace {
                requested.unwrap_or(request).to_owned()
            } else {
                request.to_owned()
            }
        },
    ));
    }
    let package_dir = format!("{cwd}/node_modules/{name}");
    let lock_path = format!("{cwd}/package-lock.json");
    let mut lock = match host.exists(&lock_path).await {
        Ok(true) => match host.read(&lock_path).await {
            Ok(body) => match serde_json::from_str(&body) {
                Ok(lock) => lock,
                Err(error) => return failure(format!("invalid {lock_path}: {error}")),
            },
            Err(error) => return failure(format!("cannot read {lock_path}: {error}")),
        },
        Ok(false) => json!({}),
        Err(error) => return failure(format!("cannot inspect {lock_path}: {error}")),
    };
    if !lock.is_object() {
        return failure(format!("invalid {lock_path}: expected JSON object"));
    }
    if lock
        .get("packages")
        .is_some_and(|packages| !packages.is_object())
    {
        return failure(format!("invalid {lock_path}: packages must be an object"));
    }
    lock["name"] = manifest.get("name").cloned().unwrap_or(Value::Null);
    lock["lockfileVersion"] = json!(3);
    if !lock["packages"].is_object() {
        lock["packages"] = json!({});
    }
    lock["packages"][""] = manifest.clone();
    if let Err(error) = host.mkdir(&format!("{cwd}/node_modules")).await {
        return failure(format!("cannot create install directory: {error}"));
    }
    if root_package.is_none()
        && package.pointer("/dist/integrity").is_none()
        && package.pointer("/dist/shasum").is_none()
    {
        return failure(format!(
            "registry did not provide integrity for {name}@{version}"
        ));
    }
    let transaction = InstallTransaction::new(host);
    let result: Result<Option<String>, String> = async {
        if let Some(root) = &root_package {
            let tarball = &root.tarball;
            transaction.host.mkdir(&package_dir).await?;
            extract_staged_tarball(&transaction, &tarball.files, &package_dir).await?;
            let mut entry = lock_entry(
                &name,
                &version,
                &tarball.resolved,
                Value::String(tarball.integrity.clone()),
                &tarball.manifest,
            );
            if root.link {
                entry["link"] = json!(true);
            }
            if root.workspace {
                entry["workspace"] = json!(true);
            }
            lock["packages"][format!("node_modules/{name}")] = entry;
            let mut dependencies = Vec::new();
            for (dependency, range) in &tarball.dependencies {
                if !valid_package_name(dependency) {
                    return Err(format!("invalid dependency name: {dependency}"));
                }
                let range = range
                    .as_str()
                    .ok_or_else(|| format!("invalid dependency spec for {dependency}"))?;
                if range.starts_with("git+")
                    || range.starts_with("file:")
                    || range.starts_with("workspace:")
                    || range.contains('/')
                {
                    return Err(format!("unsupported dependency spec for {dependency}: {range}"));
                }
                dependencies.push((dependency.clone(), range.to_owned()));
            }
            let seeds: Vec<(String, Option<String>)> = dependencies
                .iter()
                .map(|(dependency, range)| (dependency.clone(), Some(range.clone())))
                .collect();
            warm_packuments(transaction.host, &packuments, registry, fallback_registry, seeds).await;
            let packages = {
                let mut plan = InstallPlan::new(registry, fallback_registry, &packuments, &mut lock);
                plan.active.insert(format!("{name}@{version}"));
                plan.placed.insert(format!("node_modules/{name}"));
                plan_required_peers(transaction.host, cwd, &mut plan, &tarball.manifest).await?;
                for (dependency, range) in &dependencies {
                    plan_registry_package(
                        transaction.host,
                        cwd,
                        &mut plan,
                        dependency,
                        Some(range.as_str()),
                        &format!("{package_dir}/node_modules/{dependency}"),
                    )
                    .await?;
                }
                plan.finish()
            };
            let fills = execute_plan(&transaction, cwd, packages).await?;
            apply_lock_fills(&mut lock, fills);
        } else {
            install_package(
                &transaction,
                cwd,
                registry,
                fallback_registry,
                &name,
                Some(&version),
                &package_dir,
                &mut lock,
                &packuments,
            )
            .await?;
        }
        let installed_manifest: Value = match host.read(&format!("{package_dir}/package.json")).await {
            Ok(contents) => serde_json::from_str(&contents).unwrap_or_else(|_| package.clone()),
            Err(_) => package.clone(),
        };
        let scripts_warning = installed_manifest.pointer("/scripts").and_then(Value::as_object).is_some_and(|scripts| !scripts.is_empty())
            .then(|| format!("dpm npm: lifecycle scripts for {name}@{version} were not run (scripts are disabled)\n"));
        write_bin_shims(&transaction, cwd, &name, &version, &package_dir, &installed_manifest).await?;
        let writes = vec![
            (manifest_path, serde_json::to_string_pretty(&manifest).unwrap() + "\n"),
            (lock_path, serde_json::to_string_pretty(&lock).unwrap() + "\n"),
        ];
        let journal_path = metadata_transaction_path(cwd);
        let journal = serde_json::to_string(&MetadataTransaction { files: vec![
            snapshot(host, writes[0].0.clone()).await?,
            snapshot(host, writes[1].0.clone()).await?,
        ] }).map_err(|error| format!("cannot serialize metadata transaction: {error}"))?;
        transaction.write(&journal_path, &journal).await.map_err(|error| format!("cannot persist metadata transaction: {error}"))?;
        for (path, contents) in writes {
            transaction.write(&path, &contents).await.map_err(|error| format!("cannot write {path}: {error}"))?;
        }
        host.remove(&journal_path).await.map_err(|error| format!("cannot complete metadata transaction: {error}"))?;
        Ok(scripts_warning)
    }.await;
    let scripts_warning = match result {
        Ok(scripts_warning) => scripts_warning,
        Err(error) => {
            transaction.rollback().await;
            return failure(error);
        }
    };
    let stdout = format!("installed {name}@{version}\n");
    let _ = host.stdout(&stdout).await;
    CommandResult {
        status: 0,
        stdout,
        stderr: scripts_warning.unwrap_or_default(),
        plan: None,
    }
}

async fn install_many<H: HostCapabilities>(
    host: &H,
    cwd: &str,
    registry: &str,
    fallback_registry: Option<&str>,
    requests: &[String],
    offline: bool,
    frozen: bool,
) -> CommandResult {
    let before = lock_package_keys(host, cwd).await;
    let batch = BatchHost::new(host);
    let mut stdout = String::new();
    let mut stderr = String::new();

    for request in requests {
        let local_source = matches!(
            root_tarball_source(request, cwd),
            Ok(Some(RootTarballSource::File(_) | RootTarballSource::Directory(_)))
        );
        let result = if frozen || (offline && !local_source) {
            install_from_lock(&batch, cwd, request, frozen).await
        } else {
            install_one(&batch, cwd, registry, fallback_registry, request, false).await
        };
        if result.status != 0 {
            batch.clear_status().await;
            batch.rollback().await;
            return result;
        }
        stdout.push_str(&result.stdout);
        stderr.push_str(&result.stderr);
    }

    report_summary(&batch, cwd, &before, frozen).await;
    CommandResult { status: 0, stdout, stderr, plan: None }
}

fn lock_satisfies(lock: &Value, name: &str, range: &str) -> bool {
    let Some(version) = lock
        .get("packages")
        .and_then(|packages| packages.get(format!("node_modules/{name}")))
        .and_then(|entry| entry.get("version"))
        .and_then(Value::as_str)
    else {
        return false;
    };
    npm_version_requirements(range).is_ok_and(|requirements| {
        Version::parse(version).is_ok_and(|version| requirements.iter().any(|requirement| requirement.matches(&version)))
    })
}

async fn install_project<H: HostCapabilities>(
    host: &H,
    cwd: &str,
    registry: &str,
    fallback_registry: Option<&str>,
    offline: bool,
    frozen: bool,
) -> CommandResult {
    let manifest_path = format!("{cwd}/package.json");
    let manifest: Value = match host
        .read(&manifest_path)
        .await
        .and_then(|body| serde_json::from_str(&body).map_err(|error| error.to_string()))
    {
        Ok(manifest) => manifest,
        Err(error) => return failure(format!("cannot read {manifest_path}: {error}")),
    };
    if !manifest.is_object() {
        return failure(format!("invalid {manifest_path}: expected JSON object"));
    }
    let lock_path = format!("{cwd}/package-lock.json");
    let lock_body = host.read(&lock_path).await.ok();
    if frozen && lock_body.is_none() {
        return failure("npm ci can only install with an existing package-lock.json");
    }
    let lock: Value = lock_body
        .and_then(|body| serde_json::from_str(&body).ok())
        .unwrap_or(Value::Null);
    let mut dependencies = std::collections::BTreeMap::new();
    for field in ["dependencies", "devDependencies"] {
        if let Some(entries) = manifest.get(field) {
            let Some(entries) = entries.as_object() else {
                return failure(format!("invalid {manifest_path}: {field} must be an object"));
            };
            for (name, range) in entries {
                let Some(range) = range.as_str() else {
                    return failure(format!("invalid {manifest_path}: {field}.{name} must be a string"));
                };
                dependencies.insert(name.clone(), range.to_owned());
            }
        }
    }
    let before = lock_package_keys(host, cwd).await;
    let batch = BatchHost::new(host);
    let mut stdout = String::new();
    let mut stderr = String::new();
    for (name, range) in &dependencies {
        if !valid_package_name(name) {
            batch.clear_status().await;
            batch.rollback().await;
            return failure(format!("invalid package name: {name}"));
        }
        let local = range.starts_with("file:") || range.starts_with("https://") || range.starts_with("git+");
        let satisfied = lock_satisfies(&lock, name, range);
        let spec = if local { range.clone() } else { format!("{name}@{range}") };
        let result = if frozen || satisfied {
            let locked = install_from_lock(&batch, cwd, name, frozen).await;
            if locked.status == 0 || frozen || offline {
                locked
            } else {
                install_one(&batch, cwd, registry, fallback_registry, &spec, true).await
            }
        } else if offline && !local {
            failure(format!("offline cache miss for {name}@{range}: lockfile does not satisfy package.json"))
        } else {
            install_one(&batch, cwd, registry, fallback_registry, &spec, true).await
        };
        if result.status != 0 {
            batch.clear_status().await;
            batch.rollback().await;
            return result;
        }
        stdout.push_str(&result.stdout);
        stderr.push_str(&result.stderr);
    }
    report_summary(&batch, cwd, &before, frozen).await;
    CommandResult { status: 0, stdout, stderr, plan: None }
}

fn shell_quote(argument: &str) -> String {
    if !argument.is_empty()
        && argument
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'/' | b':' | b'=' | b'@' | b'%' | b'+' | b','))
    {
        argument.to_owned()
    } else {
        format!("'{}'", argument.replace('\'', "'\\''"))
    }
}

async fn run_script<H: HostCapabilities>(
    host: &H,
    cwd: &str,
    context: &ExecutionContext,
    args: &[String],
) -> CommandResult {
    let mut if_present = false;
    let mut script: Option<&str> = None;
    let mut extra: Vec<String> = Vec::new();
    let mut delimiter_seen = false;
    for arg in args {
        if script.is_none() {
            if arg == "--if-present" {
                if_present = true;
            } else if arg.starts_with("--") {
                continue;
            } else {
                script = Some(arg);
            }
        } else if arg == "--" && !delimiter_seen && extra.is_empty() {
            delimiter_seen = true;
        } else {
            extra.push(arg.clone());
        }
    }
    let manifest_path = format!("{cwd}/package.json");
    let manifest: Value = match host
        .read(&manifest_path)
        .await
        .and_then(|body| serde_json::from_str(&body).map_err(|error| error.to_string()))
    {
        Ok(manifest) => manifest,
        Err(error) => return failure(format!("cannot read {manifest_path}: {error}")),
    };
    let scripts = manifest.get("scripts").and_then(Value::as_object);
    let Some(script) = script else {
        let package = manifest.get("name").and_then(Value::as_str).unwrap_or("");
        let mut stdout = String::new();
        if let Some(scripts) = scripts.filter(|scripts| !scripts.is_empty()) {
            stdout.push_str(&format!("Scripts available in {package}:\n"));
            for (name, command) in scripts {
                stdout.push_str(&format!("  {name}\n    {}\n", command.as_str().unwrap_or("")));
            }
        }
        let _ = host.stdout(&stdout).await;
        return CommandResult { status: 0, stdout, stderr: String::new(), plan: None };
    };
    let Some(command) = scripts.and_then(|scripts| scripts.get(script)).and_then(Value::as_str) else {
        if if_present {
            return CommandResult { status: 0, stdout: String::new(), stderr: String::new(), plan: None };
        }
        return failure(format!("Missing script: \"{script}\"\n\nTo see a list of scripts, run:\n  npm run\n"));
    };
    let mut parts = Vec::new();
    for hook in [format!("pre{script}"), script.to_owned(), format!("post{script}")] {
        let Some(body) = scripts.and_then(|scripts| scripts.get(&hook)).and_then(Value::as_str) else {
            continue;
        };
        if hook == script {
            let mut body = body.to_owned();
            for argument in &extra {
                body.push(' ');
                body.push_str(&shell_quote(argument));
            }
            parts.push(body);
        } else {
            parts.push(body.to_owned());
        }
    }
    let line = if parts.len() == 1 {
        parts.remove(0)
    } else {
        parts.iter().map(|part| format!("({part})")).collect::<Vec<_>>().join(" && ")
    };
    let mut env = context.env.clone();
    env.insert("npm_lifecycle_event".to_owned(), script.to_owned());
    env.insert("npm_lifecycle_script".to_owned(), command.to_owned());
    if let Some(name) = manifest.get("name").and_then(Value::as_str) {
        env.insert("npm_package_name".to_owned(), name.to_owned());
    }
    if let Some(version) = manifest.get("version").and_then(Value::as_str) {
        env.insert("npm_package_version".to_owned(), version.to_owned());
    }
    CommandResult {
        status: 0,
        stdout: String::new(),
        stderr: String::new(),
        plan: Some(ExecutionPlan {
            command: "sh".to_owned(),
            args: vec!["-c".to_owned(), line],
            env,
            stdin: context.stdin.clone(),
            cwd: Some(cwd.to_owned()),
        }),
    }
}

pub async fn npm_command<H: HostCapabilities>(
    args: &[String],
    host: &H,
    cwd: &str,
) -> CommandResult {
    npm_command_with_context(args, host, cwd, &ExecutionContext::default(), NPM_REGISTRY, false).await
}

async fn npm_command_with_context<H: HostCapabilities>(
    args: &[String],
    host: &H,
    cwd: &str,
    context: &ExecutionContext,
    default_registry: &str,
    use_dpm_registry: bool,
) -> CommandResult {
    if args
        .first()
        .is_some_and(|arg| arg == "--help" || arg == "-h")
    {
        let result = CommandResult {
            status: 0,
            stdout: "dpm npm - npm-compatible commands\n\nnpm commands are executed by the Rust DPM core.\n".to_owned(),
            stderr: String::new(),
            plan: None,
        };
        let _ = host.stdout(&result.stdout).await;
        return result;
    }
    if args.first().is_some_and(|arg| arg == "run" || arg == "run-script") {
        return run_script(host, cwd, context, &args[1..]).await;
    }
    if args.first().is_some_and(|arg| arg == "test" || arg == "t" || arg == "tst") {
        return run_script(host, cwd, context, &["test".to_owned()].into_iter().chain(args[1..].iter().cloned()).collect::<Vec<_>>()).await;
    }
    if args.first().is_some_and(|arg| arg == "start") {
        return run_script(host, cwd, context, &["start".to_owned()].into_iter().chain(args[1..].iter().cloned()).collect::<Vec<_>>()).await;
    }
    if args
        .first()
        .is_some_and(|arg| arg == "install" || arg == "i" || arg == "add" || arg == "ci")
    {
        let clean_install = args[0] == "ci";
        let mut registry = if use_dpm_registry {
            context
                .env
                .get("DPM_REGISTRY")
                .map(String::as_str)
                .unwrap_or(default_registry)
        } else {
            default_registry
        };
        let mut requests = Vec::new();
        let mut offline = false;
        let mut npm_fallback = use_dpm_registry;
        let mut frozen = clean_install;
        let mut index = 1;
        while index < args.len() {
            if args[index] == "--registry" {
                let Some(value) = args.get(index + 1) else {
                    return failure("--registry requires an HTTPS base URL ending in /");
                };
                registry = value;
                index += 2;
            } else if args[index] == "--offline" {
                offline = true;
                index += 1;
            } else if args[index] == "--frozen-lockfile" {
                frozen = true;
                index += 1;
            } else if args[index] == "--no-npm-fallback" {
                npm_fallback = false;
                index += 1;
            } else if let Some(value) = args[index].strip_prefix("--registry=") {
                registry = value;
                index += 1;
            } else if args[index].starts_with('-') {
                index += 1;
            } else {
                requests.push(args[index].clone());
                index += 1;
            }
        }
        if clean_install && !requests.is_empty() {
            return failure("npm ci does not accept package arguments");
        }
        if requests.is_empty() && !clean_install && args[0] == "add" {
            return failure("add requires a package name");
        }
        if requests.is_empty() {
            let registry = if frozen {
                registry
            } else {
                match registry_base(registry) {
                    Ok(registry) => registry,
                    Err(error) => return failure(error),
                }
            };
            return install_project(
                host,
                cwd,
                registry,
                npm_fallback.then_some(NPM_REGISTRY),
                offline,
                frozen,
            ).await;
        }
        let needs_registry = !frozen && (!offline || requests.iter().any(|request| matches!(
            root_tarball_source(request, cwd),
            Ok(Some(RootTarballSource::File(_) | RootTarballSource::Directory(_)))
        )));
        let registry = if needs_registry {
            match registry_base(registry) {
                Ok(registry) => registry,
                Err(error) => return failure(error),
            }
        } else {
            registry
        };
        return install_many(
            host,
            cwd,
            registry,
            npm_fallback.then_some(NPM_REGISTRY),
            &requests,
            offline,
            frozen,
        ).await;
    }
    if args.first().is_some_and(|arg| arg == "exec") {
        let Some(command) = args.get(1) else {
            return failure("exec requires a command");
        };
        return CommandResult {
            status: 0,
            stdout: String::new(),
            stderr: String::new(),
            plan: Some(ExecutionPlan {
                command: command.clone(),
                args: args[2..].to_vec(),
                env: context.env.clone(),
                stdin: context.stdin.clone(),
                cwd: None,
            }),
        };
    }
    failure(format!(
        "command '{}' is not supported in the browser Rust core",
        args.first().map(String::as_str).unwrap_or("")
    ))
}

pub async fn execute<H: HostCapabilities>(args: &[String], host: &H, cwd: &str) -> CommandResult {
    execute_with_context(args, host, cwd, ExecutionContext::default()).await
}

pub async fn execute_with_context<H: HostCapabilities>(
    args: &[String],
    host: &H,
    cwd: &str,
    context: ExecutionContext,
) -> CommandResult {
    if let Err(error) = recover_metadata_transaction(host, cwd).await {
        return failure(format!("cannot recover metadata transaction: {error}"));
    }
    match args.first().map(String::as_str) {
        None | Some("--help" | "-h") => CommandResult {
            status: 0,
            stdout: "dpm - Dusk Package Manager\n\nUsage:\n  dpm install <binary>\n  dpm npm <npm arguments...>\n".to_owned(),
            stderr: String::new(),
            plan: None,
        },
        Some("npm") => npm_command_with_context(&args[1..], host, cwd, &context, NPM_REGISTRY, false).await,
        Some("install" | "i" | "add") => npm_command_with_context(args, host, cwd, &context, DPM_REGISTRY, true).await,
        Some(command) => CommandResult {
            status: 2,
            stdout: String::new(),
            stderr: format!("dpm: command '{command}' is not available in the browser Rust core yet\n"),
            plan: None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::{BTreeMap, BTreeSet};

    struct FailingHost {
        files: RefCell<BTreeMap<String, String>>,
        writes: RefCell<Vec<String>>,
        fetches: RefCell<Vec<String>>,
    }

    #[async_trait(?Send)]
    impl HostCapabilities for FailingHost {
        async fn read(&self, path: &str) -> Result<String, String> {
            self.files
                .borrow()
                .get(path)
                .cloned()
                .ok_or_else(|| "missing".to_owned())
        }
        async fn atomic_write(&self, path: &str, content: &str) -> Result<(), String> {
            self.writes.borrow_mut().push(path.to_owned());
            if path.ends_with("package-lock.json") {
                return Err("disk full".to_owned());
            }
            self.files
                .borrow_mut()
                .insert(path.to_owned(), content.to_owned());
            Ok(())
        }
        async fn remove(&self, path: &str) -> Result<(), String> {
            self.files.borrow_mut().remove(path);
            Ok(())
        }
        async fn exists(&self, path: &str) -> Result<bool, String> {
            Ok(self.files.borrow().contains_key(path))
        }
        async fn mkdir(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
        async fn fetch(&self, url: &str) -> Result<HttpResponse, String> {
            self.fetches.borrow_mut().push(url.to_owned());
            Ok(HttpResponse { status: 200, status_text: "OK".to_owned(), headers: Default::default(), body: r#"{"dist-tags":{"latest":"1.0.0"},"versions":{"1.0.0":{"name":"chalk","version":"1.0.0","dist":{"tarball":"https://example.test/chalk.tgz"}}}}"#.to_owned() })
        }
        async fn stdout(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
        async fn stderr(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn failed_install_keeps_existing_manifest_unchanged() {
        let host = FailingHost {
            files: RefCell::new(BTreeMap::from([(
                "/project/package.json".to_owned(),
                "{\"name\":\"app\"}\n".to_owned(),
            )])),
            writes: RefCell::new(Vec::new()),
            fetches: RefCell::new(Vec::new()),
        };
        let result = futures::executor::block_on(npm_command(
            &["install".to_owned(), "chalk".to_owned()],
            &host,
            "/project",
        ));

        assert_eq!(result.status, 1);
        assert_eq!(
            host.files.borrow()["/project/package.json"],
            "{\"name\":\"app\"}\n"
        );
        assert!(
            !host
                .files
                .borrow()
                .contains_key("/project/package-lock.json")
        );
    }

    #[test]
    fn npm_exec_does_not_echo_a_success_result() {
        let host = FailingHost {
            files: RefCell::new(BTreeMap::new()),
            writes: RefCell::new(Vec::new()),
            fetches: RefCell::new(Vec::new()),
        };
        let result = futures::executor::block_on(npm_command(
            &[
                "exec".to_owned(),
                "/bin/dsh".to_owned(),
                "-c".to_owned(),
                "printf planned".to_owned(),
            ],
            &host,
            "/project",
        ));

        assert_eq!(result.status, 0);
        assert_eq!(result.stdout, "");
        let plan = result
            .plan
            .expect("npm exec should return an execution plan");
        assert_eq!(plan.command, "/bin/dsh");
        assert_eq!(plan.args, ["-c", "printf planned"]);
        assert!(plan.env.is_empty());
        assert_eq!(plan.stdin, None);
    }

    #[test]
    fn resolves_legacy_relative_tarballs_against_the_registry_base() {
        assert_eq!(
            resolve_tarball_url("https://registry.example/npm/", "/tar/-/tar-0.1.0.tgz"),
            "https://registry.example/npm/tar/-/tar-0.1.0.tgz"
        );
        assert_eq!(
            resolve_tarball_url("https://registry.example/npm/", "https://cdn.example/tar-0.1.0.tgz"),
            "https://cdn.example/tar-0.1.0.tgz"
        );
    }

    #[test]
    fn invalid_existing_manifest_fails_without_writing_metadata_or_a_journal() {
        let original_manifest = "{not valid json}\n";
        let host = FailingHost {
            files: RefCell::new(BTreeMap::from([(
                "/project/package.json".to_owned(),
                original_manifest.to_owned(),
            )])),
            writes: RefCell::new(Vec::new()),
            fetches: RefCell::new(Vec::new()),
        };

        let result = futures::executor::block_on(npm_command(
            &["install".to_owned(), "chalk".to_owned()],
            &host,
            "/project",
        ));

        assert_eq!(result.status, 1);
        assert_eq!(
            host.files.borrow()["/project/package.json"],
            original_manifest
        );
        assert!(
            !host
                .files
                .borrow()
                .contains_key("/project/.dpm-metadata-transaction.json")
        );
        assert!(host.writes.borrow().is_empty());
    }

    #[test]
    fn invalid_existing_lock_fails_without_writing_metadata_or_a_journal() {
        let original_lock = "{not valid json}\n";
        let host = FailingHost {
            files: RefCell::new(BTreeMap::from([
                (
                    "/project/package.json".to_owned(),
                    "{\"name\":\"app\"}\n".to_owned(),
                ),
                (
                    "/project/package-lock.json".to_owned(),
                    original_lock.to_owned(),
                ),
            ])),
            writes: RefCell::new(Vec::new()),
            fetches: RefCell::new(Vec::new()),
        };

        let result = futures::executor::block_on(npm_command(
            &["install".to_owned(), "chalk".to_owned()],
            &host,
            "/project",
        ));

        assert_eq!(result.status, 1);
        assert_eq!(
            host.files.borrow()["/project/package-lock.json"],
            original_lock
        );
        assert!(
            !host
                .files
                .borrow()
                .contains_key("/project/.dpm-metadata-transaction.json")
        );
        assert!(host.writes.borrow().is_empty());
    }

    #[test]
    fn invalid_package_requests_never_fetch_or_construct_metadata_paths() {
        for request in [
            "../../target",
            "@scope",
            "@scope/../../target",
            "@scope//package",
        ] {
            let host = FailingHost {
                files: RefCell::new(BTreeMap::new()),
                writes: RefCell::new(Vec::new()),
                fetches: RefCell::new(Vec::new()),
            };
            let result = futures::executor::block_on(npm_command(
                &["install".to_owned(), request.to_owned()],
                &host,
                "/project",
            ));

            assert_eq!(result.status, 1, "{request}");
            assert!(host.fetches.borrow().is_empty(), "{request}");
            assert!(host.writes.borrow().is_empty(), "{request}");
            assert!(
                host.files
                    .borrow()
                    .keys()
                    .all(|path| path.starts_with("/project/")),
                "{request}"
            );
        }
    }

    #[test]
    fn valid_ordinary_and_scoped_package_names_are_accepted() {
        assert!(valid_package_name("chalk"));
        assert!(valid_package_name("@scope/package-name"));
    }

    #[test]
    fn accepts_legacy_sha1_and_rejects_sha256_and_sha512_mismatches() {
        let bytes = b"verified tarball";
        assert!(legacy_sha1_matches(
            bytes,
            &format!("{:x}", Sha1::digest(bytes))
        ));
        assert!(!sri_matches(
            bytes,
            "sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
        ));
        assert!(!sri_matches(
            bytes,
            "sha512-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=="
        ));
    }

    #[test]
    fn rejects_unsafe_tar_paths_and_keeps_scoped_package_paths() {
        assert!(archive_path(std::path::Path::new("package/../escape.js"), Some("package")).is_err());
        assert!(archive_path(std::path::Path::new("other/index.js"), Some("package")).is_err());
        assert_eq!(
            archive_path(std::path::Path::new("package/@scope/package/index.js"), Some("package")).unwrap(),
            "@scope/package/index.js"
        );
    }

    #[test]
    fn selects_tags_and_highest_satisfying_semver_range() {
        let packument = json!({
            "dist-tags": { "next": "2.0.0", "latest": "1.2.0" },
            "versions": { "1.0.0": {}, "1.2.0": {}, "2.0.0": {} },
        });
        assert_eq!(selected_version(&packument, Some("next")).unwrap(), "2.0.0");
        assert_eq!(
            selected_version(&packument, Some("^1.0.0")).unwrap(),
            "1.2.0"
        );
    }

    #[test]
    fn selects_highest_version_for_spaced_npm_comparator_conjunction() {
        let packument = json!({
            "versions": { "0.3.0": {}, "0.9.0": {}, "1.0.0": {} },
        });

        assert_eq!(
            selected_version(&packument, Some(">= 0.3.0 < 1")).unwrap(),
            "0.9.0"
        );
    }

    #[test]
    fn rejects_malformed_npm_version_specs() {
        let packument = json!({ "versions": { "1.0.0": {} } });

        assert_eq!(
            selected_version(&packument, Some(">= 1.0.0 < nope")).unwrap_err(),
            "unsupported version spec: >= 1.0.0 < nope"
        );
    }

    #[test]
    fn git_sources_require_an_immutable_https_github_or_gitlab_commit() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        assert!(matches!(
            root_tarball_source(
                &format!("git+https://github.com/example/package.git#{commit}"),
                "/project"
            ),
            Ok(Some(_))
        ));
        for source in [
            "git+https://github.com/example/package.git#main",
            "git+https://github.com/example/package.git#v1.0.0",
            "git+ssh://github.com/example/package.git#0123456789abcdef0123456789abcdef01234567",
            "git+https://token@github.com/example/package.git#0123456789abcdef0123456789abcdef01234567",
            "git+http://github.com/example/package.git#0123456789abcdef0123456789abcdef01234567",
            "git+https://code.example/example/package.git#0123456789abcdef0123456789abcdef01234567",
            "git+https://github.com/example/package.git?subdir=src#0123456789abcdef0123456789abcdef01234567",
        ] {
            assert!(root_tarball_source(source, "/project").is_err(), "{source}");
        }
    }

    fn tarball(files: &[(&str, &str)]) -> Vec<u8> {
        let mut archive = tar::Builder::new(Vec::new());
        for (path, contents) in files {
            let mut header = tar::Header::new_gnu();
            header.set_path(format!("package/{path}")).unwrap();
            header.set_size(contents.len() as u64);
            header.set_mode(0o644);
            header.set_cksum();
            archive.append(&header, contents.as_bytes()).unwrap();
        }
        archive.into_inner().unwrap()
    }

    struct DirectoryAwareHost {
        directories: RefCell<BTreeSet<String>>,
        bytes: RefCell<BTreeMap<String, Vec<u8>>>,
    }

    #[async_trait(?Send)]
    impl HostCapabilities for DirectoryAwareHost {
        async fn read(&self, _: &str) -> Result<String, String> {
            Err("not used".to_owned())
        }
        async fn atomic_write(&self, _: &str, _: &str) -> Result<(), String> {
            Err("not used".to_owned())
        }
        async fn remove(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
        async fn exists(&self, _: &str) -> Result<bool, String> {
            Ok(false)
        }
        async fn mkdir(&self, path: &str) -> Result<(), String> {
            let parent = path.rsplit_once('/').map_or("/", |(parent, _)| parent);
            if !self.directories.borrow().contains(parent) {
                return Err(format!("ENOENT: no such directory {parent}"));
            }
            self.directories.borrow_mut().insert(path.to_owned());
            Ok(())
        }
        async fn fetch(&self, _: &str) -> Result<HttpResponse, String> {
            Err("not used".to_owned())
        }
        async fn atomic_write_bytes(&self, path: &str, content: &[u8]) -> Result<(), String> {
            let parent = path.rsplit_once('/').map_or("/", |(parent, _)| parent);
            if !self.directories.borrow().contains(parent) {
                return Err(format!("ENOENT: no such directory {parent}"));
            }
            self.bytes.borrow_mut().insert(path.to_owned(), content.to_vec());
            Ok(())
        }
        async fn stdout(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
        async fn stderr(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn nested_tar_file_creates_all_parents_before_atomic_write() {
        let host = DirectoryAwareHost {
            directories: RefCell::new(BTreeSet::from([
                "/".to_owned(),
                "/project".to_owned(),
                "/project/node_modules".to_owned(),
                "/project/node_modules/tar".to_owned(),
            ])),
            bytes: RefCell::new(BTreeMap::new()),
        };
        let transaction = InstallTransaction::new(&host);

        futures::executor::block_on(extract_tarball(
            &transaction,
            &tarball(&[("dist/commonjs/mkdir.js.map", "{}")]),
            "/project/node_modules/tar",
        ))
        .unwrap();

        assert!(host
            .directories
            .borrow()
            .contains("/project/node_modules/tar/dist/commonjs"));
        assert_eq!(
            host.bytes.borrow()["/project/node_modules/tar/dist/commonjs/mkdir.js.map"],
            b"{}"
        );
    }

    struct NestedDependencyHost {
        files: RefCell<BTreeMap<String, String>>,
        packuments: BTreeMap<String, String>,
        tarballs: BTreeMap<String, Vec<u8>>,
        progress: RefCell<Vec<String>>,
    }

    #[async_trait(?Send)]
    impl HostCapabilities for NestedDependencyHost {
        async fn read(&self, path: &str) -> Result<String, String> {
            self.files
                .borrow()
                .get(path)
                .cloned()
                .ok_or_else(|| "missing".to_owned())
        }
        async fn atomic_write(&self, path: &str, content: &str) -> Result<(), String> {
            self.files
                .borrow_mut()
                .insert(path.to_owned(), content.to_owned());
            Ok(())
        }
        async fn remove(&self, path: &str) -> Result<(), String> {
            self.files.borrow_mut().remove(path);
            Ok(())
        }
        async fn exists(&self, path: &str) -> Result<bool, String> {
            Ok(self.files.borrow().contains_key(path))
        }
        async fn mkdir(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
        async fn fetch(&self, url: &str) -> Result<HttpResponse, String> {
            let name = url.rsplit('/').next().unwrap_or_default();
            Ok(HttpResponse {
                status: 200,
                status_text: "OK".to_owned(),
                headers: BTreeMap::new(),
                body: self
                    .packuments
                    .get(name)
                    .cloned()
                    .ok_or_else(|| "missing packument".to_owned())?,
            })
        }
        async fn fetch_bytes(&self, url: &str) -> Result<Vec<u8>, String> {
            self.tarballs
                .get(url)
                .cloned()
                .ok_or_else(|| "missing tarball".to_owned())
        }
        async fn atomic_write_bytes(&self, path: &str, content: &[u8]) -> Result<(), String> {
            self.files.borrow_mut().insert(
                path.to_owned(),
                String::from_utf8(content.to_vec()).unwrap(),
            );
            Ok(())
        }
        async fn stdout(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
        async fn stderr(&self, content: &str) -> Result<(), String> {
            self.progress.borrow_mut().push(content.to_owned());
            Ok(())
        }
    }

    fn nested_dependency_host() -> NestedDependencyHost {
        let parent_tarball = tarball(&[("package.json", r#"{"name":"parent","version":"1.0.0"}"#)]);
        let child_tarball = tarball(&[("package.json", r#"{"name":"child","version":"1.0.0"}"#)]);
        let package = |name: &str, dependencies: Value, tarball: &[u8]| {
            json!({
                "dist-tags": { "latest": "1.0.0" },
                "versions": { "1.0.0": {
                    "name": name,
                    "version": "1.0.0",
                    "dependencies": dependencies,
                    "dist": {
                        "tarball": format!("https://registry.test/{name}.tgz"),
                        "shasum": format!("{:x}", Sha1::digest(tarball)),
                    },
                }},
            })
            .to_string()
        };
        NestedDependencyHost {
            files: RefCell::new(BTreeMap::from([(
                "/project/package.json".to_owned(),
                r#"{"name":"app"}"#.to_owned(),
            )])),
            packuments: BTreeMap::from([
                (
                    "parent".to_owned(),
                    package("parent", json!({ "child": "^1.0.0" }), &parent_tarball),
                ),
                (
                    "child".to_owned(),
                    package("child", json!({}), &child_tarball),
                ),
            ]),
            tarballs: BTreeMap::from([
                (
                    "https://registry.test/parent.tgz".to_owned(),
                    parent_tarball,
                ),
                ("https://registry.test/child.tgz".to_owned(), child_tarball),
            ]),
            progress: RefCell::new(Vec::new()),
        }
    }

    #[test]
    fn installs_transitive_dependencies_under_their_parent_without_promoting_them() {
        let host = nested_dependency_host();

        let result = futures::executor::block_on(npm_command(
            &["install".to_owned(), "parent".to_owned()],
            &host,
            "/project",
        ));

        assert_eq!(result.status, 0, "{}", result.stderr);
        assert!(
            host.files
                .borrow()
                .contains_key("/project/node_modules/parent/node_modules/child/package.json")
        );
        assert!(
            !host
                .files
                .borrow()
                .contains_key("/project/node_modules/child/package.json")
        );
    }

    #[test]
    fn reports_npm_like_progress_on_stderr_without_changing_the_result() {
        let host = nested_dependency_host();

        let result = futures::executor::block_on(npm_command(
            &["install".to_owned(), "parent".to_owned()],
            &host,
            "/project",
        ));

        assert_eq!(result.status, 0, "{}", result.stderr);
        assert_eq!(result.stderr, "");
        assert_eq!(result.stdout, "installed parent@1.0.0\n");
        let progress = host.progress.borrow();
        assert!(progress.len() > 1);
        assert!(progress.iter().all(|line| line.starts_with('\r')));
        let (last, status_lines) = progress.split_last().unwrap();
        assert!(last.trim_start_matches('\r').trim_end().ends_with("added 2 packages"), "{last:?}");
        assert!(last.ends_with('\n'));
        for line in status_lines {
            assert!(!line.contains('\n'));
            assert!(line.starts_with("\r[ ") && line.contains("] reify: "), "{line:?}");
        }
        assert!(progress.iter().any(|line| line.contains("reify: fetched child@1.0.0")));
    }

    struct YieldOnce(bool);

    impl std::future::Future for YieldOnce {
        type Output = ();

        fn poll(mut self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<()> {
            if self.0 {
                return std::task::Poll::Ready(());
            }
            self.0 = true;
            cx.waker().wake_by_ref();
            std::task::Poll::Pending
        }
    }

    struct FanoutHost {
        files: RefCell<BTreeMap<String, String>>,
        packuments: BTreeMap<String, String>,
        tarballs: BTreeMap<String, Vec<u8>>,
        in_flight: std::cell::Cell<usize>,
        max_in_flight: std::cell::Cell<usize>,
        downloads: RefCell<BTreeMap<String, usize>>,
    }

    #[async_trait(?Send)]
    impl HostCapabilities for FanoutHost {
        async fn read(&self, path: &str) -> Result<String, String> {
            self.files
                .borrow()
                .get(path)
                .cloned()
                .ok_or_else(|| "missing".to_owned())
        }
        async fn atomic_write(&self, path: &str, content: &str) -> Result<(), String> {
            self.files
                .borrow_mut()
                .insert(path.to_owned(), content.to_owned());
            Ok(())
        }
        async fn remove(&self, path: &str) -> Result<(), String> {
            self.files.borrow_mut().remove(path);
            Ok(())
        }
        async fn exists(&self, path: &str) -> Result<bool, String> {
            Ok(self.files.borrow().contains_key(path))
        }
        async fn mkdir(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
        async fn fetch(&self, url: &str) -> Result<HttpResponse, String> {
            let name = url.rsplit('/').next().unwrap_or_default();
            Ok(HttpResponse {
                status: 200,
                status_text: "OK".to_owned(),
                headers: BTreeMap::new(),
                body: self
                    .packuments
                    .get(name)
                    .cloned()
                    .ok_or_else(|| "missing packument".to_owned())?,
            })
        }
        async fn fetch_bytes(&self, url: &str) -> Result<Vec<u8>, String> {
            *self.downloads.borrow_mut().entry(url.to_owned()).or_insert(0) += 1;
            self.in_flight.set(self.in_flight.get() + 1);
            self.max_in_flight
                .set(self.max_in_flight.get().max(self.in_flight.get()));
            YieldOnce(false).await;
            self.in_flight.set(self.in_flight.get() - 1);
            self.tarballs
                .get(url)
                .cloned()
                .ok_or_else(|| "missing tarball".to_owned())
        }
        async fn atomic_write_bytes(&self, path: &str, content: &[u8]) -> Result<(), String> {
            self.files.borrow_mut().insert(
                path.to_owned(),
                String::from_utf8(content.to_vec()).unwrap(),
            );
            Ok(())
        }
        async fn stdout(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
        async fn stderr(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn overlapping_downloads_run_concurrently_and_each_tarball_is_fetched_once() {
        let names: Vec<String> = (0..16).map(|index| format!("pkg{index}")).collect();
        let mut dependencies = serde_json::Map::new();
        let mut packuments = BTreeMap::new();
        let mut tarballs = BTreeMap::new();
        for name in &names {
            let body = format!(r#"{{"name":"{name}","version":"1.0.0"}}"#);
            let tarball_bytes = tarball(&[("package.json", body.as_str())]);
            dependencies.insert(name.clone(), json!("1.0.0"));
            packuments.insert(
                name.clone(),
                json!({
                    "dist-tags": { "latest": "1.0.0" },
                    "versions": { "1.0.0": {
                        "name": name,
                        "version": "1.0.0",
                        "dist": {
                            "tarball": format!("https://registry.test/{name}.tgz"),
                            "shasum": format!("{:x}", Sha1::digest(&tarball_bytes)),
                        },
                    }},
                })
                .to_string(),
            );
            tarballs.insert(format!("https://registry.test/{name}.tgz"), tarball_bytes);
        }
        let root_body = r#"{"name":"root","version":"1.0.0"}"#;
        let root_tarball = tarball(&[("package.json", root_body)]);
        packuments.insert(
            "root".to_owned(),
            json!({
                "dist-tags": { "latest": "1.0.0" },
                "versions": { "1.0.0": {
                    "name": "root",
                    "version": "1.0.0",
                    "dependencies": dependencies,
                    "dist": {
                        "tarball": "https://registry.test/root.tgz",
                        "shasum": format!("{:x}", Sha1::digest(&root_tarball)),
                    },
                }},
            })
            .to_string(),
        );
        tarballs.insert("https://registry.test/root.tgz".to_owned(), root_tarball);
        let host = FanoutHost {
            files: RefCell::new(BTreeMap::from([(
                "/project/package.json".to_owned(),
                r#"{"name":"app"}"#.to_owned(),
            )])),
            packuments,
            tarballs,
            in_flight: std::cell::Cell::new(0),
            max_in_flight: std::cell::Cell::new(0),
            downloads: RefCell::new(BTreeMap::new()),
        };

        let result = futures::executor::block_on(npm_command(
            &["install".to_owned(), "root".to_owned()],
            &host,
            "/project",
        ));

        assert_eq!(result.status, 0, "{}", result.stderr);
        let max = host.max_in_flight.get();
        assert!(max > 1 && max <= INSTALL_CONCURRENCY, "max in flight was {max}");
        let downloads = host.downloads.borrow();
        assert_eq!(downloads.len(), names.len() + 1);
        assert!(downloads.values().all(|count| *count == 1));
        assert!(host
            .files
            .borrow()
            .contains_key("/project/node_modules/root/package.json"));
        for name in &names {
            assert!(host
                .files
                .borrow()
                .contains_key(&format!("/project/node_modules/root/node_modules/{name}/package.json")));
        }
    }

    fn tar_link(kind: u8) -> Vec<u8> {
        let mut header = [0_u8; 512];
        header[..19].copy_from_slice(b"package/link-target");
        header[124..136].copy_from_slice(b"00000000000\0");
        header[156] = kind;
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");
        header[148..156].fill(b' ');
        let checksum: u32 = header.iter().map(|byte| u32::from(*byte)).sum();
        header[148..156].copy_from_slice(format!("{:06o}\0 ", checksum).as_bytes());
        let mut archive = header.to_vec();
        archive.resize(1536, 0);
        archive
    }

    #[test]
    fn rejects_symlink_and_hard_link_tar_entries_before_writing() {
        for kind in [b'2', b'1'] {
            let host = FailingHost {
                files: RefCell::new(BTreeMap::new()),
                writes: RefCell::new(Vec::new()),
                fetches: RefCell::new(Vec::new()),
            };
            let transaction = InstallTransaction::new(&host);
            let error = futures::executor::block_on(extract_tarball(
                &transaction,
                &tar_link(kind),
                "/project/node_modules/pkg",
            ))
            .unwrap_err();
            assert_eq!(error, "tarball links are not supported");
            assert!(host.writes.borrow().is_empty());
        }
    }

    #[test]
    fn forged_recovery_journal_cannot_escape_the_project() {
        let journal_path = "/project/.dpm-metadata-transaction.json";
        let journal = r#"{"files":[{"path":"/project/package.json","content":"{}"},{"path":"/project/package-lock.json","content":"{}"},{"path":"/outside/package.json","content":"forged"}]}"#;
        let host = FailingHost {
            files: RefCell::new(BTreeMap::from([
                (journal_path.to_owned(), journal.to_owned()),
                ("/outside/package.json".to_owned(), "unchanged".to_owned()),
            ])),
            writes: RefCell::new(Vec::new()),
            fetches: RefCell::new(Vec::new()),
        };

        let result = futures::executor::block_on(execute(
            &["npm".to_owned(), "--help".to_owned()],
            &host,
            "/project",
        ));

        assert_eq!(result.status, 1);
        assert_eq!(host.files.borrow()["/outside/package.json"], "unchanged");
        assert_eq!(host.files.borrow()[journal_path], journal);
        assert!(host.writes.borrow().is_empty());
    }

    struct InterruptedTransactionHost {
        files: RefCell<BTreeMap<String, String>>,
        lock_write_failed: RefCell<bool>,
        rollback_write_failed: RefCell<bool>,
    }

    #[async_trait(?Send)]
    impl HostCapabilities for InterruptedTransactionHost {
        async fn read(&self, path: &str) -> Result<String, String> {
            self.files
                .borrow()
                .get(path)
                .cloned()
                .ok_or_else(|| "missing".to_owned())
        }
        async fn atomic_write(&self, path: &str, content: &str) -> Result<(), String> {
            if path.ends_with("package-lock.json") && !*self.lock_write_failed.borrow() {
                *self.lock_write_failed.borrow_mut() = true;
                return Err("disk full".to_owned());
            }
            if path.ends_with("package.json")
                && !path.contains("node_modules")
                && *self.lock_write_failed.borrow()
                && !*self.rollback_write_failed.borrow()
            {
                *self.rollback_write_failed.borrow_mut() = true;
                return Err("rollback disk full".to_owned());
            }
            self.files
                .borrow_mut()
                .insert(path.to_owned(), content.to_owned());
            Ok(())
        }
        async fn remove(&self, path: &str) -> Result<(), String> {
            self.files.borrow_mut().remove(path);
            Ok(())
        }
        async fn exists(&self, path: &str) -> Result<bool, String> {
            Ok(self.files.borrow().contains_key(path))
        }
        async fn mkdir(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
        async fn fetch(&self, _: &str) -> Result<HttpResponse, String> {
            Ok(HttpResponse { status: 200, status_text: "OK".to_owned(), headers: Default::default(), body: r#"{"dist-tags":{"latest":"1.0.0"},"versions":{"1.0.0":{"name":"chalk","version":"1.0.0","dist":{"tarball":"https://example.test/chalk.tgz"}}}}"#.to_owned() })
        }
        async fn stdout(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
        async fn stderr(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn next_operation_recovers_metadata_after_promotion_and_rollback_failures() {
        let original_manifest = "{\"name\":\"app\"}\n";
        let original_lock = "{\"lockfileVersion\":3,\"packages\":{}}\n";
        let host = InterruptedTransactionHost {
            files: RefCell::new(BTreeMap::from([
                (
                    "/project/package.json".to_owned(),
                    original_manifest.to_owned(),
                ),
                (
                    "/project/package-lock.json".to_owned(),
                    original_lock.to_owned(),
                ),
            ])),
            lock_write_failed: RefCell::new(false),
            rollback_write_failed: RefCell::new(false),
        };

        let failed = futures::executor::block_on(execute(
            &["npm".to_owned(), "install".to_owned(), "chalk".to_owned()],
            &host,
            "/project",
        ));
        assert_eq!(failed.status, 1);
        assert_eq!(
            host.files.borrow()["/project/package.json"],
            original_manifest
        );
        assert!(
            !host
                .files
                .borrow()
                .contains_key("/project/.dpm-metadata-transaction.json")
        );

        let recovered = futures::executor::block_on(execute(
            &["npm".to_owned(), "--help".to_owned()],
            &host,
            "/project",
        ));
        assert_eq!(recovered.status, 0);
        assert_eq!(
            host.files.borrow()["/project/package.json"],
            original_manifest
        );
        assert_eq!(
            host.files.borrow()["/project/package-lock.json"],
            original_lock
        );
        assert!(
            !host
                .files
                .borrow()
                .contains_key("/project/.dpm-metadata-transaction.json")
        );
    }

    struct CacheHost {
        files: RefCell<BTreeMap<String, String>>,
        bytes: RefCell<BTreeMap<String, Vec<u8>>>,
        packument: String,
        tarball: Vec<u8>,
        fetches: RefCell<usize>,
        byte_fetches: RefCell<usize>,
        network_enabled: RefCell<bool>,
    }

    #[async_trait(?Send)]
    impl HostCapabilities for CacheHost {
        async fn read(&self, path: &str) -> Result<String, String> {
            self.files
                .borrow()
                .get(path)
                .cloned()
                .or_else(|| {
                    self.bytes
                        .borrow()
                        .get(path)
                        .and_then(|bytes| String::from_utf8(bytes.clone()).ok())
                })
                .ok_or_else(|| "missing".to_owned())
        }
        async fn atomic_write(&self, path: &str, content: &str) -> Result<(), String> {
            self.files
                .borrow_mut()
                .insert(path.to_owned(), content.to_owned());
            Ok(())
        }
        async fn remove(&self, path: &str) -> Result<(), String> {
            self.files.borrow_mut().remove(path);
            self.bytes.borrow_mut().remove(path);
            Ok(())
        }
        async fn exists(&self, path: &str) -> Result<bool, String> {
            Ok(self.files.borrow().contains_key(path) || self.bytes.borrow().contains_key(path))
        }
        async fn mkdir(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
        async fn fetch(&self, _: &str) -> Result<HttpResponse, String> {
            *self.fetches.borrow_mut() += 1;
            if !*self.network_enabled.borrow() {
                return Err("network disabled".to_owned());
            }
            Ok(HttpResponse {
                status: 200,
                status_text: "OK".to_owned(),
                headers: BTreeMap::new(),
                body: self.packument.clone(),
            })
        }
        async fn fetch_bytes(&self, _: &str) -> Result<Vec<u8>, String> {
            *self.byte_fetches.borrow_mut() += 1;
            if !*self.network_enabled.borrow() {
                return Err("network disabled".to_owned());
            }
            Ok(self.tarball.clone())
        }
        async fn read_bytes(&self, path: &str) -> Result<Vec<u8>, String> {
            self.bytes
                .borrow()
                .get(path)
                .cloned()
                .ok_or_else(|| "missing bytes".to_owned())
        }
        async fn atomic_write_bytes(&self, path: &str, content: &[u8]) -> Result<(), String> {
            self.bytes
                .borrow_mut()
                .insert(path.to_owned(), content.to_vec());
            Ok(())
        }
        async fn stdout(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
        async fn stderr(&self, _: &str) -> Result<(), String> {
            Ok(())
        }
    }

    fn cache_host(manifest: &str, tarball: Vec<u8>) -> CacheHost {
        let integrity = format!("sha512-{}", STANDARD.encode(Sha512::digest(&tarball)));
        CacheHost {
            files: RefCell::new(BTreeMap::from([(
                "/project/package.json".to_owned(),
                manifest.to_owned(),
            )])),
            bytes: RefCell::new(BTreeMap::new()),
            packument: json!({
                "dist-tags": { "latest": "1.0.0" },
                "versions": { "1.0.0": {
                    "name": "chalk", "version": "1.0.0",
                    "dist": { "tarball": "https://registry.test/chalk.tgz", "integrity": integrity }
                }}
            })
            .to_string(),
            tarball,
            fetches: RefCell::new(0),
            byte_fetches: RefCell::new(0),
            network_enabled: RefCell::new(true),
        }
    }

    #[test]
    fn offline_registry_install_uses_verified_cached_tarball_without_network() {
        let host = cache_host(
            "{\"name\":\"app\"}",
            tarball(&[("package.json", r#"{"name":"chalk","version":"1.0.0"}"#)]),
        );
        assert_eq!(
            futures::executor::block_on(npm_command(
                &["install".to_owned(), "chalk".to_owned()],
                &host,
                "/project"
            ))
            .status,
            0
        );
        let network_calls = (*host.fetches.borrow(), *host.byte_fetches.borrow());
        *host.network_enabled.borrow_mut() = false;

        let result = futures::executor::block_on(npm_command(
            &[
                "install".to_owned(),
                "--offline".to_owned(),
                "chalk".to_owned(),
            ],
            &host,
            "/project",
        ));

        assert_eq!(result.status, 0, "{}", result.stderr);
        assert_eq!(
            (*host.fetches.borrow(), *host.byte_fetches.borrow()),
            network_calls
        );
    }

    #[test]
    fn offline_registry_cache_miss_is_clear_and_never_fetches() {
        let tarball = tarball(&[("package.json", r#"{"name":"chalk","version":"1.0.0"}"#)]);
        let host = cache_host(
            "{\"name\":\"app\",\"dependencies\":{\"chalk\":\"^1.0.0\"}}",
            tarball,
        );
        host.files.borrow_mut().insert("/project/package-lock.json".to_owned(), r#"{"lockfileVersion":3,"packages":{"node_modules/chalk":{"name":"chalk","version":"1.0.0","resolved":"https://registry.test/chalk.tgz","integrity":"sha512-missing"}}}"#.to_owned());
        *host.network_enabled.borrow_mut() = false;

        let result = futures::executor::block_on(npm_command(
            &[
                "install".to_owned(),
                "--offline".to_owned(),
                "chalk".to_owned(),
            ],
            &host,
            "/project",
        ));

        assert_eq!(result.status, 1);
        assert!(
            result.stderr.contains("offline cache miss for chalk@1.0.0"),
            "{}",
            result.stderr
        );
        assert_eq!(*host.fetches.borrow(), 0);
        assert_eq!(*host.byte_fetches.borrow(), 0);
    }

    #[test]
    fn frozen_lockfile_rejects_manifest_divergence_without_writes() {
        let host = cache_host(
            "{\"name\":\"app\",\"dependencies\":{\"chalk\":\"^2.0.0\"}}",
            tarball(&[("package.json", r#"{"name":"chalk","version":"1.0.0"}"#)]),
        );
        let original_lock = r#"{"lockfileVersion":3,"packages":{"node_modules/chalk":{"name":"chalk","version":"1.0.0","resolved":"https://registry.test/chalk.tgz","integrity":"sha512-missing"}}}"#;
        host.files.borrow_mut().insert(
            "/project/package-lock.json".to_owned(),
            original_lock.to_owned(),
        );

        let result = futures::executor::block_on(npm_command(
            &[
                "install".to_owned(),
                "--frozen-lockfile".to_owned(),
                "chalk".to_owned(),
            ],
            &host,
            "/project",
        ));

        assert_eq!(result.status, 1);
        assert!(
            result.stderr.contains("frozen lockfile divergence"),
            "{}",
            result.stderr
        );
        assert_eq!(
            host.files.borrow()["/project/package.json"],
            "{\"name\":\"app\",\"dependencies\":{\"chalk\":\"^2.0.0\"}}"
        );
        assert_eq!(
            host.files.borrow()["/project/package-lock.json"],
            original_lock
        );
    }

    #[test]
    fn local_tarballs_are_cached_by_their_deterministic_fingerprint_without_network() {
        let tarball = tarball(&[("package.json", r#"{"name":"local","version":"1.0.0"}"#)]);
        let host = cache_host("{\"name\":\"app\"}", tarball.clone());
        host.bytes
            .borrow_mut()
            .insert("/project/local.tgz".to_owned(), tarball);
        *host.network_enabled.borrow_mut() = false;

        let result = futures::executor::block_on(npm_command(
            &[
                "install".to_owned(),
                "--offline".to_owned(),
                "file:local.tgz".to_owned(),
            ],
            &host,
            "/project",
        ));

        assert_eq!(result.status, 0, "{}", result.stderr);
        assert_eq!(*host.fetches.borrow(), 0);
        assert_eq!(*host.byte_fetches.borrow(), 0);
        assert!(
            host.bytes
                .borrow()
                .keys()
                .any(|path| path.starts_with("/project/.dpm-cache/"))
        );
    }

    fn project_files(files: &[(&str, &str)]) -> FailingHost {
        FailingHost {
            files: RefCell::new(
                files
                    .iter()
                    .map(|(path, body)| ((*path).to_owned(), (*body).to_owned()))
                    .collect(),
            ),
            writes: RefCell::new(Vec::new()),
            fetches: RefCell::new(Vec::new()),
        }
    }

    #[test]
    fn project_install_then_ci_reuses_the_lockfile_offline() {
        let tarball = tarball(&[("package.json", r#"{"name":"chalk","version":"1.0.0","bin":{"chalk":"cli.js"}}"#), ("cli.js", "")]);
        let manifest = "{\"name\":\"app\",\"devDependencies\":{\"chalk\":\"^1.0.0\"}}\n";
        let host = cache_host(manifest, tarball);

        let install = futures::executor::block_on(npm_command(&["install".to_owned()], &host, "/project"));
        assert_eq!(install.status, 0, "{}", install.stderr);
        let rewritten: Value = serde_json::from_str(&host.files.borrow()["/project/package.json"]).unwrap();
        assert_eq!(rewritten, serde_json::from_str::<Value>(manifest).unwrap());
        assert!(futures::executor::block_on(host.exists("/project/node_modules/chalk/package.json")).unwrap());
        assert!(futures::executor::block_on(host.exists("/project/node_modules/.bin/chalk")).unwrap());

        *host.network_enabled.borrow_mut() = false;
        futures::executor::block_on(host.remove("/project/node_modules/chalk/package.json")).unwrap();
        let ci = futures::executor::block_on(npm_command(&["ci".to_owned()], &host, "/project"));
        assert_eq!(ci.status, 0, "{}", ci.stderr);
        assert!(futures::executor::block_on(host.exists("/project/node_modules/chalk/package.json")).unwrap());
        let rewritten: Value = serde_json::from_str(&host.files.borrow()["/project/package.json"]).unwrap();
        assert_eq!(rewritten, serde_json::from_str::<Value>(manifest).unwrap());
    }

    #[test]
    fn ci_requires_an_existing_lockfile_and_rejects_package_arguments() {
        let host = project_files(&[("/project/package.json", "{\"name\":\"app\",\"dependencies\":{\"chalk\":\"^1.0.0\"}}")]);
        let result = futures::executor::block_on(npm_command(&["ci".to_owned()], &host, "/project"));
        assert_eq!(result.status, 1);
        assert!(result.stderr.contains("package-lock.json"), "{}", result.stderr);

        let result = futures::executor::block_on(npm_command(&["ci".to_owned(), "chalk".to_owned()], &host, "/project"));
        assert_eq!(result.status, 1);
        assert!(result.stderr.contains("does not accept package arguments"), "{}", result.stderr);
    }

    #[test]
    fn npm_run_returns_the_package_script_as_a_plan_in_the_project() {
        let host = project_files(&[("/project/package.json", "{\"name\":\"app\",\"version\":\"1.2.3\",\"scripts\":{\"build\":\"echo hi\"}}")]);
        let result = futures::executor::block_on(npm_command(&["run".to_owned(), "build".to_owned()], &host, "/project"));

        assert_eq!(result.status, 0, "{}", result.stderr);
        let plan = result.plan.expect("npm run should return an execution plan");
        assert_eq!(plan.command, "sh");
        assert_eq!(plan.args, ["-c", "echo hi"]);
        assert_eq!(plan.cwd.as_deref(), Some("/project"));
        assert_eq!(plan.env["npm_lifecycle_event"], "build");
        assert_eq!(plan.env["npm_lifecycle_script"], "echo hi");
        assert_eq!(plan.env["npm_package_name"], "app");
        assert_eq!(plan.env["npm_package_version"], "1.2.3");
    }

    #[test]
    fn npm_run_runs_pre_and_post_hooks_and_appends_quoted_arguments() {
        let host = project_files(&[("/project/package.json", "{\"name\":\"app\",\"scripts\":{\"prebuild\":\"echo pre\",\"build\":\"echo build\",\"postbuild\":\"echo post\"}}")]);
        let result = futures::executor::block_on(npm_command(
            &["run".to_owned(), "build".to_owned(), "--".to_owned(), "a b".to_owned(), "--flag".to_owned()],
            &host,
            "/project",
        ));

        assert_eq!(result.status, 0, "{}", result.stderr);
        assert_eq!(
            result.plan.expect("plan").args[1],
            "(echo pre) && (echo build 'a b' --flag) && (echo post)"
        );
    }

    #[test]
    fn npm_run_reports_missing_scripts_and_honours_if_present() {
        let host = project_files(&[("/project/package.json", "{\"name\":\"app\",\"scripts\":{\"test\":\"echo t\"}}")]);
        let missing = futures::executor::block_on(npm_command(&["run".to_owned(), "lint".to_owned()], &host, "/project"));
        assert_eq!(missing.status, 1);
        assert!(missing.stderr.contains("Missing script: \"lint\""), "{}", missing.stderr);
        assert!(missing.plan.is_none());

        let optional = futures::executor::block_on(npm_command(
            &["run".to_owned(), "--if-present".to_owned(), "lint".to_owned()],
            &host,
            "/project",
        ));
        assert_eq!(optional.status, 0);
        assert!(optional.plan.is_none());
    }

    #[test]
    fn npm_test_and_start_are_shortcuts_for_run() {
        let host = project_files(&[("/project/package.json", "{\"name\":\"app\",\"scripts\":{\"test\":\"echo t\",\"start\":\"echo s\"}}")]);
        let test = futures::executor::block_on(npm_command(&["test".to_owned(), "--watch".to_owned()], &host, "/project"));
        assert_eq!(test.plan.expect("test plan").args[1], "echo t --watch");
        let start = futures::executor::block_on(npm_command(&["start".to_owned()], &host, "/project"));
        assert_eq!(start.plan.expect("start plan").args[1], "echo s");
    }
}
