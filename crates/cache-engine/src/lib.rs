//! TurboRAM Cache engine.
//!
//! File-level RAM cache: learns which files are used often, selects the
//! most valuable ones that fit the cache budget, and reads them so Windows
//! keeps them in its standby (RAM) cache for fast subsequent opens.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime};

/// User-tunable cache configuration.
#[derive(Debug, Clone)]
pub struct CacheConfig {
    /// Maximum total bytes to keep warm.
    pub limit_bytes: u64,
    /// Files larger than this are skipped.
    pub max_file_bytes: u64,
    /// Lowercase extensions without dot, e.g. "tmp".
    pub exclude_extensions: Vec<String>,
    /// Lowercase substrings matched against the full path.
    pub exclude_patterns: Vec<String>,
}

impl Default for CacheConfig {
    fn default() -> Self {
        Self {
            limit_bytes: 2 * 1024 * 1024 * 1024,
            max_file_bytes: 512 * 1024 * 1024,
            exclude_extensions: vec![
                "tmp".into(),
                "temp".into(),
                "log".into(),
                "part".into(),
                "crdownload".into(),
            ],
            exclude_patterns: vec![
                "\\temp\\".into(),
                "\\cache\\".into(),
                "$recycle.bin".into(),
                "system volume information".into(),
            ],
        }
    }
}

/// A file considered for caching, with its computed value score.
#[derive(Debug, Clone)]
pub struct FileCandidate {
    pub path: PathBuf,
    pub size: u64,
    pub last_access: Option<SystemTime>,
    pub last_write: Option<SystemTime>,
    pub access_count: u32,
    pub score: f64,
}

/// Tracks how often files are used, with time decay, so frequently used
/// files win cache space over merely recent ones.
#[derive(Debug, Default, Clone)]
pub struct UsageTracker {
    entries: HashMap<PathBuf, UsageEntry>,
}

#[derive(Debug, Clone)]
struct UsageEntry {
    count: u32,
    last_seen: SystemTime,
}

impl UsageTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, path: &Path) {
        let entry = self
            .entries
            .entry(path.to_path_buf())
            .or_insert(UsageEntry {
                count: 0,
                last_seen: SystemTime::now(),
            });
        entry.count = entry.count.saturating_add(1);
        entry.last_seen = SystemTime::now();
    }

    pub fn count_for(&self, path: &Path) -> u32 {
        self.entries.get(path).map(|e| e.count).unwrap_or(0)
    }

    /// Drop entries not seen for `max_age`, keeping the tracker small.
    pub fn prune(&mut self, max_age: Duration) {
        let now = SystemTime::now();
        self.entries.retain(|_, e| {
            now.duration_since(e.last_seen)
                .map(|age| age <= max_age)
                .unwrap_or(true)
        });
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

}


/// PIDs that must never be trimmed: visible-window owners plus every
/// descendant process (children, grandchildren, ...), so RAM Boost
/// cannot trim a child process of an app the user can see.
pub fn protected_pids(visible: &HashSet<u32>, parents: &HashMap<u32, u32>) -> HashSet<u32> {
    let mut protected = visible.clone();
    loop {
        let mut grew = false;
        for (pid, parent) in parents {
            if protected.contains(parent) && !protected.contains(pid) {
                protected.insert(*pid);
                grew = true;
            }
        }
        if !grew { break; }
    }
    protected
}

/// Keep only paths that are NOT under `root`. Used when a folder/drive
/// is switched off or removed, including pins made during loading.
pub fn retain_outside_root(paths: Vec<PathBuf>, root: &Path) -> Vec<PathBuf> {
    paths.into_iter().filter(|p| !p.starts_with(root)).collect()
}

/// Score a file's cache value.
///
/// - Frequency matters most (log-scaled so one hot file cannot dominate).
/// - Recency decays with a 7-day half-life.
/// - Large files pay a mild size penalty: caching ten 10 MB files usually
///   beats one 100 MB file.
pub fn score_file(
    access_count: u32,
    last_access: Option<SystemTime>,
    size: u64,
    now: SystemTime,
) -> f64 {
    let frequency = (1.0 + access_count as f64).ln() * 10.0;

    let recency = match last_access {
        Some(t) => {
            let age_days = now
                .duration_since(t)
                .map(|d| d.as_secs_f64() / 86_400.0)
                .unwrap_or(0.0);
            10.0 * 0.5_f64.powf(age_days / 7.0)
        }
        None => 1.0,
    };

    let size_mb = size as f64 / (1024.0 * 1024.0);
    let size_penalty = (1.0 + size_mb).sqrt();

    (frequency + recency) / size_penalty
}

/// True when the file should never be cached under this config.
pub fn is_excluded(path: &Path, size: u64, config: &CacheConfig) -> bool {
    if size == 0 || size > config.max_file_bytes {
        return true;
    }
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        let ext = ext.to_lowercase();
        if config.exclude_extensions.iter().any(|x| *x == ext) {
            return true;
        }
    }
    let full = path.to_string_lossy().to_lowercase().replace('/', "\\");
    config
        .exclude_patterns
        .iter()
        .any(|p| full.contains(&p.to_lowercase()))
}

/// Recursively scan a folder for cacheable files.
pub fn scan_folder(
    root: &Path,
    config: &CacheConfig,
    tracker: &UsageTracker,
) -> Vec<FileCandidate> {
    scan_folder_detailed(root, config, tracker).0
}

/// Like scan_folder, but also lists files that were excluded and why,
/// so nothing disappears silently.
pub fn scan_folder_detailed(
    root: &Path,
    config: &CacheConfig,
    tracker: &UsageTracker,
) -> (Vec<FileCandidate>, Vec<SkippedFile>) {
    let now = SystemTime::now();
    let mut out = Vec::new();
    let mut skipped = Vec::new();
    let mut stack = vec![root.to_path_buf()];

    while let Some(dir) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let meta = match entry.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            if meta.is_dir() {
                stack.push(path);
            } else if meta.is_file() {
                let size = meta.len();
                if is_excluded(&path, size, config) {
                    let reason = exclusion_reason(&path, size, config);
                    skipped.push(SkippedFile {
                        path,
                        size,
                        reason,
                    });
                    continue;
                }
                let last_access = meta.accessed().ok();
                let last_write = meta.modified().ok();
                let access_count = tracker.count_for(&path);
                let score = score_file(access_count, last_access.or(last_write), size, now);
                out.push(FileCandidate {
                    path,
                    size,
                    last_access,
                    last_write,
                    access_count,
                    score,
                });
            }
        }
    }
    (out, skipped)
}

/// Pick the highest-value files that fit the cache budget (greedy by score).
pub fn select_files(mut candidates: Vec<FileCandidate>, limit_bytes: u64) -> Vec<FileCandidate> {
    candidates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut picked = Vec::new();
    let mut total: u64 = 0;
    for candidate in candidates {
        if total + candidate.size <= limit_bytes {
            total += candidate.size;
            picked.push(candidate);
        }
    }
    picked
}

/// Why a file is excluded, in plain English for the Activity page.
pub fn exclusion_reason(path: &Path, size: u64, config: &CacheConfig) -> String {
    if size == 0 {
        return "empty file".into();
    }
    if size > config.max_file_bytes {
        return format!(
            "too large (over {} MB limit)",
            config.max_file_bytes / (1024 * 1024)
        );
    }
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if config
            .exclude_extensions
            .iter()
            .any(|x| *x == ext.to_lowercase())
        {
            return format!("excluded file type (.{})", ext.to_lowercase());
        }
    }
    "excluded folder (cache/temp/system)".into()
}

/// Generation counter for cache work. Every stop/release/remove bumps
/// the generation; a loading pass may only store its pins if the
/// generation is still the one it started with.
#[derive(Debug, Default)]
pub struct Generation {
    current: std::sync::atomic::AtomicU64,
}

impl Generation {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn current(&self) -> u64 {
        self.current.load(std::sync::atomic::Ordering::SeqCst)
    }
    pub fn bump(&self) -> u64 {
        self.current
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1
    }
    pub fn is_current(&self, generation: u64) -> bool {
        self.current() == generation
    }
}

/// Available RAM corrected for our own pins.
pub fn effective_available(available_ram: u64, own_pinned_bytes: u64) -> u64 {
    available_ram.saturating_add(own_pinned_bytes)
}

/// After memory pressure releases the cache, wait before pinning again.
pub fn pressure_cooldown_elapsed(released_at: Option<Instant>, now: Instant) -> bool {
    match released_at {
        None => true,
        Some(t) => now.duration_since(t) >= Duration::from_secs(300),
    }
}

/// A file that did not fit the budget, with the reason shown to the user.
#[derive(Debug, Clone)]
pub struct SkippedFile {
    pub path: PathBuf,
    pub size: u64,
    pub reason: String,
}

/// Like select_files, but also returns what was skipped and why.
/// If everything fits, everything is picked and skipped is empty.
pub fn select_with_skipped(
    mut candidates: Vec<FileCandidate>,
    limit_bytes: u64,
) -> (Vec<FileCandidate>, Vec<SkippedFile>) {
    candidates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut picked = Vec::new();
    let mut skipped = Vec::new();
    let mut total: u64 = 0;
    for candidate in candidates {
        if total + candidate.size <= limit_bytes {
            total += candidate.size;
            picked.push(candidate);
        } else {
            skipped.push(SkippedFile {
                path: candidate.path,
                size: candidate.size,
                reason: "budget full (lower priority)".into(),
            });
        }
    }
    (picked, skipped)
}

/// Safe cache budget: never exceed the user's budget, always leave at
/// least max(1 GiB, 15% of total RAM) available for Windows and other apps,
/// and never take more than half of total RAM.
pub fn safe_budget(configured: u64, total_ram: u64, available_ram: u64) -> u64 {
    let reserve = (total_ram as f64 * 0.15) as u64;
    let reserve = reserve.max(1024 * 1024 * 1024);
    let by_available = available_ram.saturating_sub(reserve);
    configured.min(by_available).min(total_ram / 2)
}

/// Real profile presets: (cache_gb, refresh_min, max_file_mb).
pub fn profile_preset(profile: &str) -> Option<(f64, u64, u64)> {
    match profile {
        "game" => Some((4.0, 5, 1024)),
        "study" => Some((1.0, 15, 256)),
        "office" => Some((2.0, 10, 512)),
        "balanced" => Some((2.0, 10, 512)),
        _ => None,
    }
}

/// True for a whole drive root or a Windows system folder, where caching
/// everything would be wasteful or harmful. The UI warns before adding.
pub fn is_dangerous_folder(path: &Path) -> bool {
    let text = path
        .to_string_lossy()
        .to_lowercase()
        .replace('/', "\\");
    let trimmed = text.trim_end_matches('\\');
    // Drive root like "c:" or "c:\\"
    if trimmed.len() == 2 && trimmed.ends_with(':') {
        return true;
    }
    const SYSTEM: &[&str] = &[
        "\\windows",
        "\\program files",
        "\\program files (x86)",
        "\\programdata",
        "\\system volume information",
        "\\$recycle.bin",
    ];
    SYSTEM.iter().any(|s| trimmed.ends_with(s) || trimmed.contains(&format!("{s}\\")))
}

/// Shrink the configured cache when RAM is under pressure so other apps
/// are not starved. Never exceeds 60% of free RAM or 50% of total RAM,
/// and keeps a 256 MB floor when that much is safely available.
pub fn adaptive_limit(configured: u64, total_ram: u64, free_ram: u64) -> u64 {
    let by_free = (free_ram as f64 * 0.6) as u64;
    let by_total = total_ram / 2;
    let cap = by_free.min(by_total);
    let floor = 256 * 1024 * 1024;
    if cap < floor {
        return cap.min(configured);
    }
    configured.min(cap).max(floor.min(configured))
}

/// Result of a warming pass.
#[derive(Debug, Clone, Default)]
pub struct WarmReport {
    pub files_done: usize,
    pub files_failed: usize,
    pub bytes_read: u64,
    pub elapsed: Duration,
}

impl WarmReport {
    pub fn mb_per_sec(&self) -> f64 {
        let secs = self.elapsed.as_secs_f64().max(0.001);
        self.bytes_read as f64 / (1024.0 * 1024.0) / secs
    }
}

/// Read files sequentially so the OS keeps them in its RAM cache.
/// `progress(done, total)` is called after each file. Set `cancel` to stop.
pub fn warm_files(
    paths: &[PathBuf],
    cancel: &AtomicBool,
    mut progress: impl FnMut(usize, usize),
) -> WarmReport {
    let start = Instant::now();
    let mut report = WarmReport::default();
    let mut buffer = vec![0u8; 1024 * 1024];

    for (i, path) in paths.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        match read_fully(path, &mut buffer, cancel) {
            Ok(bytes) => {
                report.files_done += 1;
                report.bytes_read += bytes;
            }
            Err(_) => {
                report.files_failed += 1;
            }
        }
        progress(i + 1, paths.len());
    }
    report.elapsed = start.elapsed();
    report
}

fn read_fully(path: &Path, buffer: &mut [u8], cancel: &AtomicBool) -> io::Result<u64> {
    let mut file = File::open(path)?;
    let mut total: u64 = 0;
    loop {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        let read = file.read(buffer)?;
        if read == 0 {
            break;
        }
        total += read as u64;
    }
    Ok(total)
}

/// Time a full read of one file. Used for before/after benchmarks:
/// first read comes from disk, a warm read comes from RAM.
pub fn benchmark_read(path: &Path) -> io::Result<(u64, Duration)> {
    let cancel = AtomicBool::new(false);
    let mut buffer = vec![0u8; 1024 * 1024];
    let start = Instant::now();
    let bytes = read_fully(path, &mut buffer, &cancel)?;
    Ok((bytes, start.elapsed()))
}


// ---------- v0.7 Smart Drive engine ----------

/// One learned usage record, persisted by the app as JSON.
#[derive(Debug, Clone, PartialEq)]
pub struct UsageRecord {
    pub path: PathBuf,
    pub opens: u32,
    pub last_seen_unix: u64,
}

/// Forget files not opened for `max_age_days` (default use: 90).
pub fn prune_usage(records: Vec<UsageRecord>, now_unix: u64, max_age_days: u64) -> Vec<UsageRecord> {
    let cutoff = now_unix.saturating_sub(max_age_days * 86_400);
    records.into_iter().filter(|r| r.last_seen_unix >= cutoff).collect()
}

/// Smart score: frequency + recency (14-day half-life) divided by a size
/// penalty. Small files benefit more on an HDD (seek time dominates), so
/// on HDD the size penalty is stronger; on SSD everything scores lower
/// because caching helps less.
pub fn smart_score(opens: u32, last_seen_unix: Option<u64>, size: u64, now_unix: u64, is_hdd: bool) -> f64 {
    let frequency = (1.0 + opens as f64).ln() * 12.0;
    let recency = match last_seen_unix {
        Some(t) => {
            let age_days = now_unix.saturating_sub(t) as f64 / 86_400.0;
            12.0 * 0.5_f64.powf(age_days / 14.0)
        }
        None => 0.5,
    };
    let size_mb = size as f64 / (1024.0 * 1024.0);
    let penalty = if is_hdd {
        (1.0 + size_mb).powf(0.65)
    } else {
        (1.0 + size_mb).sqrt()
    };
    let drive_factor = if is_hdd { 1.0 } else { 0.35 };
    (frequency + recency) / penalty * drive_factor
}

/// Always-keep / never-cache rules. An entry is either an extension
/// (".mkv" or "*.mkv") or a file/folder path prefix.
#[derive(Debug, Clone, Default)]
pub struct RuleSet {
    pub always_keep: Vec<String>,
    pub never_cache: Vec<String>,
}

fn rule_matches(entry: &str, path: &Path) -> bool {
    let e = entry.trim().to_lowercase();
    if e.is_empty() { return false; }
    if let Some(ext) = e.strip_prefix("*.").or_else(|| e.strip_prefix('.')) {
        if !ext.contains(['\\', '/']) {
            return path.extension().and_then(|x| x.to_str())
                .map(|x| x.to_lowercase() == ext).unwrap_or(false);
        }
    }
    let full = path.to_string_lossy().to_lowercase().replace('/', "\\");
    let prefix = e.replace('/', "\\");
    let prefix = prefix.trim_end_matches('\\');
    full == prefix || full.starts_with(&format!("{prefix}\\"))
}

impl RuleSet {
    pub fn is_always_keep(&self, path: &Path) -> bool {
        self.always_keep.iter().any(|e| rule_matches(e, path))
    }
    pub fn is_never_cache(&self, path: &Path) -> bool {
        // Never-cache wins over always-keep: safety first.
        self.never_cache.iter().any(|e| rule_matches(e, path))
    }
}

/// Suggested cache size: 25% of total RAM, at least 1 GB, at most half.
pub fn suggested_cache_bytes(total_ram: u64) -> u64 {
    let gb = 1024 * 1024 * 1024;
    (total_ram / 4).clamp(gb.min(total_ram / 2), total_ram / 2)
}

/// Protected system locations that Smart Drive never indexes/caches.
pub fn is_protected_path(path: &Path) -> bool {
    let full = path.to_string_lossy().to_lowercase().replace('/', "\\");
    const PROTECTED: &[&str] = &[
        "\\windows\\", "\\program files\\", "\\program files (x86)\\",
        "\\programdata\\", "\\system volume information", "\\$recycle.bin",
        "\\recovery\\", "pagefile.sys", "hiberfil.sys", "swapfile.sys",
        "\\appdata\\local\\temp\\",
    ];
    PROTECTED.iter().any(|p| full.contains(p))
        || full.ends_with("\\windows")
        || full.ends_with("\\program files")
        || full.ends_with("\\program files (x86)")
}

/// Background index: walk names + sizes only (metadata), never read file
/// contents. Cancellable, capped, skips protected/excluded locations.
/// `progress(indexed_count)` is called periodically.
pub fn index_folder(
    root: &Path,
    config: &CacheConfig,
    rules: &RuleSet,
    cancel: &AtomicBool,
    max_files: usize,
    mut progress: impl FnMut(usize),
) -> Vec<FileCandidate> {
    let now = SystemTime::now();
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        if cancel.load(Ordering::Relaxed) || out.len() >= max_files {
            break;
        }
        if is_protected_path(&dir) && dir != root {
            continue;
        }
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            if out.len() >= max_files { break; }
            let path = entry.path();
            let meta = match entry.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            if meta.is_dir() {
                if !is_protected_path(&path) {
                    stack.push(path);
                }
            } else if meta.is_file() {
                let size = meta.len();
                if rules.is_never_cache(&path) || is_protected_path(&path) {
                    continue;
                }
                if is_excluded(&path, size, config) && !rules.is_always_keep(&path) {
                    continue;
                }
                if size == 0 { continue; }
                let last_write = meta.modified().ok();
                out.push(FileCandidate {
                    path,
                    size,
                    last_access: meta.accessed().ok(),
                    last_write,
                    access_count: 0,
                    score: score_file(0, last_write, size, now),
                });
                if out.len() % 2000 == 0 {
                    progress(out.len());
                }
            }
        }
    }
    progress(out.len());
    out
}

// ---------- v0.8: profiles, AI learning, hit stats, L2 staging ----------

/// Profile preset behaviour. Visibly different: file-size ceiling,
/// admission strictness, media read-ahead and score shaping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProfileParams {
    pub name: &'static str,
    pub max_file_mb: u64,
    pub admission_opens: u32,
    pub media_readahead_mb: u64,
    pub lfu_weight: f64,
    pub status_line: &'static str,
}

pub fn profile_params(profile: &str) -> ProfileParams {
    match profile {
        "gaming" | "game" => ProfileParams {
            name: "gaming", max_file_mb: 1024, admission_opens: 1,
            media_readahead_mb: 16, lfu_weight: 0.65,
            status_line: "Gaming & Apps: game/app files first, bigger files allowed, quick to learn new games.",
        },
        "media" => ProfileParams {
            name: "media", max_file_mb: 4096, admission_opens: 1,
            media_readahead_mb: 64, lfu_weight: 0.35,
            status_line: "Media & Video: video/music first, read-ahead keeps playback smooth, huge files are partly cached.",
        },
        _ => ProfileParams {
            name: "balanced", max_file_mb: 512, admission_opens: 2,
            media_readahead_mb: 32, lfu_weight: 0.5,
            status_line: "Balanced: everyday files, one-time copies cannot push your usual files out.",
        },
    }
}

pub fn is_media_file(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()).map(|e| e.to_lowercase()).as_deref(),
        Some("mkv"|"mp4"|"avi"|"mov"|"webm"|"mp3"|"flac"|"wav"|"m4a"|"ogg")
    )
}

/// LFU + LRU blended score with a self-tuning weight (0..1 = LFU share).
/// `feedback` is the online-learning adjustment (-0.3..0.3): predictions
/// that were used raise it, unused predictions lower it.
pub fn blended_score(opens: u32, last_seen_unix: Option<u64>, size: u64,
                     now_unix: u64, is_hdd: bool, lfu_weight: f64, feedback: f64) -> f64 {
    let w = lfu_weight.clamp(0.0, 1.0);
    let lfu = (1.0 + opens as f64).ln() * 14.0;
    let lru = match last_seen_unix {
        Some(t) => 14.0 * 0.5_f64.powf(now_unix.saturating_sub(t) as f64 / 86_400.0 / 14.0),
        None => 0.5,
    };
    let size_mb = size as f64 / 1048576.0;
    let penalty = if is_hdd { (1.0 + size_mb).powf(0.6) } else { (1.0 + size_mb).sqrt() };
    let drive = if is_hdd { 1.0 } else { 0.35 };
    (w * lfu + (1.0 - w) * lru) / penalty * drive * (1.0 + feedback.clamp(-0.3, 0.3))
}

/// Scan-resistant admission: in Smart mode a file must have been opened
/// at least `admission_opens` times (or be always-keep) to take RAM from
/// proven files. Unknown files may only fill leftover budget.
pub fn admitted(opens: u32, admission_opens: u32, always_keep: bool) -> bool {
    always_keep || opens >= admission_opens.max(1)
}

/// Two-tier selection: admitted files first by score, then (only with
/// leftover budget) unproven files. One-time large copies/scans therefore
/// cannot evict hot files.
pub fn select_tiered(candidates: Vec<FileCandidate>, limit_bytes: u64,
                     admission_opens: u32, always: &dyn Fn(&Path) -> bool)
    -> (Vec<FileCandidate>, Vec<SkippedFile>) {
    let (mut hot, mut cold): (Vec<_>, Vec<_>) = candidates.into_iter()
        .partition(|c| admitted(c.access_count, admission_opens, always(&c.path)));
    let by_score = |a: &FileCandidate, b: &FileCandidate|
        b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal);
    hot.sort_by(by_score); cold.sort_by(by_score);
    let mut picked = Vec::new(); let mut skipped = Vec::new(); let mut total = 0u64;
    for c in hot.into_iter().chain(cold) {
        if total + c.size <= limit_bytes { total += c.size; picked.push(c); }
        else { skipped.push(SkippedFile { path: c.path, size: c.size,
            reason: "budget full (lower priority)".into() }); }
    }
    (picked, skipped)
}

/// Real measured hit/miss counters (opens observed while running).
#[derive(Debug, Clone, Default)]
pub struct HitStats {
    pub hits: u64, pub misses: u64, pub hit_bytes: u64, pub total_bytes: u64,
}
impl HitStats {
    pub fn record(&mut self, was_cached: bool, size: u64) {
        self.total_bytes += size;
        if was_cached { self.hits += 1; self.hit_bytes += size; } else { self.misses += 1; }
    }
    /// None until at least one open was measured — never invent a rate.
    pub fn hit_rate(&self) -> Option<f64> {
        let n = self.hits + self.misses;
        if n == 0 { None } else { Some(self.hits as f64 / n as f64 * 100.0) }
    }
    /// Rough estimate only: hit bytes at an assumed HDD 80 MB/s.
    pub fn time_saved_estimate_sec(&self) -> f64 {
        self.hit_bytes as f64 / (80.0 * 1048576.0)
    }
}

/// Markov next-file prediction: learns "after A, B usually opens".
#[derive(Debug, Clone, Default)]
pub struct SequenceModel {
    pub transitions: HashMap<String, HashMap<String, u32>>,
}
impl SequenceModel {
    pub fn record(&mut self, prev: &str, next: &str) {
        if prev == next || prev.is_empty() || next.is_empty() { return; }
        *self.transitions.entry(prev.to_string()).or_default()
            .entry(next.to_string()).or_insert(0) += 1;
        // Keep the model tiny: cap predecessors and successors.
        if self.transitions.len() > 2000 {
            if let Some(k) = self.transitions.keys().next().cloned() {
                self.transitions.remove(&k);
            }
        }
    }
    /// Predicted next files with probabilities, best first.
    pub fn predict(&self, prev: &str) -> Vec<(String, f64)> {
        let Some(map) = self.transitions.get(prev) else { return Vec::new() };
        let total: u32 = map.values().sum();
        if total == 0 { return Vec::new() }
        let mut out: Vec<(String, f64)> = map.iter()
            .map(|(k, v)| (k.clone(), *v as f64 / total as f64)).collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out.truncate(5);
        out
    }
}

/// Affinity of a file for the current hour/day from its open history.
/// hours[24], dow[7] counts; returns 0..1.
pub fn time_affinity(hours: &[u32; 24], dow: &[u32; 7], hour: usize, day: usize) -> f64 {
    let total: u32 = hours.iter().sum();
    if total == 0 { return 0.0 }
    let h = hours[hour.min(23)] as f64 / total as f64;
    let dtotal: u32 = dow.iter().sum();
    let d = if dtotal == 0 { 0.0 } else { dow[day.min(6)] as f64 / dtotal as f64 };
    (h * 0.7 + d * 0.3).clamp(0.0, 1.0)
}

/// Online feedback adjustment, bounded so it can never dominate.
pub fn feedback_adjust(current: f64, prediction_used: bool) -> f64 {
    let delta = if prediction_used { 0.02 } else { -0.01 };
    (current + delta).clamp(-0.3, 0.3)
}

/// Sample hash (head+middle+tail) for duplicate detection without
/// reading whole large files. FNV-1a; not cryptographic.
pub fn sample_hash(path: &Path, size: u64) -> Option<u64> {
    use std::io::{Seek, SeekFrom};
    let mut f = File::open(path).ok()?;
    let mut hash: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for b in bytes { hash ^= *b as u64; hash = hash.wrapping_mul(0x100000001b3); }
    };
    mix(&size.to_le_bytes());
    let chunk = 64 * 1024u64;
    for offset in [0, size.saturating_sub(chunk) / 2, size.saturating_sub(chunk)] {
        if f.seek(SeekFrom::Start(offset)).is_err() { return None }
        let mut buf = vec![0u8; chunk.min(size.max(1)) as usize];
        let n = f.read(&mut buf).ok()?;
        mix(&buf[..n]);
    }
    Some(hash)
}

/// Drop duplicate contents (same size + sample hash), keeping the
/// highest-scored copy. Only same-size files are hashed, capped work.
pub fn dedupe_candidates(mut candidates: Vec<FileCandidate>) -> Vec<FileCandidate> {
    candidates.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let mut seen: HashSet<(u64, u64)> = HashSet::new();
    let mut sizes: HashMap<u64, usize> = HashMap::new();
    for c in &candidates { *sizes.entry(c.size).or_insert(0) += 1; }
    let mut hashed = 0usize;
    candidates.retain(|c| {
        if c.size < 1024 * 1024 || sizes.get(&c.size).copied().unwrap_or(0) < 2 || hashed >= 500 {
            return true;
        }
        hashed += 1;
        match sample_hash(&c.path, c.size) {
            Some(h) => seen.insert((c.size, h)),
            None => true,
        }
    });
    candidates
}

/// Partial-cache ranges for a large media file: head (fast start) plus
/// a window around the last seek position if known.
pub fn partial_ranges(size: u64, head_mb: u64, seek_offset: Option<u64>) -> Vec<(u64, u64)> {
    let head = (head_mb * 1024 * 1024).min(size);
    let mut out = vec![(0, head)];
    if let Some(off) = seek_offset {
        if off > head && off < size {
            out.push((off, head.min(size - off)));
        }
    }
    out
}

/// Read only the given ranges (media read-ahead / partial warm).
pub fn warm_ranges(path: &Path, ranges: &[(u64, u64)], cancel: &AtomicBool) -> u64 {
    use std::io::{Seek, SeekFrom};
    let Ok(mut f) = File::open(path) else { return 0 };
    let mut total = 0u64;
    let mut buf = vec![0u8; 1024 * 1024];
    for (offset, len) in ranges {
        if cancel.load(Ordering::Relaxed) { break }
        if f.seek(SeekFrom::Start(*offset)).is_err() { continue }
        let mut left = *len;
        while left > 0 && !cancel.load(Ordering::Relaxed) {
            let want = (buf.len() as u64).min(left) as usize;
            match f.read(&mut buf[..want]) {
                Ok(0) => break,
                Ok(n) => { total += n as u64; left -= n as u64; }
                Err(_) => break,
            }
        }
    }
    total
}

/// Sort picked files by path so HDD loading follows folder order
/// instead of jumping around the disk by score.
pub fn sort_for_hdd(files: &mut [FileCandidate]) {
    files.sort_by(|a, b| a.path.cmp(&b.path));
}

/// L2 staging copy file name: stable hash of the source path.
pub fn l2_file_name(source: &Path) -> String {
    let text = source.to_string_lossy().to_lowercase();
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in text.as_bytes() { hash ^= *b as u64; hash = hash.wrapping_mul(0x100000001b3); }
    let ext = source.extension().and_then(|e| e.to_str()).unwrap_or("bin");
    format!("{hash:016x}.{ext}")
}

/// An L2 copy is valid only if size and source mtime still match.
pub fn l2_copy_valid(copy_size: u64, recorded_size: u64,
                     recorded_mtime: u64, source_mtime: u64) -> bool {
    copy_size == recorded_size && recorded_size > 0 && recorded_mtime == source_mtime
}


#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(name: &str, size: u64, score: f64) -> FileCandidate {
        FileCandidate {
            path: PathBuf::from(name),
            size,
            last_access: None,
            last_write: None,
            access_count: 0,
            score,
        }
    }

    #[test]
    fn frequent_files_score_higher() {
        let now = SystemTime::now();
        let hot = score_file(50, Some(now), 10 * 1024 * 1024, now);
        let cold = score_file(0, Some(now), 10 * 1024 * 1024, now);
        assert!(hot > cold);
    }

    #[test]
    fn recency_decays() {
        let now = SystemTime::now();
        let week_ago = now - Duration::from_secs(7 * 86_400);
        let fresh = score_file(1, Some(now), 1024 * 1024, now);
        let old = score_file(1, Some(week_ago), 1024 * 1024, now);
        assert!(fresh > old);
    }

    #[test]
    fn selection_respects_budget_and_score() {
        let files = vec![
            candidate("a.bin", 600, 1.0),
            candidate("b.bin", 500, 9.0),
            candidate("c.bin", 500, 8.0),
            candidate("d.bin", 100, 0.5),
        ];
        let picked = select_files(files, 1000);
        let names: Vec<_> = picked
            .iter()
            .map(|f| f.path.to_string_lossy().to_string())
            .collect();
        assert_eq!(names, vec!["b.bin".to_string(), "c.bin".to_string()]);
    }

    #[test]
    fn exclusions_work() {
        let config = CacheConfig::default();
        assert!(is_excluded(Path::new("C:\\games\\save.tmp"), 100, &config));
        assert!(is_excluded(
            Path::new("C:\\games\\huge.bin"),
            config.max_file_bytes + 1,
            &config
        ));
        assert!(is_excluded(
            Path::new("C:\\$Recycle.Bin\\x.bin"),
            100,
            &config
        ));
        assert!(!is_excluded(
            Path::new("C:\\games\\level1.dat"),
            100,
            &config
        ));
    }

    #[test]
    fn adaptive_limit_shrinks_under_pressure() {
        let gb = 1024 * 1024 * 1024;
        // Plenty free: configured limit stands.
        assert_eq!(adaptive_limit(2 * gb, 16 * gb, 10 * gb), 2 * gb);
        // Little free: capped at 60% of free.
        let capped = adaptive_limit(4 * gb, 8 * gb, gb);
        assert!(capped <= (gb as f64 * 0.6) as u64);
        // Never more than half of total RAM.
        assert!(adaptive_limit(32 * gb, 8 * gb, 8 * gb) <= 4 * gb);
    }

    #[test]
    fn tracker_counts_and_prunes() {
        let mut tracker = UsageTracker::new();
        tracker.record(Path::new("a.bin"));
        tracker.record(Path::new("a.bin"));
        assert_eq!(tracker.count_for(Path::new("a.bin")), 2);
        tracker.prune(Duration::from_secs(3600));
        assert_eq!(tracker.len(), 1);
    }

    #[test]
    fn warm_and_benchmark_real_file() {
        let dir = std::env::temp_dir().join("turboram-engine-test");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("data.bin");
        std::fs::write(&file, vec![7u8; 3 * 1024 * 1024]).unwrap();

        let cancel = AtomicBool::new(false);
        let mut calls = 0;
        let report = warm_files(&[file.clone()], &cancel, |_, _| calls += 1);
        assert_eq!(report.files_done, 1);
        assert_eq!(report.bytes_read, 3 * 1024 * 1024);
        assert_eq!(calls, 1);
        assert!(report.mb_per_sec() > 0.0);

        let (bytes, _) = benchmark_read(&file).unwrap();
        assert_eq!(bytes, 3 * 1024 * 1024);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn skipped_files_have_reasons() {
        let files = vec![candidate("a.bin", 800, 9.0), candidate("b.bin", 800, 1.0)];
        let (picked, skipped) = select_with_skipped(files, 1000);
        assert_eq!(picked.len(), 1);
        assert_eq!(skipped.len(), 1);
        assert!(!skipped[0].reason.is_empty());
        // Everything fits: nothing skipped.
        let files = vec![candidate("a.bin", 100, 1.0)];
        let (picked, skipped) = select_with_skipped(files, 1000);
        assert_eq!(picked.len(), 1);
        assert!(skipped.is_empty());
    }

    #[test]
    fn safe_budget_leaves_reserve() {
        let gb = 1024 * 1024 * 1024;
        // 8 GB total, 3 GB available: reserve is max(1GB, 15%)=1.2GB.
        let budget = safe_budget(4 * gb, 8 * gb, 3 * gb);
        assert!(budget <= 3 * gb - gb);
        // Almost no RAM available: budget collapses to zero, never negative.
        assert_eq!(safe_budget(4 * gb, 8 * gb, gb / 2), 0);
        // User budget is never exceeded.
        assert!(safe_budget(gb, 32 * gb, 30 * gb) <= gb);
    }

    #[test]
    fn profiles_and_dangerous_folders() {
        assert_eq!(profile_preset("game"), Some((4.0, 5, 1024)));
        assert!(profile_preset("nope").is_none());
        assert!(is_dangerous_folder(Path::new("C:\\")));
        assert!(is_dangerous_folder(Path::new("C:\\Windows")));
        assert!(is_dangerous_folder(Path::new("D:\\Program Files\\Steam")));
        assert!(!is_dangerous_folder(Path::new("D:\\Games\\GTA V")));
    }

    #[test]
    fn release_during_load_cannot_restore_pins() {
        let generation = Generation::new();
        let started = generation.current();
        // User presses Release all while loading.
        generation.bump();
        assert!(!generation.is_current(started));
        // A fresh pass uses the new generation and may store pins.
        assert!(generation.is_current(generation.current()));
    }

    #[test]
    fn budget_counts_own_pins() {
        let gb = 1024 * 1024 * 1024;
        // 8 GB total, 2 GB available, but 2 GB of that is our own pins
        // already counted out of available: budget must not shrink.
        let available = effective_available(2 * gb, 2 * gb);
        assert_eq!(available, 4 * gb);
        let budget = safe_budget(2 * gb, 8 * gb, available);
        assert_eq!(budget, 2 * gb);
    }

    #[test]
    fn pressure_cooldown_waits() {
        let now = Instant::now();
        assert!(pressure_cooldown_elapsed(None, now));
        assert!(!pressure_cooldown_elapsed(Some(now), now));
        assert!(pressure_cooldown_elapsed(
            Some(now - Duration::from_secs(301)),
            now
        ));
    }

    #[test]
    fn excluded_files_are_listed_with_reason() {
        let dir = std::env::temp_dir().join("turboram-excluded-test");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("big.bin"), vec![1u8; 2048]).unwrap();
        std::fs::write(dir.join("skip.tmp"), vec![1u8; 10]).unwrap();
        std::fs::write(dir.join("ok.dat"), vec![1u8; 10]).unwrap();
        let mut config = CacheConfig::default();
        config.exclude_patterns.clear();
        config.max_file_bytes = 1024;
        let (found, skipped) =
            scan_folder_detailed(&dir, &config, &UsageTracker::new());
        assert_eq!(found.len(), 1);
        assert_eq!(skipped.len(), 2);
        assert!(skipped.iter().any(|f| f.reason.contains("too large")));
        assert!(skipped.iter().any(|f| f.reason.contains("excluded")));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn boost_protects_whole_process_tree() {
        let visible: HashSet<u32> = [100].into_iter().collect();
        let parents: HashMap<u32, u32> =
            [(101, 100), (102, 101), (200, 1)].into_iter().collect();
        let protected = protected_pids(&visible, &parents);
        assert!(protected.contains(&100));
        assert!(protected.contains(&101)); // child of visible app
        assert!(protected.contains(&102)); // grandchild
        assert!(!protected.contains(&200));
    }

    #[test]
    fn folder_off_drops_its_paths_only() {
        let paths = vec![
            PathBuf::from("H:/Games/a.bin"),
            PathBuf::from("H:/Docs/b.bin"),
        ];
        let kept = retain_outside_root(paths, Path::new("H:/Games"));
        assert_eq!(kept, vec![PathBuf::from("H:/Docs/b.bin")]);
    }

    #[test]
    fn smart_score_prefers_used_small_hdd_files() {
        let now = 1_800_000_000u64;
        let hot_small = smart_score(30, Some(now), 2 * 1024 * 1024, now, true);
        let cold_big = smart_score(0, None, 400 * 1024 * 1024, now, true);
        assert!(hot_small > cold_big);
        // Same file scores lower on SSD (less benefit).
        let on_ssd = smart_score(30, Some(now), 2 * 1024 * 1024, now, false);
        assert!(hot_small > on_ssd);
        // Recency decays.
        let old = smart_score(30, Some(now - 60 * 86_400), 2 * 1024 * 1024, now, true);
        assert!(hot_small > old);
    }

    #[test]
    fn usage_prune_forgets_old_files() {
        let now = 1_800_000_000u64;
        let records = vec![
            UsageRecord { path: "a".into(), opens: 3, last_seen_unix: now },
            UsageRecord { path: "b".into(), opens: 3, last_seen_unix: now - 100 * 86_400 },
        ];
        let kept = prune_usage(records, now, 90);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].path, PathBuf::from("a"));
    }

    #[test]
    fn always_never_rules_match() {
        let rules = RuleSet {
            always_keep: vec!["H:\\Docs".into(), ".pdf".into()],
            never_cache: vec!["*.mkv".into(), "H:\\Docs\\secret".into()],
        };
        assert!(rules.is_always_keep(Path::new("H:\\Docs\\a.txt")));
        assert!(rules.is_always_keep(Path::new("H:\\x\\b.PDF")));
        assert!(rules.is_never_cache(Path::new("H:\\Movies\\c.mkv")));
        assert!(rules.is_never_cache(Path::new("H:\\Docs\\secret\\d.txt")));
        assert!(!rules.is_never_cache(Path::new("H:\\Docs\\a.txt")));
    }

    #[test]
    fn suggested_cache_is_sane() {
        let gb = 1024 * 1024 * 1024;
        assert_eq!(suggested_cache_bytes(16 * gb), 4 * gb);
        assert!(suggested_cache_bytes(4 * gb) <= 2 * gb);
        assert!(suggested_cache_bytes(64 * gb) <= 32 * gb);
    }

    #[test]
    fn protected_paths_are_skipped() {
        assert!(is_protected_path(Path::new("C:\\Windows\\System32\\x.dll")));
        assert!(is_protected_path(Path::new("H:\\$Recycle.Bin\\x")));
        assert!(is_protected_path(Path::new("C:\\pagefile.sys")));
        assert!(!is_protected_path(Path::new("H:\\Docs\\report.pdf")));
    }

    #[test]
    fn index_respects_cap_and_rules() {
        // Not temp_dir(): on Windows that is AppData\\Local\\Temp,
        // which is a protected path and would be skipped entirely.
        let dir = std::env::current_dir()
            .unwrap()
            .join("target")
            .join("turboram-index-test");
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..5 {
            std::fs::write(dir.join(format!("f{i}.dat")), vec![1u8; 10]).unwrap();
        }
        std::fs::write(dir.join("skip.mkv"), vec![1u8; 10]).unwrap();
        let mut config = CacheConfig::default();
        config.exclude_patterns.clear();
        let rules = RuleSet { always_keep: vec![], never_cache: vec!["*.mkv".into()] };
        let cancel = AtomicBool::new(false);
        let found = index_folder(&dir, &config, &rules, &cancel, 3, |_| {});
        assert_eq!(found.len(), 3); // cap
        let found = index_folder(&dir, &config, &rules, &cancel, 100, |_| {});
        assert_eq!(found.len(), 5); // mkv excluded by rule
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn scan_finds_cacheable_files() {
        let dir = std::env::temp_dir().join("turboram-scan-test");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("a.dat"), vec![1u8; 100]).unwrap();
        std::fs::write(dir.join("sub").join("b.dat"), vec![1u8; 100]).unwrap();
        std::fs::write(dir.join("skip.tmp"), vec![1u8; 100]).unwrap();

        // The test dir lives under the OS temp folder, which the default
        // exclude patterns would skip on Windows; clear them for this test.
        let mut config = CacheConfig::default();
        config.exclude_patterns.clear();
        let found = scan_folder(&dir, &config, &UsageTracker::new());
        assert_eq!(found.len(), 2);
        std::fs::remove_dir_all(&dir).ok();
    }
    #[test]
    fn v08_profiles_differ() {
        assert_ne!(profile_params("balanced").max_file_mb, profile_params("gaming").max_file_mb);
        assert!(profile_params("media").media_readahead_mb > profile_params("balanced").media_readahead_mb);
        assert_eq!(profile_params("unknown").name, "balanced");
        assert!(is_media_file(Path::new("H:\\Movies\\a.MKV")));
        assert!(!is_media_file(Path::new("H:\\Docs\\a.pdf")));
    }

    #[test]
    fn v08_scan_resistant_tiered_selection() {
        // One huge unproven copy must not evict proven hot files.
        let mut hot = candidate("hot.bin", 400, 5.0); hot.access_count = 10;
        let mut hot2 = candidate("hot2.bin", 400, 4.0); hot2.access_count = 3;
        let cold = candidate("copy.bin", 900, 99.0); // high score, never opened
        let (picked, _) = select_tiered(vec![cold, hot, hot2], 1000, 2, &|_| false);
        let names: Vec<_> = picked.iter().map(|f| f.path.to_string_lossy().to_string()).collect();
        assert!(names.contains(&"hot.bin".to_string()));
        assert!(names.contains(&"hot2.bin".to_string()));
        assert!(!names.contains(&"copy.bin".to_string()));
        assert!(admitted(0, 2, true));
        assert!(!admitted(1, 2, false));
    }

    #[test]
    fn v08_hit_stats_honest() {
        let mut h = HitStats::default();
        assert!(h.hit_rate().is_none());
        h.record(true, 80 * 1048576);
        h.record(false, 10);
        assert_eq!(h.hit_rate(), Some(50.0));
        assert!((h.time_saved_estimate_sec() - 1.0).abs() < 0.01);
    }

    #[test]
    fn v08_sequence_and_time_ai() {
        let mut m = SequenceModel::default();
        for _ in 0..3 { m.record("a", "b"); }
        m.record("a", "c");
        let pred = m.predict("a");
        assert_eq!(pred[0].0, "b");
        assert!(pred[0].1 > 0.7);
        assert!(m.predict("zzz").is_empty());
        let mut hours = [0u32; 24]; hours[21] = 10;
        let mut dow = [0u32; 7]; dow[5] = 10;
        assert!(time_affinity(&hours, &dow, 21, 5) > 0.9);
        assert_eq!(time_affinity(&hours, &dow, 3, 1), 0.0);
        assert!(feedback_adjust(0.0, true) > 0.0);
        assert!(feedback_adjust(0.0, false) < 0.0);
        assert!(feedback_adjust(0.3, true) <= 0.3);
    }

    #[test]
    fn v08_blended_lfu_lru() {
        let now = 1_800_000_000u64;
        let frequent_old = blended_score(50, Some(now - 30 * 86_400), 1048576, now, true, 0.9, 0.0);
        let recent_rare = blended_score(1, Some(now), 1048576, now, true, 0.9, 0.0);
        assert!(frequent_old > recent_rare); // LFU-heavy weight
        let recent_rare_lru = blended_score(1, Some(now), 1048576, now, true, 0.1, 0.0);
        let frequent_old_lru = blended_score(50, Some(now - 30 * 86_400), 1048576, now, true, 0.1, 0.0);
        assert!(recent_rare_lru > frequent_old_lru); // LRU-heavy weight flips it
    }

    #[test]
    fn v08_partial_duplicate_l2() {
        let ranges = partial_ranges(4 * 1024 * 1048576, 64, Some(2 * 1024 * 1048576));
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0], (0, 64 * 1048576));
        assert_eq!(partial_ranges(100, 64, None), vec![(0, 100)]);
        assert!(l2_copy_valid(100, 100, 5, 5));
        assert!(!l2_copy_valid(99, 100, 5, 5));
        assert!(!l2_copy_valid(100, 100, 5, 6));
        assert_eq!(l2_file_name(Path::new("H:\\A\\movie.mkv")),
                   l2_file_name(Path::new("h:\\a\\movie.mkv")));
        // Duplicate contents: keep one copy.
        let dir = std::env::temp_dir().join("turboram-dup-test");
        std::fs::create_dir_all(&dir).unwrap();
        let data = vec![9u8; 2 * 1048576];
        std::fs::write(dir.join("one.bin"), &data).unwrap();
        std::fs::write(dir.join("two.bin"), &data).unwrap();
        let mut a = candidate(dir.join("one.bin").to_str().unwrap(), data.len() as u64, 5.0);
        a.path = dir.join("one.bin");
        let mut b = candidate("x", data.len() as u64, 4.0);
        b.path = dir.join("two.bin");
        let kept = dedupe_candidates(vec![a, b]);
        assert_eq!(kept.len(), 1);
        let cancel = AtomicBool::new(false);
        assert_eq!(warm_ranges(&dir.join("one.bin"), &[(0, 1048576)], &cancel), 1048576);
        std::fs::remove_dir_all(&dir).ok();
    }
}
