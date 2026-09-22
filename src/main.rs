use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Read};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime};
use tiny_http::{Header, Method, Response, Server, StatusCode};

/// Inject an SSE comment into a streaming response after this much backend
/// silence, so upstream proxies (Cloudflare 524, ~100s edge idle timeout) never
/// see a stale origin connection during a long prefill. SSE comments (`: ...`)
/// are ignored by compliant clients. Only applies to `text/event-stream`.
const SSE_KEEPALIVE_SECS: Duration = Duration::from_secs(60);
const SSE_KEEPALIVE_BYTES: &[u8] = b": keepalive\n\n";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize, Clone)]
struct ModelConfig {
    name: String,
    /// "vllm" or "llamacpp"
    engine: String,
    port: u16,
    /// Full command vector for the vllm engine (executable + args).
    #[serde(default)]
    serve: Vec<String>,
    /// GGUF path for the llamacpp engine.
    #[serde(default)]
    model_path: String,
    /// Optional per-model override for the llama-server binary. Falls back to
    /// the global `llama_server_bin`, so a single model can run on a patched or
    /// forked build while the others stay on the default.
    #[serde(default)]
    llama_server_bin: Option<String>,
    #[serde(default = "default_n_gpu_layers")]
    n_gpu_layers: String,
    #[serde(default)]
    extra_flags: Vec<String>,
    #[serde(default)]
    ctx_size: Option<u32>,
    #[serde(default = "default_wait_ms")]
    wait_ms: u64,
    #[serde(default = "default_drain_ms")]
    drain_ms: u64,
    #[serde(default = "default_hold_ms")]
    hold_ms: u64,
    /// Retry-After (seconds) sent to clients during a load. Independent of
    /// `wait_ms` (the loader's max health-wait): cold starts are ~40-110s, so a
    /// 60s retry keeps the client's feedback loop short while it keeps polling.
    #[serde(default = "default_retry_secs")]
    retry_secs: u64,
    /// llamacpp engine: how many requests may run concurrently. Set to the
    /// llama-server `-np` slot count (2 for two sessions). Default 1 keeps the
    /// v1 serialization semantics for single-slot fallbacks.
    #[serde(default = "default_max_concurrent")]
    max_concurrent: usize,
    #[serde(default)]
    log_path: Option<String>,
    /// Client-facing aliases (e.g. "Gamer/qwen3.6mtp") that resolve to this key.
    #[serde(default)]
    aliases: Vec<String>,
    /// Directory for disk slot save/restore (`--slot-save-path` on the llama-server
    /// cmdline). When set, the proxy saves an evicted session's KV+recurrent state
    /// to `<dir>/<session>.bin` and restores it on re-admit so a session switch
    /// resumes from cache instead of a full re-prefill.
    #[serde(default)]
    slot_save_path: Option<String>,
}

fn default_n_gpu_layers() -> String {
    "all".to_string()
}
fn default_wait_ms() -> u64 {
    300_000
}
fn default_drain_ms() -> u64 {
    60_000
}
/// How long the request that triggered a cold start holds its connection while
/// the model loads (instead of immediately 503ing). Cloudflare drops origin
/// connections held >~100s, so the cap must stay below that; a load that takes
/// longer still falls back to 503 + Retry-After.
fn default_hold_ms() -> u64 {
    85_000
}
fn default_retry_secs() -> u64 {
    60
}
fn default_max_concurrent() -> usize {
    1
}

#[derive(Debug, Deserialize)]
struct AppConfig {
    default_model: String,
    #[serde(default = "default_idle_timeout")]
    idle_timeout_secs: u64,
    /// Session-ownership lease: an admitted session keeps its warm spot for
    /// this many seconds after its last request (renewed on every admitted
    /// request and on each completion) before a waiting outsider may evict it.
    #[serde(default = "default_lease_secs")]
    lease_secs: u64,
    /// How many distinct sessions may hold warm spots simultaneously (cap on
    /// the session scheduler). Sessions beyond this get 503 + escalating
    /// Retry-After until an admitted session goes quiet past the lease.
    #[serde(default = "default_max_sessions")]
    max_sessions: usize,
    /// Session-scheduler hold cap (ms): a seen/warm session that collides with a
    /// busy warm set is HELD server-side up to this long instead of being 503'd.
    /// Once the cap elapses the request gets a retryable 503 + Retry-After, so
    /// the client's retry loop re-queues it (a longer hold would instead trip the
    /// client HTTP stack's headers timeout, which is NOT retried and kills the
    /// request). Must stay below the client's headers timeout (undici default
    /// 300s) so the 503 lands before the abort.
    #[serde(default = "default_sched_hold_ms")]
    sched_hold_ms: u64,
    #[serde(default)]
    llama_server_bin: String,
    /// Disk slot-save retention: delete snapshot files older than this (default
    /// 7 days). Combined with `slot_max_bytes`, keeps `slots/` bounded.
    #[serde(default = "default_slot_retention_secs")]
    slot_retention_secs: u64,
    /// Disk slot-save cap: prune oldest snapshots while total size exceeds this
    /// (default 500 GiB).
    #[serde(default = "default_slot_max_bytes")]
    slot_max_bytes: u64,
    models: HashMap<String, ModelConfig>,
}

fn default_idle_timeout() -> u64 {
    1800
}
fn default_lease_secs() -> u64 {
    60
}
fn default_max_sessions() -> usize {
    2
}
/// Default session-scheduler hold cap: 4 minutes. Holds the connection (no
/// headers) while a warm spot is busy, then falls back to a retryable 503 so
/// the client retries and eventually gets in — instead of the client's HTTP
/// stack silently aborting on its own headers timeout with no retry.
fn default_sched_hold_ms() -> u64 {
    240_000
}
fn default_slot_retention_secs() -> u64 {
    7 * 24 * 3600
}
fn default_slot_max_bytes() -> u64 {
    500 * 1024 * 1024 * 1024
}

#[derive(Deserialize)]
struct ChatBody {
    model: Option<String>,
}

fn extract_model(body: &[u8]) -> Option<String> {
    if body.is_empty() {
        return None;
    }
    serde_json::from_slice::<ChatBody>(body)
        .ok()
        .and_then(|c| c.model)
}

/// Extract a short "session description" for the dashboard: the first sentence
/// of the FIRST user message in the request body (opencode re-sends the full
/// history, so the first user message is the session's initial task — a stable
/// label for what the session is about). Log-only; the forwarded body is
/// untouched.
fn extract_prompt_desc(body: &[u8]) -> String {
    let Ok(v) = serde_json::from_slice::<Value>(body) else {
        return String::new();
    };
    let Some(msgs) = v.get("messages").and_then(|m| m.as_array()) else {
        return String::new();
    };
    for m in msgs {
        if m.get("role").and_then(|r| r.as_str()) != Some("user") {
            continue;
        }
        let text = match m.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => {
                let mut t = String::new();
                for p in parts {
                    if let Some(txt) = p.get("text").and_then(|x| x.as_str()) {
                        t.push_str(txt);
                    }
                }
                t
            }
            _ => continue,
        };
        if text.trim().is_empty() {
            continue;
        }
        // Collapse whitespace/newlines into single spaces so the log line stays
        // one line.
        let mut flat = String::with_capacity(text.len());
        let mut prev_space = true;
        for ch in text.chars() {
            if ch.is_whitespace() {
                if !prev_space {
                    flat.push(' ');
                }
                prev_space = true;
            } else {
                flat.push(ch);
                prev_space = false;
            }
        }
        let flat = flat.trim();
        // Cut at the first sentence terminator (. ! ?), capped at 80 chars.
        let mut cut = flat.len();
        for (i, ch) in flat.char_indices() {
            if ch == '.' || ch == '!' || ch == '?' {
                cut = i + 1;
                break;
            }
        }
        let end = flat.floor_char_boundary(cut.min(80));
        let mut desc = flat[..end].trim().to_string();
        // Never let a stray quote break the `desc="..."` journal format.
        desc = desc.replace('"', "'");
        return desc;
    }
    String::new()
}

fn resolve_model_key(config: &AppConfig, model: &str) -> Result<String, String> {
    if config.models.contains_key(model) {
        return Ok(model.to_string());
    }
    for (k, m) in &config.models {
        if m.name == model || m.aliases.iter().any(|a| a == model) {
            return Ok(k.clone());
        }
    }
    Err(format!(
        "Unknown model '{}'. Available: {:?}",
        model,
        config.models.keys().collect::<Vec<_>>()
    ))
}

/// Rewrite the forwarded body's `model` field to the canonical served name.
/// vLLM validates `model` against `--served-model-name` and 404s on the client
/// keys (e.g. `Gamer/qwen3.6mtp`), so the router is the only place that knows
/// the mapping. Also drop empty `tools: []` arrays (headroom injects them and
/// vLLM rejects them with a 400). For multi-slot models, `slot` pins the request
/// to a fixed llama-server slot via `id_slot`.
///
/// Returns `(rewritten_body, pin_applied)`. `pin_applied` is true only when a
/// non-`None` `slot` was actually written into the body; a body that cannot be
/// parsed (or serialized) as a JSON object silently loses the pin, which the
/// caller logs so a dropped pin is observable rather than invisible.
fn rewrite_body_model(body: &[u8], canonical: &str, slot: Option<usize>) -> (Vec<u8>, bool) {
    if body.is_empty() {
        return (body.to_vec(), false);
    }
    match serde_json::from_slice::<Value>(body) {
        Ok(mut v) => {
            let mut pinned = false;
            if let Some(obj) = v.as_object_mut() {
                obj.insert(
                    "model".to_string(),
                    Value::String(canonical.to_string()),
                );
                if let Some(s) = slot {
                    obj.insert("id_slot".to_string(), Value::from(s as u64));
                    pinned = true;
                }
                if obj
                    .get("tools")
                    .map(|t| t.is_array() && t.as_array().map_or(false, |a| a.is_empty()))
                    .unwrap_or(false)
                {
                    obj.remove("tools");
                }
            }
            match serde_json::to_vec(&v) {
                Ok(out) => (out, pinned),
                Err(_) => (body.to_vec(), false),
            }
        }
        Err(_) => (body.to_vec(), false),
    }
}

/// Pin a session to a stable slot for multi-slot (`max_concurrent > 1`) models:
/// pick the least-loaded slot on first sight, then keep it. Returns None for
/// serial models or requests without a session id.
fn assign_slot(shared: &Shared, model: &ModelConfig, sid: &str) -> Option<usize> {
    let n = model.max_concurrent;
    if n <= 1 || sid.is_empty() {
        return None;
    }
    let mut m = shared.session_slots.lock().unwrap();
    if let Some(&(s, _)) = m.get(sid) {
        if s < n {
            m.insert(sid.to_string(), (s, Instant::now()));
            return Some(s);
        }
        // Stale index from a previously-loaded model: drop it and reassign.
        m.remove(sid);
    }
    // Load balancing must reflect *live* sessions only: a stale map (from a
    // previous backend) would otherwise skew every assignment. Prune anything
    // that has not been touched within the idle timeout.
    let cutoff = Instant::now() - Duration::from_secs(shared.config.idle_timeout_secs);
    m.retain(|_, (_, t)| *t > cutoff);
    let mut counts = vec![0usize; n];
    for &(v, _) in m.values() {
        if v < n {
            counts[v] += 1;
        }
    }
    let slot = (0..n).min_by_key(|&i| counts[i]).unwrap_or(0);
    m.insert(sid.to_string(), (slot, Instant::now()));
    Some(slot)
}

fn load_config() -> AppConfig {
    let config_path = env::var("LLM_MODELS_CONFIG")
        .unwrap_or_else(|_| "models.json".to_string());
    let data = fs::read_to_string(&config_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {}", config_path, e));
    serde_json::from_str(&data)
        .unwrap_or_else(|e| panic!("failed to parse {}: {}", config_path, e))
}

// ---------------------------------------------------------------------------
// Shared state
// ---------------------------------------------------------------------------

struct ActiveModel {
    key: String,
    /// Process id of the backend. Either spawned by this proxy, or adopted
    /// from a previous proxy instance on startup so restarts never kill warm
    /// sessions.
    pid: i32,
    port: u16,
    last_request: Instant,
}

struct SlotState {
    active: Option<ActiveModel>,
    in_flight: usize,
    loading: bool,
    target: Option<String>,
    last_error: Option<String>,
}

struct LoadRequest {
    key: Option<String>,
}

/// Session scheduler state for the serial (`llamacpp`, max_concurrent <= 1)
/// slot. Caps the number of warm sessions so their KV caches survive, and
/// gives a waiting outsider escalating 503 backoff until a spot frees.
struct SchedState {
    /// Sessions admitted to warm spots, front = most recently active.
    admitted: Vec<String>,
    /// Last-activity per admitted session; drives the lease eviction.
    last_active: HashMap<String, Instant>,
    /// Non-admitted sessions that collided, in arrival order (escalation rank).
    /// Cleared when a session is admitted; drives the Retry-After backoff.
    outsiders: Vec<String>,
    /// Sessions that must NEVER be 503'd again — anyone ever admitted (or
    /// already told to wait once). Sticky across evictions/admissions (cleared
    /// only on idle unload), so a returning previously-warm session is HELD on
    /// re-entry instead of bouncing a fresh 503 every time it collides. Only a
    /// session that has never been admitted gets one informational 503 on its
    /// first collision.
    seen: Vec<String>,
    /// Session id of the request currently executing in the serial slot. It is
    /// protected from eviction even if its lease lapses mid-stream.
    current: Option<String>,
}

impl Default for SchedState {
    fn default() -> Self {
        SchedState {
            admitted: Vec::new(),
            last_active: HashMap::new(),
            outsiders: Vec::new(),
            seen: Vec::new(),
            current: None,
        }
    }
}

/// Disk KV swap tracking for the serial (`-np 1`) llama-server slot.
///
/// The proxy serializes requests through one backend slot; a session switch
/// wipes the previous session's KV (a full re-prefill on the next return). To
/// preserve warm sessions, the proxy snapshots the slot state to disk
/// (`slot_save_path`) on eviction and restores it on re-admission.
///
/// Tracking is deliberately conservative: `owner` records which session's KV we
/// believe currently occupies the slot, and `empty` whether the slot is known
/// to hold nothing. A save only happens when the slot actually holds the
/// outgoing session's KV (owner is Some and differs from the incoming session);
/// a restore only happens when the incoming session has a snapshot AND the slot
/// is either empty or currently holding a different, saved session. An adopted
/// backend (proxy restart preserving warm KV) has `owner=None, empty=false`:
/// we do not know what is in the slot, so we never blindly restore over it.
struct SlotSwap {
    /// Session id whose KV currently occupies the serial slot (None = unknown).
    owner: Option<String>,
    /// True when the slot is known to be empty (fresh spawn, or after a kill).
    empty: bool,
}

impl Default for SlotSwap {
    fn default() -> Self {
        SlotSwap {
            owner: None,
            empty: true,
        }
    }
}

struct Shared {
    config: AppConfig,
    slot: Mutex<SlotState>,
    loader_req: Mutex<Option<LoadRequest>>,
    loader_cv: Condvar,
    // Signalled by the loader when a load finishes (success or failure) so a
    // request that is holding through the cold start wakes and can forward.
    loaded_cv: Condvar,
    // llamacpp-engine concurrency. Serial fallback (max_concurrent <= 1) uses a
    // mutex (exact v1 semantics); models with `-np N` opt in via `max_concurrent`
    // and draw from the permit counter so N sessions run simultaneously.
    llamacpp_lock: Mutex<()>,
    llamacpp_sem: Mutex<usize>,
    sched: Mutex<SchedState>,
    // Woken when scheduler state changes (admissions, evictions, stream
    // completions) so a held outsider re-checks for a free warm spot.
    sched_cv: Condvar,
    // Which session's KV currently occupies the serial llama-server slot
    // (`-np 1`, single slot). Drives disk save/restore on session switches.
    slot_swap: Mutex<SlotSwap>,
    /// Sessions whose KV has been loaded into the *current* llama-server process
    /// (so it may live in that process's RAM prompt cache). Cleared on
    /// spawn/kill/adopt. The proxy cannot query llama.cpp's prompt cache, so it
    /// tracks presence itself; the disk swap is skipped only for these sessions.
    ram_ready: Mutex<HashSet<String>>,
    /// Sessions where a skipped disk swap produced a full re-prefill
    /// (`cached_tokens == 0`). They always get the disk guarantee again until a
    /// later request shows a RAM hit.
    ram_miss: Mutex<HashSet<String>>,
    /// For multi-slot (`max_concurrent > 1`) models: stable session id -> (slot,
    /// last-touched) pinning. llama.cpp otherwise routes by longest-common-prefix,
    /// so sessions that share a long system prompt collapse onto ONE slot,
    /// overwrite each other and serialize. Pinning keeps each session in its own
    /// warm slot. Cleared on every backend teardown (the KV is gone with the
    /// process); a stale index is bounds-checked and dropped in `assign_slot`.
    session_slots: Mutex<HashMap<String, (usize, Instant)>>,
}

/// RAII guard that returns a llamacpp concurrency permit on drop. Held for the
/// whole request so a second session can run while the first is mid-stream.
struct LlamaPermit {
    shared: Arc<Shared>,
}
impl Drop for LlamaPermit {
    fn drop(&mut self) {
        *self.shared.llamacpp_sem.lock().unwrap() += 1;
    }
}

enum Decision {
    Serve(u16),
    Loading,
    Load,
}

// ---------------------------------------------------------------------------
// Process / lifecycle helpers
// ---------------------------------------------------------------------------

/// True if the process is still running. Reaps the child if it was ours and has
/// exited (prevents zombies); falls back to `kill(pid, 0)` for adopted
/// processes that are no longer our children after a proxy restart.
fn process_alive(pid: i32) -> bool {
    let mut status: i32 = 0;
    let r = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
    if r == pid {
        return false; // our child, reaped now that it exited
    }
    if r == 0 {
        return true; // our child, still running
    }
    if r == -1 {
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ECHILD) {
            // not our child (adopted across a proxy restart)
            return unsafe { libc::kill(pid, 0) } == 0;
        }
        return false; // ESRCH or unexpected error
    }
    true
}

/// SIGTERM then SIGKILL the whole process group, then reap. vLLM uses
/// multiprocessing workers; killing only the parent would orphan workers that
/// hold the CUDA context and leave VRAM reserved. The backend is spawned with
/// `process_group(0)` so it is its own group leader (pgid == pid).
fn kill_process_group(pid: i32) {
    eprintln!("model-scheduler: SIGTERM process group -{}", pid);
    unsafe {
        libc::kill(-pid, libc::SIGTERM);
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if !process_alive(pid) {
            return;
        }
        if Instant::now() > deadline {
            eprintln!(
                "model-scheduler: SIGTERM ignored, SIGKILL process group -{}",
                pid
            );
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
            let mut status: i32 = 0;
            let _ = unsafe { libc::waitpid(pid, &mut status, 0) };
            return;
        }
        thread::sleep(Duration::from_millis(200));
    }
}

/// Find the pid of the LISTEN socket on a TCP port via `ss`.
fn find_pid_on_port(port: u16) -> Option<i32> {
    let out = Command::new("ss").arg("-tlnp").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    let needle = format!(":{}", port);
    for line in text.lines() {
        if line.contains(&needle) && line.contains("pid=") {
            // e.g. users:(("llama-server",pid=129593,fd=37))
            if let Some(start) = line.find("pid=") {
                let num: String = line[start + 4..]
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                if let Ok(pid) = num.parse::<i32>() {
                    return Some(pid);
                }
            }
        }
    }
    None
}

/// Adopt healthy backends left over from a previous proxy instance (or crash)
/// so a proxy restart never kills warm sessions; kill stale processes bound to
/// configured model ports so a dead backend doesn't block the port.
fn reconcile_backends(shared: &Shared) {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(2))
        .timeout(Duration::from_secs(2))
        .build();
    for (key, model) in &shared.config.models {
        let health_url = format!("http://127.0.0.1:{}/health", model.port);
        if agent.get(&health_url).call().is_ok() {
            if let Some(pid) = find_pid_on_port(model.port) {
                let mut s = shared.slot.lock().unwrap();
                if s.active.is_none() {
                    eprintln!(
                        "reconcile: adopting {} on :{} (pid {}) — sessions preserved",
                        key, model.port, pid
                    );
                    s.active = Some(ActiveModel {
                        key: key.clone(),
                        pid,
                        port: model.port,
                        last_request: Instant::now(),
                    });
                    // Adopted backend: a warm session's KV may still be in the
                    // slot, but we don't know which. Mark it unknown (not empty)
                    // so the swap logic never blindly restores over it.
                    *shared.slot_swap.lock().unwrap() = SlotSwap {
                        owner: None,
                        empty: false,
                    };
                    // Adopted backend: we don't know which sessions its RAM
                    // prompt cache still holds, so require a disk restore until
                    // each session has been served once under this process.
                    shared.ram_ready.lock().unwrap().clear();
                }
            }
            continue;
        }
        // Not healthy: free the port so a future spawn can bind it.
        let _ = Command::new("fuser")
            .args(["-k", &format!("{}/tcp", model.port)])
            .status();
    }
    thread::sleep(Duration::from_millis(300));
}

fn spawn_model(shared: &Shared, model: &ModelConfig) -> Result<Child, String> {
    let _ = Command::new("fuser")
        .args(["-k", &format!("{}/tcp", model.port)])
        .status();
    thread::sleep(Duration::from_millis(500));

    let mut cmd;
    if model.engine == "vllm" {
        if model.serve.is_empty() {
            return Err(format!(
                "model '{}': engine vllm requires a 'serve' command vector",
                model.name
            ));
        }
        cmd = Command::new(&model.serve[0]);
        cmd.args(&model.serve[1..]);
        // Single-GPU box: run vLLM in one process so the process-group kill is
        // reliable (workers otherwise outlive the parent on SIGKILL).
        cmd.env("VLLM_ENABLE_V1_MULTIPROCESSING", "0");
        // vLLM subprocesses need the venv bin on PATH (flashinfer/torch JIT
        // look up `ninja`), and must NOT inherit CUDA_HOME (flashinfer's JIT
        // uses the system nvcc 12.0, which is the consistent nvcc/ptxas pair).
        let venv_bin = Path::new(&model.serve[0])
            .parent()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default();
        if !venv_bin.is_empty() {
            let old_path = env::var("PATH").unwrap_or_default();
            cmd.env("PATH", format!("{}:/usr/bin:/usr/local/bin:{}", venv_bin, old_path));
        }
        cmd.env_remove("CUDA_HOME");
    } else {
        if model.model_path.is_empty() {
            return Err(format!(
                "model '{}': engine llamacpp requires 'model_path'",
                model.name
            ));
        }
        let bin = match model.llama_server_bin.clone() {
            Some(b) if !b.is_empty() => b,
            _ if !shared.config.llama_server_bin.is_empty() => shared.config.llama_server_bin.clone(),
            _ => "llama-server".to_string(),
        };
        cmd = Command::new(bin);
        cmd.arg("-m").arg(&model.model_path);
        cmd.arg("--n-gpu-layers").arg(&model.n_gpu_layers);
        if let Some(ctx) = model.ctx_size {
            cmd.arg("--ctx-size").arg(ctx.to_string());
        }
        cmd.arg("--port").arg(model.port.to_string());
        cmd.arg("--host").arg("0.0.0.0");
        cmd.arg("--alias").arg(&model.name);
        for f in &model.extra_flags {
            cmd.arg(f);
        }
    }

    // Spawn as a process-group leader so the whole tree can be killed.
    cmd.process_group(0);

    if let Some(log_path) = &model.log_path {
        let f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_path)
            .map_err(|e| format!("cannot open {}: {}", log_path, e))?;
        cmd.stdout(
            f.try_clone()
                .map_err(|e| format!("stdout dup: {}", e))?,
        );
        cmd.stderr(f);
    } else {
        cmd.stdout(Stdio::null());
        cmd.stderr(Stdio::null());
    }

    cmd.spawn()
        .map_err(|e| format!("failed to start '{}' ({}): {}", model.name, model.engine, e))
}

fn wait_healthy(model: &ModelConfig, child: &mut Child, port: u16) -> Result<(), String> {
    let start = Instant::now();
    let timeout = Duration::from_millis(model.wait_ms);
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(2))
        .timeout(Duration::from_secs(2))
        .build();
    let health_url = format!("http://127.0.0.1:{}/health", port);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return Err(format!(
                    "{} exited unexpectedly (status {}). Log: {}",
                    model.name,
                    status,
                    model.log_path.as_deref().unwrap_or("(none)")
                ));
            }
            Ok(None) => {}
            Err(e) => return Err(format!("failed to check {}: {}", model.name, e)),
        }
        if start.elapsed() > timeout {
            let tail = read_log_tail(model);
            let tail = match tail {
                Some(t) => format!("\n--- log tail ---\n{}", t),
                None => String::new(),
            };
            return Err(format!(
                "Model '{}' failed to become healthy within {}s.{}",
                model.name,
                timeout.as_secs(),
                tail
            ));
        }
        match agent.get(&health_url).call() {
            Ok(_) => {
                eprintln!(
                    "model-scheduler: {} healthy on :{} in {}s",
                    model.name,
                    port,
                    start.elapsed().as_secs()
                );
                return Ok(());
            }
            Err(_) => thread::sleep(Duration::from_millis(500)),
        }
    }
}

fn read_log_tail(model: &ModelConfig) -> Option<String> {
    let path = model.log_path.as_ref()?;
    let data = fs::read_to_string(path).ok()?;
    let v: Vec<&str> = data.lines().collect();
    let n = v.len();
    let take = if n > 20 { n - 20 } else { 0 };
    Some(v[take..].join("\n"))
}

fn decr_in_flight(shared: &Shared, key: &str) {
    let mut s = shared.slot.lock().unwrap();
    s.in_flight = s.in_flight.saturating_sub(1);
    if let Some(a) = s.active.as_mut() {
        if a.key == key {
            a.last_request = Instant::now();
        }
    }
}

/// Wait for the requested model to become healthy, holding the connection up
/// to `cap`. On success the in-flight refcount is already incremented (atomic
/// with the liveness check) and the port is returned. `Err(Some(e))` = load
/// failed; `Err(None)` = still loading past the cap (caller returns 503).
fn wait_loaded(shared: &Shared, key: &str, port: u16, cap: Duration) -> Result<u16, Option<String>> {
    let start = Instant::now();
    let mut s = shared.slot.lock().unwrap();
    loop {
        if !s.loading {
            let matches = match s.active.as_ref() {
                Some(a) => (a.key == key || a.port == port) && process_alive(a.pid),
                None => false,
            };
            if matches {
                s.in_flight += 1;
                if let Some(a) = s.active.as_mut() {
                    a.last_request = Instant::now();
                }
                return Ok(port);
            }
            if s.active.is_none() {
                if let Some(e) = &s.last_error {
                    return Err(Some(e.clone()));
                }
            }
        }
        if start.elapsed() > cap {
            return Err(None);
        }
        let (guard, _) = shared
            .loaded_cv
            .wait_timeout(s, Duration::from_millis(250))
            .unwrap();
        s = guard;
    }
}

// ---------------------------------------------------------------------------
// Loader thread: drain → kill → spawn → health-wait, never holding a client
// connection. Request threads return 503 + Retry-After while this runs.
// ---------------------------------------------------------------------------

fn loader_main(shared: Arc<Shared>) {
    loop {
        let key = {
            let mut q = shared.loader_req.lock().unwrap();
            loop {
                if let Some(r) = q.take() {
                    break r.key;
                }
                q = shared.loader_cv.wait(q).unwrap();
            }
        };
        let Some(key) = key else { continue };
        let Some(model) = shared.config.models.get(&key).cloned() else {
            eprintln!("loader: unknown model key '{}'", key);
            continue;
        };
        // A stale/duplicate load request: the model may already be running.
        {
            let s = shared.slot.lock().unwrap();
            let same = match s.active.as_ref() {
                Some(a) => a.key == key || a.port == model.port,
                None => false,
            };
            let alive = same
                && s.active
                    .as_ref()
                    .map(|a| process_alive(a.pid))
                    .unwrap_or(false);
            if alive {
                eprintln!("loader: {} already running, skipping stale load", key);
                continue;
            }
        }
        eprintln!("loader: switching to {} (engine {})...", model.name, model.engine);

        {
            let mut s = shared.slot.lock().unwrap();
            s.loading = true;
            s.target = Some(key.clone());
            s.last_error = None;
        }

        // Drain in-flight work up to the deadline, then kill regardless.
        let drain_ms = Duration::from_millis(model.drain_ms);
        let drain_start = Instant::now();
        loop {
            {
                let s = shared.slot.lock().unwrap();
                if s.active.is_none() || s.in_flight == 0 {
                    break;
                }
            }
            if drain_start.elapsed() > drain_ms {
                let inflight = shared.slot.lock().unwrap().in_flight;
                eprintln!(
                    "loader: drain deadline ({}s) hit with {} in-flight, killing anyway",
                    drain_ms.as_secs(),
                    inflight
                );
                break;
            }
            thread::sleep(Duration::from_millis(200));
        }

        {
            let mut s = shared.slot.lock().unwrap();
            if let Some(a) = s.active.take() {
                eprintln!("loader: killing {} (pid {})", a.key, a.pid);
                kill_process_group(a.pid);
            }
        }
        // The KV cache dies with the process: drop per-session slot pins so a
        // returning session is not pinned to an index now holding another
        // session's (restored) KV. llama.cpp's token-verified LCP routing
        // re-establishes reuse on reload.
        shared.session_slots.lock().unwrap().clear();
        let _ = Command::new("nvidia-smi")
            .args(["--query-gpu=memory.used", "--format=csv,noheader"])
            .output();

        let spawn_start = Instant::now();
        match spawn_model(&shared, &model).and_then(|mut child| {
            let port = model.port;
            wait_healthy(&model, &mut child, port)?;
            Ok((child.id() as i32, port))
        }) {
            Ok((pid, port)) => {
                // Multi-slot models: bring back the persisted per-slot snapshots
                // BEFORE marking the backend ready, so no request can race the
                // restore and take a full re-prefill.
                if model.max_concurrent > 1 {
                    restore_all_slots(&model, port, &key);
                }
                let mut s = shared.slot.lock().unwrap();
                s.active = Some(ActiveModel {
                    key: key.clone(),
                    pid,
                    port,
                    last_request: Instant::now(),
                });
                s.loading = false;
                s.target = None;
                drop(s);
                // Fresh llama-server: its slot is empty.
                *shared.slot_swap.lock().unwrap() = SlotSwap::default();
                shared.ram_ready.lock().unwrap().clear();
                shared.loaded_cv.notify_all();
                eprintln!(
                    "loader: {} ready on :{} (spawn {}s)",
                    model.name,
                    port,
                    spawn_start.elapsed().as_secs()
                );
            }
            Err(e) => {
                let mut s = shared.slot.lock().unwrap();
                s.last_error = Some(e.clone());
                s.loading = false;
                s.target = None;
                drop(s);
                shared.loaded_cv.notify_all();
                eprintln!("loader: FAILED to start {}: {}", model.name, e);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Idle thread: kill after idle_timeout_secs, deferring while in-flight so a
// long streaming generation is never SIGTERM'd mid-stream.
// ---------------------------------------------------------------------------

fn idle_main(shared: Arc<Shared>) {
    let idle_timeout = Duration::from_secs(shared.config.idle_timeout_secs);
    let mut prune_counter = 0u32;
    loop {
        thread::sleep(Duration::from_secs(30));
        // Prune slot snapshots roughly every 2 hours (240 × 30s ticks).
        prune_counter += 1;
        if prune_counter % 240 == 0 {
            prune_slots(&shared);
        }
        let mut s = shared.slot.lock().unwrap();
        if s.loading {
            continue;
        }
        let stale = match &s.active {
            Some(a) => a.last_request.elapsed() > idle_timeout && s.in_flight == 0,
            None => false,
        };
        if stale {
            if let Some(a) = s.active.take() {
                eprintln!(
                    "model-scheduler: {} idle >{}s, stopping to free VRAM (pid {})",
                    a.key,
                    idle_timeout.as_secs(),
                    a.pid
                );
                // Snapshot the current slot occupant before the KV dies, so a
                // later reload can restore the session from disk.
                if let Some(model) = shared.config.models.get(&a.key) {
                    if model.max_concurrent > 1 {
                        save_all_slots(model, a.port, &a.key);
                    } else {
                        save_current_slot(&shared, model, a.port);
                    }
                }
                kill_process_group(a.pid);
                let _ = Command::new("nvidia-smi")
                    .args(["--query-gpu=memory.used", "--format=csv,noheader"])
                    .output();
            }
            // The KV cache is gone with the process: clear warm-session state so
            // the next cold start is open to anyone.
            drop(s);
            let mut sc = shared.sched.lock().unwrap();
            sc.admitted.clear();
            sc.last_active.clear();
            sc.outsiders.clear();
            sc.seen.clear();
            sc.current = None;
            drop(sc);
            // Next load spawns an empty slot.
            *shared.slot_swap.lock().unwrap() = SlotSwap::default();
            shared.ram_ready.lock().unwrap().clear();
            // The KV is gone with the process: pins are meaningless, and
            // `restore_all_slots` reloads per-slot files by index, so a stale
            // pin could point a session at another session's restored KV.
            shared.session_slots.lock().unwrap().clear();
        }
    }
}

// ---------------------------------------------------------------------------
// Session scheduler: cap the number of warm sessions so their KV caches survive,
// and give waiting outsiders escalating 503 backoff.
// ---------------------------------------------------------------------------

const NEWCOMER_WAIT_STEP_SECS: u64 = 30;
const NEWCOMER_WAIT_CAP_SECS: u64 = 120;

/// Admission decision for the serial (`llamacpp`, max_concurrent <= 1) slot.
///
/// Returns `(admit, retry_secs)`: `admit=true` means the session may run (it is
/// in the admitted set or just joined it); `admit=false` means 503 with the
/// given Retry-After. Retry-After escalates with the outsider's arrival rank:
/// 1st outsider ~30s, 2nd ~60s, 3rd+ ~120s (cap). Sessions beyond the cap poll
/// with this backoff until an admitted session goes quiet past the lease.
fn sched_admit(
    sched: &mut SchedState,
    sid: &str,
    max_sessions: usize,
    lease: Duration,
) -> (bool, u64) {
    let now = Instant::now();

    if let Some(pos) = sched.admitted.iter().position(|s| s == sid) {
        sched.admitted.remove(pos);
        sched.admitted.insert(0, sid.to_string());
        sched.last_active.insert(sid.to_string(), now);
        sched.outsiders.retain(|s| s != sid);
        mark_seen(sched, sid);
        return (true, 0);
    }

    if sched.admitted.len() < max_sessions {
        sched.admitted.insert(0, sid.to_string());
        sched.last_active.insert(sid.to_string(), now);
        sched.outsiders.retain(|s| s != sid);
        mark_seen(sched, sid);
        return (true, 0);
    }

    // Full: evict the least-recently-active admitted session whose lease has
    // lapsed and which is not currently streaming. The current session is
    // protected even if its lease lapses mid-stream.
    let current = sched.current.as_deref();
    if let Some(pos) = sched.admitted.iter().rposition(|s| {
        Some(s.as_str()) != current
            && sched
                .last_active
                .get(s)
                .map_or(true, |t| now.saturating_duration_since(*t) >= lease)
    }) {
        let evicted = sched.admitted.remove(pos);
        sched.last_active.remove(&evicted);
        sched.admitted.insert(0, sid.to_string());
        sched.last_active.insert(sid.to_string(), now);
        sched.outsiders.retain(|s| s != sid);
        mark_seen(sched, sid);
        eprintln!(
            "  sched: evicted '{}' (idle past lease), admitted '{}'",
            evicted, sid
        );
        return (true, 0);
    }

    // Deny: register the outsider, escalate Retry-After by arrival rank.
    let rank = match sched.outsiders.iter().position(|s| s == sid) {
        Some(pos) => pos + 1,
        None => {
            sched.outsiders.push(sid.to_string());
            sched.outsiders.len()
        }
    };
    mark_seen(sched, sid);
    let retry = (rank as u64 * NEWCOMER_WAIT_STEP_SECS).min(NEWCOMER_WAIT_CAP_SECS);
    (false, retry)
}

/// Remember a session must never be 503'd again: anyone ever admitted to a warm
/// spot (or already told to wait once) is sticky here until idle unload, so a
/// returning evicted session is HELD instead of bouncing a fresh first-collision
/// 503 every time it collides.
fn mark_seen(sched: &mut SchedState, sid: &str) {
    if !sched.seen.iter().any(|s| s == sid) {
        sched.seen.push(sid.to_string());
    }
}

/// Called when an admitted session's request completes: clears the current
/// marker and renews its lease so a long generation doesn't cost the warm spot.
fn renew_session(shared: &Shared, sid: &str) {
    let mut sc = shared.sched.lock().unwrap();
    if sc.current.as_deref() == Some(sid) {
        sc.current = None;
    }
    sc.last_active.insert(sid.to_string(), Instant::now());
    // A stream completed: wake any held outsider so it can re-check for a slot.
    shared.sched_cv.notify_all();
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

/// Sanitize a session id into a safe filename stem (no path separators).
fn slot_stem(sid: &str) -> String {
    let mut out = String::with_capacity(sid.len());
    for c in sid.chars() {
        if c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.' {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    if out.len() > 120 {
        out.truncate(120);
    }
    out
}

/// True if this session has a disk KV snapshot under the model's
/// `slot_save_path`. Survives idle unload / proxy restart clearing the
/// scheduler's in-RAM `seen` set, so a returning previously-warm session is
/// still recognized as warm and never 503'd.
fn session_has_disk_state(model: &ModelConfig, sid: &str) -> bool {
    let Some(dir) = &model.slot_save_path else {
        return false;
    };
    Path::new(dir).join(format!("{}.bin", slot_stem(sid))).exists()
}

/// `--cache-ram <MiB>` parsed from a model's llama-server flags, or None when
/// the RAM prompt cache is disabled/absent (then the disk swap is always used).
fn cache_ram_mib(model: &ModelConfig) -> Option<u64> {
    let flags = &model.extra_flags;
    for (i, f) in flags.iter().enumerate() {
        let val = if f == "--cache-ram" {
            flags.get(i + 1).and_then(|v| v.parse::<u64>().ok())
        } else {
            f.strip_prefix("--cache-ram=").and_then(|v| v.parse::<u64>().ok())
        };
        if let Some(n) = val {
            return if n == 0 { None } else { Some(n) };
        }
    }
    None
}

/// Bytes a session's KV occupies under the model's `slot_save_path`:
/// `<stem>.bin` plus its `<stem>.bin.ckpt` checkpoint sidecar. The proxy-side
/// estimate of the RAM prompt-cache entry the session needs to stay warm.
fn snapshot_bytes(model: &ModelConfig, sid: &str) -> u64 {
    let Some(dir) = &model.slot_save_path else {
        return 0;
    };
    let base = Path::new(dir);
    let stem = slot_stem(sid);
    let bin = base.join(format!("{}.bin", stem));
    let ckpt = base.join(format!("{}.bin.ckpt", stem));
    bin.metadata().map(|m| m.len()).unwrap_or(0)
        + ckpt.metadata().map(|m| m.len()).unwrap_or(0)
}

/// Fraction of `--cache-ram` the admitted rotation may occupy before we stop
/// trusting the RAM prompt cache and fall back to the disk swap. Snapshot sizes
/// understate the live entry (the MTP draft state rides along), so keep margin.
const RAM_SWAP_MARGIN_PCT: u64 = 70;

/// True when the sessions we want the RAM prompt cache to keep warm — the
/// current slot owner and every admitted session — fit `--cache-ram` with
/// headroom, making the disk save/restore redundant for the switch.
///
/// This is an estimate: the proxy cannot query llama.cpp's prompt cache, and
/// llama.cpp can still skip a cached entry (its `f_keep < 0.25` gate) and
/// re-prefill. `cached_tokens` on the response is the health check for that.
fn ram_holds_warm_set(shared: &Shared, model: &ModelConfig) -> bool {
    let Some(budget_mib) = cache_ram_mib(model) else {
        return false;
    };
    let mut ids: Vec<String> = Vec::new();
    {
        let sc = shared.sched.lock().unwrap();
        ids.extend(sc.admitted.iter().cloned());
    }
    if let Some(o) = shared.slot_swap.lock().unwrap().owner.clone() {
        ids.push(o);
    }
    ids.sort();
    ids.dedup();

    let total: u64 = ids.iter().map(|s| snapshot_bytes(model, s)).sum();
    let limit = budget_mib.saturating_mul(1024 * 1024) / 100 * RAM_SWAP_MARGIN_PCT;
    total > 0 && total <= limit
}

/// POST /slots/0?action=save|restore to the llama-server backend. Runs while the
/// proxy holds the serial lock, so the backend slot is idle (previous stream
/// completed). Returns true on a 2xx.
fn slot_save_restore(port: u16, action: &str, filename: &str) -> bool {
    slot_save_restore_id(port, 0, action, filename)
}

/// Like [`slot_save_restore`] but targets a specific llama-server slot id.
fn slot_save_restore_id(port: u16, slot_id: usize, action: &str, filename: &str) -> bool {
    let url = format!("http://127.0.0.1:{}/slots/{}?action={}", port, slot_id, action);
    let body = json!({ "filename": filename }).to_string();
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(5))
        .timeout(Duration::from_secs(30))
        .build();
    match agent.post(&url).send_string(&body) {
        Ok(resp) => {
            let ok = resp.status() >= 200 && resp.status() < 300;
            eprintln!(
                "  slot{}: '{}' -> HTTP {}",
                action, filename, resp.status()
            );
            ok
        }
        Err(e) => {
            eprintln!("  slot{}: '{}' failed: {}", action, filename, e);
            false
        }
    }
}

/// Persist every slot of a multi-slot (`max_concurrent > 1`) model to
/// `<slot_save_path>/<model>_slot<N>.bin`. Called before an idle unload so the
/// whole resident rotation survives the process being killed (freeing VRAM and
/// RAM), and can be restored on the next load. Best-effort; empty slots save 0
/// tokens. Uses per-slot (not per-session) names because llama.cpp routes a
/// returning session to a slot by longest-common-prefix.
fn save_all_slots(model: &ModelConfig, port: u16, key: &str) {
    let Some(dir) = &model.slot_save_path else {
        return;
    };
    if !Path::new(dir).is_dir() {
        return;
    }
    for slot_id in 0..model.max_concurrent.max(1) {
        let fname = format!("{}_slot{}.bin", slot_stem(key), slot_id);
        slot_save_restore_id(port, slot_id, "save", &fname);
    }
}

/// Restore persisted per-slot snapshots into their slots after a cold load.
fn restore_all_slots(model: &ModelConfig, port: u16, key: &str) {
    let Some(dir) = &model.slot_save_path else {
        return;
    };
    for slot_id in 0..model.max_concurrent.max(1) {
        let fname = format!("{}_slot{}.bin", slot_stem(key), slot_id);
        if !Path::new(dir).join(&fname).exists() {
            continue;
        }
        slot_save_restore_id(port, slot_id, "restore", &fname);
    }
}

/// On a serial-lock session switch, persist the outgoing session's KV to disk
/// and restore the incoming session's — UNLESS the whole warm rotation fits the
/// RAM prompt cache, in which case the disk round-trip is skipped and llama.cpp
/// serves the switch from RAM. Returns true when the disk swap was skipped.
/// No-op (returns false) unless the model has `slot_save_path` configured.
fn maybe_swap_slot(shared: &Shared, model: &ModelConfig, sid: &str, port: u16) -> bool {
    let Some(dir) = &model.slot_save_path else {
        return false;
    };
    if model.engine != "llamacpp" || model.max_concurrent > 1 {
        return false;
    }

    let stem = slot_stem(sid);
    let snapshot = Path::new(dir).join(format!("{}.bin", stem));

    // Claim the slot for this session and read who previously owned it.
    let (prev, slot_empty) = {
        let mut sw = shared.slot_swap.lock().unwrap();
        let p = sw.owner.clone();
        let e = sw.empty;
        sw.owner = Some(sid.to_string());
        sw.empty = false;
        (p, e)
    };

    // RAM-warm switch: skip the disk round-trip when the incoming session and
    // the outgoing one have both been served under this backend (so their KV may
    // be in its RAM prompt cache) and the whole admitted rotation fits
    // `--cache-ram`. `slot_empty` is true right after a spawn, when the RAM
    // cache is empty and a disk restore is still required. A session that
    // already missed on a skip (`ram_miss`) always gets the disk guarantee.
    let ready = {
        let r = shared.ram_ready.lock().unwrap();
        r.contains(sid) && prev.as_deref().map(|p| r.contains(p)).unwrap_or(false)
    };
    let disowned = shared.ram_miss.lock().unwrap().contains(sid);
    if !slot_empty && ready && !disowned && ram_holds_warm_set(shared, model) {
        eprintln!(
            "  slotswap: '{}' — RAM-warm, skipping disk (warm set fits --cache-ram)",
            sid
        );
        shared.ram_ready.lock().unwrap().insert(sid.to_string());
        return true;
    }

    // The slot currently holds `prev`'s KV (a different session): snapshot it
    // before restoring `sid` overwrites the slot. `had_prev` only counts a
    // *different* session — consecutive requests of the same session must not
    // self-restore, since a restore clears the slot's in-RAM context
    // checkpoints (forcing a full re-prefill on hybrid-recurrent models).
    let had_prev = prev.as_deref().is_some_and(|p| p != sid);
    if let Some(ref prev) = prev {
        if prev != sid {
            slot_save_restore(port, "save", &format!("{}.bin", slot_stem(prev)));
        }
    }

    // Restore `sid`'s state if we have a snapshot for it and the slot is empty
    // (fresh spawn / post-kill) or was just saved (a different session was in
    // the slot). Never restore over an unknown/adopted slot.
    if snapshot.exists() && (slot_empty || had_prev) {
        slot_save_restore(port, "restore", &format!("{}.bin", stem));
    }

    // KV is now loaded into this backend: it may be served from RAM next time.
    shared.ram_ready.lock().unwrap().insert(sid.to_string());
    false
}

/// Snapshot the current slot occupant's KV before the backend is killed (idle
/// unload or model switch), so a later reload can restore the session from
/// disk. No-op unless the model has `slot_save_path` and a known owner.
fn save_current_slot(shared: &Shared, model: &ModelConfig, port: u16) {
    let Some(dir) = &model.slot_save_path else {
        return;
    };
    let owner = shared.slot_swap.lock().unwrap().owner.clone();
    let Some(owner) = owner else {
        return;
    };
    if !Path::new(dir).is_dir() {
        return;
    }
    slot_save_restore(port, "save", &format!("{}.bin", slot_stem(&owner)));
}

/// Prune the disk slot-save directory: drop snapshots older than
/// `slot_retention_secs`, then evict oldest snapshots while the total exceeds
/// `slot_max_bytes`. Runs periodically from the idle thread so `slots/` stays
/// bounded without any manual cleanup.
fn prune_slots(shared: &Shared) {
    let retention = Duration::from_secs(shared.config.slot_retention_secs);
    let max_bytes = shared.config.slot_max_bytes;

    let mut dirs: Vec<&str> = Vec::new();
    for m in shared.config.models.values() {
        if let Some(d) = &m.slot_save_path {
            if !dirs.iter().any(|x| *x == d.as_str()) {
                dirs.push(d.as_str());
            }
        }
    }

    let mut freed = 0u64;
    for &dir in &dirs {
        let Ok(entries) = fs::read_dir(dir) else {
            continue;
        };

        // 1) Age-based. A snapshot is `<stem>.bin` plus its optional
        //    `<stem>.bin.ckpt` sidecar (context checkpoints): count and remove
        //    them as ONE unit. A sidecar with no `.bin` can never be restored,
        //    so drop it too. Matching on extension == "bin" alone silently
        //    excluded every `.bin.ckpt` (extension "ckpt") from pruning, which
        //    is how the directory grew past the cap without bound.
        for entry in entries.flatten() {
            let path = entry.path();
            let name = match path.file_name().and_then(|n| n.to_str()) {
                Some(n) => n.to_string(),
                None => continue,
            };
            if !name.ends_with(".bin") && !name.ends_with(".bin.ckpt") {
                continue;
            }
            let Ok(meta) = entry.metadata() else { continue };
            if !meta.is_file() {
                continue;
            }
            let Ok(modified) = meta.modified() else { continue };
            let Ok(age) = SystemTime::now().duration_since(modified) else { continue };

            if let Some(bin_name) = name.strip_suffix(".ckpt") {
                // Orphaned sidecar: only drop once it is not an in-flight write.
                let bin = path.with_file_name(bin_name);
                if !bin.exists() && age > Duration::from_secs(3600) {
                    let size = meta.len();
                    if fs::remove_file(&path).is_ok() {
                        eprintln!("  slotsprune: removed orphan sidecar {} ({:.1} MiB)", path.display(), size as f64 / 1048576.0);
                        freed += size;
                    }
                }
            } else if age > retention {
                // `.bin`: remove it together with its sidecar.
                let sidecar = path.with_extension("bin.ckpt");
                let csize = sidecar.metadata().map(|m| m.len()).unwrap_or(0);
                let mut removed = fs::remove_file(&path).is_ok();
                if sidecar.exists() && fs::remove_file(&sidecar).is_ok() {
                    removed = true;
                }
                if removed {
                    let size = meta.len() + csize;
                    eprintln!("  slotsprune: removed {} (+sidecar, {:.1} MiB total, age {:.0}d)", path.display(), size as f64 / 1048576.0, age.as_secs() as f64 / 86400.0);
                    freed += size;
                }
            }
        }
    }

    // 2) Size-based: evict oldest first while the directory is over the cap.
    for &dir in &dirs {
        loop {
            // Count `.bin` AND `.bin.ckpt`: the cap must reflect real disk use.
            let total: u64 = fs::read_dir(dir)
                .map(|rd| {
                    rd.flatten()
                        .filter(|e| {
                            let n = e.file_name().to_string_lossy().to_string();
                            n.ends_with(".bin") || n.ends_with(".bin.ckpt")
                        })
                        .filter_map(|e| e.metadata().ok())
                        .map(|m| m.len())
                        .sum()
                })
                .unwrap_or(0);
            if total <= max_bytes {
                break;
            }
            let oldest = fs::read_dir(dir)
                .map(|rd| {
                    rd.flatten()
                        .filter(|e| e.file_name().to_string_lossy().ends_with(".bin"))
                        .filter_map(|e| e.metadata().ok().map(|m| (m.modified().ok(), m.len(), e.path())))
                        .min_by_key(|(mtime, _, _)| *mtime)
                })
                .ok()
                .flatten();
            let Some((_, size, path)) = oldest else {
                break;
            };
            let sidecar = path.with_extension("bin.ckpt");
            let csize = sidecar.metadata().map(|m| m.len()).unwrap_or(0);
            let mut removed = fs::remove_file(&path).is_ok();
            if sidecar.exists() && fs::remove_file(&sidecar).is_ok() {
                removed = true;
            }
            if removed {
                let total_size = size + csize;
                eprintln!("  slotsprune: evicted {} (+sidecar, {:.1} MiB total, over cap)", path.display(), total_size as f64 / 1048576.0);
                freed += total_size;
            } else {
                break;
            }
        }
    }

    if freed > 0 {
        eprintln!("  slotsprune: freed {:.1} MiB total", freed as f64 / 1048576.0);
    }
}

fn method_str(m: &Method) -> &'static str {
    match m {
        Method::Get => "GET",
        Method::Head => "HEAD",
        Method::Post => "POST",
        Method::Put => "PUT",
        Method::Delete => "DELETE",
        Method::Patch => "PATCH",
        _ => "GET",
    }
}

/// Emit an error in the OpenAI-style JSON envelope so clients (opencode /
/// @ai-sdk) surface a consistent structured error instead of raw plain text:
/// `{"error": {"type": ..., "message": ..., "retryable": ...}}`. A `retry_secs`
/// sets the `Retry-After` header (and marks the error retryable).
fn respond_error(
    request: tiny_http::Request,
    status: u16,
    etype: &str,
    message: &str,
    retry_secs: Option<u64>,
) {
    let body = json!({
        "error": {
            "type": etype,
            "message": message,
            "retryable": retry_secs.is_some(),
        }
    })
    .to_string();
    let mut resp = Response::from_string(body).with_status_code(StatusCode(status));
    if let Ok(h) = Header::from_bytes("Content-Type", "application/json") {
        resp = resp.with_header(h);
    }
    if let Some(r) = retry_secs {
        if let Ok(h) = Header::from_bytes("Retry-After", r.to_string().as_str()) {
            resp = resp.with_header(h);
        }
    }
    let _ = request.respond(resp);
}

fn respond_503(request: tiny_http::Request, body: String, retry_secs: u64) {
    respond_error(request, 503, "service_unavailable", &body, Some(retry_secs));
}

/// Reader wrapper that runs a callback once the stream is exhausted (or
/// dropped), used to release the per-model in-flight refcount exactly when the
/// client has received the whole stream.
struct TrackingReader<R> {
    inner: Option<R>,
    on_eof: Option<Box<dyn FnOnce() + Send>>,
}

impl<R: Read> TrackingReader<R> {
    fn new(inner: R, on_eof: Box<dyn FnOnce() + Send>) -> Self {
        TrackingReader {
            inner: Some(inner),
            on_eof: Some(on_eof),
        }
    }
}

impl<R> TrackingReader<R> {
    fn finish(&mut self) {
        if let Some(f) = self.on_eof.take() {
            f();
        }
    }
}

impl<R: Read> Read for TrackingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self
            .inner
            .as_mut()
            .expect("read after eof")
            .read(buf)?;
        if n == 0 {
            self.finish();
        }
        Ok(n)
    }
}

impl<R> Drop for TrackingReader<R> {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Pass-through reader that watches the backend body for llama.cpp's reported
/// cache hit count (`"cached_tokens":N`, OpenAI `usage.prompt_tokens_details`)
/// and invokes `on_hit` once with the value. Read-only: bytes are forwarded
/// unchanged. Used to verify that a skipped disk swap really hit the RAM cache.
struct CacheHitReader<R> {
    inner: R,
    tail: Vec<u8>,
    on_hit: Option<Box<dyn FnOnce(u64) + Send>>,
}

impl<R: Read> CacheHitReader<R> {
    fn new(inner: R, on_hit: Box<dyn FnOnce(u64) + Send>) -> Self {
        CacheHitReader {
            inner,
            tail: Vec::new(),
            on_hit: Some(on_hit),
        }
    }
}

impl<R: Read> Read for CacheHitReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n == 0 || self.on_hit.is_none() {
            return Ok(n);
        }
        self.tail.extend_from_slice(&buf[..n]);

        const NEEDLE: &[u8] = b"\"cached_tokens\":";
        // Only the newly appended bytes (plus a generous overlap for a needle
        // split across reads) can hold a fresh occurrence: rescanning the whole
        // window on every read would be O(stream^2).
        let start = self.tail.len().saturating_sub(n + NEEDLE.len() + 24);
        if let Some(rel) = self.tail[start..].windows(NEEDLE.len()).position(|w| w == NEEDLE) {
            let pos = start + rel;
            let mut i = pos + NEEDLE.len();
            while i < self.tail.len() && self.tail[i].is_ascii_whitespace() {
                i += 1;
            }
            let mut j = i;
            while j < self.tail.len() && self.tail[j].is_ascii_digit() {
                j += 1;
            }
            // Only accept a complete integer: the digit run must be terminated
            // by a delimiter, not merely the end of what we have read so far.
            if j > i && j < self.tail.len() {
                if let Ok(s) = std::str::from_utf8(&self.tail[i..j]) {
                    if let Ok(v) = s.parse::<u64>() {
                        if let Some(f) = self.on_hit.take() {
                            f(v);
                        }
                    }
                }
            }
        }
        // The usage block sits at the very end of the stream; bound the window.
        if self.tail.len() > 64 * 1024 {
            let drain = self.tail.len() - 1024;
            self.tail.drain(..drain);
        }
        Ok(n)
    }
}

/// Reader wrapper that injects an SSE keepalive comment when the backend is
/// silent for `SSE_KEEPALIVE_SECS`. Wraps the underlying streaming body in a
/// background thread + channel: the reader thread does the blocking backend
/// reads and forwards chunks; the proxy-side read that the client drains from
/// shows up with `SSE_KEEPALIVE_BYTES` whenever `recv_timeout` elapses first.
/// This keeps Cloudflare's edge from timing out a connection that is genuinely
/// processing (e.g. a long token prefill) but emitting no bytes yet.
///
/// The in-flight refcount is released on EOF or drop (same contract as
/// `TrackingReader`), so a kill/abort still decrements exactly once.
struct KeepAliveReader {
    rx: mpsc::Receiver<io::Result<Vec<u8>>>,
    buf: io::Cursor<Vec<u8>>,
    on_eof: Option<Box<dyn FnOnce() + Send>>,
}

impl KeepAliveReader {
    fn new<R>(inner: R, on_eof: Box<dyn FnOnce() + Send>) -> Self
    where
        R: Read + Send + 'static,
    {
        let (tx, rx) = mpsc::channel::<io::Result<Vec<u8>>>();
        thread::spawn(move || {
            let mut inner = inner;
            let mut chunk = vec![0u8; 8192];
            loop {
                match inner.read(&mut chunk) {
                    Ok(0) => {
                        let _ = tx.send(Ok(Vec::new()));
                        break;
                    }
                    Ok(n) => {
                        if tx.send(Ok(chunk[..n].to_vec())).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                }
            }
        });
        KeepAliveReader {
            rx,
            buf: io::Cursor::new(Vec::new()),
            on_eof: Some(on_eof),
        }
    }

    fn finish(&mut self) {
        if let Some(f) = self.on_eof.take() {
            f();
        }
    }
}

impl Read for KeepAliveReader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        // Serve any leftover buffered bytes first so a chunk that arrived whole
        // (or a keepalive comment) is delivered without re-reading it.
        let filled = self.buf.read(out)?;
        if filled > 0 {
            return Ok(filled);
        }
        loop {
            match self.rx.recv_timeout(SSE_KEEPALIVE_SECS) {
                Ok(Ok(chunk)) => {
                    if chunk.is_empty() {
                        self.finish();
                        return Ok(0);
                    }
                    self.buf = io::Cursor::new(chunk);
                    let n = self.buf.read(out)?;
                    if n > 0 {
                        return Ok(n);
                    }
                }
                Ok(Err(e)) => {
                    self.finish();
                    return Err(e);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    // Backend silent for the keepalive window: emit a comment.
                    let n = out.len().min(SSE_KEEPALIVE_BYTES.len());
                    out[..n].copy_from_slice(&SSE_KEEPALIVE_BYTES[..n]);
                    return Ok(n);
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    // Reader thread exited without a clean EOF (dropped).
                    self.finish();
                    return Ok(0);
                }
            }
        }
    }
}

impl Drop for KeepAliveReader {
    fn drop(&mut self) {
        self.finish();
    }
}

fn forward_llm(
    shared: Arc<Shared>,
    request: tiny_http::Request,
    path: &str,
    body: Vec<u8>,
    key: &str,
    canonical: &str,
    port: u16,
    session: Option<String>,
    ram_skipped: bool,
) {
    let slot = session
        .as_deref()
        .and_then(|sid| shared.config.models.get(key).and_then(|m| assign_slot(&shared, m, sid)));
    let (out_body, pin_applied) = rewrite_body_model(&body, canonical, slot);
    if slot.is_some() && !pin_applied {
        if let Some(sid) = session.as_deref() {
            eprintln!(
                "  warn: dropped id_slot pin for session '{}' (body not parseable)",
                sid
            );
        }
    }

    let mut headers: Vec<(String, String)> = Vec::new();
    for h in request.headers() {
        let f = h.field.as_str().as_str();
        // The Bearer token must not land in vLLM access logs. Hop-by-hop
        // headers (content-length/transfer-encoding/connection/accept-encoding)
        // are NOT forwarded: ureq sets correct framing for the rewritten body
        // and manages its own connection/gzip handling.
        if !f.eq_ignore_ascii_case("Host")
            && !f.eq_ignore_ascii_case("Authorization")
            && !f.eq_ignore_ascii_case("Content-Length")
            && !f.eq_ignore_ascii_case("Transfer-Encoding")
            && !f.eq_ignore_ascii_case("Connection")
            && !f.eq_ignore_ascii_case("Accept-Encoding")
        {
            headers.push((f.to_string(), h.value.as_str().to_string()));
        }
    }

    let backend_url = format!("http://127.0.0.1:{}{}", port, path);
    let method = method_str(request.method());
    let start = Instant::now();
    let sid_tag = session
        .as_deref()
        .map(|s| format!(" session '{}'", s))
        .unwrap_or_default();
    let desc = extract_prompt_desc(&body);
    let desc_tag = if desc.is_empty() {
        String::new()
    } else {
        format!(" desc=\"{}\"", desc)
    };
    eprintln!(
        "  fwd[{}] -> {} (model {}){}{}",
        method, backend_url, key, sid_tag, desc_tag
    );

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout(Duration::from_secs(7200))
        .build();
    let mut req = agent.request(method, &backend_url);
    for (k, v) in &headers {
        req = req.set(k, v);
    }
    let result = if out_body.is_empty() {
        req.call()
    } else {
        req.send_bytes(&out_body)
    };

    let shared_d = Arc::clone(&shared);
    let key_d = key.to_string();
    let sid_d = session.clone();
    let decr = move || {
        decr_in_flight(&shared_d, &key_d);
        if let Some(s) = sid_d {
            renew_session(&shared_d, &s);
        }
    };

    match result {
        Ok(resp) | Err(ureq::Error::Status(_, resp)) => {
            let status = resp.status();
            let ct = resp.header("content-type").map(|s| s.to_string());
            let cl = resp.header("content-length").map(|s| s.to_string());
            let is_sse = ct
                .as_deref()
                .map(|c| c.contains("text/event-stream"))
                .unwrap_or(false);
            let reader = resp.into_reader();
            let mut hdrs: Vec<Header> = Vec::new();
            if let Some(ct) = ct {
                if let Ok(h) = Header::from_bytes("Content-Type", ct) {
                    hdrs.push(h);
                }
            }
            if let Some(cl) = cl {
                if let Ok(h) = Header::from_bytes("Content-Length", cl) {
                    hdrs.push(h);
                }
            }
            eprintln!(
                "  stream[{}] — {} (status {}){}",
                method, backend_url, status, sid_tag
            );
            // SSE responses: wrap the body so we can inject keepalive comments
            // and stop Cloudflare from 524-ing a long prefill. Buffered JSON
            // responses stream through as-is (KeepAliveReader must not touch
            // them — a comment would corrupt the payload).
            let body_reader: Box<dyn Read + Send> = if is_sse {
                Box::new(KeepAliveReader::new(reader, Box::new(decr)))
            } else {
                Box::new(TrackingReader::new(reader, Box::new(decr)))
            };
            // Watch the response for the backend's reported cache hit
            // (`usage.prompt_tokens_details.cached_tokens`). If a skipped disk
            // swap turns out to have re-prefilled (`cached_tokens == 0`),
            // remember the session so the next request uses the disk guarantee;
            // a later hit clears it. Always wrapped so recovery is observed even
            // while a session is on the forced-disk path.
            let body_reader: Box<dyn Read + Send> = match &session {
                Some(s) => {
                    let sh = Arc::clone(&shared);
                    let s = s.clone();
                    Box::new(CacheHitReader::new(
                        body_reader,
                        Box::new(move |cached: u64| {
                            if cached > 0 {
                                if sh.ram_miss.lock().unwrap().remove(&s) {
                                    eprintln!(
                                        "  ramcheck: '{}' — RAM hit restored (cached={}), disk swap stays off",
                                        s, cached
                                    );
                                }
                            } else if ram_skipped && sh.ram_miss.lock().unwrap().insert(s.clone()) {
                                eprintln!(
                                    "  ramcheck: '{}' — RAM skip caused a full re-prefill, disk swap forced next time",
                                    s
                                );
                            }
                        }),
                    ))
                }
                None => body_reader,
            };
            let response = Response::new(
                StatusCode(status as u16),
                hdrs,
                body_reader,
                None,
                None,
            );
            let _ = request.respond(response);
            eprintln!(
                "  done[{}] — {} ({}s total, status {}){}",
                method,
                backend_url,
                start.elapsed().as_secs(),
                status,
                sid_tag
            );
        }
        Err(e) => {
            let elapsed = start.elapsed();
            eprintln!("  err[{}] — {} ({}s): {}{}", method, backend_url, elapsed.as_secs(), e, sid_tag);
            decr();
            respond_error(
                request,
                502,
                "upstream_error",
                &format!("Backend error: {}", e),
                None,
            );
        }
    }
}

fn forward_buffered(
    request: tiny_http::Request,
    path: &str,
    method: &Method,
    body: Vec<u8>,
    port: u16,
) {
    let backend_url = format!("http://127.0.0.1:{}{}", port, path);
    let m = method_str(method);
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout(Duration::from_secs(60))
        .build();
    let result = if body.is_empty() {
        agent.request(m, &backend_url).call()
    } else {
        agent.request(m, &backend_url).send_bytes(&body)
    };
    let _ = match result {
        Ok(resp) | Err(ureq::Error::Status(_, resp)) => {
            let status = resp.status();
            let ct = resp.header("content-type").map(|s| s.to_string());
            let mut reader = resp.into_reader();
            let mut rb = Vec::new();
            let _ = reader.read_to_end(&mut rb);
            let mut response =
                Response::from_data(rb).with_status_code(StatusCode(status as u16));
            if let Some(ct) = ct {
                if let Ok(h) = Header::from_bytes("Content-Type", ct) {
                    response = response.with_header(h);
                }
            }
            let _ = request.respond(response);
        }
        Err(e) => {
            respond_error(
                request,
                502,
                "upstream_error",
                &format!("Backend error: {}", e),
                None,
            );
        }
    };
}

// ---------------------------------------------------------------------------
// LLM request handling
// ---------------------------------------------------------------------------

fn handle_llm(shared: Arc<Shared>, request: tiny_http::Request, path: String) {
    let mut request = request;
    let mut body = Vec::new();
    let _ = request.as_reader().read_to_end(&mut body);

    let raw_model = extract_model(&body).unwrap_or_else(|| shared.config.default_model.clone());
    let key = match resolve_model_key(&shared.config, &raw_model) {
        Ok(k) => k,
        Err(msg) => {
            eprintln!("  reject 400 (unknown model {})", raw_model);
            respond_error(request, 400, "invalid_request_error", &msg, None);
            return;
        }
    };
    let model = match shared.config.models.get(&key) {
        Some(m) => m.clone(),
        None => {
            respond_error(request, 500, "server_error", "model not configured", None);
            return;
        }
    };
    let canonical = model.name.clone();

    // Session id (X-Session-ID) drives the scheduler. Requests without one
    // bypass admission (they still serialize on the lock) and never claim a
    // warm spot.
    let sid = request
        .headers()
        .iter()
        .find(|h| h.field.equiv("X-Session-ID"))
        .map(|h| h.value.as_str().trim().to_string())
        .filter(|id| !id.is_empty());

    // llamacpp engine: a model with `max_concurrent > 1` (e.g. llama-server
    // `-np 2`) runs that many sessions simultaneously via a permit counter;
    // beyond that, 503 + Retry-After. Serial fallbacks (max_concurrent = 1)
    // use the session scheduler: a small set of admitted sessions keeps warm
    // KV-cache spots (never 503'd, they hold on the lock), and outsiders get
    // escalating 503 backoff until a spot frees.
    //
    // Outsider policy: only a session that has NEVER been admitted gets a single
    // immediate 503 (so the client sees "busy" at once); everyone else — any
    // previously-warm session or an already-503'd newcomer — is HELD server-side
    // (queued) until a warm spot frees or `sched_hold_ms` elapses, then served.
    // This survives clients with a fixed retry budget (opencode caps at 5) — the
    // hold spans the `lease_secs` window, so the request is already queued when a
    // busy warm set frees up instead of bouncing 503s. If the busy window outlasts
    // `sched_hold_ms`, a retryable 503 + Retry-After is sent so the client's retry
    // loop re-queues it (an indefinite hold would trip the client headers timeout,
    // which is NOT retried and kills the request).
    let _serial = if model.engine == "llamacpp" && model.max_concurrent <= 1 {
        let lease = Duration::from_secs(shared.config.lease_secs);
        if let Some(ref sid) = sid {
            // A session with a disk KV snapshot (it survived an idle unload /
            // proxy restart that cleared `seen`) is still warm and must never
            // get the newcomer 503.
            let disk_warm = session_has_disk_state(&model, sid);
            let mut sc = shared.sched.lock().unwrap();
            // Was this session already told to wait? `seen` is sticky: anyone
            // ever admitted (or already 503'd once) is held here, so a returning
            // previously-warm session never sees a fresh 503.
            let is_retry = sc.outsiders.iter().any(|s| s == sid)
                || sc.seen.iter().any(|s| s == sid)
                || disk_warm;
            let (admit, retry) = sched_admit(&mut sc, sid, shared.config.max_sessions, lease);
            if !admit && !is_retry {
                // First collision ever for a brand-new session: one immediate 503
                // so the client knows the warm set is busy; retries are held below.
                drop(sc);
                eprintln!(
                    "  reject[sched] 503 (session '{}' collides, retry {}s)",
                    sid, retry
                );
                respond_503(
                    request,
                    format!(
                        "Busy: the active sessions have priority. Retry in {}s.",
                        retry
                    ),
                    retry,
                );
                return;
            }
            if !admit {
                // Retry: hold the request until a warm spot frees, but only up
                // to `sched_hold_ms`. Any session reaching here is `seen` (it is
                // previously-warm or got its one 503 already), so it is never
                // bounced with the newcomer 503 — but an indefinite hold would
                // let the client's HTTP stack abort on its headers timeout
                // (undici `Headers Timeout Error`, default 300s), which is NOT
                // retried and silently kills the session's request. So once the
                // cap elapses we send a retryable 503 + Retry-After: the client
                // retries (503 is retryable), re-enters as a seen session, and is
                // held again — a ~4-5min probe cadence until a warm spot frees.
                // Wake on scheduler changes; poll on a 250ms cadence (covers
                // lease-lapse eviction, which has no notification).
                let hold_start = Instant::now();
                let hold_cap = Duration::from_millis(shared.config.sched_hold_ms);
                let mut admitted = false;
                while !admitted && hold_start.elapsed() < hold_cap {
                    let (guard, _) = shared.sched_cv.wait_timeout(sc, Duration::from_millis(250)).unwrap();
                    sc = guard;
                    let (a, _) = sched_admit(&mut sc, sid, shared.config.max_sessions, lease);
                    admitted = a;
                }
                shared.sched_cv.notify_all();
                drop(sc);
                if !admitted {
                    eprintln!(
                        "  reject[sched] 503 (session '{}' held {:.0}s, warm set still busy, retry {}s)",
                        sid,
                        hold_cap.as_secs_f64(),
                        model.retry_secs
                    );
                    respond_503(
                        request,
                        format!(
                            "Busy: the active sessions still have priority. Retry in {}s.",
                            model.retry_secs
                        ),
                        model.retry_secs,
                    );
                    return;
                }
            } else {
                shared.sched_cv.notify_all();
                drop(sc);
            }
        }
        let guard = shared.llamacpp_lock.lock().unwrap();
        // The request that acquires the serial lock is the one executing:
        // protect it from eviction and renew its lease.
        if let Some(ref sid) = sid {
            let mut sc = shared.sched.lock().unwrap();
            sc.current = Some(sid.clone());
            sc.last_active.insert(sid.clone(), Instant::now());
        }
        Some(guard)
    } else {
        None
    };
    let _permit: Option<LlamaPermit> = if model.engine == "llamacpp" && model.max_concurrent > 1 {
        let mut c = shared.llamacpp_sem.lock().unwrap();
        if *c > 0 {
            *c -= 1;
            Some(LlamaPermit {
                shared: Arc::clone(&shared),
            })
        } else {
            eprintln!(
                "  reject[llamacpp] 503 ({} slots busy, retry {}s)",
                model.max_concurrent, model.retry_secs
            );
            respond_503(
                request,
                format!(
                    "Busy: all {} sessions in use. Retry in {}s.",
                    model.max_concurrent, model.retry_secs
                ),
                model.retry_secs,
            );
            return;
        }
    } else {
        None
    };

    // Load-or-serve decision, one critical section. incrementing in_flight here
    // (under the same mutex the idle/loader threads check) means a request is
    // never killed mid-stream: idle defers on in_flight, and only the drain
    // deadline forces a switch kill.
    let decision = {
        let mut s = shared.slot.lock().unwrap();
        if s.loading {
            Decision::Loading
        } else if s.active.is_none() {
            Decision::Load
        } else {
            let matches = {
                let a = s.active.as_ref().unwrap();
                (a.key == key || a.port == model.port) && process_alive(a.pid)
            };
            if matches {
                s.in_flight += 1;
                if let Some(a) = s.active.as_mut() {
                    a.last_request = Instant::now();
                }
                Decision::Serve(model.port)
            } else {
                Decision::Load
            }
        }
    };

    match decision {
        Decision::Serve(port) => {
            let ram_skipped = match sid.as_deref() {
                Some(s) => maybe_swap_slot(&shared, &model, s, port),
                None => false,
            };
            forward_llm(
                Arc::clone(&shared),
                request,
                &path,
                body,
                &key,
                &canonical,
                port,
                sid.clone(),
                ram_skipped,
            );
        }
        Decision::Load => {
            {
                let mut q = shared.loader_req.lock().unwrap();
                let already = q
                    .as_ref()
                    .map(|r| r.key.as_deref() == Some(key.as_str()))
                    .unwrap_or(false);
                if !already {
                    *q = Some(LoadRequest {
                        key: Some(key.clone()),
                    });
                    shared.loader_cv.notify_one();
                }
            }
            // Hold the triggering request through the (usually <85s) cold start
            // so the client that initiates the load gets a real response and
            // headroom never sees a 503. Longer loads fall back to 503.
            let hold = Duration::from_millis(model.hold_ms);
            match wait_loaded(&shared, &key, model.port, hold) {
                Ok(port) => {
                    let ram_skipped = match sid.as_deref() {
                        Some(s) => maybe_swap_slot(&shared, &model, s, port),
                        None => false,
                    };
                    forward_llm(
                        Arc::clone(&shared),
                        request,
                        &path,
                        body,
                        &key,
                        &canonical,
                        port,
                        sid.clone(),
                        ram_skipped,
                    );
                }
                Err(e) => {
                    let retry_s = model.retry_secs.max(1);
                    let msg = match e {
                        Some(err) => format!(
                            "Model '{}' failed to load. {} Retry in {}s.",
                            model.name, err, retry_s
                        ),
                        None => format!(
                            "Model '{}' is still loading. Retry in {}s.",
                            model.name, retry_s
                        ),
                    };
                    let sid_ctx = sid
                        .as_deref()
                        .map(|s| format!(" session '{}'", s))
                        .unwrap_or_default();
                    eprintln!(
                        "  reject 503 (cold start held {}s, then timed out){}",
                        hold.as_secs(),
                        sid_ctx
                    );
                    respond_503(request, msg, retry_s);
                }
            }
        }
        // Model already loading: a warm session (sticky-seen or disk-warm) is
        // HELD until the model is ready — it must never be bounced with a 503.
        // Only a brand-new outsider gets the immediate 503 + Retry-After.
        Decision::Loading => {
            let warm = match sid.as_deref() {
                Some(s) => {
                    let sc = shared.sched.lock().unwrap();
                    sc.seen.iter().any(|x| x == s)
                        || sc.outsiders.iter().any(|x| x == s)
                        || session_has_disk_state(&model, s)
                }
                None => false,
            };
            if warm {
                let hold = Duration::from_millis(model.hold_ms);
                match wait_loaded(&shared, &key, model.port, hold) {
                    Ok(port) => {
                        let ram_skipped = match sid.as_deref() {
                            Some(s) => maybe_swap_slot(&shared, &model, s, port),
                            None => false,
                        };
                        forward_llm(
                            Arc::clone(&shared),
                            request,
                            &path,
                            body,
                            &key,
                            &canonical,
                            port,
                            sid.clone(),
                            ram_skipped,
                        );
                    }
                    Err(e) => {
                        let retry_s = model.retry_secs.max(1);
                        let msg = match e {
                            Some(err) => format!(
                                "Model '{}' failed to load. {} Retry in {}s.",
                                model.name, err, retry_s
                            ),
                            None => format!(
                                "Model '{}' is still loading. Retry in {}s.",
                                model.name, retry_s
                            ),
                        };
                        let sid_ctx = sid
                            .as_deref()
                            .map(|s| format!(" session '{}'", s))
                            .unwrap_or_default();
                        eprintln!(
                            "  reject 503 (warm session held {}s, still loading){}",
                            hold.as_secs(),
                            sid_ctx
                        );
                        respond_503(request, msg, retry_s);
                    }
                }
            } else {
                let retry_s = model.retry_secs.max(1);
                let sid_ctx = sid
                    .as_deref()
                    .map(|s| format!(" session '{}'", s))
                    .unwrap_or_default();
                eprintln!("  reject 503 (already loading {}){}", key, sid_ctx);
                respond_503(
                    request,
                    format!(
                        "Model '{}' is loading. Retry in {}s.",
                        model.name, retry_s
                    ),
                    retry_s,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() {
    let port: u16 = env::var("LLM_PROXY_PORT")
        .unwrap_or_else(|_| "8081".to_string())
        .parse()
        .expect("invalid LLM_PROXY_PORT");

    let host = env::var("LLM_PROXY_HOST").unwrap_or_else(|_| "0.0.0.0".to_string());
    let api_key = env::var("LLM_API_KEY").expect("LLM_API_KEY required");

    let config = load_config();
    let addr = format!("{}:{}", host, port);
    let max_concurrent = config
        .models
        .values()
        .map(|m| m.max_concurrent.max(1))
        .max()
        .unwrap_or(1);

    let shared = Arc::new(Shared {
        config,
        slot: Mutex::new(SlotState {
            active: None,
            in_flight: 0,
            loading: false,
            target: None,
            last_error: None,
        }),
        loader_req: Mutex::new(None),
        loader_cv: Condvar::new(),
        loaded_cv: Condvar::new(),
        llamacpp_lock: Mutex::new(()),
        llamacpp_sem: Mutex::new(max_concurrent),
        sched: Mutex::new(SchedState::default()),
        sched_cv: Condvar::new(),
        slot_swap: Mutex::new(SlotSwap::default()),
        ram_ready: Mutex::new(HashSet::new()),
        ram_miss: Mutex::new(HashSet::new()),
        session_slots: Mutex::new(HashMap::new()),
    });

    // Reconcile backends from a previous proxy instance: adopt healthy ones so
    // restarts never kill warm sessions, kill stale ones bound to configured
    // model ports. Set LLM_PROXY_SKIP_ORPHAN_CLEANUP=1 to skip (useful in
    // tests / co-existence).
    let skip_cleanup = env::var("LLM_PROXY_SKIP_ORPHAN_CLEANUP")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if !skip_cleanup {
        reconcile_backends(&shared);
    }

    let loader_shared = Arc::clone(&shared);
    thread::spawn(move || loader_main(loader_shared));

    let idle_shared = Arc::clone(&shared);
    thread::spawn(move || idle_main(idle_shared));

    let server =
        Server::http(&addr).expect("failed to bind llm-proxy (thin router mode)");
    eprintln!(
        "thin-router: {} -> models={:?} idle_timeout={}s",
        addr,
        shared.config.models.keys().collect::<Vec<_>>(),
        shared.config.idle_timeout_secs
    );

    for mut request in server.incoming_requests() {
        let auth = request
            .headers()
            .iter()
            .find(|h| h.field.equiv("Authorization"))
            .map(|h| h.value.as_str());

        if auth != Some(&format!("Bearer {}", api_key)) {
            respond_error(request, 401, "authentication_error", "Unauthorized", None);
            continue;
        }

        let path = request.url().to_string();
        let method = request.method().clone();

        // Router-served endpoints: survive an idle unload without a dead-port 502.
        if path == "/health" {
            let _ = request.respond(Response::from_string("ok"));
            continue;
        }
        if path == "/v1/models" {
            let models: Vec<Value> = shared
                .config
                .models
                .values()
                .map(|m| json!({"id": m.name, "object": "model", "created": 0, "owned_by": "llm-proxy"}))
                .collect();
            let body = serde_json::to_vec(&json!({"object": "list", "data": models}))
                .unwrap_or_default();
            let mut resp = Response::from_data(body);
            if let Ok(h) = Header::from_bytes("Content-Type", "application/json") {
                resp = resp.with_header(h);
            }
            let _ = request.respond(resp);
            continue;
        }

        let is_llm_call = path.contains("/chat/completions")
            || path.contains("/responses")
            || path.contains("/completions")
            || path.contains("/generate");

        if !is_llm_call {
            let mut body = Vec::new();
            let _ = request.as_reader().read_to_end(&mut body);
            let backend_port = {
                let s = shared.slot.lock().unwrap();
                s.active.as_ref().map(|a| a.port)
            };
            match backend_port {
                Some(p) => forward_buffered(request, &path, &method, body, p),
                None => {
                    respond_error(
                        request,
                        503,
                        "service_unavailable",
                        "No model loaded. Issue a chat request to load the default model.",
                        None,
                    );
                }
            }
            continue;
        }

        let shared2 = Arc::clone(&shared);
        thread::spawn(move || handle_llm(shared2, request, path));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config() -> AppConfig {
        let data = r#"{
          "default_model": "qwen",
          "idle_timeout_secs": 1800,
          "lease_secs": 60,
          "max_sessions": 2,
          "models": {
            "qwen": {
              "name": "Qwen3.6-27B-MTP",
              "engine": "vllm",
              "port": 8091,
              "serve": ["vllm", "serve", "/path/to/model", "--port", "8091"],
              "wait_ms": 300000,
              "aliases": ["Gamer/qwen3.6mtp", "qwen"]
            },
            "gemma": {
              "name": "Gemma-3-12B-IT",
              "engine": "llamacpp",
              "port": 8085,
              "model_path": "/m/gemma.gguf",
              "ctx_size": 131072,
              "extra_flags": ["--flash-attn", "on"]
            }
          }
        }"#;
        serde_json::from_str(data).unwrap()
    }

    fn multislot_config() -> AppConfig {
        let data = r#"{
          "default_model": "bonsai",
          "idle_timeout_secs": 1800,
          "models": {
            "bonsai": {
              "name": "Bonsai-2-27B-MTP",
              "engine": "llamacpp",
              "port": 8082,
              "model_path": "/m/bonsai.gguf",
              "ctx_size": 400000,
              "max_concurrent": 2
            }
          }
        }"#;
        serde_json::from_str(data).unwrap()
    }

    fn test_shared(config: AppConfig) -> Arc<Shared> {
        let max_concurrent = config
            .models
            .values()
            .map(|m| m.max_concurrent.max(1))
            .max()
            .unwrap_or(1);
        Arc::new(Shared {
            config,
            slot: Mutex::new(SlotState {
                active: None,
                in_flight: 0,
                loading: false,
                target: None,
                last_error: None,
            }),
            loader_req: Mutex::new(None),
            loader_cv: Condvar::new(),
            loaded_cv: Condvar::new(),
            llamacpp_lock: Mutex::new(()),
            llamacpp_sem: Mutex::new(max_concurrent),
            sched: Mutex::new(SchedState::default()),
            sched_cv: Condvar::new(),
            slot_swap: Mutex::new(SlotSwap::default()),
            ram_ready: Mutex::new(HashSet::new()),
            ram_miss: Mutex::new(HashSet::new()),
            session_slots: Mutex::new(HashMap::new()),
        })
    }

    #[test]
    fn resolves_key_display_name_and_alias() {
        let c = test_config();
        assert_eq!(resolve_model_key(&c, "qwen").unwrap(), "qwen");
        assert_eq!(resolve_model_key(&c, "Qwen3.6-27B-MTP").unwrap(), "qwen");
        assert_eq!(
            resolve_model_key(&c, "Gamer/qwen3.6mtp").unwrap(),
            "qwen"
        );
        assert_eq!(resolve_model_key(&c, "Gemma-3-12B-IT").unwrap(), "gemma");
        assert!(resolve_model_key(&c, "nope").is_err());
    }

    #[test]
    fn rewrites_model_field_to_canonical_name() {
        let body = br#"{"model":"Gamer/qwen3.6mtp","messages":[{"role":"user","content":"hi"}]}"#;
        let (out, _) = rewrite_body_model(body, "Qwen3.6-27B-MTP", None);
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["model"], "Qwen3.6-27B-MTP");
        assert_eq!(v["messages"][0]["content"], "hi");
    }

    #[test]
    fn drops_empty_tools_array() {
        let body = br#"{"model":"qwen","tools":[],"messages":[{"role":"user","content":"hi"}]}"#;
        let (out, _) = rewrite_body_model(body, "Qwen3.6-27B-MTP", None);
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert!(v.get("tools").is_none());
        // non-empty tools are preserved
        let body2 = br#"{"model":"qwen","tools":[{"type":"function"}],"messages":[]}"#;
        let (out2, _) = rewrite_body_model(body2, "Qwen3.6-27B-MTP", None);
        let v2: Value = serde_json::from_slice(&out2).unwrap();
        assert_eq!(v2["tools"].as_array().map(|a| a.len()), Some(1));
    }

    #[test]
    fn rewrite_adds_model_when_absent() {
        let body = br#"{"messages":[]}"#;
        let (out, _) = rewrite_body_model(body, "Qwen3.6-27B-MTP", None);
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["model"], "Qwen3.6-27B-MTP");
    }

    #[test]
    fn rewrite_leaves_non_json_untouched() {
        let body = b"not json";
        assert_eq!(rewrite_body_model(body, "X", None).0, body.to_vec());
    }

    #[test]
    fn rewrite_reports_pin_application() {
        // Parseable object: pin written and reported.
        let body = br#"{"model":"qwen","messages":[]}"#;
        let (out, pinned) = rewrite_body_model(body, "X", Some(1));
        assert!(pinned);
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["id_slot"], 1);
        // No slot requested: nothing to report.
        assert!(!rewrite_body_model(body, "X", None).1);
        // Non-object JSON drops the pin (the caller logs the warning).
        let arr = br#"[1,2,3]"#;
        let (out, pinned) = rewrite_body_model(arr, "X", Some(1));
        assert!(!pinned);
        assert_eq!(out, arr.to_vec());
        // Non-JSON body drops the pin too.
        assert!(!rewrite_body_model(b"not json", "X", Some(1)).1);
    }

    #[test]
    fn assign_slot_bounds_and_balances_live_sessions() {
        let shared = test_shared(multislot_config());
        let model = shared.config.models.get("bonsai").unwrap();

        // More distinct sessions than slots: every returned slot is in range.
        for i in 0..5 {
            let s = assign_slot(&shared, model, &format!("s{}", i)).unwrap();
            assert!(s < model.max_concurrent, "slot {} out of range", s);
        }

        // Age every pin past the idle timeout so the next assignments start from
        // a clean (pruned) map.
        let old = Instant::now() - Duration::from_secs(shared.config.idle_timeout_secs + 1);
        for v in shared.session_slots.lock().unwrap().values_mut() {
            v.1 = old;
        }

        // Two concurrently-live distinct sessions get distinct slots.
        let a = assign_slot(&shared, model, "live-a").unwrap();
        let b = assign_slot(&shared, model, "live-b").unwrap();
        assert_ne!(a, b, "two live sessions must not share a slot");
        assert!(a < model.max_concurrent && b < model.max_concurrent);

        // A stale out-of-range cached index is dropped and reassigned in range.
        shared
            .session_slots
            .lock()
            .unwrap()
            .insert("stale".to_string(), (99, Instant::now()));
        let s = assign_slot(&shared, model, "stale").unwrap();
        assert!(s < model.max_concurrent, "stale index not corrected: {}", s);

        // An in-range cached pin is reused (warm slot) and its timestamp is
        // refreshed, so it is not pruned as stale.
        assert_eq!(assign_slot(&shared, model, "live-a").unwrap(), a);
        let cutoff = Instant::now() - Duration::from_secs(shared.config.idle_timeout_secs);
        let m = shared.session_slots.lock().unwrap();
        assert!(m.get("live-a").map(|(_, t)| *t > cutoff).unwrap_or(false));
    }

    #[test]
    fn extracts_first_user_sentence_as_desc() {
        let body = br#"{"model":"qwen","messages":[
            {"role":"system","content":"be brief"},
            {"role":"user","content":"Refactor the auth module.\n\nSplit it in two and add tests."},
            {"role":"assistant","content":"done"},
            {"role":"user","content":"ok thanks"}
        ]}"#;
        assert_eq!(extract_prompt_desc(body), "Refactor the auth module.");
        // multimodal content arrays (text parts joined)
        let body2 = br#"{"messages":[{"role":"user","content":[{"type":"text","text":"Look at this"},{"type":"image_url"}]}]}"#;
        assert_eq!(extract_prompt_desc(body2), "Look at this");
        // first sentence capped at 80 chars
        let body3 = br#"{"messages":[{"role":"user","content":"aaa bbb ccc ddd eee fff ggg hhh iii jjj kkk lll mmm nnn ooo ppp qqq rrr sss ttt uuu vvv ww."}]}"#;
        let d3 = extract_prompt_desc(body3);
        assert!(d3.len() <= 80, "capped, got {} chars: {}", d3.len(), d3);
        // no user message / not chat json -> empty
        assert_eq!(extract_prompt_desc(br#"{"messages":[]}"#), "");
        assert_eq!(extract_prompt_desc(b"nope"), "");
    }

    #[test]
    fn parses_v2_config_schema() {
        let c = test_config();
        assert_eq!(c.default_model, "qwen");
        assert_eq!(c.models.len(), 2);
        assert_eq!(c.models["qwen"].engine, "vllm");
        assert_eq!(c.models["qwen"].wait_ms, 300_000);
        assert_eq!(c.models["gemma"].engine, "llamacpp");
        assert_eq!(c.models["gemma"].port, 8085);
        assert_eq!(c.lease_secs, 60);
        assert_eq!(c.max_sessions, 2);
    }
    #[test]
    fn sched_admit_owner_priority_and_escalation() {
        let lease = Duration::from_secs(60);
        let mut s = SchedState::default();

        // first session acquires a spot
        assert_eq!(sched_admit(&mut s, "a", 2, lease), (true, 0));
        // being admitted marks the session sticky-seen: it must never be 503'd
        // again, even after an eviction
        assert!(s.seen.iter().any(|x| x == "a"));
        // same session always admitted (renews, moves to front)
        assert_eq!(sched_admit(&mut s, "a", 2, lease), (true, 0));
        // second distinct session fills the cap
        assert_eq!(sched_admit(&mut s, "b", 2, lease), (true, 0));
        // third session denied: 1st outsider -> 30s
        assert_eq!(sched_admit(&mut s, "c", 2, lease), (false, 30));
        // fourth: 2nd outsider -> 60s
        assert_eq!(sched_admit(&mut s, "d", 2, lease), (false, 60));
        // repeated outsider keeps its rank
        assert_eq!(sched_admit(&mut s, "c", 2, lease), (false, 30));
        // admitted session (even mid-stream) still admitted
        s.current = Some("a".to_string());
        assert_eq!(sched_admit(&mut s, "a", 2, lease), (true, 0));

        // simulate both admitted sessions idle past the lease: an outsider may
        // evict the least-recently-active one
        let now = Instant::now();
        s.last_active.insert("a".to_string(), now - Duration::from_secs(120));
        s.last_active.insert("b".to_string(), now - Duration::from_secs(61));
        assert_eq!(sched_admit(&mut s, "c", 2, lease), (true, 0));
        assert_eq!(s.admitted, vec!["c".to_string(), "a".to_string()]);
        // the evicted previously-warm session stays sticky-seen, so a returning
        // request for it is HELD (is_retry), never a fresh 503
        assert!(s.seen.iter().any(|x| x == "a"));

        // a currently-streaming session is protected from eviction even when
        // its lease lapses
        let mut s2 = SchedState::default();
        sched_admit(&mut s2, "a", 1, lease);
        s2.current = Some("a".to_string());
        s2.last_active.insert("a".to_string(), Instant::now() - Duration::from_secs(120));
        assert_eq!(sched_admit(&mut s2, "c", 1, lease), (false, 30));
        assert_eq!(s2.admitted, vec!["a".to_string()]);

        // but an idle (non-streaming) session past its lease IS evictable
        let mut s3 = SchedState::default();
        sched_admit(&mut s3, "a", 1, lease);
        s3.last_active.insert("a".to_string(), Instant::now() - Duration::from_secs(120));
        assert_eq!(sched_admit(&mut s3, "c", 1, lease), (true, 0));
        assert_eq!(s3.admitted, vec!["c".to_string()]);
    }
}
