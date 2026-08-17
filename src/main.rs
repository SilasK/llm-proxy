use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Read};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tiny_http::{Header, Method, Response, Server, StatusCode};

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
    #[serde(default)]
    llama_server_bin: String,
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
/// vLLM rejects them with a 400).
fn rewrite_body_model(body: &[u8], canonical: &str) -> Vec<u8> {
    if body.is_empty() {
        return body.to_vec();
    }
    match serde_json::from_slice::<Value>(body) {
        Ok(mut v) => {
            if let Some(obj) = v.as_object_mut() {
                obj.insert(
                    "model".to_string(),
                    Value::String(canonical.to_string()),
                );
                if obj
                    .get("tools")
                    .map(|t| t.is_array() && t.as_array().map_or(false, |a| a.is_empty()))
                    .unwrap_or(false)
                {
                    obj.remove("tools");
                }
            }
            serde_json::to_vec(&v).unwrap_or_else(|_| body.to_vec())
        }
        Err(_) => body.to_vec(),
    }
}

fn load_config() -> AppConfig {
    let config_path = env::var("LLM_MODELS_CONFIG")
        .unwrap_or_else(|_| "/home/silask/llm/models.json".to_string());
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
    /// Sessions that already received their single immediate 503. Sticky across
    /// evictions/admissions (cleared only on idle unload) so a returning evicted
    /// session is HELD on re-entry instead of bouncing a fresh first-collision
    /// 503 every time it collides.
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
        let bin = if shared.config.llama_server_bin.is_empty() {
            "/home/silask/llama.cpp/build/bin/llama-server".to_string()
        } else {
            shared.config.llama_server_bin.clone()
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
                let mut s = shared.slot.lock().unwrap();
                s.active = Some(ActiveModel {
                    key,
                    pid,
                    port,
                    last_request: Instant::now(),
                });
                s.loading = false;
                s.target = None;
                drop(s);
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
    loop {
        thread::sleep(Duration::from_secs(30));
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

/// Remember a session has been part of the rotation (admitted or denied), so a
/// future collision is recognized as a retry and HELD instead of 503'd again.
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

fn respond_503(request: tiny_http::Request, body: String, retry_secs: u64) {
    let mut resp = Response::from_string(body).with_status_code(StatusCode(503));
    if let Ok(h) = Header::from_bytes("Retry-After", retry_secs.to_string().as_str()) {
        resp = resp.with_header(h);
    }
    let _ = request.respond(resp);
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

fn forward_llm(
    shared: Arc<Shared>,
    request: tiny_http::Request,
    path: &str,
    body: Vec<u8>,
    key: &str,
    canonical: &str,
    port: u16,
    session: Option<String>,
) {
    let out_body = rewrite_body_model(&body, canonical);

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
    eprintln!("  fwd[{}] -> {} (model {}){}", method, backend_url, key, sid_tag);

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
            let response = Response::new(
                StatusCode(status as u16),
                hdrs,
                TrackingReader::new(reader, Box::new(decr)),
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
            let _ = request.respond(
                Response::from_string(format!("Backend error: {}", e))
                    .with_status_code(StatusCode(502)),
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
            let _ = request.respond(
                Response::from_string(format!("Backend error: {}", e))
                    .with_status_code(StatusCode(502)),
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
            let _ = request
                .respond(Response::from_string(msg).with_status_code(StatusCode(400)));
            return;
        }
    };
    let model = match shared.config.models.get(&key) {
        Some(m) => m.clone(),
        None => {
            let _ = request
                .respond(Response::from_string("model not configured").with_status_code(StatusCode(500)));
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
    // Outsider policy: the FIRST collision returns a single immediate 503 (so
    // the client sees "busy" at once); on a retry the request is HELD
    // server-side (queued) until a warm spot frees or `hold_ms` elapses, then
    // served. This survives clients with a fixed retry budget (opencode caps
    // at 5) — the hold spans the `lease_secs` window, so the request is already
    // queued when a busy warm set frees up instead of bouncing 503s.
    let _serial = if model.engine == "llamacpp" && model.max_concurrent <= 1 {
        let lease = Duration::from_secs(shared.config.lease_secs);
        if let Some(ref sid) = sid {
            let mut sc = shared.sched.lock().unwrap();
            // Was this session already denied once (got its single 503)? i.e.
            // this is a retry. Sticky across evictions/admissions so a returning
            // session is held instead of bouncing fresh 503s every collision.
            let is_retry = sc.outsiders.iter().any(|s| s == sid)
                || sc.seen.iter().any(|s| s == sid);
            let (admit, retry) = sched_admit(&mut sc, sid, shared.config.max_sessions, lease);
            if !admit && !is_retry {
                // First collision: one immediate 503; retries are held below.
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
                // Retry: hold the request until a warm spot frees or hold_ms
                // elapses. Wake on scheduler changes; poll on a 250ms cadence
                // (covers lease-lapse eviction, which has no notification).
                let deadline = Instant::now() + Duration::from_millis(model.hold_ms);
                let mut admitted = false;
                let mut retry = retry;
                while !admitted {
                    let now = Instant::now();
                    if now >= deadline {
                        break;
                    }
                    let wait = Duration::from_millis(250).min(deadline - now);
                    let (guard, _) = shared.sched_cv.wait_timeout(sc, wait).unwrap();
                    sc = guard;
                    let (a, r) = sched_admit(&mut sc, sid, shared.config.max_sessions, lease);
                    admitted = a;
                    retry = r;
                }
                shared.sched_cv.notify_all();
                drop(sc);
                if !admitted {
                    eprintln!(
                        "  reject[sched] 503 (session '{}' held {}ms, no slot freed)",
                        sid, model.hold_ms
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
            forward_llm(
                Arc::clone(&shared),
                request,
                &path,
                body,
                &key,
                &canonical,
                port,
                sid.clone(),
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
                Ok(port) => forward_llm(
                    Arc::clone(&shared),
                    request,
                    &path,
                    body,
                    &key,
                    &canonical,
                    port,
                    sid.clone(),
                ),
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
        // Model already loading (not the triggering request): 503 immediately,
        // never post a second load for it.
        Decision::Loading => {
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
            let _ = request
                .respond(Response::from_string("Unauthorized").with_status_code(StatusCode(401)));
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
                    let _ = request.respond(
                        Response::from_string(
                            "No model loaded. Issue a chat request to load the default model.",
                        )
                        .with_status_code(StatusCode(503)),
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
              "serve": ["/home/silask/llm/.venv-vllm/bin/vllm", "serve", "/m", "--port", "8091"],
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
        let out = rewrite_body_model(body, "Qwen3.6-27B-MTP");
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["model"], "Qwen3.6-27B-MTP");
        assert_eq!(v["messages"][0]["content"], "hi");
    }

    #[test]
    fn drops_empty_tools_array() {
        let body = br#"{"model":"qwen","tools":[],"messages":[{"role":"user","content":"hi"}]}"#;
        let out = rewrite_body_model(body, "Qwen3.6-27B-MTP");
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert!(v.get("tools").is_none());
        // non-empty tools are preserved
        let body2 = br#"{"model":"qwen","tools":[{"type":"function"}],"messages":[]}"#;
        let out2 = rewrite_body_model(body2, "Qwen3.6-27B-MTP");
        let v2: Value = serde_json::from_slice(&out2).unwrap();
        assert_eq!(v2["tools"].as_array().map(|a| a.len()), Some(1));
    }

    #[test]
    fn rewrite_adds_model_when_absent() {
        let body = br#"{"messages":[]}"#;
        let out = rewrite_body_model(body, "Qwen3.6-27B-MTP");
        let v: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(v["model"], "Qwen3.6-27B-MTP");
    }

    #[test]
    fn rewrite_leaves_non_json_untouched() {
        let body = b"not json";
        assert_eq!(rewrite_body_model(body, "X"), body.to_vec());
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
