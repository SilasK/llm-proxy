use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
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
///
/// Two constraints learned the hard way (multiple 524s on 90k-token prefills):
///  - `tiny_http` sends the body through `chunked_transfer::Encoder`, which
///    buffers up to **8 KiB** internally and is only flushed when that buffer
///    fills or the response ends (it then writes through a 1 KiB `BufWriter`
///    that is likewise only flushed at the end). A short keepalive comment
///    therefore never leaves the process during the prefill: it sits in the
///    encoder buffer, the edge still sees ~100s of silence, and 524s. The
///    payload is padded past the 8 KiB buffer, which is what forces it onto the
///    wire (verified against a probe: 2 KiB stays buffered to EOF, 8 KiB+ is
///    delivered immediately). It also means ordinary token streaming reaches
///    the client in ~8 KiB bursts — so a *slow* long generation can approach
///    the edge timeout on its own, which is the other reason to keep this low.
///  - the interval must be well under the edge timeout.
/// Divergence guard thresholds. A request whose backend-reported prefix reuse
/// falls below `DIVERGENCE_REUSE_RATIO` for a prompt of at least
/// `DIVERGENCE_MIN_PROMPT` tokens re-evaluated most of its own history, so the
/// slot's KV + checkpoints for that session cannot be trusted for the next
/// request (a title/aux call or an edited message will do this). The session is
/// then forced onto the disk-restore path once.
const DIVERGENCE_MIN_PROMPT: u64 = 8192;
const DIVERGENCE_REUSE_RATIO: f64 = 0.5;

/// Outcome of the divergence guard for one response, given whether a disk
/// snapshot was restored for it and whether that snapshot is already known to
/// be unusable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AfterDivergence {
    /// The restore was applied to this request and still missed (or the
    /// snapshot was already known bad). Never replay the snapshot: keep the
    /// live slot state, which this request just rebuilt correctly, so the next
    /// turn can continue in place instead of paying another full re-prefill.
    DropSnapshot,
    /// The in-slot KV is not this session's continuation, but the snapshot is
    /// still good: skip the save and restore it on the next request.
    ForceRestore,
}

fn after_divergence(restored_here: bool, snapshot_bad: bool) -> AfterDivergence {
    if restored_here || snapshot_bad {
        AfterDivergence::DropSnapshot
    } else {
        AfterDivergence::ForceRestore
    }
}

/// Whether a divergent conversation's in-slot state must be preserved on a
/// switch-out instead of being written to disk. Only a divergent conversation
/// that already has a snapshot has something worth protecting. Without one the
/// live slot state is the *only* state that can ever cache this conversation:
/// skipping the save would leave it with no snapshot forever, so every turn it
/// returns to an empty slot and re-prefills its whole history (observed as a
/// 71k-token, ~2 min prefill per turn). Saving is safe because
/// `after_divergence` drops the file again the moment a restore of it still
/// misses, so a bad snapshot cannot loop.
fn keep_divergent_snapshot(divergent: bool, have_snapshot: bool) -> bool {
    divergent && have_snapshot
}

/// Age of a snapshot file in seconds. `u64::MAX` means "unknown or missing", so
/// callers treat it as stale and rewrite it.
fn snapshot_age_secs(path: &Path) -> u64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| SystemTime::now().duration_since(t).ok())
        .map(|d| d.as_secs())
        .unwrap_or(u64::MAX)
}

/// Acquire `m` within `budget`, polling. An admitted request must not sit
/// silently on the serial lock behind a long generation: the Cloudflare edge
/// kills a request that sends no bytes for ~100s with a **524**, which the
/// client does not retry, and the client's own headers timeout behaves the same
/// way. A retryable 503 is the safe failure mode, so the wait is bounded here
/// and the request goes back to the client (whose retry restarts both timers).
/// `None` means the budget elapsed.
fn lock_timeout<'a, T>(m: &'a Mutex<T>, budget: Duration) -> Option<std::sync::MutexGuard<'a, T>> {
    let deadline = Instant::now() + budget;
    loop {
        if let Ok(g) = m.try_lock() {
            return Some(g);
        }
        if Instant::now() >= deadline {
            return None;
        }
        thread::sleep(Duration::from_millis(25));
    }
}

/// Whether the serial slot holds a conversation other than the one arriving,
/// i.e. whether its KV has to be saved before being overwritten.
///
/// Persistence is keyed by **conversation**, not by scheduling session: sibling
/// subagents share one `X-Session-ID` (OpenCode sends the parent's id on every
/// subagent request) but have entirely different histories, so a sibling switch
/// is a real swap. Sharing the scheduling id is what keeps admission/eviction
/// cheap; it must not make snapshots disappear. Consecutive requests of the same
/// conversation return false and stay warm in place.
fn slot_holds_other_conversation(
    prev_conv: Option<&str>,
    prev_sid: Option<&str>,
    conv: &str,
) -> bool {
    prev_conv.or(prev_sid).is_some_and(|p| p != conv)
}

const SSE_KEEPALIVE_SECS: Duration = Duration::from_secs(15);
/// SSE comment line repeated until the payload exceeds the encoder's 8 KiB
/// buffer (clients ignore `:` comment lines, so this is protocol-safe).
const SSE_KEEPALIVE_LINE: &[u8] = b": keepalive\n";
const SSE_KEEPALIVE_PAD: usize = 12288;

fn sse_keepalive_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(SSE_KEEPALIVE_PAD);
    while out.len() < SSE_KEEPALIVE_PAD {
        out.extend_from_slice(SSE_KEEPALIVE_LINE);
    }
    out
}

/// Interval for the *queue* keepalive. 10s is well under the Cloudflare edge
/// idle timeout, and a real `data:` event is cheap for a client to ignore.
const QUEUE_KEEPALIVE_SECS: Duration = Duration::from_secs(10);

/// Prefill guard: how long to wait for the backend's own cache-decision line
/// (`cached n_tokens`) before giving up and streaming as-is. llama-server
/// writes it ~15ms after accepting the task, before any prefill is billed.
const PREFILL_GUARD_WAIT: Duration = Duration::from_millis(2500);
const PREFILL_GUARD_POLL: Duration = Duration::from_millis(50);
/// A RAM-skip counts as missed when less than half of the prompt was reused.
/// Same threshold as the post-hoc divergence guard.
const PREFILL_GUARD_MIN_REUSE: f64 = 0.5;

/// A syntactically valid, no-op OpenAI streaming chunk used as the queue
/// heartbeat.
///
/// An SSE *comment* would be the obvious choice, but a gateway in front of the
/// proxy (LiteLLM) parses the upstream stream and only forwards `data:` events,
/// so comments never reach the client and its headers timeout keeps ticking.
/// An empty-delta chunk is a real event: gateways forward it, and every
/// OpenAI-compatible client treats it as a no-op delta.
fn queue_heartbeat() -> Vec<u8> {
    let ev = json!({
        "id": "chatcmpl-queue",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "queue",
        "choices": [{"index": 0, "delta": {}, "finish_reason": null}]
    });
    format!("data: {}\n\n", ev).into_bytes()
}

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

/// Offload target for title-generation prompts (see `is_title_request`).
#[derive(Debug, Deserialize, Clone)]
struct TitlegenConfig {
    /// Full OpenAI-compatible endpoint, e.g. `http://127.0.0.1:11434/v1/chat/completions`.
    url: String,
    /// Model name to send there (rewritten into the forwarded body).
    model: String,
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
    /// the client's retry loop re-queues it. Must stay below the Cloudflare edge
    /// idle timeout (~100s) — a longer hold is killed at the edge with a 524,
    /// which the client does not retry.
    #[serde(default = "default_sched_hold_ms")]
    sched_hold_ms: u64,
    /// How long a *queued streaming* request may wait for a warm spot and the
    /// GPU slot after the proxy already sent the SSE head. Sending the head up
    /// front stops the client's headers timeout (`undici`, 300s, NOT retryable)
    /// from ever starting, and `: keepalive` comments keep the Cloudflare edge
    /// (which kills ~100s of silence with a 524) fed, so a session can wait its
    /// turn instead of being dropped. Overschedule sessions freely: they queue
    /// and are served one after another. On expiry the stream gets an SSE error
    /// event (the head is already on the wire, so no status code is possible).
    #[serde(default = "default_queue_max_secs")]
    queue_max_secs: u64,
    /// How long a client-declared priority lane sticks to a session (renewed on
    /// every request that declares it). After this the session falls back to
    /// normal, so a forgotten `/priority` flag cannot pin the box forever.
    #[serde(default = "default_priority_ttl_secs")]
    priority_ttl_secs: u64,
    /// Warm-spot lease for high-priority sessions: an interactive session keeps
    /// its KV between turns for longer than normal traffic.
    #[serde(default = "default_lease_high_secs")]
    lease_high_secs: u64,
    /// Warm-spot lease for background sessions: batch work gives the slot back
    /// quickly.
    #[serde(default = "default_lease_background_secs")]
    lease_background_secs: u64,
    /// A background request waiting this long is promoted to normal once, so
    /// batch work cannot be starved forever by an always-busy interactive set.
    #[serde(default = "default_starvation_secs")]
    starvation_secs: u64,
    /// How long one sibling subagent conversation keeps the *child lane* of its
    /// family while quiet. Only one sibling of a parent runs at a time; a
    /// different sibling waits until the active one has been quiet this long.
    /// Shorter than the warm-spot lease on purpose: a child's turns are seconds
    /// apart, so a longer silence means it is waiting on a tool and the lane
    /// should move. A handoff costs a save+restore (2.5-4.5 s), not a prefill.
    #[serde(default = "default_child_lease_secs")]
    child_lease_secs: u64,
    /// Force the disk save/restore on every session switch instead of trusting
    /// llama.cpp's RAM prompt cache ("RAM-warm skip"). On hybrid/recurrent
    /// models the RAM path has no non-checkpoint fallback, and a slot overwritten
    /// by any foreign request loses the checkpoints a returning session needs —
    /// so the skip occasionally costs a full re-prefill. Measured on the 3090 Ti
    /// at ~100k context: save 3.15 s + restore 0.29 s (1.16 GiB) per *switch*,
    /// against 40–100 s for a miss; consecutive requests of the same session
    /// never swap. Enable when snapshots are cheap relative to a re-prefill.
    #[serde(default)]
    slot_swap_always: bool,
    /// A conversation's disk snapshot is rewritten only when it is missing or
    /// older than this (seconds, default 600). The *restore* still runs on
    /// every session switch, so llama.cpp always resumes from the last
    /// checkpoint of a real prefix instead of relying on its RAM prompt cache
    /// (which it cannot consult once the process or the cache entry is gone).
    /// Skipping the save does not cost a full prefill: a stale snapshot is
    /// still a prefix of the conversation, so the restore resumes at its last
    /// context checkpoint and only the delta is evaluated. It trades a few
    /// seconds of delta prefill per switch for ~2.5 GiB less NVMe write per
    /// switch (measured 365 GiB/h with every-turn saves).
    #[serde(default = "default_snapshot_refresh_secs")]
    snapshot_refresh_secs: u64,
    /// Answer title-generation prompts with a small local model instead of
    /// forwarding them to the GPU backend. See `is_title_request`.
    #[serde(default)]
    titlegen: Option<TitlegenConfig>,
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
/// Default session-scheduler hold cap: 85 seconds. Holds the connection (no
/// headers) while a warm spot is busy, then falls back to a retryable 503 so
/// the client retries and eventually gets in.
///
/// This must stay below the SHORTEST timeout on the path, which is not the
/// client's own headers timeout (undici, 300s) but the Cloudflare edge: a
/// tunneled request that sends no bytes for ~100s is killed with a **524**,
/// which the client does NOT retry (isRetryable is false) — it surfaces as a
/// hard failure. The old 240s default guaranteed that 524 for any session that
/// collided with a busy warm set. 85s leaves ~15s of margin and, like
/// `hold_ms`, keeps the fallback a retryable 503 instead of an edge timeout.
fn default_sched_hold_ms() -> u64 {
    85_000
}
/// Default `queue_max_secs`: one hour. A queued streaming request keeps its
/// connection alive with SSE comments, so the only hard limits are the client's
/// own patience and LiteLLM's `request_timeout` in front of the proxy.
fn default_queue_max_secs() -> u64 {
    3600
}
fn default_priority_ttl_secs() -> u64 {
    300
}
fn default_lease_high_secs() -> u64 {
    300
}
fn default_lease_background_secs() -> u64 {
    30
}
fn default_starvation_secs() -> u64 {
    600
}
fn default_child_lease_secs() -> u64 {
    30
}
fn default_slot_retention_secs() -> u64 {
    7 * 24 * 3600
}
/// Default `snapshot_refresh_secs`: rewrite a conversation's disk snapshot at
/// most every 10 minutes. Matches the new `idle_timeout_secs`, so a snapshot is
/// never more than one idle window out of date.
fn default_snapshot_refresh_secs() -> u64 {
    600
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

/// Atomically claim one of the N physical slot gates of a multi-slot
/// (`max_concurrent > 1`) model, and point the session's pin at the claimed
/// slot. Returns None when every slot is already busy.
///
/// This is the *only* concurrency limiter for multi-slot models. There is no
/// separate permit counter: a request holds exactly one slot gate from the
/// moment it is admitted until its stream completes, so the number of in-flight
/// requests can never exceed the number of slots, and no request can block on a
/// slot while occupying a concurrency slot (the old bug that let one busy slot
/// starve the others). The session's pin is only a preference — if its pinned
/// slot is busy it is re-pointed at whatever slot is actually free.
fn try_claim_slot(shared: &Shared, model: &ModelConfig, sid: Option<&str>) -> Option<usize> {
    let n = model.max_concurrent;
    if n == 0 {
        return None;
    }
    let pinned = sid.and_then(|s| {
        shared
            .session_slots
            .lock()
            .unwrap()
            .get(s)
            .map(|&(slot, _)| slot)
            .filter(|&slot| slot < n)
    });
    let mut busy = shared.slot_busy.lock().unwrap();
    // Prefer the session's existing slot when it is free, else the first free
    // slot. Re-pointing the pin means two live sessions can never be pinned to
    // the same busy slot while another slot sits idle.
    let slot = pinned
        .into_iter()
        .chain((0..n).filter(|&i| Some(i) != pinned))
        .find(|&i| !busy.get(i).copied().unwrap_or(true))?;
    if let Some(x) = busy.get_mut(slot) {
        *x = true;
    }
    drop(busy);
    if let Some(s) = sid {
        shared
            .session_slots
            .lock()
            .unwrap()
            .insert(s.to_string(), (slot, Instant::now()));
    }
    Some(slot)
}

/// Multi-slot admission: claim a free slot, holding the request server-side
/// (up to `sched_hold_ms`) until one frees. Returns None on timeout so the
/// caller can send a single retryable 503. Holding rather than 503-ing each
/// arrival keeps clients with a small retry budget alive, and unlike the old
/// permit counter a held request consumes no slot while it waits.
fn admit_multi_slot(shared: &Shared, model: &ModelConfig, sid: Option<&str>) -> Option<usize> {
    if let Some(slot) = try_claim_slot(shared, model, sid) {
        return Some(slot);
    }
    let cap = Duration::from_millis(shared.config.sched_hold_ms);
    let start = Instant::now();
    loop {
        let remaining = cap.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            return None;
        }
        // Wake on every release; the 250ms cap covers any missed notification.
        let wait = remaining.min(Duration::from_millis(250));
        let guard = shared.slot_busy.lock().unwrap();
        let _ = shared.slot_busy_cv.wait_timeout(guard, wait).unwrap();
        if let Some(slot) = try_claim_slot(shared, model, sid) {
            if start.elapsed() > Duration::from_secs(1) {
                eprintln!(
                    "  sched: held '{}' {:.0}s for a free slot, then admitted on slot {}",
                    sid.unwrap_or("-"),
                    start.elapsed().as_secs_f64(),
                    slot
                );
            }
            return Some(slot);
        }
    }
}

/// RAII guard for a claimed slot. Releases the gate — and marks the session's
/// KV dirty so the next eviction writes it out — on every exit path, including
/// errors before the request is ever forwarded.
struct SlotClaim {
    shared: Arc<Shared>,
    slot: usize,
    sid: Option<String>,
}
impl Drop for SlotClaim {
    fn drop(&mut self) {
        if let Some(ref s) = self.sid {
            mark_slot_complete(&self.shared, s, self.slot);
        }
        slot_gate_release(&self.shared, self.slot);
    }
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

/// Session priority lane, declared per request by the client via
/// `X-LLM-Priority: high|normal|background` (missing/unknown = normal).
///
/// Ordering matters: a lane may only evict a session in the same or a weaker
/// lane (`High < Normal < Background`), so an interactive turn never waits
/// behind a batch job, while a batch job can never push an interactive session
/// out of its warm spot. It is deliberately an enum, not a free number: a
/// numeric scale invites every client to send 0 and makes eviction between
/// equal values arbitrary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Priority {
    High,
    Normal,
    Background,
}

impl Priority {
    fn as_str(self) -> &'static str {
        match self {
            Priority::High => "high",
            Priority::Normal => "normal",
            Priority::Background => "background",
        }
    }
}

fn parse_priority(value: Option<&str>) -> Priority {
    match value.unwrap_or("").trim().to_ascii_lowercase().as_str() {
        "high" | "interactive" => Priority::High,
        "background" | "low" | "batch" => Priority::Background,
        _ => Priority::Normal,
    }
}

/// Per-lane lease and starvation policy, resolved once per request from the
/// global config.
struct LanePolicy {
    high: Duration,
    normal: Duration,
    background: Duration,
    /// A background request waiting this long is promoted to normal once, so a
    /// permanently busy interactive set cannot starve batch work forever.
    starvation: Duration,
}

impl LanePolicy {
    fn lease(&self, lane: Priority) -> Duration {
        match lane {
            Priority::High => self.high,
            Priority::Normal => self.normal,
            Priority::Background => self.background,
        }
    }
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
    /// Lane per session (last declared). Kept across evictions so an evicted
    /// high session is re-admitted ahead of normal traffic.
    lanes: HashMap<String, Priority>,
    /// First time each session was denied a warm spot; drives the background
    /// starvation promotion.
    outsider_since: HashMap<String, Instant>,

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
    /// True per session that is a subagent *child* (`x-opencode-parent-session-id`
    /// present). A child may never evict a root session, so a parent that spawned
    /// subagents keeps at least one warm spot while the family runs; roots are
    /// preferred victims when a child needs a spot.
    child: HashMap<String, bool>,
    /// Family (parent session id) -> the sibling *conversation* that currently
    /// owns the child lane, plus its last activity. Only one sibling subagent
    /// conversation of a family runs at a time: a different sibling is held until
    /// the active one has been quiet past its lease. The parent (root) is exempt
    /// and never blocked by this. Replaces the open fan-out, where six siblings
    /// interleaved on the single slot and every turn boundary cost a save and a
    /// restore.
    active_child: HashMap<String, (String, Instant)>,
}

impl Default for SchedState {
    fn default() -> Self {
        SchedState {
            admitted: Vec::new(),
            last_active: HashMap::new(),
            outsiders: Vec::new(),
            lanes: HashMap::new(),
            outsider_since: HashMap::new(),
            seen: Vec::new(),
            current: None,
            child: HashMap::new(),
            active_child: HashMap::new(),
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
    /// This is the *scheduling* id (`X-Session-ID`), i.e. the parent for a
    /// subagent family. It drives admission, not persistence: see `conv`.
    owner: Option<String>,
    /// Conversation whose KV currently occupies the slot
    /// (`x-opencode-session-id`, falling back to the scheduling id). Snapshot
    /// files are per conversation, and *every* conversation change is a real
    /// swap: sibling subagents share the scheduling id but have different
    /// histories, so each one's state is saved and restored on its own.
    conv: Option<String>,
    /// True when the slot is known to be empty (fresh spawn, or after a kill).
    empty: bool,
}

impl Default for SlotSwap {
    fn default() -> Self {
        SlotSwap {
            owner: None,
            conv: None,
            empty: true,
        }
    }
}

/// Per-slot persistence state for multi-slot (`max_concurrent > 1`) models.
/// `owner` is the session whose KV we last put in the slot; `dirty` marks that a
/// turn has completed since the slot's state was last written to disk (so an
/// eviction can skip a redundant save); `empty` is true only right after a fresh
/// spawn/kill, when the slot contents are known to be nothing. On adoption the
/// contents are unknown, so `empty = false` and the slot is never blindly
/// restored-over or attributed.
#[derive(Clone, Debug)]
struct SlotOcc {
    owner: Option<String>,
    dirty: bool,
    empty: bool,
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
    // and are admitted by claiming one of the N physical slot gates (see
    // `slot_busy`), so the number of in-flight requests can never exceed the
    // number of slots.
    llamacpp_lock: Mutex<()>,
    sched: Mutex<SchedState>,
    // Woken when scheduler state changes (admissions, evictions, stream
    // completions) so a held outsider re-checks for a free warm spot.
    sched_cv: Condvar,
    /// Sticky priority lane per session, with the time it was last declared.
    /// Client-controlled (`X-LLM-Priority`), decays to normal after
    /// `priority_ttl_secs`. Cleared with the scheduler on idle unload.
    priority: Mutex<HashMap<String, (Priority, Instant)>>,
    // Which session's KV currently occupies the serial llama-server slot
    // (`-np 1`, single slot). Drives disk save/restore on session switches.
    slot_swap: Mutex<SlotSwap>,
    /// Sessions whose KV has been loaded into the *current* llama-server process
    /// (so it may live in that process's RAM prompt cache). Cleared on
    /// spawn/kill/adopt. The proxy cannot query llama.cpp's prompt cache, so it
    /// tracks presence itself; the disk swap is skipped only for these sessions.
    ram_ready: Mutex<HashSet<String>>,
    /// Last observed prompt size per conversation, from the response usage
    /// block. Sizes the RAM entry of a conversation that has no snapshot yet
    /// (see `estimated_ram_bytes`).
    prompt_tokens: Mutex<HashMap<String, u64>>,
    /// Sessions whose KV currently sitting in the slot is *not* their own
    /// continuation (a title/aux call, an edited message or an undo re-evaluated
    /// the prompt from a different prefix). Saving that slot would overwrite the
    /// session's good snapshot with garbage, so the save is skipped and the next
    /// request restores instead.
    divergent: Mutex<HashSet<String>>,
    /// Sessions where a skipped disk swap produced a full re-prefill
    /// (`cached_tokens == 0`). They always get the disk guarantee again until a
    /// later request shows a RAM hit.
    ram_miss: Mutex<HashSet<String>>,
    /// Sessions whose disk snapshot was just restored into the slot for the
    /// request now in flight. Consumed once at the end of that response: if the
    /// request *still* re-evaluated its whole prompt, the snapshot cannot match
    /// this client's history at all (see `snapshot_bad`).
    restore_applied: Mutex<HashSet<String>>,
    /// Sessions whose snapshot was proven unable to match the client's history
    /// (a restore was applied and the request still re-evaluated everything).
    /// Replaying such a snapshot is pure loss: it overwrites the slot's correct
    /// KV with a state the prompt can never extend, so the next request pays
    /// another full re-prefill and re-arms the guard — one production session
    /// did 88 of those in five hours. While a session is listed here we never
    /// restore it, we always allow its slot to be saved (so the file gets
    /// rewritten with the slot's real state), and a later divergence is served
    /// from the live slot instead of a guaranteed-miss restore. The entry is
    /// cleared once a save refreshes the snapshot.
    snapshot_bad: Mutex<HashSet<String>>,
    /// For multi-slot (`max_concurrent > 1`) models: stable session id -> (slot,
    /// last-touched) pinning. llama.cpp otherwise routes by longest-common-prefix,
    /// so sessions that share a long system prompt collapse onto ONE slot,
    /// overwrite each other and serialize. Pinning keeps each session in its own
    /// warm slot. A session's pin is only a *preference*: when its slot is busy
    /// and another is free the pin is re-pointed (see `try_claim_slot`), so two
    /// live sessions never contend for one slot while another sits idle. Cleared
    /// on every backend teardown (the KV is gone with the process).
    session_slots: Mutex<HashMap<String, (usize, Instant)>>,
    /// Per-slot owner/dirty state for multi-slot persistence (see [`SlotOcc`]).
    slot_occ: Mutex<Vec<SlotOcc>>,
    /// Per-slot forward gate: a request holds `slot_busy[n]` from just before its
    /// save/restore swap until its stream completes, so a swap always runs
    /// against an idle slot and two sessions never mutate one slot at once.
    slot_busy: Mutex<Vec<bool>>,
    slot_busy_cv: Condvar,
    /// Raw request/response capture (`LLM_PROXY_CAPTURE_DIR`); None = disabled.
    capture_dir: Option<String>,
    capture_max_bytes: u64,
    /// Family access keys -> display name (`LLM_FAMILY_KEYS=name:key,...`).
    /// Checked after the admin key (`LLM_API_KEY`). Only the *name* is ever
    /// logged; the key itself stays in the env file. A request authenticated
    /// with a family key and carrying no `X-Session-ID` gets a synthesized
    /// stable id (`family-<name>`) so it still gets a warm spot and a disk
    /// snapshot instead of bypassing admission entirely.
    family_keys: HashMap<String, String>,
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
                        conv: None,
                        empty: false,
                    };
                    // Adopted backend: slot contents are unknown (possibly warm)
                    // for multi-slot models too, so mark them not-empty and never
                    // restore over them.
                    reset_slot_state(&shared, false);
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
                // Persist the resident multi-slot rotation before the KV dies,
                // so a switch back restores each session's own context.
                if let Some(model) = shared.config.models.get(&a.key) {
                    if model.max_concurrent > 1 {
                        save_all_slots(&shared, model, a.port);
                    }
                }
                kill_process_group(a.pid);
            }
        }
        // The KV cache dies with the process: drop per-session slot pins so a
        // returning session is not pinned to an index now holding another
        // session's (restored) KV. llama.cpp's token-verified LCP routing
        // re-establishes reuse on reload.
        shared.session_slots.lock().unwrap().clear();
        reset_slot_state(&shared, true);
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
                // Multi-slot snapshots are per session (`<sid>.bin`) and restored
                // lazily the first time each session returns (see
                // `maybe_swap_slot_multi`), so there is nothing to restore
                // eagerly here and no restore/re-prefill race to avoid.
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
                // Fresh llama-server: its slots are empty.
                *shared.slot_swap.lock().unwrap() = SlotSwap::default();
                reset_slot_state(&shared, true);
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
    let mut refresh_attempts: HashMap<String, Instant> = HashMap::new();
    loop {
        thread::sleep(Duration::from_secs(30));
        // Periodic snapshot backstop for the conversation resident in the slot
        // (a session that never switches out would otherwise never re-save).
        refresh_stale_snapshot(&shared, &mut refresh_attempts);
        // Prune slot snapshots roughly every 2 hours (240 × 30s ticks).
        prune_counter += 1;
        if prune_counter % 240 == 0 {
            prune_slots(&shared);
        }
        // Cap the raw capture dir every ~30 min when capture is enabled.
        if prune_counter % 60 == 0 {
            if let Some(dir) = shared.capture_dir.as_deref() {
                prune_capture(dir, shared.capture_max_bytes);
            }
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
                        save_all_slots(&shared, model, a.port);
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
            sc.lanes.clear();
            sc.outsider_since.clear();
            sc.seen.clear();
            sc.current = None;
            sc.active_child.clear();
            drop(sc);
            shared.priority.lock().unwrap().clear();
            // Next load spawns an empty slot.
            *shared.slot_swap.lock().unwrap() = SlotSwap::default();
            reset_slot_state(&shared, true);
            shared.ram_ready.lock().unwrap().clear();
            // The KV is gone with the process: pins are meaningless, and the
            // per-slot owner map would be stale, so clear it.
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
///
/// Sibling subagents of one family are serialised inside their single warm spot:
/// one conversation holds the *child lane* until it has been quiet past
/// `child_lease`, and a different sibling is denied until then. The family's own
/// session is exempt (root, or a subagent that has children of its own), so it
/// can always go in between two child turns.
fn sched_admit(
    sched: &mut SchedState,
    sid: &str,
    conv: Option<&str>,
    max_sessions: usize,
    lane: Priority,
    policy: &LanePolicy,
    is_root: bool,
    child_lease: Duration,
) -> (bool, u64) {
    let now = Instant::now();
    let conv = conv.unwrap_or(sid);
    // `own` is the family's own session: its own id arriving as the conversation
    // key. That covers both a root and a subagent that has spawned its own
    // children (OpenCode sends a subagent-parent its own id as
    // `x-opencode-session-id`), so a parent nested under another parent is still
    // exempt from the child lane.
    let own = conv == sid;
    sched.lanes.insert(sid.to_string(), lane);
    sched.child.insert(sid.to_string(), !is_root);

    // Child lane: a family runs one sibling conversation at a time. The active
    // sibling keeps it across its turns (that is what keeps them warm in place),
    // and a sibling takes over once the active one has been quiet past its lease.
    // The family's own session is exempt: it always gets in, and taking the slot
    // from a child only costs a save+restore, not a prefill.
    if !own {
        if let Some((active, last)) = sched.active_child.get(sid) {
            if active != conv && now.saturating_duration_since(*last) < child_lease {
                // Held, not bounced: the family is already `seen`, so the caller
                // queues this request and re-checks on its 250ms cadence.
                return (false, NEWCOMER_WAIT_STEP_SECS);
            }
        }
    }

    let (admit, retry) = sched_admit_session(sched, sid, max_sessions, lane, policy);
    if admit && !own {
        if let Some((active, _)) = sched.active_child.get(sid) {
            if active != conv {
                eprintln!(
                    "  sched: child lane '{}' -> '{}' (previous sibling quiet past lease)",
                    active, conv
                );
            }
        }
        sched
            .active_child
            .insert(sid.to_string(), (conv.to_string(), now));
    }
    (admit, retry)
}

fn sched_admit_session(
    sched: &mut SchedState,
    sid: &str,
    max_sessions: usize,
    lane: Priority,
    policy: &LanePolicy,
) -> (bool, u64) {
    let now = Instant::now();

    if let Some(pos) = sched.admitted.iter().position(|s| s == sid) {
        sched.admitted.remove(pos);
        sched.admitted.insert(0, sid.to_string());
        sched.last_active.insert(sid.to_string(), now);
        sched.outsiders.retain(|s| s != sid);
        sched.outsider_since.remove(sid);
        mark_seen(sched, sid);
        return (true, 0);
    }

    if sched.admitted.len() < max_sessions {
        sched.admitted.insert(0, sid.to_string());
        sched.last_active.insert(sid.to_string(), now);
        sched.outsiders.retain(|s| s != sid);
        sched.outsider_since.remove(sid);
        mark_seen(sched, sid);
        return (true, 0);
    }

    // Starvation guard: a background request that has waited long enough is
    // treated as normal for this decision, so an always-busy interactive set
    // cannot starve batch work forever. The declared lane is unchanged.
    let mut effective = lane;
    if effective == Priority::Background {
        if let Some(since) = sched.outsider_since.get(sid) {
            if now.saturating_duration_since(*since) >= policy.starvation {
                effective = Priority::Normal;
                eprintln!(
                    "  sched: '{}' background promoted to normal after {}s of waiting",
                    sid,
                    policy.starvation.as_secs()
                );
            }
        }
    }

    // Full: evict the weakest admitted session whose own lane lease has lapsed
    // and which is not currently streaming. A lane may only evict the same or a
    // weaker lane (High < Normal < Background): high never yields to normal or
    // background, background only displaces background.
    //
    // Subagent children form a second, structural tier below the roots: a child
    // never evicts a root (the parent keeps its warm spot while its subagents
    // run), and a root always prefers a child as its victim. Otherwise the lane
    // and lease rules are unchanged.
    let incoming_child = *sched.child.get(sid).unwrap_or(&false);
    let current = sched.current.as_deref();
    let mut best: Option<(usize, Priority, Instant, bool)> = None;
    for (pos, s) in sched.admitted.iter().enumerate() {
        if Some(s.as_str()) == current {
            continue;
        }
        let cand_child = *sched.child.get(s).unwrap_or(&false);
        if !cand_child && incoming_child {
            continue;
        }
        let cand_lane = *sched.lanes.get(s).unwrap_or(&Priority::Normal);
        if cand_lane < effective {
            continue;
        }
        let last = sched.last_active.get(s).copied().unwrap_or(now);
        if now.saturating_duration_since(last) < policy.lease(cand_lane) {
            continue;
        }
        let better = match best {
            None => true,
            Some((_, bl, bt, bc)) => {
                if cand_child != bc {
                    cand_child
                } else {
                    cand_lane > bl || (cand_lane == bl && last < bt)
                }
            }
        };
        if better {
            best = Some((pos, cand_lane, last, cand_child));
        }
    }
    if let Some((pos, cand_lane, _, _)) = best {
        let evicted = sched.admitted.remove(pos);
        sched.last_active.remove(&evicted);
        sched.admitted.insert(0, sid.to_string());
        sched.last_active.insert(sid.to_string(), now);
        sched.outsiders.retain(|s| s != sid);
        sched.outsider_since.remove(sid);
        mark_seen(sched, sid);
        eprintln!(
            "  sched: evicted '{}' (prio {}, idle past lease), admitted '{}' (prio {})",
            evicted,
            cand_lane.as_str(),
            sid,
            lane.as_str()
        );
        return (true, 0);
    }

    // Deny: register the outsider (and the first denial time, for the
    // starvation guard), escalate Retry-After by arrival rank.
    sched.outsider_since.entry(sid.to_string()).or_insert(now);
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
/// Also renews the child lane when this request belongs to the sibling that owns
/// it, so a 200s generation does not hand the lane to a waiting sibling.
fn renew_session(shared: &Shared, sid: &str, conv: Option<&str>) {
    let mut sc = shared.sched.lock().unwrap();
    if sc.current.as_deref() == Some(sid) {
        sc.current = None;
    }
    sc.last_active.insert(sid.to_string(), Instant::now());
    let conv = conv.unwrap_or(sid);
    if let Some((active, last)) = sc.active_child.get_mut(sid) {
        if active == conv {
            *last = Instant::now();
        }
    }
    // A stream completed: wake any held outsider so it can re-check for a slot.
    shared.sched_cv.notify_all();
}

/// Record a client-declared priority lane for a session and drop entries older
/// than the TTL, so the map cannot grow without bound.
fn note_priority(shared: &Shared, sid: &str, lane: Priority) {
    let ttl = Duration::from_secs(shared.config.priority_ttl_secs);
    let mut m = shared.priority.lock().unwrap();
    m.retain(|_, (_, since)| since.elapsed() < ttl);
    m.insert(sid.to_string(), (lane, Instant::now()));
}

/// Current lane for a session: the last declared one while the TTL holds,
/// otherwise normal.
fn priority_for(shared: &Shared, sid: &str) -> Priority {
    let ttl = Duration::from_secs(shared.config.priority_ttl_secs);
    let m = shared.priority.lock().unwrap();
    match m.get(sid) {
        Some((lane, since)) if since.elapsed() < ttl => *lane,
        _ => Priority::Normal,
    }
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

/// Case-insensitive request-header lookup, trimmed, empty values dropped.
fn header_value(request: &tiny_http::Request, name: &'static str) -> Option<String> {
    request
        .headers()
        .iter()
        .find(|h| h.field.equiv(name))
        .map(|h| h.value.as_str().trim().to_string())
        .filter(|v| !v.is_empty())
}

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
fn session_has_disk_state(model: &ModelConfig, sid: &str, conv: Option<&str>) -> bool {
    let Some(dir) = &model.slot_save_path else {
        return false;
    };
    let has = |key: &str| Path::new(dir).join(format!("{}.bin", slot_stem(key))).exists();
    // Conversations own the snapshots; fall back to the scheduling id for
    // clients that do not send a per-conversation id.
    conv.is_some_and(has) || has(sid)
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
/// trusting the RAM prompt cache and fall back to the disk swap.
///
/// 50% (was 70%, measured 2026-11-24): the estimate below is now accurate for
/// the live entry, which leaves this purely as headroom for the checkpoints,
/// the queued-but-not-admitted sessions and llama.cpp's own bookkeeping. At 70%
/// the cache sat at 14.3 GiB of 16.4 GiB and evicted entries
/// (`making room for prompt cache entry`), and 6 of 31 RAM-warm skips missed.
const RAM_SWAP_MARGIN_PCT: u64 = 50;

/// Live RAM prompt-cache entry size relative to the on-disk snapshot.
///
/// Measured on the 3090 box (2026-11-24): a 136k-token conversation's snapshot
/// file is 2,857 MiB while llama-server reports the live entry as
/// `3,095.5 + 537.3 (draft) = 3,632.8 MiB`, and a 139k one is 3,975.5 MiB
/// against a ~3,136 MiB file. The MTP draft state rides along in RAM but is
/// saved compressed, so the file understates the live entry by ~1.28x.
const RAM_ENTRY_INFLATION_PCT: u64 = 130;

/// Per-token size of a saved sequence state, measured on this box.
///
/// Qwen4-35B-A3B: a 106k-token conversation saves a 1.42 GB file, i.e. ~13.4
/// KiB/token (the 27B hybrid was ~22 KiB/token). Used only as a fallback for a
/// conversation that has no snapshot on disk yet, so a small over-estimate is
/// safe: it takes the disk path rather than guessing RAM-warm.
const SNAPSHOT_BYTES_PER_TOKEN: u64 = 13_600;

/// Bytes of RAM prompt cache a conversation is expected to occupy once served:
/// the snapshot size scaled up to the live entry (draft KV included, see
/// `RAM_ENTRY_INFLATION_PCT`).
///
/// A conversation with no snapshot yet (first switch-out never happened, or the
/// file was pruned) used to estimate as 0, so a rotation of brand-new deep
/// subagents looked tiny and the switch skipped the disk. 2026-12-08: the day
/// before, 633 such skips ran against an estimate of 2.7 of 8 GiB while the
/// entries were 1.4-2.6 GB each, and 149 requests paid a full 30-50s prefill.
/// Fall back to the last observed prompt size instead; `None` means neither is
/// known, and the caller must not trust the RAM cache.
fn estimated_ram_bytes(
    model: &ModelConfig,
    sid: &str,
    prompt_tokens: Option<u64>,
) -> Option<u64> {
    let snap = snapshot_bytes(model, sid);
    if snap > 0 {
        return Some(pct_of_bytes(snap, RAM_ENTRY_INFLATION_PCT));
    }
    let toks = prompt_tokens?;
    if toks == 0 {
        return None;
    }
    Some(pct_of_bytes(
        toks.saturating_mul(SNAPSHOT_BYTES_PER_TOKEN),
        RAM_ENTRY_INFLATION_PCT,
    ))
}

/// `pct` percent of `bytes`, rounded down. Multiply before dividing so a MiB-
/// sized value does not lose precision to integer truncation.
fn pct_of_bytes(bytes: u64, pct: u64) -> u64 {
    bytes.saturating_mul(pct) / 100
}

/// The RAM prompt-cache budget the warm set may use, in bytes.
fn ram_budget_bytes(budget_mib: u64) -> u64 {
    pct_of_bytes(budget_mib.saturating_mul(1024 * 1024), RAM_SWAP_MARGIN_PCT)
}

/// `(total, limit)` for a set of already-inflated per-session sizes. Pure so
/// the accounting is unit-testable without a backend or a slot directory.
fn warm_set_bytes(sizes: &[u64], budget_mib: u64) -> (u64, u64) {
    (sizes.iter().sum(), ram_budget_bytes(budget_mib))
}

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
    // A conversation whose size is unknown (no snapshot, never seen a prompt)
    // must not be assumed to fit: that is how a RAM-warm skip turned into a
    // full re-prefill.
    let Some(sizes) = warm_set_sizes(shared, model) else {
        return false;
    };
    let (total, limit) = warm_set_bytes(&sizes, budget_mib);
    total > 0 && total <= limit
}

/// Inflated per-session sizes for the admitted set plus the current owner.
/// `None` when any of them cannot be sized (see `estimated_ram_bytes`).
fn warm_set_sizes(shared: &Shared, model: &ModelConfig) -> Option<Vec<u64>> {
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
    let prompt_tokens = shared.prompt_tokens.lock().unwrap();
    ids.iter()
        .map(|s| estimated_ram_bytes(model, s, prompt_tokens.get(s).copied()))
        .collect()
}

/// The warm-set estimate in MiB, for the switch log line. Only called on the
/// RAM-warm path, where every size is known.
fn warm_set_estimate_mib(shared: &Shared, model: &ModelConfig) -> u64 {
    warm_set_sizes(shared, model)
        .map(|sizes| sizes.iter().sum::<u64>() / (1024 * 1024))
        .unwrap_or(0)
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

/// What a slot switch should do, decided purely from the slot's recorded state
/// so it can be unit-tested without a backend.
#[derive(Debug, PartialEq)]
struct SwapPlan {
    /// Session id whose KV must be written to disk before it is overwritten.
    save_prev: Option<String>,
    /// Restore the incoming session's snapshot into the slot.
    restore: bool,
}

fn plan_swap(
    prev: Option<&str>,
    prev_dirty: bool,
    prev_empty: bool,
    sid: &str,
    snapshot_exists: bool,
) -> SwapPlan {
    // Same session: keep the slot warm, no disk traffic at all.
    if prev == Some(sid) {
        return SwapPlan {
            save_prev: None,
            restore: false,
        };
    }
    // A different (or unknown) occupant: snapshot it if it changed since the
    // last save. Only a *known, dirty* owner is worth a disk write.
    let save_prev = match prev {
        Some(p) if prev_dirty => Some(p.to_string()),
        _ => None,
    };
    // Restore ours when the slot's contents are safe to overwrite: either it is
    // freshly empty, or it held a different known owner we are evicting. An
    // adopted slot (`prev == None`, `empty == false`) has unknown contents and
    // is never clobbered.
    let restore = (prev_empty || prev.is_some()) && snapshot_exists;
    SwapPlan { save_prev, restore }
}

/// Release a claimed slot gate and wake any held admission. Ownership of a
/// claimed slot is tracked by [`SlotClaim`]; this is also used by tests.
fn slot_gate_release(shared: &Shared, slot_id: usize) {
    let mut b = shared.slot_busy.lock().unwrap();
    if let Some(x) = b.get_mut(slot_id) {
        *x = false;
    }
    shared.slot_busy_cv.notify_all();
}

/// A turn finished on `slot_id`: mark the owner's KV as changed so the next
/// eviction (or unload) writes it out.
fn mark_slot_complete(shared: &Shared, sid: &str, slot_id: usize) {
    let mut occ = shared.slot_occ.lock().unwrap();
    if let Some(o) = occ.get_mut(slot_id) {
        if o.owner.as_deref() == Some(sid) {
            o.dirty = true;
        }
    }
}

/// Reset all per-slot persistence state. `empty = true` after a fresh spawn or
/// after a kill (KV gone); `empty = false` on adoption (contents unknown).
fn reset_slot_state(shared: &Shared, empty: bool) {
    {
        let mut occ = shared.slot_occ.lock().unwrap();
        for o in occ.iter_mut() {
            *o = SlotOcc {
                owner: None,
                dirty: false,
                empty,
            };
        }
    }
    {
        let mut b = shared.slot_busy.lock().unwrap();
        for x in b.iter_mut() {
            *x = false;
        }
    }
    shared.slot_busy_cv.notify_all();
}

/// Multi-slot session persistence. Called with `slot_id`'s gate held (so the
/// slot is idle) whenever a request is about to be forwarded there:
///   - if the slot already holds this session, do nothing (stay warm in RAM);
///   - otherwise snapshot the outgoing owner to `<sid>.bin` if it changed, then
///     restore this session's `<sid>.bin` if one exists.
/// Session-named (not per-slot-index) so a returning session recovers *its own*
/// context instead of whatever last occupied the slot.
fn maybe_swap_slot_multi(shared: &Shared, model: &ModelConfig, sid: &str, slot_id: usize, port: u16) {
    let Some(dir) = &model.slot_save_path else {
        return;
    };
    if !Path::new(dir).is_dir() {
        return;
    }

    let (prev, prev_dirty, prev_empty) = {
        let occ = shared.slot_occ.lock().unwrap();
        match occ.get(slot_id) {
            Some(o) => (o.owner.clone(), o.dirty, o.empty),
            None => (None, false, true),
        }
    };

    let snapshot = Path::new(dir).join(format!("{}.bin", slot_stem(sid)));
    // A snapshot already proven not to match this client's history is never
    // replayed (see `snapshot_bad`).
    let restorable =
        snapshot.exists() && !shared.snapshot_bad.lock().unwrap().contains(sid);
    let plan = plan_swap(
        prev.as_deref(),
        prev_dirty,
        prev_empty,
        sid,
        restorable,
    );

    if let Some(ref p) = plan.save_prev {
        let fname = format!("{}.bin", slot_stem(p));
        eprintln!("  slotsync: evict '{}' -> {} (slot {})", p, fname, slot_id);
        slot_save_restore_id(port, slot_id, "save", &fname);
        shared.snapshot_bad.lock().unwrap().remove(p.as_str());
    }
    if plan.restore {
        eprintln!("  slotsync: restore '{}' into slot {}", sid, slot_id);
        slot_save_restore_id(port, slot_id, "restore", &format!("{}.bin", slot_stem(sid)));
        shared.restore_applied.lock().unwrap().insert(sid.to_string());
    }

    let mut occ = shared.slot_occ.lock().unwrap();
    if let Some(o) = occ.get_mut(slot_id) {
        *o = SlotOcc {
            owner: Some(sid.to_string()),
            dirty: false,
            empty: false,
        };
    }
}

/// Persist the owner of every slot of a multi-slot (`max_concurrent > 1`) model
/// to `<slot_save_path>/<sid>.bin`, but only for owners with unsaved changes.
/// Called before an idle unload so the resident rotation survives the process
/// being killed. Per-session names so the next load restores each session's own
/// context lazily when it returns (see [`maybe_swap_slot_multi`]).
fn save_all_slots(shared: &Shared, model: &ModelConfig, port: u16) {
    let Some(dir) = &model.slot_save_path else {
        return;
    };
    if !Path::new(dir).is_dir() {
        return;
    }
    let occ: Vec<SlotOcc> = shared.slot_occ.lock().unwrap().clone();
    for (slot_id, o) in occ.iter().enumerate() {
        if let Some(ref sid) = o.owner {
            if o.dirty {
                let fname = format!("{}.bin", slot_stem(sid));
                eprintln!("  slotsync: unload save '{}' -> {} (slot {})", sid, fname, slot_id);
                slot_save_restore_id(port, slot_id, "save", &fname);
            }
        }
    }
}

/// On a serial-lock session switch, persist the outgoing conversation's KV to
/// disk and restore the incoming conversation's — UNLESS the whole warm rotation
/// fits the RAM prompt cache, in which case the disk round-trip is skipped and
/// llama.cpp serves the switch from RAM. Returns true when the disk swap was
/// skipped.
/// No-op (returns false) unless the model has `slot_save_path` configured.
///
/// `sid` is the scheduling key (`X-Session-ID`, the parent for a subagent
/// family); `conv` is the conversation key (`x-opencode-session-id`) used for
/// the snapshot filename. Persistence is keyed by **conversation**: sibling
/// subagents share `sid` but have different histories, so a sibling switch is a
/// real swap (save the outgoing conversation, restore the incoming one). Only
/// consecutive requests of the *same* conversation stay warm in place — that
/// matters for hybrid-recurrent models, where a restore clears the slot's
/// in-RAM context checkpoints.
fn maybe_swap_slot(
    shared: &Shared,
    model: &ModelConfig,
    sid: &str,
    conv: Option<&str>,
    port: u16,
) -> bool {
    let Some(dir) = &model.slot_save_path else {
        return false;
    };
    if model.engine != "llamacpp" || model.max_concurrent > 1 {
        return false;
    }

    let conv = conv.unwrap_or(sid);
    let stem = slot_stem(conv);
    let snapshot = Path::new(dir).join(format!("{}.bin", stem));

    // Claim the slot for this session/conversation, and read what it held.
    let (prev, prev_conv, slot_empty) = {
        let mut sw = shared.slot_swap.lock().unwrap();
        let p = sw.owner.clone();
        let pc = sw.conv.clone();
        let e = sw.empty;
        sw.owner = Some(sid.to_string());
        sw.conv = Some(conv.to_string());
        sw.empty = false;
        (p, pc, e)
    };

    // A *different conversation* needs a real swap even under the same
    // scheduling id: sibling subagents share `X-Session-ID` but have different
    // histories. Only consecutive requests of the same conversation stay warm
    // in place.
    let had_prev = slot_holds_other_conversation(prev_conv.as_deref(), prev.as_deref(), conv);
    let swap_start = Instant::now();

    // Snapshot backstop, *before* any skip decision: keep the outgoing
    // conversation's disk snapshot fresh enough to be a cheap resume point, but
    // rewrite it only when it is missing or older than `snapshot_refresh_secs`.
    // A rewrite costs ~2.5 GiB of NVMe per switch; a stale snapshot costs only
    // the delta since it was taken (the restore resumes at its last context
    // checkpoint), so bounded staleness is the cheaper half of that trade.
    if had_prev {
        // The outgoing conversation's in-slot KV is worthless if its last
        // request diverged (title/aux call, undo, edited message): saving it
        // would replace a good snapshot with garbage. Keep the snapshot and let
        // that conversation restore it on its next request. A divergent
        // conversation with no snapshot has nothing to protect, so its live
        // state is saved instead (see `keep_divergent_snapshot`).
        let leaving = prev_conv.clone().or_else(|| prev.clone());
        if let Some(ref leaving) = leaving {
            let divergent = shared.divergent.lock().unwrap().contains(leaving);
            let snap_path = Path::new(dir).join(format!("{}.bin", slot_stem(leaving)));
            let have_snapshot = snap_path.exists();
            let snap_age = snapshot_age_secs(&snap_path);
            if keep_divergent_snapshot(divergent, have_snapshot) {
                eprintln!(
                    "  slotswap: '{}' — slot holds a divergent prompt, keeping its snapshot",
                    leaving
                );
            } else if have_snapshot && snap_age < shared.config.snapshot_refresh_secs {
                eprintln!(
                    "  slotswap: '{}' — snapshot {}s old (refresh {}s), keeping it (no write)",
                    leaving, snap_age, shared.config.snapshot_refresh_secs
                );
            } else {
                if divergent {
                    eprintln!(
                        "  slotswap: '{}' — divergent prompt and no snapshot, saving the live state",
                        leaving
                    );
                }
                slot_save_restore(port, "save", &format!("{}.bin", slot_stem(leaving)));
                // The slot's real state is on disk again: whatever made the old
                // snapshot unusable no longer applies.
                shared.snapshot_bad.lock().unwrap().remove(leaving.as_str());
            }
        }
    }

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
    let disowned = shared.ram_miss.lock().unwrap().contains(conv);
    if !shared.config.slot_swap_always
        && !slot_empty
        && ready
        && !disowned
        && ram_holds_warm_set(shared, model)
    {
        eprintln!(
            "  slotswap: '{}' — RAM-warm, skipping disk (warm set fits {} of {} MiB cache-ram)",
            sid,
            warm_set_estimate_mib(shared, model),
            cache_ram_mib(model).unwrap_or(0)
        );
        shared.ram_ready.lock().unwrap().insert(sid.to_string());
        return true;
    }

    // A request from the *same* conversation can still leave the slot
    // untrustworthy: a divergent prompt (undo, edited message, title/aux call)
    // overwrites the KV and its checkpoints, so the conversation's own
    // continuation is no longer extendable in place. The divergence guard marks
    // that conversation; honour it with a disk restore.
    let known_occupant = had_prev || prev.as_deref() == Some(sid);
    let forced_restore = known_occupant && shared.ram_miss.lock().unwrap().remove(conv);

    // Restore this conversation's state if we have a snapshot for it and the
    // slot is empty (fresh spawn / post-kill) or holds a different conversation
    // we are evicting. Never restore over an unknown/adopted slot, and never
    // replay a snapshot that already failed to match this client's history: that
    // only overwrites the slot's freshly-prefilled (correct) KV and buys another
    // full re-prefill.
    let bad_snapshot = shared.snapshot_bad.lock().unwrap().contains(conv);
    let restored = !bad_snapshot
        && snapshot.exists()
        && (slot_empty || had_prev || forced_restore);
    if restored {
        slot_save_restore(port, "restore", &format!("{}.bin", stem));
        shared.divergent.lock().unwrap().remove(conv);
        // One shot: the response decides whether the restore actually matched.
        shared.restore_applied.lock().unwrap().insert(conv.to_string());
    }
    if had_prev || forced_restore {
        eprintln!(
            "  slotswap: '{}'{} — disk swap {}ms (restored={}, forced={}, divergence_guard={})",
            sid,
            if conv == sid {
                String::new()
            } else {
                format!(" conv '{}'", conv)
            },
            swap_start.elapsed().as_millis(),
            restored,
            shared.config.slot_swap_always,
            forced_restore
        );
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
    let (owner, conv) = {
        let sw = shared.slot_swap.lock().unwrap();
        (sw.owner.clone(), sw.conv.clone())
    };
    let Some(owner) = owner else {
        return;
    };
    let conv = conv.unwrap_or_else(|| owner.clone());
    if !Path::new(dir).is_dir() {
        return;
    }
    slot_save_restore(port, "save", &format!("{}.bin", slot_stem(&conv)));
    // The snapshot now matches the slot, so a previous "cannot match this
    // client's history" verdict no longer holds.
    shared.snapshot_bad.lock().unwrap().remove(&conv);
}

/// Refresh the resident slot's disk snapshot when it has gone stale.
///
/// The save inside `maybe_swap_slot` only runs at a session/completion switch,
/// so a conversation that keeps owning the slot never re-saves and its snapshot
/// can age for hours. This is the periodic backstop: on an idle tick, if the
/// slot's owner has a snapshot older than `snapshot_refresh_secs`, take the
/// serial lock **non-blocking** (so no request is executing) and write it.
///
/// Note what this does and does not use: llama.cpp exposes no way to serialize
/// a `--cache-ram` entry, so a cached *other* session cannot be flushed. What is
/// saveable is the resident slot, which holds the deepest state of its owner —
/// exactly what the snapshot should contain. So a snapshot is always at most
/// `snapshot_refresh_secs` old for the session in the slot, and at most one
/// switch (or one unload) old for the rest.
fn refresh_stale_snapshot(shared: &Shared, last_attempt: &mut HashMap<String, Instant>) {
    // Cheap pre-check first, so the only log lines are for a conversation that
    // genuinely needs a save (no per-tick noise when everything is fresh).
    let Some(conv) = shared.slot_swap.lock().unwrap().conv.clone() else {
        return;
    };
    let port = match shared.slot.lock().unwrap().active.as_ref() {
        Some(a) => a.port,
        None => return,
    };
    let Some(model) = shared.config.models.values().find(|m| m.port == port) else {
        return;
    };
    if model.engine != "llamacpp" || model.max_concurrent > 1 {
        return;
    }
    let Some(dir) = &model.slot_save_path else {
        return;
    };
    let stem = slot_stem(&conv);
    let path = Path::new(dir).join(format!("{}.bin", stem));
    let age = snapshot_age_secs(&path);
    if age < shared.config.snapshot_refresh_secs {
        return;
    }
    // A divergent slot holds a foreign prompt: saving it would poison the
    // conversation's good snapshot.
    if shared.divergent.lock().unwrap().contains(&conv) {
        return;
    }
    if let Some(t) = last_attempt.get(&conv) {
        if t.elapsed() < Duration::from_secs(300) {
            return;
        }
    }
    // A held lock means a request is executing or queued: wait for a quieter
    // tick rather than delaying it with a multi-GiB write.
    let age_txt = if age == u64::MAX {
        "no snapshot".to_string()
    } else {
        format!("snapshot {}s old", age)
    };
    let Ok(_guard) = shared.llamacpp_lock.try_lock() else {
        eprintln!(
            "  slotrefresh: '{}' — {}, but the slot is busy, next tick",
            conv, age_txt
        );
        return;
    };
    if shared.slot.lock().unwrap().in_flight > 0 {
        return;
    }
    last_attempt.insert(conv.clone(), Instant::now());
    if slot_save_restore(port, "save", &format!("{}.bin", stem)) {
        eprintln!(
            "  slotrefresh: '{}' — periodic save ({}, refresh {}s)",
            conv, age_txt, shared.config.snapshot_refresh_secs
        );
        shared.snapshot_bad.lock().unwrap().remove(conv.as_str());
    } else {
        eprintln!("  slotrefresh: '{}' — periodic save FAILED, backing off", conv);
    }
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

    // 3) Drop prompt-size bookkeeping for conversations that no longer have a
    //    snapshot, so the map cannot grow without bound. A conversation that
    //    is still warm is re-measured on its next response anyway.
    {
        let mut known = shared.prompt_tokens.lock().unwrap();
        if !known.is_empty() {
            let mut have: HashSet<String> = HashSet::new();
            for &dir in &dirs {
                if let Ok(rd) = fs::read_dir(dir) {
                    for e in rd.flatten() {
                        let n = e.file_name().to_string_lossy().to_string();
                        if let Some(stem) = n.strip_suffix(".bin") {
                            have.insert(stem.to_string());
                        }
                    }
                }
            }
            known.retain(|sid, _| have.contains(sid));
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

/// Where a completion response goes.
///
/// `Respond` is the normal path: the head is written by tiny_http when the
/// backend answers. `Stream` means the proxy already took the socket over to
/// keep a queued request alive (see `begin_sse_stream`), so the 200 +
/// `text/event-stream` head is on the wire and only body bytes can be written.
enum Output {
    Respond(tiny_http::Request),
    Stream(Box<dyn Write + Send + 'static>),
}

/// Minimal HTTP/1.1 chunked encoder for the queue path.
///
/// The response head is written by hand (it has to exist *before* the wait), so
/// tiny_http's own chunked encoder is not involved. A close-delimited body is
/// not an option: HTTP/2 gateways reject it (Cloudflare closes the stream with
/// INTERNAL_ERROR) and an in-path proxy can end up buffering the whole stream.
struct ChunkedWriter {
    inner: Box<dyn Write + Send + 'static>,
    finished: bool,
}

impl ChunkedWriter {
    fn new(inner: Box<dyn Write + Send + 'static>) -> Self {
        ChunkedWriter {
            inner,
            finished: false,
        }
    }

    fn finish(&mut self) {
        if !self.finished {
            let _ = self.inner.write_all(b"0\r\n\r\n");
            let _ = self.inner.flush();
            self.finished = true;
        }
    }
}

impl Write for ChunkedWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        self.inner
            .write_all(format!("{:x}\r\n", buf.len()).as_bytes())?;
        self.inner.write_all(buf)?;
        self.inner.write_all(b"\r\n")?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

impl Drop for ChunkedWriter {
    fn drop(&mut self) {
        self.finish();
    }
}

/// Take over the connection and put an SSE response head on the wire *before*
/// the request waits for a slot.
///
/// This is what lets sessions queue instead of dying: `undici` (opencode's
/// fetch) aborts a request that has received no response headers after 300s,
/// and that abort is not retryable. Once the head is out, that timer stops; the
/// body stays open for as long as the queue needs it and the client just waits
/// for events.
fn begin_sse_stream(request: tiny_http::Request) -> Option<Box<dyn Write + Send + 'static>> {
    let mut raw = request.into_writer();
    let head: &[u8] = b"HTTP/1.1 200 OK\r\n\
Content-Type: text/event-stream\r\n\
Cache-Control: no-cache\r\n\
Transfer-Encoding: chunked\r\n\
X-Accel-Buffering: no\r\n\r\n";
    // The head itself is written raw; only the body is chunk-framed.
    if raw.write_all(head).is_err() {
        return None;
    }
    let mut w = ChunkedWriter::new(raw);
    if w.write_all(&queue_heartbeat()).is_err() || w.flush().is_err() {
        return None;
    }
    Some(Box::new(w))
}

/// One SSE comment batch, flushed so it reaches the client (and the edge)
/// immediately.
fn pump_queue_keepalive(w: &mut (dyn Write + Send)) -> bool {
    w.write_all(&queue_heartbeat()).is_ok() && w.flush().is_ok()
}

/// Sink for an error once the request may already be streaming. With the SSE
/// head on the wire a status code is no longer possible, so emit an
/// OpenAI-shaped error event (clients surface it as a failed request) and close
/// the stream; otherwise respond normally.
fn fail_out(
    request: Option<tiny_http::Request>,
    queued: &mut Option<Box<dyn Write + Send + 'static>>,
    status: u16,
    etype: &str,
    message: &str,
    retry_secs: Option<u64>,
) {
    if let Some(w) = queued.as_mut() {
        let payload = json!({
            "error": {
                "type": etype,
                "message": message,
                "retryable": retry_secs.is_some(),
            }
        });
        let _ = write!(w, "data: {}\n\n", payload);
        let _ = w.flush();
        return;
    }
    if let Some(r) = request {
        respond_error(r, status, etype, message, retry_secs);
    }
}

/// `fail_out` for the usual busy/unavailable case.
fn fail_503(
    request: Option<tiny_http::Request>,
    queued: &mut Option<Box<dyn Write + Send + 'static>>,
    body: &str,
    retry_secs: u64,
) {
    fail_out(
        request,
        queued,
        503,
        "service_unavailable",
        body,
        Some(retry_secs),
    );
}

/// Move the request into an `Output`: the untouched HTTP request when we still
/// own the head, else the socket the queue path already took over.
fn take_out(
    request: &mut Option<tiny_http::Request>,
    queued: &mut Option<Box<dyn Write + Send + 'static>>,
) -> Option<Output> {
    match request.take() {
        Some(r) => Some(Output::Respond(r)),
        None => queued.take().map(Output::Stream),
    }
}

/// True when the body asks for an SSE stream (`"stream": true`). Only those can
/// be queued: a buffered JSON client cannot be kept alive with SSE comments.
fn body_wants_stream(body: &[u8]) -> bool {
    serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|v| v.get("stream").and_then(Value::as_bool))
        .unwrap_or(false)
}

/// Reader wrapper that runs a callback once the stream is exhausted (or
/// dropped), used to release the per-model in-flight refcount exactly when the
/// client has received the whole stream.
// ---------------------------------------------------------------------------
// Raw request/response capture (env-gated, off by default)
// ---------------------------------------------------------------------------

/// Stable, filesystem-safe capture tag: `<ts_ms>_<session>_<hash8>`.
fn capture_tag(ts_ms: u64, sid: Option<&str>, body: &[u8]) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    body.hash(&mut h);
    let sid_tag = sid.map(slot_stem).unwrap_or_else(|| "nosession".to_string());
    format!("{}_{}_{:08x}", ts_ms, sid_tag, h.finish() as u32)
}

/// Metadata for one captured exchange; the completion line (with byte count and
/// the backend-reported `cached_tokens`) is written when `CaptureReader` drops.
struct Capture {
    tag: String,
    ts_ms: u64,
    sid: Option<String>,
    slot: Option<usize>,
    desc: String,
    model: String,
    resp_path: String,
    index_path: String,
    cached: Arc<Mutex<Option<u64>>>,
}

/// Write the exact forwarded request body and return a [`Capture`] describing
/// where the response tee and completion metadata go.
fn capture_start(
    dir: &str,
    body: &[u8],
    sid: Option<&str>,
    slot: Option<usize>,
    desc: &str,
    model: &str,
) -> Option<Capture> {
    let base = Path::new(dir);
    let reqs = base.join("requests");
    let resps = base.join("responses");
    if fs::create_dir_all(&reqs).is_err() || fs::create_dir_all(&resps).is_err() {
        return None;
    }
    let ts_ms = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let tag = capture_tag(ts_ms, sid, body);
    if fs::write(reqs.join(format!("{}.json", tag)), body).is_err() {
        return None;
    }
    Some(Capture {
        resp_path: resps
            .join(format!("{}.sse", tag))
            .to_string_lossy()
            .into_owned(),
        index_path: base.join("index.jsonl").to_string_lossy().into_owned(),
        tag,
        ts_ms,
        sid: sid.map(|s| s.to_string()),
        slot,
        desc: desc.to_string(),
        model: model.to_string(),
        cached: Arc::new(Mutex::new(None)),
    })
}

/// Tee the response stream to `<dir>/responses/<tag>.sse` and append one JSON
/// line to `<dir>/index.jsonl` on completion. Read-only: bytes are unchanged.
struct CaptureReader<R> {
    inner: R,
    file: Option<fs::File>,
    cap: Option<Capture>,
    bytes: u64,
}

impl<R: Read> CaptureReader<R> {
    fn new(inner: R, cap: Capture) -> Self {
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&cap.resp_path)
            .ok();
        CaptureReader {
            inner,
            file,
            cap: Some(cap),
            bytes: 0,
        }
    }
}

impl<R: Read> Read for CaptureReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.bytes += n as u64;
            if let Some(f) = self.file.as_mut() {
                let _ = f.write_all(&buf[..n]);
            }
        }
        Ok(n)
    }
}

impl<R> Drop for CaptureReader<R> {
    fn drop(&mut self) {
        if let Some(mut f) = self.file.take() {
            let _ = f.flush();
        }
        if let Some(cap) = self.cap.take() {
            let cached = cap.cached.lock().unwrap().unwrap_or(0);
            let line = json!({
                "ts_ms": cap.ts_ms,
                "tag": cap.tag,
                "sid": cap.sid,
                "slot": cap.slot,
                "model": cap.model,
                "desc": cap.desc,
                "resp_bytes": self.bytes,
                "cached_tokens": cached,
                "resp_file": cap.resp_path,
            })
            .to_string();
            if let Ok(mut f) = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&cap.index_path)
            {
                let _ = writeln!(f, "{}", line);
            }
        }
    }
}

/// Delete oldest capture files until the directory fits `max_bytes`.
fn prune_capture(dir: &str, max_bytes: u64) {
    let base = Path::new(dir);
    let mut files: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = Vec::new();
    let mut total = 0u64;
    for sub in ["requests", "responses"] {
        let Ok(rd) = fs::read_dir(base.join(sub)) else {
            continue;
        };
        for e in rd.flatten() {
            if let Ok(m) = e.metadata() {
                if m.is_file() {
                    let t = m.modified().unwrap_or(std::time::UNIX_EPOCH);
                    total += m.len();
                    files.push((t, m.len(), e.path()));
                }
            }
        }
    }
    if total <= max_bytes {
        return;
    }
    files.sort_by_key(|(t, _, _)| *t);
    for (_, len, path) in files {
        if total <= max_bytes {
            break;
        }
        if fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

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
    prompt: Option<u64>,
    cached: Option<u64>,
    on_done: Option<Box<dyn FnOnce(Option<u64>, Option<u64>) + Send>>,
}

impl<R: Read> CacheHitReader<R> {
    fn new(
        inner: R,
        on_done: Box<dyn FnOnce(Option<u64>, Option<u64>) + Send>,
    ) -> Self {
        CacheHitReader {
            inner,
            tail: Vec::new(),
            prompt: None,
            cached: None,
            on_done: Some(on_done),
        }
    }
}

/// Parse the integer following `needle` in `window` (which must start at a
/// scan offset), accepting only a complete digit run terminated by a delimiter.
fn grab_counter(window: &[u8], needle: &[u8]) -> Option<u64> {
    let pos = window.windows(needle.len()).position(|w| w == needle)?;
    let mut i = pos + needle.len();
    while i < window.len() && window[i].is_ascii_whitespace() {
        i += 1;
    }
    let mut j = i;
    while j < window.len() && window[j].is_ascii_digit() {
        j += 1;
    }
    if j > i && j < window.len() {
        std::str::from_utf8(&window[i..j]).ok()?.parse::<u64>().ok()
    } else {
        None
    }
}

impl<R: Read> Read for CacheHitReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        if self.on_done.is_none() {
            return Ok(n);
        }
        if n == 0 {
            // End of stream: the usage block is the last thing sent. Fire once
            // with whatever both counters resolved to (either may be absent).
            if let Some(f) = self.on_done.take() {
                f(self.prompt, self.cached);
            }
            return Ok(0);
        }
        self.tail.extend_from_slice(&buf[..n]);
        if self.tail.len() > 64 * 1024 {
            let drain = self.tail.len() - 4096;
            self.tail.drain(..drain);
        }
        // The usage block sits at the very end of the stream; only look at the
        // trailing window, and stop scanning once a counter is known.
        let from = self.tail.len().saturating_sub(4096);
        let window = &self.tail[from..];
        if self.prompt.is_none() {
            self.prompt = grab_counter(window, b"\"prompt_tokens\":");
        }
        if self.cached.is_none() {
            self.cached = grab_counter(window, b"\"cached_tokens\":");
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
    /// True when the last chunk the backend sent ended on an SSE event boundary.
    /// A keepalive comment must never be spliced into a half-written event, so
    /// it is only emitted while the backend is between events.
    at_boundary: bool,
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
            at_boundary: true,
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
                    self.at_boundary = chunk.ends_with(b"\n");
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
                    // While the reader is mid-event, wait another window rather
                    // than splicing a comment into a half-written payload.
                    if !self.at_boundary {
                        continue;
                    }
                    let keepalive = sse_keepalive_bytes();
                    let n = out.len().min(keepalive.len());
                    out[..n].copy_from_slice(&keepalive[..n]);
                    // `io::copy` reads at most 8 KiB at a time, so the tail of
                    // the pad has to be handed out on the *next* read: that
                    // second write is what pushes the encoder's full 8 KiB
                    // buffer out to the socket.
                    if n < keepalive.len() {
                        self.buf = io::Cursor::new(keepalive[n..].to_vec());
                    }
                    eprintln!(
                        "  keepalive: backend silent {}s — flushing {}B of SSE comments",
                        SSE_KEEPALIVE_SECS.as_secs(),
                        keepalive.len()
                    );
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

// ---------------------------------------------------------------------------
// Prefill guard: read llama-server's own cache decision from its log
// ---------------------------------------------------------------------------

/// Incremental reader over a llama-server log.
///
/// A few ms after accepting a task, llama-server logs how much of the prompt it
/// reused (`task.n_tokens = N` then `cached n_tokens = C`) and it continues
/// prefilling either way. That line is the only *early* signal that a RAM-warm
/// skip actually missed; without it the proxy cannot know until the response's
/// usage block arrives, long after the prefill was paid.
struct LogTail {
    file: Option<File>,
    pending: Vec<u8>,
    last_task: u64,
    decision: Option<(u64, u64, u64)>, // (task, n_tokens, cached)
    prompt_of: Option<(u64, u64)>,     // (task, n_tokens) awaiting its cached line
}

impl LogTail {
    fn new(path: &str) -> Self {
        let mut t = LogTail {
            file: None,
            pending: Vec::new(),
            last_task: 0,
            decision: None,
            prompt_of: None,
        };
        t.open(path);
        t
    }

    fn open(&mut self, path: &str) {
        self.file = File::open(path).ok().and_then(|mut f| {
            f.seek(SeekFrom::End(0)).ok()?;
            Some(f)
        });
    }

    /// Read whatever was appended since the last poll, process complete lines.
    fn poll(&mut self) {
        let Some(f) = self.file.as_mut() else {
            return;
        };
        let mut chunk = Vec::new();
        match f.read_to_end(&mut chunk) {
            Ok(0) => return,
            Ok(_) => {}
            Err(_) => {
                self.file = None;
                return;
            }
        }
        self.pending.extend_from_slice(&chunk);
        let mut start = 0;
        for i in 0..self.pending.len() {
            if self.pending[i] == b'\n' {
                let line = self.pending[start..i].to_vec();
                start = i + 1;
                self.process(&line);
            }
        }
        if start > 0 {
            self.pending.drain(..start);
        }
        if self.pending.len() > 64 * 1024 {
            self.pending.clear();
        }
    }

    fn process(&mut self, line: &[u8]) {
        let s = String::from_utf8_lossy(line);
        let Some(task) = task_id(&s) else {
            return;
        };
        if task > self.last_task {
            self.last_task = task;
        }
        if s.contains("new prompt") {
            if let Some(n) = counter_after(&s, "task.n_tokens = ") {
                self.prompt_of = Some((task, n));
            }
        }
        if let Some(c) = counter_after(&s, "cached n_tokens = ") {
            if let Some((t, n)) = self.prompt_of {
                if t == task {
                    self.decision = Some((task, n, c));
                }
            }
        }
    }
}

/// Parse the `| task <id> |` field of a llama-server log line.
fn task_id(line: &str) -> Option<u64> {
    let i = line.find("| task ")? + "| task ".len();
    let rest = &line[i..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse::<u64>().ok()
}

/// Parse the integer that starts at `needle` (e.g. `cached n_tokens = `).
fn counter_after(line: &str, needle: &str) -> Option<u64> {
    let i = line.find(needle)? + needle.len();
    let rest = &line[i..];
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<u64>().ok()
}

fn with_log_tail<R>(path: &str, f: impl FnOnce(&mut LogTail) -> R) -> R {
    use std::sync::OnceLock;
    static TAILS: OnceLock<Mutex<HashMap<String, LogTail>>> = OnceLock::new();
    let map = TAILS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap();
    let tail = guard
        .entry(path.to_string())
        .or_insert_with(|| LogTail::new(path));
    f(tail)
}

/// True when the backend slot is not processing a task.
fn slot_idle(port: u16) -> bool {
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(2))
        .timeout(Duration::from_secs(3))
        .build();
    match agent.get(&format!("http://127.0.0.1:{}/slots", port)).call() {
        Ok(resp) => {
            let mut body = String::new();
            let _ = resp.into_reader().read_to_string(&mut body);
            !body.contains("\"is_processing\":true")
        }
        // Older backend without /slots: nothing to wait for.
        Err(_) => true,
    }
}

fn wait_slot_idle(port: u16, cap: Duration) -> bool {
    let deadline = Instant::now() + cap;
    while Instant::now() < deadline {
        if slot_idle(port) {
            return true;
        }
        thread::sleep(Duration::from_millis(100));
    }
    false
}

/// Wait for this request's cache decision in the backend log and return
/// `(n_tokens, cached)`. `base_task` is the highest task id seen before the
/// request was sent, so a stale line from the previous request cannot be
/// mistaken for this one.
fn watch_prefill(model: &ModelConfig, base_task: u64) -> Option<(u64, u64)> {
    let path = model.log_path.as_deref()?;
    let deadline = Instant::now() + PREFILL_GUARD_WAIT;
    while Instant::now() < deadline {
        let found = with_log_tail(path, |t| {
            t.poll();
            t.decision.filter(|(id, _, _)| *id > base_task)
        });
        if let Some((_, n, c)) = found {
            return Some((n, c));
        }
        thread::sleep(PREFILL_GUARD_POLL);
    }
    None
}

fn forward_llm(
    shared: Arc<Shared>,
    out: Output,
    req_method: Method,
    client_headers: Vec<(String, String)>,
    path: &str,
    body: Vec<u8>,
    key: &str,
    canonical: &str,
    port: u16,
    session: Option<String>,
    // Snapshot/conversation key for the divergence bookkeeping
    // (`x-opencode-session-id` when the client sends one, else the session id).
    snap: Option<String>,
    priority: Priority,
    ram_skipped: bool,
    claim: Option<SlotClaim>,
    // Authenticated principal (`LLM_FAMILY_KEYS` name; None = admin key).
    // Logged by name only, never the key.
    user: Option<String>,
) {
    // The slot was already claimed (gate held) during admission; `claim` is held
    // for the whole function and releases the gate on drop.
    let slot = claim.as_ref().map(|c| c.slot);
    // Multi-slot persistence: the slot's gate is already held (so the swap always
    // sees an idle slot), so just snapshot the outgoing owner and restore ours
    // before the request is sent.
    if let (Some(slot_id), Some(sid), Some(m)) =
        (slot, session.as_deref(), shared.config.models.get(key))
    {
        if m.max_concurrent > 1 && m.slot_save_path.is_some() {
            maybe_swap_slot_multi(&shared, m, sid, slot_id, port);
        }
    }
    let (out_body, pin_applied) = rewrite_body_model(&body, canonical, slot);
    if slot.is_some() && !pin_applied {
        if let Some(sid) = session.as_deref() {
            eprintln!(
                "  warn: dropped id_slot pin for session '{}' (body not parseable)",
                sid
            );
        }
    }
    let _claim = claim;

    let mut headers: Vec<(String, String)> = Vec::new();
    for (f, v) in client_headers {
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
            headers.push((f, v));
        }
    }

    let backend_url = format!("http://127.0.0.1:{}{}", port, path);
    let method = method_str(&req_method);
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
    let prio_tag = format!(" prio={}", priority.as_str());
    let user_tag = user.map(|u| format!(" user='{}'", u)).unwrap_or_default();
    eprintln!(
        "  fwd[{}] -> {} (model {}){}{}{}{}",
        method, backend_url, key, sid_tag, prio_tag, desc_tag, user_tag
    );

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout(Duration::from_secs(7200))
        .build();
    let send = || {
        let mut req = agent.request(method, &backend_url);
        for (k, v) in &headers {
            req = req.set(k, v);
        }
        if out_body.is_empty() {
            req.call()
        } else {
            req.send_bytes(&out_body)
        }
    };

    // Prefill guard. Only meaningful when the proxy took the RAM-warm shortcut:
    // that is the one case where it expected a cache hit and could be wrong.
    // (Set `LLM_PROXY_PREFILL_GUARD_ALWAYS=1` to force it for testing.)
    let model_ref = shared.config.models.get(key);
    let guard_armed = model_ref
        .map(|m| {
            (ram_skipped || env::var_os("LLM_PROXY_PREFILL_GUARD_ALWAYS").is_some())
                && m.max_concurrent <= 1
                && m.log_path.is_some()
                && m.slot_save_path.is_some()
        })
        .unwrap_or(false);
    let base_task = if guard_armed {
        model_ref
            .and_then(|m| m.log_path.as_deref())
            .map(|p| {
                with_log_tail(p, |t| {
                    t.poll();
                    t.decision = None;
                    t.last_task
                })
            })
            .unwrap_or(0)
    } else {
        0
    };

    let mut result = send();

    let early = if guard_armed {
        match &result {
            Ok(resp)
                if resp.status() == 200
                    && resp
                        .header("content-type")
                        .map(|c| c.contains("text/event-stream"))
                        .unwrap_or(false) =>
            {
                model_ref.and_then(|m| watch_prefill(m, base_task))
            }
            _ => None,
        }
    } else {
        None
    };

    if let Some((n_tokens, cached)) = early {
        if (n_tokens as f64) >= DIVERGENCE_MIN_PROMPT as f64
            && (cached as f64) < (n_tokens as f64) * PREFILL_GUARD_MIN_REUSE
        {
            eprintln!(
                "  prefill-guard: '{}' RAM skip missed (cached {} of {} tokens) — abort, restore, resend",
                session.as_deref().unwrap_or("-"),
                cached,
                n_tokens
            );
            // Dropping the response closes the backend connection; llama-server
            // cancels the task on disconnect (verified: releases ~0.3s later).
            drop(result);
            if let (Some(conv), Some(m)) = (snap.as_deref().or(session.as_deref()), model_ref) {
                shared.ram_miss.lock().unwrap().insert(conv.to_string());
                if let Some(dir) = &m.slot_save_path {
                    let stem = slot_stem(conv);
                    let snap_path = Path::new(dir).join(format!("{}.bin", stem));
                    if snap_path.exists() && wait_slot_idle(port, Duration::from_secs(5)) {
                        if slot_save_restore(port, "restore", &format!("{}.bin", stem)) {
                            shared.divergent.lock().unwrap().remove(conv);
                            shared
                                .restore_applied
                                .lock()
                                .unwrap()
                                .insert(conv.to_string());
                            eprintln!("  prefill-guard: restored '{}' — resending", stem);
                        }
                    }
                }
            }
            result = send();
        }
    }

    // Optional raw capture (env `LLM_PROXY_CAPTURE_DIR`). Started after the
    // guard so an aborted attempt cannot leave an empty capture behind.
    let capture = shared
        .capture_dir
        .as_deref()
        .and_then(|dir| capture_start(dir, &out_body, session.as_deref(), slot, &desc, key));
    let capture_cached = capture.as_ref().map(|c| Arc::clone(&c.cached));

    let shared_d = Arc::clone(&shared);
    let key_d = key.to_string();
    let sid_d = session.clone();
    let conv_d = snap.clone();
    let decr = move || {
        decr_in_flight(&shared_d, &key_d);
        if let Some(s) = sid_d {
            renew_session(&shared_d, &s, conv_d.as_deref());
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
            let body_reader: Box<dyn Read + Send> = match &snap.clone().or_else(|| session.clone()) {
                Some(s) => {
                    let sh = Arc::clone(&shared);
                    let s = s.clone();
                    Box::new(CacheHitReader::new(
                        body_reader,
                        Box::new(move |prompt: Option<u64>, cached: Option<u64>| {
                            // Consume the one-shot marker immediately: it belongs
                            // to *this* response, so it must never leak onto a
                            // later one (no usage block, aborted stream, or a
                            // prompt too small to judge).
                            let restored_here = sh.restore_applied.lock().unwrap().remove(&s);
                            if let Some(c) = cached {
                                if let Some(cell) = &capture_cached {
                                    *cell.lock().unwrap() = Some(c);
                                }
                            }
                            let (Some(p), Some(c)) = (prompt, cached) else {
                                return;
                            };
                            // Remember the prompt size for the RAM estimate: a
                            // conversation with no snapshot yet is sized from it
                            // instead of counting as 0 bytes.
                            if p > 0 {
                                sh.prompt_tokens
                                    .lock()
                                    .unwrap()
                                    .insert(s.clone(), p);
                            }
                            if p < DIVERGENCE_MIN_PROMPT {
                                return;
                            }
                            let reused = c as f64 / p as f64;
                            if let Some(cell) = &capture_cached {
                                *cell.lock().unwrap() = Some(c);
                            }
                            if reused >= DIVERGENCE_REUSE_RATIO {
                                // Healthy prefix reuse: the slot holds this
                                // session's own continuation again.
                                sh.divergent.lock().unwrap().remove(&s);
                                if sh.ram_miss.lock().unwrap().remove(&s) {
                                    eprintln!(
                                        "  ramcheck: '{}' — cache reuse restored (cached={}/{}), restore flag cleared",
                                        s, c, p
                                    );
                                }
                                return;
                            }
                            // This request re-evaluated most of its own prompt:
                            // either a skipped disk swap missed, or the slot's
                            // checkpoints were clobbered by a divergent request
                            // (a title/aux call under the same session id).
                            //
                            // If a restore was applied to this very request and
                            // it *still* re-evaluated everything, the snapshot
                            // simply does not match this client's history. Replaying
                            // it on the next request only overwrites the correct KV
                            // that this prefill just rebuilt, buying another full
                            // re-prefill and re-arming the guard on every turn. Drop
                            // the snapshot instead and keep the live slot state: the
                            // next turn continues in place, and the file is rewritten
                            // with the real state at the next save.
                            let dropped = sh.snapshot_bad.lock().unwrap().contains(&s);
                            match after_divergence(restored_here, dropped) {
                                AfterDivergence::DropSnapshot => {
                                    if !dropped {
                                        sh.snapshot_bad.lock().unwrap().insert(s.clone());
                                        eprintln!(
                                            "  divergence: '{}' — restored snapshot still re-evaluated {} of {} tokens ({:.0}% reuse), dropped; keeping live slot state",
                                            s,
                                            p - c,
                                            p,
                                            reused * 100.0
                                        );
                                    }
                                    sh.divergent.lock().unwrap().remove(&s);
                                    sh.ram_miss.lock().unwrap().remove(&s);
                                }
                                AfterDivergence::ForceRestore => {
                                    // The snapshot is untouched and still useful:
                                    // the in-slot KV is not this session's
                                    // continuation, so skip saving it and restore
                                    // the snapshot on the next request.
                                    sh.divergent.lock().unwrap().insert(s.clone());
                                    if sh.ram_miss.lock().unwrap().insert(s.clone()) {
                                        eprintln!(
                                            "  divergence: '{}' re-evaluated {} of {} tokens ({:.0}% reuse{}) — disk restore forced for the next request",
                                            s,
                                            p - c,
                                            p,
                                            reused * 100.0,
                                            if ram_skipped { ", disk swap was skipped" } else { "" }
                                        );
                                    }
                                }
                            }
                        }),
                    ))
                }
                None => body_reader,
            };
            // Tee the client-visible response to disk when capturing.
            let mut body_reader: Box<dyn Read + Send> = match capture {
                Some(cap) => Box::new(CaptureReader::new(body_reader, cap)),
                None => body_reader,
            };
            match out {
                Output::Respond(request) => {
                    let response = Response::new(
                        StatusCode(status as u16),
                        hdrs,
                        body_reader,
                        None,
                        None,
                    );
                    let _ = request.respond(response);
                }
                Output::Stream(mut w) => {
                    // Queued request: the 200 + `text/event-stream` head is
                    // already on the wire, so a backend status cannot be
                    // forwarded anymore. A normal SSE body streams straight
                    // through (the KeepAliveReader wrapper injects comments
                    // during backend silence); anything else becomes an SSE
                    // error event so the client fails instead of hanging.
                    if (200..300).contains(&status) && is_sse {
                        let _ = io::copy(&mut body_reader, &mut w);
                    } else {
                        let mut raw = String::new();
                        let _ = body_reader.by_ref().take(8 * 1024).read_to_string(&mut raw);
                        let payload = json!({
                            "error": {
                                "type": "upstream_error",
                                "message": format!("Backend returned HTTP {}: {}", status, raw.trim()),
                            }
                        });
                        let _ = write!(w, "data: {}\n\n", payload);
                    }
                    let _ = w.flush();
                }
            }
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
            match out {
                Output::Respond(request) => respond_error(
                    request,
                    502,
                    "upstream_error",
                    &format!("Backend error: {}", e),
                    None,
                ),
                Output::Stream(mut w) => {
                    let payload = json!({
                        "error": {
                            "type": "upstream_error",
                            "message": format!("Backend error: {}", e),
                        }
                    });
                    let _ = write!(w, "data: {}\n\n", payload);
                    let _ = w.flush();
                }
            }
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

/// OpenCode's hidden `title` agent sends a distinctive maintenance prompt: a
/// system message starting "You name conversations so the user can find them
/// later…" and a user message ending "Reply with only the title." — and it
/// carries **no tools**, unlike any real agent turn (12+ tool schemas).
/// Matching both markers keeps false positives out.
fn is_title_request(body: &[u8]) -> bool {
    fn has(hay: &[u8], needle: &[u8]) -> bool {
        hay.windows(needle.len()).any(|w| w == needle)
    }
    let marked = has(body, b"You name conversations")
        || has(body, b"Reply with only the title");
    if !marked {
        return false;
    }
    // A normal turn always attaches tool definitions.
    !has(body, b"\"tools\":[{\"type\":")
}

/// Answer a title-generation request from the configured small local model.
/// Never touches the backend slot, the scheduler or the in-flight accounting.
fn forward_titlegen(
    cfg: &TitlegenConfig,
    request: tiny_http::Request,
    body: &[u8],
    sid: Option<&str>,
) {
    let started = Instant::now();
    let (out_body, _) = rewrite_body_model(body, &cfg.model, None);
    let resp = ureq::post(&cfg.url)
        .set("Content-Type", "application/json")
        .send_bytes(&out_body);
    match resp {
        Ok(r) | Err(ureq::Error::Status(_, r)) => {
            let status = r.status();
            let ct = r
                .header("content-type")
                .unwrap_or("application/json")
                .to_string();
            let mut hdrs: Vec<Header> = Vec::new();
            if let Ok(h) = Header::from_bytes("Content-Type", ct) {
                hdrs.push(h);
            }
            let reader = r.into_reader();
            let response = Response::new(StatusCode(status as u16), hdrs, reader, None, None);
            let _ = request.respond(response);
            eprintln!(
                "  titlegen -> {} model={} (status {}, {}ms) session '{}'",
                cfg.url,
                cfg.model,
                status,
                started.elapsed().as_millis(),
                sid.unwrap_or("-")
            );
        }
        Err(e) => {
            eprintln!(
                "  titlegen -> {} failed after {}ms: {} — falling through to 502",
                cfg.url,
                started.elapsed().as_millis(),
                e
            );
            respond_error(
                request,
                502,
                "upstream_error",
                &format!("title model error: {}", e),
                None,
            );
        }
    }
}

fn handle_llm(shared: Arc<Shared>, request: tiny_http::Request, path: String, user: Option<String>) {
    let mut request = request;
    let mut body = Vec::new();
    let _ = request.as_reader().read_to_end(&mut body);

    // Title-generation offload: OpenCode's hidden `title` agent runs under the
    // session's own model, sending a *divergent* prompt with the same
    // X-Session-ID — which overwrites the slot's KV and checkpoints and makes
    // the session's next real turn re-prefill. Those requests are answered by a
    // small local model instead, so they never touch the backend slot at all.
    if let Some(tg) = shared.config.titlegen.clone() {
        if path.contains("chat/completions") && is_title_request(&body) {
            let sid = request
                .headers()
                .iter()
                .find(|h| h.field.equiv("X-Session-ID"))
                .map(|h| h.value.as_str().trim().to_string())
                .filter(|id| !id.is_empty());
            forward_titlegen(&tg, request, &body, sid.as_deref());
            return;
        }
    }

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
    //
    // Two keys are in play for OpenCode v2:
    //   * `X-Session-ID`        — the *affinity* id: for a subagent request this
    //                             is deliberately the PARENT's id (upstream
    //                             opencode#51923), so siblings pin to the same
    //                             backend. Used for admission, leases and the
    //                             slot owner, which keeps sibling switches free.
    //   * `x-opencode-session-id` — the *conversation* id (child sessions carry
    //                             their own). Used for the disk snapshot and the
    //                             divergence bookkeeping, so a subagent can never
    //                             overwrite its parent's saved KV.
    // `x-opencode-parent-session-id` marks a subagent child.
    //
    // A request authenticated with a *family key* and carrying no
    // `X-Session-ID` gets a synthesized stable id (`family-<name>`): without
    // any id the request would bypass admission, never claim a warm spot and
    // never restore a snapshot. Admin requests keep the old no-id behaviour.
    let sid = header_value(&request, "X-Session-ID")
        .or_else(|| user.clone().map(|u| format!("family-{}", u)));
    let is_root = header_value(&request, "x-opencode-parent-session-id").is_none();
    let conv = header_value(&request, "x-opencode-session-id")
        .or_else(|| sid.clone());

    // Priority lane (`X-LLM-Priority: high|normal|background`). Client-declared
    // and sticky per session for `priority_ttl_secs`; an absent header keeps the
    // last declared lane until it decays. Missing/unknown value = normal.
    let declared_priority = request
        .headers()
        .iter()
        .find(|h| h.field.equiv("X-LLM-Priority"))
        .map(|h| h.value.as_str().trim().to_string())
        .filter(|v| !v.is_empty());
    let priority = match &sid {
        Some(s) => {
            if let Some(v) = declared_priority.as_deref() {
                note_priority(&shared, s, parse_priority(Some(v)));
            }
            priority_for(&shared, s)
        }
        None => Priority::Normal,
    };

    // Client-facing request metadata is captured *before* any path can take the
    // socket over (`begin_sse_stream`), so forwarding does not need the
    // `tiny_http::Request` itself.
    let req_method = request.method().clone();
    let client_headers: Vec<(String, String)> = request
        .headers()
        .iter()
        .map(|h| {
            (
                h.field.as_str().as_str().to_string(),
                h.value.as_str().to_string(),
            )
        })
        .collect();

    // Can this request wait in the queue? Only a streaming client can be kept
    // alive with SSE comments, and only while the model is actually serving
    // (a loading/cold backend keeps its own shorter hold + 503 path).
    let serving_now = {
        let s = shared.slot.lock().unwrap();
        !s.loading && s.active.is_some()
    };
    let client_can_queue = serving_now && body_wants_stream(&body);
    // `req_slot` is `None` once the queue path has written the SSE head; from
    // then on all responses go through `queued`.
    let mut req_slot: Option<tiny_http::Request> = Some(request);
    let mut queued: Option<Box<dyn Write + Send + 'static>> = None;

    // Warm-spot cap for THIS request, bounded by the RAM prompt-cache budget
    // rather than only by a session count. Admitting a session whose KV cannot
    // coexist with the others in `--cache-ram` just evicts one of them, and
    // that session then misses on return (a full re-prefill). Long sessions
    // are 5-6 GiB each, so three of them overflow the 16 GiB cache; the median
    // session is ~1.1 GiB and three still fit. So: keep the configured cap
    // while the admitted set (plus this request) fits 90% of the cache, and
    // stop growing once it does not.
    let warm_cap = {
        let configured = shared.config.max_sessions;
        match (cache_ram_mib(&model), sid.as_deref()) {
            (Some(mib), Some(cand)) => {
                let admitted: Vec<String> = {
                    let sc = shared.sched.lock().unwrap();
                    sc.admitted.iter().cloned().collect()
                };
                let mut ids = admitted.clone();
                if !ids.iter().any(|s| s == cand) {
                    ids.push(cand.to_string());
                }
                // A conversation that cannot be sized (no snapshot, no prompt
                // seen yet) must count as "does not fit": admitting it on a
                // guess is how a warm spot got evicted and re-prefilled.
                let (total, unknown) = {
                    let toks = shared.prompt_tokens.lock().unwrap();
                    let mut total = 0u64;
                    let mut unknown = false;
                    for s in &ids {
                        match estimated_ram_bytes(&model, s, toks.get(s).copied()) {
                            Some(b) => total = total.saturating_add(b),
                            None => {
                                unknown = true;
                                break;
                            }
                        }
                    }
                    (total, unknown)
                };
                let budget = pct_of_bytes(mib.saturating_mul(1024 * 1024), 90);
                if (unknown || total > budget) && !admitted.is_empty() {
                    let cap = admitted.len().max(1).min(configured);
                    let sized = if unknown {
                        format!("{}+unknown", total / (1024 * 1024 * 1024))
                    } else {
                        format!("{}", total / (1024 * 1024 * 1024))
                    };
                    eprintln!(
                        "  sched: warm cap {} (admitted {} + this session = {} GiB > {} GiB cache budget)",
                        cap,
                        admitted.len(),
                        sized,
                        budget / (1024 * 1024 * 1024)
                    );
                    cap
                } else {
                    configured
                }
            }
            _ => configured,
        }
    };

    // llamacpp engine: a model with `max_concurrent > 1` (e.g. llama-server
    // `-np 2`) runs that many sessions simultaneously via a permit counter;
    // beyond that, 503 + Retry-After. Serial fallbacks (max_concurrent = 1)
    // use the session scheduler: a small set of admitted sessions keeps warm
    // KV-cache spots (never 503'd, they hold on the lock), and outsiders queue
    // behind them.
    //
    // Queue policy: a streaming request that cannot be admitted right away gets
    // the SSE head immediately and is then held server-side, fed with
    // `: keepalive` comments, until a warm spot and the GPU slot free up. The
    // head stops the client's headers timeout (undici 300s, not retryable) and
    // the comments stop the Cloudflare edge (524 on ~100s of silence), so
    // sessions can be overscheduled: send N, they run semi-sequentially and all
    // finish. Non-streaming clients keep the bounded hold + retryable 503.
    let _serial = if model.engine == "llamacpp" && model.max_concurrent <= 1 {
        // One silent-window budget for the whole wait: admission hold plus the
        // serial-lock wait must fit under the Cloudflare no-bytes timeout.
        let wait_start = Instant::now();
        let policy = LanePolicy {
            high: Duration::from_secs(shared.config.lease_high_secs),
            normal: Duration::from_secs(shared.config.lease_secs),
            background: Duration::from_secs(shared.config.lease_background_secs),
            starvation: Duration::from_secs(shared.config.starvation_secs),
        };
        if let Some(ref sid) = sid {
            let mut sc = shared.sched.lock().unwrap();
            let (admit, retry) =
                sched_admit(
                    &mut sc,
                    sid,
                    conv.as_deref(),
                    warm_cap,
                    priority,
                    &policy,
                    is_root,
                    Duration::from_secs(shared.config.child_lease_secs),
                );
            // A non-streaming background request never holds: hand it back to
            // the client's queue immediately. A streaming one queues like any
            // other (it cannot evict a stronger lane, so interactive turns stay
            // ahead): its 503 ended OpenCode subagents for good.
            if !admit && priority == Priority::Background && !client_can_queue {
                drop(sc);
                eprintln!(
                    "  reject[sched] 503 (session '{}' prio=background, warm set busy, retry {}s)",
                    sid, retry
                );
                fail_503(
                    req_slot.take(),
                    &mut queued,
                    &format!(
                        "Busy: background lane yields to interactive sessions. Retry in {}s.",
                        retry
                    ),
                    retry,
                );
                return;
            }
            if !admit {
                // Queue it. A streaming client gets the SSE head *now*, so its
                // headers timeout never starts and the connection stays usable
                // while it waits; a non-streaming client keeps the old bounded
                // hold and the retryable 503 fallback.
                if client_can_queue && queued.is_none() {
                    match req_slot.take().and_then(begin_sse_stream) {
                        Some(w) => {
                            queued = Some(w);
                            eprintln!(
                                "  queue: '{}' prio={} — SSE head sent, waiting for a warm spot",
                                sid,
                                priority.as_str()
                            );
                        }
                        None => return, // client already gone
                    }
                }
                let hold_start = Instant::now();
                let hold_cap = if queued.is_some() {
                    Duration::from_secs(shared.config.queue_max_secs)
                } else {
                    Duration::from_millis(shared.config.sched_hold_ms)
                };
                let mut admitted = false;
                let mut last_ping = Instant::now();
                // Wake on scheduler changes; poll on a 250ms cadence (covers
                // lease-lapse eviction, which has no notification).
                while !admitted && hold_start.elapsed() < hold_cap {
                    let (guard, _) = shared
                        .sched_cv
                        .wait_timeout(sc, Duration::from_millis(250))
                        .unwrap();
                    sc = guard;
                    let (a, _) = sched_admit(
                        &mut sc,
                        sid,
                        conv.as_deref(),
                        warm_cap,
                        priority,
                        &policy,
                        is_root,
                        Duration::from_secs(shared.config.child_lease_secs),
                    );
                    admitted = a;
                    if !admitted && last_ping.elapsed() >= QUEUE_KEEPALIVE_SECS {
                        let alive = match queued.as_mut() {
                            Some(w) => pump_queue_keepalive(w.as_mut()),
                            None => true,
                        };
                        if !alive {
                            // The client closed the tab: release the queue slot
                            // instead of holding a warm-spot reservation for it.
                            eprintln!("  queue: '{}' disconnected while waiting", sid);
                            shared.sched_cv.notify_all();
                            return;
                        }
                        last_ping = Instant::now();
                    }
                }
                shared.sched_cv.notify_all();
                drop(sc);
                if !admitted {
                    eprintln!(
                        "  reject[sched] queue expired (session '{}' prio={} waited {:.0}s)",
                        sid,
                        priority.as_str(),
                        hold_start.elapsed().as_secs_f64()
                    );
                    fail_503(
                        req_slot.take(),
                        &mut queued,
                        &format!(
                            "Busy: no warm spot freed within {}s. Retry later.",
                            shared.config.queue_max_secs
                        ),
                        model.retry_secs,
                    );
                    return;
                }
                eprintln!(
                    "  sched: held '{}' (prio {}) {:.0}s, then admitted{}",
                    sid,
                    priority.as_str(),
                    hold_start.elapsed().as_secs_f64(),
                    if queued.is_some() { " (queued stream)" } else { "" }
                );
            } else {
                shared.sched_cv.notify_all();
                drop(sc);
            }
        }
        // GPU-slot wait. The slot is single and a generation can run for
        // minutes, so a queued request is *kept alive* (SSE head already sent,
        // `: keepalive` comments every 10s) until the slot frees, and then runs.
        // A non-queued client (no session id, non-streaming) keeps the bounded
        // wait + retryable 503, because nothing is on the wire to keep it alive.
        //
        // A session that was *admitted* on arrival still has to wait here for
        // the serial GPU lock, and before 2026-11-24 it fell through to the
        // bounded `sched_hold_ms` wait and a 503 (9 of them in 2h under a
        // 5-session fan-out, each retried by the client). Take the SSE head for
        // a streaming client here too, so an admitted-but-blocked request joins
        // the same keepalive queue instead of bouncing.
        if client_can_queue && queued.is_none() {
            match req_slot.take().and_then(begin_sse_stream) {
                Some(w) => {
                    queued = Some(w);
                    eprintln!(
                        "  queue: '{}' prio={} — SSE head sent, waiting for the GPU slot",
                        sid.as_deref().unwrap_or("-"),
                        priority.as_str()
                    );
                }
                None => return, // client already gone
            }
        }
        let hold_cap = Duration::from_millis(shared.config.sched_hold_ms);
        let budget = hold_cap
            .saturating_sub(wait_start.elapsed())
            .max(Duration::from_secs(5));
        let guard = if queued.is_some() {
            let cap = Duration::from_secs(shared.config.queue_max_secs);
            let mut last_ping = Instant::now();
            let mut got = None;
            while got.is_none() && wait_start.elapsed() < cap {
                match shared.llamacpp_lock.try_lock() {
                    Ok(g) => got = Some(g),
                    Err(_) => {
                        if last_ping.elapsed() >= QUEUE_KEEPALIVE_SECS {
                            let alive = match queued.as_mut() {
                                Some(w) => pump_queue_keepalive(w.as_mut()),
                                None => true,
                            };
                            if !alive {
                                eprintln!(
                                    "  queue: session '{}' disconnected while waiting for the GPU slot",
                                    sid.as_deref().unwrap_or("-")
                                );
                                return;
                            }
                            last_ping = Instant::now();
                        }
                        thread::sleep(Duration::from_millis(100));
                    }
                }
            }
            match got {
                Some(g) => g,
                None => {
                    eprintln!(
                        "  reject[lock] queue expired (session '{}' prio={} waited {:.0}s)",
                        sid.as_deref().unwrap_or("-"),
                        priority.as_str(),
                        wait_start.elapsed().as_secs_f64()
                    );
                    fail_503(
                        req_slot.take(),
                        &mut queued,
                        &format!(
                            "Busy: the GPU slot stayed busy for {}s. Retry later.",
                            shared.config.queue_max_secs
                        ),
                        model.retry_secs,
                    );
                    return;
                }
            }
        } else {
            let Some(guard) = lock_timeout(&shared.llamacpp_lock, budget) else {
                eprintln!(
                    "  reject[lock] 503 (session '{}' prio={} waited {:.0}s for the slot, retry {}s)",
                    sid.as_deref().unwrap_or("-"),
                    priority.as_str(),
                    wait_start.elapsed().as_secs_f64(),
                    model.retry_secs
                );
                fail_503(
                    req_slot.take(),
                    &mut queued,
                    &format!(
                        "Busy: the GPU slot is still running another request. Retry in {}s.",
                        model.retry_secs
                    ),
                    model.retry_secs,
                );
                return;
            };
            guard
        };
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
    // Multi-slot models are admitted by claiming one physical slot gate (no
    // separate permit counter). If every slot is busy the request is HELD
    // server-side up to `sched_hold_ms` and admitted as soon as one frees; only
    // on timeout is a single retryable 503 sent. A held request consumes no
    // slot, so it can never starve the other slots (the old bug).
    let claim: Option<SlotClaim> = if model.engine == "llamacpp" && model.max_concurrent > 1 {
        match admit_multi_slot(&shared, &model, sid.as_deref()) {
            Some(slot) => Some(SlotClaim {
                shared: Arc::clone(&shared),
                slot,
                sid: sid.clone(),
            }),
            None => {
                eprintln!(
                    "  reject[llamacpp] 503 (all {} slots busy for {:.0}s, retry {}s)",
                    model.max_concurrent,
                    shared.config.sched_hold_ms as f64 / 1000.0,
                    model.retry_secs
                );
                fail_503(
                    req_slot.take(),
                    &mut queued,
                    &format!(
                        "Busy: all {} sessions in use. Retry in {}s.",
                        model.max_concurrent, model.retry_secs
                    ),
                    model.retry_secs,
                );
                return;
            }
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
                Some(s) => maybe_swap_slot(&shared, &model, s, conv.as_deref(), port),
                None => false,
            };
            let Some(out) = take_out(&mut req_slot, &mut queued) else {
                return;
            };
            forward_llm(
                Arc::clone(&shared),
                out,
                req_method.clone(),
                client_headers.clone(),
                &path,
                body,
                &key,
                &canonical,
                port,
                sid.clone(),
                conv.clone(),
                priority,
                ram_skipped,
                claim,
                user,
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
                        Some(s) => maybe_swap_slot(&shared, &model, s, conv.as_deref(), port),
                        None => false,
                    };
                    let Some(out) = take_out(&mut req_slot, &mut queued) else {
                        return;
                    };
                    forward_llm(
                        Arc::clone(&shared),
                        out,
                        req_method.clone(),
                        client_headers.clone(),
                        &path,
                        body,
                        &key,
                        &canonical,
                        port,
                        sid.clone(),
                        conv.clone(),
                        priority,
                        ram_skipped,
                        claim,
                        user,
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
                    fail_503(req_slot.take(), &mut queued, &msg, retry_s);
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
                        || session_has_disk_state(&model, s, conv.as_deref())
                }
                None => false,
            };
            if warm {
                let hold = Duration::from_millis(model.hold_ms);
                match wait_loaded(&shared, &key, model.port, hold) {
                    Ok(port) => {
                        let ram_skipped = match sid.as_deref() {
                            Some(s) => maybe_swap_slot(&shared, &model, s, conv.as_deref(), port),
                            None => false,
                        };
                        let Some(out) = take_out(&mut req_slot, &mut queued) else {
                            return;
                        };
                        forward_llm(
                            Arc::clone(&shared),
                            out,
                            req_method.clone(),
                            client_headers.clone(),
                            &path,
                            body,
                            &key,
                            &canonical,
                            port,
                            sid.clone(),
                            conv.clone(),
                            priority,
                            ram_skipped,
                            claim,
                            user,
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
                        fail_503(req_slot.take(), &mut queued, &msg, retry_s);
                    }
                }
            } else {
                let retry_s = model.retry_secs.max(1);
                let sid_ctx = sid
                    .as_deref()
                    .map(|s| format!(" session '{}'", s))
                    .unwrap_or_default();
                eprintln!("  reject 503 (already loading {}){}", key, sid_ctx);
                fail_503(
                    req_slot.take(),
                    &mut queued,
                    &format!(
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

/// Parse `LLM_FAMILY_KEYS` (comma-separated `name:key` pairs) into a
/// key -> name map. Malformed entries (no `:`, empty name or key) are skipped
/// with a warning so a typo cannot prevent the proxy from starting.
fn parse_family_keys(raw: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for entry in raw.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        match entry.split_once(':') {
            Some((name, key)) if !name.trim().is_empty() && !key.trim().is_empty() => {
                out.entry(key.trim().to_string())
                    .or_insert_with(|| name.trim().to_string());
            }
            _ => eprintln!(
                "  warn: ignoring malformed LLM_FAMILY_KEYS entry (expected name:key)"
            ),
        }
    }
    out
}

fn main() {
    let port: u16 = env::var("LLM_PROXY_PORT")
        .unwrap_or_else(|_| "8081".to_string())
        .parse()
        .expect("invalid LLM_PROXY_PORT");

    let host = env::var("LLM_PROXY_HOST").unwrap_or_else(|_| "0.0.0.0".to_string());
    let api_key = env::var("LLM_API_KEY").expect("LLM_API_KEY required");

    // Optional family keys: `LLM_FAMILY_KEYS=name1:key1,name2:key2`. Each entry
    // is accepted like the admin key; the name (never the key) is logged and
    // used for the synthesized session id.
    let family_keys = match env::var("LLM_FAMILY_KEYS") {
        Ok(raw) if !raw.trim().is_empty() => parse_family_keys(&raw),
        _ => HashMap::new(),
    };
    if !family_keys.is_empty() {
        eprintln!(
            "  family keys: {} configured ({:?})",
            family_keys.len(),
            family_keys.values().collect::<Vec<_>>()
        );
    }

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
        sched: Mutex::new(SchedState::default()),
        sched_cv: Condvar::new(),
        priority: Mutex::new(HashMap::new()),
        slot_swap: Mutex::new(SlotSwap::default()),
        ram_ready: Mutex::new(HashSet::new()),
        prompt_tokens: Mutex::new(HashMap::new()),
        ram_miss: Mutex::new(HashSet::new()),
        restore_applied: Mutex::new(HashSet::new()),
        snapshot_bad: Mutex::new(HashSet::new()),
        divergent: Mutex::new(HashSet::new()),
        session_slots: Mutex::new(HashMap::new()),
        slot_occ: Mutex::new(
            (0..max_concurrent)
                .map(|_| SlotOcc {
                    owner: None,
                    dirty: false,
                    empty: true,
                })
                .collect(),
        ),
        slot_busy: Mutex::new(vec![false; max_concurrent]),
        slot_busy_cv: Condvar::new(),
        capture_dir: env::var("LLM_PROXY_CAPTURE_DIR")
            .ok()
            .filter(|s| !s.is_empty()),
        capture_max_bytes: env::var("LLM_PROXY_CAPTURE_MAX_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(2048)
            * 1024
            * 1024,
        family_keys,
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
        // Auth: the admin key (`LLM_API_KEY`) or one of the family keys. The
        // result is the *name* to log and synthesize into a session id (None
        // = admin); no match -> 401. The key itself is never logged.
        let auth = request
            .headers()
            .iter()
            .find(|h| h.field.equiv("Authorization"))
            .map(|h| h.value.as_str());
        let mut user: Option<String> = None;
        let mut authorized = false;
        if let Some(tok) = auth.and_then(|a| a.strip_prefix("Bearer ")) {
            if tok == api_key {
                authorized = true;
            } else if let Some(name) = shared.family_keys.get(tok) {
                user = Some(name.clone());
                authorized = true;
            }
        }
        if !authorized {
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
        thread::spawn(move || handle_llm(shared2, request, path, user));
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
            sched: Mutex::new(SchedState::default()),
            sched_cv: Condvar::new(),
            priority: Mutex::new(HashMap::new()),
            slot_swap: Mutex::new(SlotSwap::default()),
            ram_ready: Mutex::new(HashSet::new()),
            prompt_tokens: Mutex::new(HashMap::new()),
            ram_miss: Mutex::new(HashSet::new()),
            restore_applied: Mutex::new(HashSet::new()),
            snapshot_bad: Mutex::new(HashSet::new()),
            divergent: Mutex::new(HashSet::new()),
            session_slots: Mutex::new(HashMap::new()),
            slot_occ: Mutex::new(
                (0..max_concurrent)
                    .map(|_| SlotOcc {
                        owner: None,
                        dirty: false,
                        empty: true,
                    })
                    .collect(),
            ),
            slot_busy: Mutex::new(vec![false; max_concurrent]),
            slot_busy_cv: Condvar::new(),
            capture_dir: None,
            capture_max_bytes: 0,
            family_keys: HashMap::new(),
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
    fn plan_swap_same_session_stays_warm() {
        // Consecutive turns of one session must never touch disk.
        assert_eq!(
            plan_swap(Some("s1"), true, false, "s1", true),
            SwapPlan { save_prev: None, restore: false }
        );
    }

    #[test]
    fn lock_timeout_gives_up_instead_of_blocking_forever() {
        let m = Mutex::new(1);
        // Free mutex: acquired immediately.
        assert!(lock_timeout(&m, Duration::from_millis(50)).is_some());
        // Held mutex: the wait is bounded instead of blocking the caller (and,
        // in production, the client connection) for the whole generation.
        let held = m.lock().unwrap();
        let start = Instant::now();
        assert!(lock_timeout(&m, Duration::from_millis(80)).is_none());
        assert!(start.elapsed() < Duration::from_secs(2));
        drop(held);
        assert!(lock_timeout(&m, Duration::from_millis(80)).is_some());
    }

    #[test]
    fn slot_swap_is_keyed_by_conversation_not_scheduling_session() {
        // Sibling subagents share the parent's X-Session-ID but have their own
        // histories: a switch between them is a real swap.
        assert!(slot_holds_other_conversation(
            Some("conv_a"),
            Some("parent"),
            "conv_b"
        ));
        // The parent itself taking the slot back is a swap too.
        assert!(slot_holds_other_conversation(
            Some("conv_a"),
            Some("parent"),
            "parent"
        ));
        // Same conversation, same scheduling id: stay warm in place, never
        // self-restore (a restore clears the hybrid model's checkpoints).
        assert!(!slot_holds_other_conversation(
            Some("conv_a"),
            Some("parent"),
            "conv_a"
        ));
        // Clients without a conversation header fall back to the session id.
        assert!(!slot_holds_other_conversation(Some("s1"), Some("s1"), "s1"));
        assert!(slot_holds_other_conversation(Some("s1"), Some("s1"), "s2"));
        // Empty slot / adopted backend: nothing known to save.
        assert!(!slot_holds_other_conversation(None, None, "conv_a"));
    }

    #[test]
    fn plan_swap_eviction_saves_dirty_owner_and_restores() {
        // Evicting a dirty owner with a snapshot for the incoming session:
        // save the outgoing, restore the incoming.
        assert_eq!(
            plan_swap(Some("s1"), true, false, "s2", true),
            SwapPlan { save_prev: Some("s1".to_string()), restore: true }
        );
    }

    #[test]
    fn plan_swap_skips_save_when_owner_clean() {
        // No new turn since the last save -> no redundant disk write.
        assert_eq!(
            plan_swap(Some("s1"), false, false, "s2", true),
            SwapPlan { save_prev: None, restore: true }
        );
    }

    #[test]
    fn plan_swap_restores_into_fresh_empty_slot() {
        assert_eq!(
            plan_swap(None, false, true, "s1", true),
            SwapPlan { save_prev: None, restore: true }
        );
        // No snapshot -> nothing to restore.
        assert_eq!(
            plan_swap(None, false, true, "s1", false),
            SwapPlan { save_prev: None, restore: false }
        );
    }

    #[test]
    fn plan_swap_never_clobbers_adopted_slot() {
        // prev == None and empty == false: adopted backend, contents unknown.
        assert_eq!(
            plan_swap(None, false, false, "s1", true),
            SwapPlan { save_prev: None, restore: false }
        );
    }

    const MIB: u64 = 1024 * 1024;

    #[test]
    fn ram_budget_is_half_of_cache_ram() {
        // `--cache-ram 16384` -> 8 GiB may be occupied by the warm set.
        assert_eq!(ram_budget_bytes(16384), 8192 * MIB);
    }

    #[test]
    fn warm_set_does_not_fit_five_deep_sessions() {
        // Measured 2026-11-24: five concurrent agent sessions whose snapshot
        // files sum to 12.7 GiB. Inflated by 1.3x that is 16.5 GiB of live RAM
        // entries, far past the 8 GiB budget, so the switch must take the disk
        // swap instead of guessing RAM-warm.
        let sizes = [3136, 2857, 2235, 3576, 926].map(|m| m * MIB);
        let (total, limit) = warm_set_bytes(&sizes, 16384);
        assert!(total > limit, "total {total} should exceed limit {limit}");
    }

    #[test]
    fn warm_set_fits_two_small_sessions() {
        // Two 1.1 GiB sessions (the median) stay well inside the budget.
        let sizes = [1126 * MIB, 1126 * MIB];
        let (total, limit) = warm_set_bytes(&sizes, 16384);
        assert!(total <= limit);
    }

    #[test]
    fn estimated_ram_bytes_inflates_the_snapshot() {
        // A 2857 MiB snapshot was measured as a 3632 MiB live entry
        // (3095.5 MiB state + 537.3 MiB draft). The inflated estimate must
        // cover that and not run away from it.
        let est = pct_of_bytes(2857 * MIB, RAM_ENTRY_INFLATION_PCT);
        assert!(est >= 3632 * MIB, "estimate {est} must cover the live entry");
        assert!(est < 4096 * MIB, "estimate {est} should stay near it");
    }

    fn model_with_slot_dir(dir: &str) -> ModelConfig {
        let data = format!(
            r#"{{"name":"m","engine":"llamacpp","port":8085,"model_path":"/m.gguf",
                 "slot_save_path":"{}","extra_flags":["--cache-ram","8192"]}}"#,
            dir
        );
        serde_json::from_str(&data).unwrap()
    }

    #[test]
    fn unknown_size_never_fits_the_warm_set() {
        // No snapshot and no prompt seen: the conversation cannot be sized, so
        // the caller must take the disk path instead of guessing RAM-warm.
        // 2026-12-08: 633 skips ran against a 2.7-of-8-GiB estimate while the
        // real entries were 1.4-2.6 GB each.
        let model = model_with_slot_dir("/nonexistent-slots-for-test");
        assert_eq!(estimated_ram_bytes(&model, "ses_x", None), None);
        // A snapshot that exists on disk always wins.
        let dir = std::env::temp_dir().join(format!("llm-proxy-est-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::File::create(dir.join("ses_y.bin"))
            .unwrap()
            .set_len(1000 * MIB)
            .unwrap();
        let model = model_with_slot_dir(dir.to_str().unwrap());
        let by_file = estimated_ram_bytes(&model, "ses_y", Some(1)).unwrap();
        assert_eq!(by_file, pct_of_bytes(1000 * MIB, RAM_ENTRY_INFLATION_PCT));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prompt_size_sizes_a_conversation_without_a_snapshot() {
        // A brand-new deep subagent has no `.bin` yet. Its last prompt size is
        // the only signal, and it must not estimate as zero bytes.
        let model = model_with_slot_dir("/nonexistent-slots-for-test");
        let est = estimated_ram_bytes(&model, "ses_z", Some(100_000)).unwrap();
        assert_eq!(
            est,
            pct_of_bytes(100_000 * SNAPSHOT_BYTES_PER_TOKEN, RAM_ENTRY_INFLATION_PCT)
        );
        assert!(est > 1500 * MIB, "100k tokens must not look cheap: {est}");
    }

    #[test]
    fn divergence_without_restore_arms_a_restore() {
        // First miss with a good snapshot: the in-slot KV is not this
        // session's continuation, so restore the snapshot next time.
        assert_eq!(after_divergence(false, false), AfterDivergence::ForceRestore);
    }

    #[test]
    fn divergence_after_a_failed_restore_drops_the_snapshot() {
        // The restore was applied and the request still re-evaluated
        // everything: replaying it would only buy another full re-prefill.
        assert_eq!(after_divergence(true, false), AfterDivergence::DropSnapshot);
        // Once dropped it stays dropped until a save refreshes the file.
        assert_eq!(after_divergence(false, true), AfterDivergence::DropSnapshot);
        assert_eq!(after_divergence(true, true), AfterDivergence::DropSnapshot);
    }

    #[test]
    fn divergent_conversation_without_a_snapshot_still_gets_saved() {
        // With a snapshot on disk: keep it, the live state is garbage.
        assert!(keep_divergent_snapshot(true, true));
        // Without one there is nothing to protect. Skipping the save would
        // leave the conversation with no snapshot forever, so every turn it
        // returns to an empty slot and re-prefills its whole history.
        assert!(!keep_divergent_snapshot(true, false));
        // Non-divergent conversations always save.
        assert!(!keep_divergent_snapshot(false, true));
        assert!(!keep_divergent_snapshot(false, false));
    }

    #[test]
    fn capture_tag_is_stable_and_sanitized() {
        let a = capture_tag(1234, Some("ses_ab/cd"), b"body");
        assert_eq!(a, capture_tag(1234, Some("ses_ab/cd"), b"body"));
        assert!(a.starts_with("1234_ses_ab_cd_"));
        assert!(!a.contains('/'));
        // Different bodies -> different tags; no session -> "nosession".
        assert_ne!(a, capture_tag(1234, Some("ses_ab/cd"), b"other"));
        assert!(capture_tag(1, None, b"x").starts_with("1_nosession_"));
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
    fn try_claim_slot_is_atomic_and_repoints_busy_pins() {
        let shared = test_shared(multislot_config());
        let model = shared.config.models.get("bonsai").unwrap();
        assert_eq!(model.max_concurrent, 2);

        // Two live sessions claim distinct slots; a third finds none free.
        let a = try_claim_slot(&shared, model, Some("A")).unwrap();
        let b = try_claim_slot(&shared, model, Some("B")).unwrap();
        assert_ne!(a, b, "two live sessions must not share a slot");
        assert!(try_claim_slot(&shared, model, Some("C")).is_none());

        // A returning session (its slot was released when the last stream ended)
        // gets its pinned slot back while it is free.
        slot_gate_release(&shared, a);
        assert_eq!(try_claim_slot(&shared, model, Some("A")).unwrap(), a);

        // Release A again; a *new* session takes the free slot even though B's
        // pin is on the other one.
        slot_gate_release(&shared, a);
        let c = try_claim_slot(&shared, model, Some("C")).unwrap();
        assert_eq!(c, a);
        assert_eq!(shared.session_slots.lock().unwrap().get("C").unwrap().0, a);

        // Release B and a fresh session claims it.
        slot_gate_release(&shared, b);
        let d = try_claim_slot(&shared, model, Some("D")).unwrap();
        assert_eq!(d, b);

        // A session whose stale pin is out of range still gets an in-range slot
        // once one is free.
        slot_gate_release(&shared, c);
        shared
            .session_slots
            .lock()
            .unwrap()
            .insert("stale".to_string(), (99, Instant::now()));
        let s = try_claim_slot(&shared, model, Some("stale")).unwrap();
        assert!(s < model.max_concurrent, "stale index not corrected: {}", s);
    }

    #[test]
    fn admit_multi_slot_holds_until_a_slot_frees() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let shared = test_shared(multislot_config());
        let model = shared.config.models.get("bonsai").unwrap().clone();

        // Fill every slot.
        let c0 = try_claim_slot(&shared, &model, Some("a")).unwrap();
        let _c1 = try_claim_slot(&shared, &model, Some("b")).unwrap();

        // Hold cap is tiny so the test is fast.
        let shared2 = Arc::clone(&shared);
        let model2 = model.clone();
        let done = Arc::new(AtomicUsize::new(0));
        let done2 = Arc::clone(&done);
        let waiter = std::thread::spawn(move || {
            let slot = admit_multi_slot(&shared2, &model2, Some("waiter"));
            done2.store(slot.map(|s| s + 1).unwrap_or(0), Ordering::SeqCst);
        });

        // Give the waiter a moment to enter the hold, then free a slot.
        std::thread::sleep(Duration::from_millis(100));
        slot_gate_release(&shared, c0);
        waiter.join().unwrap();
        let got = done.load(Ordering::SeqCst);
        assert_eq!(got, c0 + 1, "held waiter should claim the freed slot");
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
        let pol = test_policy(60);
        let mut s = SchedState::default();

        // first session acquires a spot
        assert_eq!(sched_admit(&mut s, "a", None, 2, Priority::Normal, &pol, true, test_child_lease()), (true, 0));
        // being admitted marks the session sticky-seen: it must never be 503'd
        // again, even after an eviction
        assert!(s.seen.iter().any(|x| x == "a"));
        // same session always admitted (renews, moves to front)
        assert_eq!(sched_admit(&mut s, "a", None, 2, Priority::Normal, &pol, true, test_child_lease()), (true, 0));
        // second distinct session fills the cap
        assert_eq!(sched_admit(&mut s, "b", None, 2, Priority::Normal, &pol, true, test_child_lease()), (true, 0));
        // third session denied: 1st outsider -> 30s
        assert_eq!(sched_admit(&mut s, "c", None, 2, Priority::Normal, &pol, true, test_child_lease()), (false, 30));
        // fourth: 2nd outsider -> 60s
        assert_eq!(sched_admit(&mut s, "d", None, 2, Priority::Normal, &pol, true, test_child_lease()), (false, 60));
        // repeated outsider keeps its rank
        assert_eq!(sched_admit(&mut s, "c", None, 2, Priority::Normal, &pol, true, test_child_lease()), (false, 30));
        // admitted session (even mid-stream) still admitted
        s.current = Some("a".to_string());
        assert_eq!(sched_admit(&mut s, "a", None, 2, Priority::Normal, &pol, true, test_child_lease()), (true, 0));

        // simulate both admitted sessions idle past the lease: an outsider may
        // evict the least-recently-active one (the current one stays protected)
        let now = Instant::now();
        s.last_active.insert("a".to_string(), now - Duration::from_secs(120));
        s.last_active.insert("b".to_string(), now - Duration::from_secs(61));
        assert_eq!(sched_admit(&mut s, "c", None, 2, Priority::Normal, &pol, true, test_child_lease()), (true, 0));
        assert_eq!(s.admitted, vec!["c".to_string(), "a".to_string()]);
        // the evicted previously-warm session stays sticky-seen, so a returning
        // request for it is HELD (is_retry), never a fresh 503
        assert!(s.seen.iter().any(|x| x == "a"));

        // a currently-streaming session is protected from eviction even when
        // its lease lapses
        let mut s2 = SchedState::default();
        sched_admit(&mut s2, "a", None, 1, Priority::Normal, &pol, true, test_child_lease());
        s2.current = Some("a".to_string());
        s2.last_active.insert("a".to_string(), Instant::now() - Duration::from_secs(120));
        assert_eq!(sched_admit(&mut s2, "c", None, 1, Priority::Normal, &pol, true, test_child_lease()), (false, 30));
        assert_eq!(s2.admitted, vec!["a".to_string()]);

        // but an idle (non-streaming) session past its lease IS evictable
        let mut s3 = SchedState::default();
        sched_admit(&mut s3, "a", None, 1, Priority::Normal, &pol, true, test_child_lease());
        s3.last_active.insert("a".to_string(), Instant::now() - Duration::from_secs(120));
        assert_eq!(sched_admit(&mut s3, "c", None, 1, Priority::Normal, &pol, true, test_child_lease()), (true, 0));
        assert_eq!(s3.admitted, vec!["c".to_string()]);
    }

    /// Lane policy used by the scheduler tests.
    fn test_child_lease() -> Duration {
        Duration::from_secs(30)
    }

    fn test_policy(normal_secs: u64) -> LanePolicy {
        LanePolicy {
            high: Duration::from_secs(300),
            normal: Duration::from_secs(normal_secs),
            background: Duration::from_secs(30),
            starvation: Duration::from_secs(600),
        }
    }

    #[test]
    fn sched_priority_lanes_evict_weakest_first() {
        let pol = test_policy(60);
        let mut s = SchedState::default();
        let now = Instant::now();

        // fill both warm spots: one background, one normal, both idle past lease
        assert_eq!(sched_admit(&mut s, "bg", None, 2, Priority::Background, &pol, true, test_child_lease()), (true, 0));
        assert_eq!(sched_admit(&mut s, "nm", None, 2, Priority::Normal, &pol, true, test_child_lease()), (true, 0));
        s.last_active.insert("bg".to_string(), now - Duration::from_secs(120));
        s.last_active.insert("nm".to_string(), now - Duration::from_secs(120));

        // high may evict any weaker lane; background goes first
        assert_eq!(sched_admit(&mut s, "hi", None, 2, Priority::High, &pol, true, test_child_lease()), (true, 0));
        assert!(s.admitted.iter().any(|x| x == "hi"));
        assert!(s.admitted.iter().any(|x| x == "nm"));
        assert!(!s.admitted.iter().any(|x| x == "bg"));

        // normal cannot evict an idle high session, even past its lease (keep
        // the other normal session fresh so only the high one is a candidate)
        s.last_active.insert("hi".to_string(), now - Duration::from_secs(120));
        s.last_active.insert("nm".to_string(), Instant::now());
        assert_eq!(sched_admit(&mut s, "nm2", None, 2, Priority::Normal, &pol, true, test_child_lease()), (false, 30));
        assert!(s.admitted.iter().any(|x| x == "hi"));

        // background cannot evict normal either, even when both are idle
        s.last_active.insert("nm".to_string(), now - Duration::from_secs(120));
        let (bg_ok, _) = sched_admit(&mut s, "bg2", None, 2, Priority::Background, &pol, true, test_child_lease());
        assert!(!bg_ok);
        assert!(s.admitted.iter().any(|x| x == "nm"));

        // background can displace background
        let mut b = SchedState::default();
        sched_admit(&mut b, "bg1", None, 1, Priority::Background, &pol, true, test_child_lease());
        b.last_active.insert("bg1".to_string(), now - Duration::from_secs(120));
        assert_eq!(sched_admit(&mut b, "bg2", None, 1, Priority::Background, &pol, true, test_child_lease()), (true, 0));
        assert_eq!(b.admitted, vec!["bg2".to_string()]);
    }

    #[test]
    fn sched_child_never_evicts_root() {
        let pol = test_policy(60);
        let now = Instant::now();

        // parent + one child filling a 2-slot set, both idle past the lease: a
        // second subagent may take the *child's* spot, never the parent's.
        let mut s = SchedState::default();
        assert_eq!(sched_admit(&mut s, "parent", None, 2, Priority::Normal, &pol, true, test_child_lease()), (true, 0));
        assert_eq!(sched_admit(&mut s, "child", None, 2, Priority::Normal, &pol, false, test_child_lease()), (true, 0));
        s.last_active.insert("parent".to_string(), now - Duration::from_secs(600));
        s.last_active.insert("child".to_string(), now - Duration::from_secs(600));
        assert_eq!(sched_admit(&mut s, "child2", None, 2, Priority::Normal, &pol, false, test_child_lease()), (true, 0));
        assert!(s.admitted.iter().any(|x| x == "parent"), "parent keeps its warm spot");
        assert!(!s.admitted.iter().any(|x| x == "child"), "the sibling was the victim");

        // two idle roots and no children: a child is denied rather than
        // displacing a parent.
        let mut s2 = SchedState::default();
        sched_admit(&mut s2, "p1", None, 2, Priority::Normal, &pol, true, test_child_lease());
        sched_admit(&mut s2, "p2", None, 2, Priority::Normal, &pol, true, test_child_lease());
        s2.last_active.insert("p1".to_string(), now - Duration::from_secs(600));
        s2.last_active.insert("p2".to_string(), now - Duration::from_secs(600));
        assert_eq!(sched_admit(&mut s2, "c", None, 2, Priority::Normal, &pol, false, test_child_lease()), (false, 30));

        // a root prefers a child as its victim, even when the child is fresher.
        let mut s3 = SchedState::default();
        sched_admit(&mut s3, "parent", None, 2, Priority::Normal, &pol, true, test_child_lease());
        sched_admit(&mut s3, "child", None, 2, Priority::Normal, &pol, false, test_child_lease());
        s3.last_active.insert("parent".to_string(), now - Duration::from_secs(600));
        s3.last_active.insert("child".to_string(), now - Duration::from_secs(600));
        assert_eq!(sched_admit(&mut s3, "root2", None, 2, Priority::Normal, &pol, true, test_child_lease()), (true, 0));
        assert!(!s3.admitted.iter().any(|x| x == "child"), "child evicted before the parent");
    }

    #[test]
    fn sched_child_lane_runs_one_sibling_at_a_time() {
        let pol = test_policy(60);
        let mut s = SchedState::default();
        // The parent opens the family's warm spot, then hands it to one child.
        assert_eq!(
            sched_admit(&mut s, "parent", Some("parent"), 2, Priority::Normal, &pol, true, test_child_lease()),
            (true, 0)
        );
        assert_eq!(
            sched_admit(&mut s, "parent", Some("child_a"), 2, Priority::Normal, &pol, false, test_child_lease()),
            (true, 0)
        );
        // The same sibling keeps the lane across its turns: warm in place.
        assert_eq!(
            sched_admit(&mut s, "parent", Some("child_a"), 2, Priority::Normal, &pol, false, test_child_lease()),
            (true, 0)
        );
        // A different sibling is held while the first is still working.
        assert_eq!(
            sched_admit(&mut s, "parent", Some("child_b"), 2, Priority::Normal, &pol, false, test_child_lease()),
            (false, NEWCOMER_WAIT_STEP_SECS)
        );
        // ...but the family's own session always gets in, even while a child owns
        // the lane. It may itself be a subagent of a higher parent (`is_root`
        // false), which is the normal "subagent that spawns subagents" shape.
        assert_eq!(
            sched_admit(&mut s, "parent", Some("parent"), 2, Priority::Normal, &pol, false, test_child_lease()),
            (true, 0)
        );
        // The same still holds for a real root.
        assert_eq!(
            sched_admit(&mut s, "parent", Some("parent"), 2, Priority::Normal, &pol, true, test_child_lease()),
            (true, 0)
        );
        // Once the active sibling has been quiet past its lease, the lane moves.
        s.active_child.insert(
            "parent".to_string(),
            ("child_a".to_string(), Instant::now() - Duration::from_secs(120)),
        );
        assert_eq!(
            sched_admit(&mut s, "parent", Some("child_b"), 2, Priority::Normal, &pol, false, test_child_lease()),
            (true, 0)
        );
        assert_eq!(
            s.active_child.get("parent").map(|(c, _)| c.as_str()),
            Some("child_b")
        );
    }

    #[test]
    fn sched_child_lane_is_per_family() {
        let pol = test_policy(60);
        let mut s = SchedState::default();
        sched_admit(&mut s, "p1", Some("p1"), 3, Priority::Normal, &pol, true, test_child_lease());
        sched_admit(&mut s, "p1", Some("p1_child"), 3, Priority::Normal, &pol, false, test_child_lease());
        // A different family's child is not blocked by p1's lane.
        assert_eq!(
            sched_admit(&mut s, "p2", Some("p2_child"), 3, Priority::Normal, &pol, false, test_child_lease()),
            (true, 0)
        );
    }

    #[test]
    fn sched_priority_high_uses_longer_lease() {
        let pol = test_policy(60);
        let mut s = SchedState::default();
        let now = Instant::now();
        sched_admit(&mut s, "h1", None, 1, Priority::High, &pol, true, test_child_lease());
        // 100s idle: past the normal lease, inside the high lease
        s.last_active.insert("h1".to_string(), now - Duration::from_secs(100));
        assert_eq!(sched_admit(&mut s, "h2", None, 1, Priority::High, &pol, true, test_child_lease()), (false, 30));
        // 400s idle: the high lease lapsed, high may displace high
        s.last_active.insert("h1".to_string(), now - Duration::from_secs(400));
        assert_eq!(sched_admit(&mut s, "h2", None, 1, Priority::High, &pol, true, test_child_lease()), (true, 0));
        assert_eq!(s.admitted, vec!["h2".to_string()]);
    }

    #[test]
    fn sched_background_promoted_after_starvation() {
        let pol = test_policy(60);
        let mut s = SchedState::default();
        let now = Instant::now();
        sched_admit(&mut s, "a", None, 2, Priority::Normal, &pol, true, test_child_lease());
        sched_admit(&mut s, "b", None, 2, Priority::Normal, &pol, true, test_child_lease());
        s.last_active.insert("a".to_string(), now - Duration::from_secs(120));
        s.last_active.insert("b".to_string(), now - Duration::from_secs(120));

        // background is denied while both normal sessions are inside the warm set
        assert_eq!(sched_admit(&mut s, "bg", None, 2, Priority::Background, &pol, true, test_child_lease()), (false, 30));
        // after the starvation window it is treated as normal and gets a spot
        s.outsider_since.insert("bg".to_string(), now - Duration::from_secs(700));
        assert_eq!(sched_admit(&mut s, "bg", None, 2, Priority::Background, &pol, true, test_child_lease()), (true, 0));
        assert!(s.admitted.iter().any(|x| x == "bg"));
    }

    #[test]
    fn priority_parsing() {
        assert_eq!(parse_priority(Some("high")), Priority::High);
        assert_eq!(parse_priority(Some("  HIGH ")), Priority::High);
        assert_eq!(parse_priority(Some("interactive")), Priority::High);
        assert_eq!(parse_priority(Some("background")), Priority::Background);
        assert_eq!(parse_priority(Some("batch")), Priority::Background);
        assert_eq!(parse_priority(Some("normal")), Priority::Normal);
        assert_eq!(parse_priority(Some("nonsense")), Priority::Normal);
        assert_eq!(parse_priority(None), Priority::Normal);
    }

}

#[cfg(test)]
mod keepalive_tests {
    use super::*;

    /// A backend that stays silent for `silent` then emits one SSE event.
    struct Silent {
        silent: Duration,
        payload: Option<Vec<u8>>,
    }
    impl Read for Silent {
        fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
            if let Some(p) = self.payload.take() {
                let n = out.len().min(p.len());
                out[..n].copy_from_slice(&p[..n]);
                return Ok(n);
            }
            thread::sleep(self.silent);
            self.payload = Some(b"data: {\"ok\":true}\n\n".to_vec());
            self.read(out)
        }
    }

    /// The keepalive must be large enough that `io::copy`'s two 8 KiB reads
    /// push tiny_http's 8 KiB `chunked_transfer` buffer out. Anything smaller is
    /// silently held until the response ends — the exact bug that produced 524s.
    #[test]
    fn keepalive_payload_exceeds_encoder_buffer() {
        let pad = sse_keepalive_bytes();
        assert!(pad.len() > 8192, "pad {} <= 8192", pad.len());
        assert!(pad.starts_with(b": "), "must be an SSE comment, not an event");
        assert!(pad.ends_with(b"\n"));
    }

    /// Silences shorter than the keepalive window pass through untouched.
    #[test]
    fn short_silence_is_not_padded() {
        let inner = Silent { silent: Duration::from_millis(10), payload: None };
        let mut r = KeepAliveReader::new(inner, Box::new(|| {}));
        let mut out = vec![0u8; 4096];
        let n = r.read(&mut out).unwrap();
        assert!(n > 0);
        assert_eq!(&out[..n], b"data: {\"ok\":true}\n\n");
    }

    #[test]
    fn parse_family_keys_maps_key_to_name_and_skips_malformed() {
        let m = parse_family_keys("alice:sk-alice-1, bob:sk-bob-2,,no-colon,carol:,sk-only-key:");
        assert_eq!(m.get("sk-alice-1"), Some(&"alice".to_string()));
        assert_eq!(m.get("sk-bob-2"), Some(&"bob".to_string()));
        assert_eq!(m.len(), 2);
    }

    #[test]
    fn parse_family_keys_empty_is_empty() {
        assert!(parse_family_keys("").is_empty());
        assert!(parse_family_keys("  ,  ").is_empty());
    }
}
