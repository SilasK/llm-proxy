# llm-proxy — thin lifecycle router for llama.cpp / vLLM

Single-GPU LLM hosting is painful: one model at a time (24 GB VRAM), slow cold starts, Cloudflare dropping held connections after ~100s, and concurrent sessions thrashing each other's KV cache.

`llm-proxy` is a **thin Rust router** (`tiny_http` + `ureq`, 4 deps) that sits in front of `llama-server` or `vllm serve` and handles all the plumbing:

- **Auth boundary** — Bearer token checked here, stripped before forwarding (backends bind `127.0.0.1` with no key, no token in backend logs)
- **Model routing** — resolves `model` by config key / display name / alias, rewrites the body to the canonical served name (vLLM/llama-server 404 on client keys), strips empty `tools: []`
- **Lifecycle** — spawns backends on demand, health-polls `/health` every 500 ms up to `wait_ms`, kills the whole process group (SIGTERM → SIGKILL) so CUDA workers die with the parent, re-adopts healthy backends after a proxy restart (so `systemctl restart llm-proxy` never kills warm sessions)
- **Cloudflare-safe cold starts** — request that triggers a load holds up to `hold_ms` (85 s, < Cloudflare's ~100 s drop), others get `503 + Retry-After` immediately; warm sessions are held through the load instead of bounced
- **Idle unload** — kills after `idle_timeout_secs` (30 min), deferred while `in_flight > 0` so a long generation is never SIGTERM'd mid-stream
- **Session-aware KV preservation** (`llamacpp` engine) — serial `llama-server -np 1` only has one slot. The proxy keeps a small warm set (`max_sessions: 2`, `lease_secs: 75 s`) so only 2 sessions churn the RAM prompt cache (`--cache-ram`) + context checkpoints. Warm sessions are never 503'd — they're held server-side up to `sched_hold_ms` (240 s, < client's 300 s headers timeout) then get a retryable 503 that the client's `maxRetries` loop re-queues. Disk slot save/restore (`--slot-save-path`) snapshots KV + recurrent state on eviction and restores on re-admit, so a session switch resumes from cache with only new tokens evaluated.
- **Unified error envelope** — all errors are `{"error":{"type","message","retryable"}}` + `Retry-After` on 503s, router-served `/health` and `/v1/models` survive idle unload.

Tested on a single 24 GB card with Qwen3.8-27B-MTP (GGUF Q5_K/Q4_K, `--ctx-size 200000`, `--cache-ram 16384`, `--ctx-checkpoints 6`, `--reasoning-preserve`) behind `cloudflared` at `qwen.silask.ch`.

## When is this useful?

- You self-host on one GPU and want to multiplex models without keeping all of them in VRAM
- You're behind Cloudflare Tunnel and need cold starts not to surface as 502s
- You run agentic clients (opencode, etc.) with 2–4 concurrent sessions and need KV to stay warm instead of re-prefilling 120 K tokens on every switch
- You want a minimal, auditable Rust binary instead of a Python gateway

If you run multi-GPU or keep all models resident, you don't need this.

## Architecture

```
Internet → Cloudflare → cloudflared tunnel → llm-proxy:8081 → llama-server:8082 / vllm:8091
                                              (thin router)    (one at a time)
LAN clients ────────────────────────────────→ llm-proxy:8081
```

## Quick start

```bash
cargo build --release
cp models.json.example models.json
cp llm-proxy.env.example llm-proxy.env   # set LLM_API_KEY
# edit models.json: model_path / serve, ports, ctx_size, extra_flags
./target/release/llm-proxy
# or: systemctl --user enable --now llm-proxy (see llm-proxy.service.example)
```

```bash
curl http://127.0.0.1:8081/v1/chat/completions \
  -H "Authorization: Bearer $LLM_API_KEY" \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Hello"}]}'
```

## Configuration

`LLM_MODELS_CONFIG` env var or `models.json` in the working directory. See `models.json.example`:

- Global: `default_model`, `idle_timeout_secs`, `lease_secs`, `max_sessions`, `sched_hold_ms`, `slot_retention_secs`/`slot_max_bytes`, `llama_server_bin`
- Per model: `name`, `engine` (`llamacpp` | `vllm`), `port`, `model_path` (llamacpp) or `serve` (vllm command vector), `ctx_size`, `extra_flags`, `wait_ms`/`drain_ms`/`hold_ms`/`retry_secs`, `slot_save_path`, `log_path`, `aliases`

`llm-proxy.env` (loaded via systemd `EnvironmentFile`):

```
LLM_PROXY_PORT=8081
LLM_PROXY_HOST=0.0.0.0
LLM_API_KEY=your-secret
# LLM_MODELS_CONFIG=/path/to/models.json
```

## Client requirements

Set `maxRetries` high (e.g. 60). A busy warm set returns `503 + Retry-After` (30/60/120 s escalation) while admitted sessions hold the slot — the default `maxRetries: 2` gives up before `lease_secs` (75 s) frees a spot. A 503 is retryable; a headers-timeout abort (undici default 300 s) is *not* — `sched_hold_ms` (240 s) stays below it so the 503 lands first.

Pass a stable `X-Session-ID` (e.g. `opencode-${SESSION_ID}`) so the scheduler can keep KV warm per-session. Without it, every request is a new session and gets the newcomer 503.

## Files

- `src/main.rs` — single-file proxy (~2100 lines)
- `models.json.example` — example config for both engines
- `llm-proxy.env.example` — env template (no secrets)
- `llm-proxy.service.example` — systemd user unit (`KillMode=process` so restarts don't kill llama-server)

## Diagnostics

```bash
systemctl --user status llm-proxy
journalctl --user -u llm-proxy -n 50 --no-pager  # fwd/stream/done/reject with session + desc="..."
nvidia-smi --query-gpu=memory.used --format=csv,noheader
pgrep -af llama-server
tail -20 logs/qwen.log  # MTP acceptance, tok/s, checkpoint activity (needs -lv 4)
```

## License

MIT — see `LICENSE`.
