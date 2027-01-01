# easyai-server — the OpenAI-compatible chat server

> **A drop-in `llama-server` replacement that loads a GGUF, exposes
> `/v1/chat/completions` (streaming SSE + tool calls), serves an
> embedded SvelteKit webui, and answers MCP / Ollama clients out of the
> same process.** Single binary, hardened systemd unit, central INI
> config, keyword-indexed knowledge tools (a passive RAG technique),
> operator-defined external tools.

---

## Table of contents

1. [Configuration — `/etc/easyai/easyai.ini`](#1-configuration--etceasyaieasyaiini)
2. [Command-line flags](#2-command-line-flags)
3. [API endpoints](#3-api-endpoints)
4. [Tool gating + sandbox](#4-tool-gating--sandbox)
5. [Authentication](#5-authentication)
6. [The default persona — Deep](#6-the-default-persona--deep)
7. [Webui customisation](#7-webui-customisation) · [MODELS dashboard](#models-dashboard-models)
8. [Performance tuning](#8-performance-tuning)
9. [Verbose observability](#9-verbose-observability)
10. [Hardening / security](#10-hardening--security)
11. [Cross-references](#11-cross-references)

---

## 1. Configuration — `/etc/easyai/easyai.ini`

Every CLI flag `easyai-server` accepts has a matching INI entry. The
systemd unit's `ExecStart` is intentionally short — operators tweak
this file and restart, not the unit.

### Two ways to change it without a text editor

Both are drawn from one description of the file
(`src/settings.cpp`, an [INIx](https://github.com/solariun/INIx) schema):
every key with its type, limits, allowed values and what each one means,
default and explanation. A key added there appears in both.

| Where | How |
| --- | --- |
| Browser | `/models` → **Settings**. One control per key, grouped by section, with the explanation beside it. A key with a fixed set of values offers only those. Model profiles, peer models and MCP users are added and removed in the panel at the top. **Save** writes the file; **Restart now** applies it. |
| Terminal | `easyai-config` — the same, full screen. Run it as a user who may write the file: `sudo -u easyai easyai-config`. |
| Scripts | `easyai-config check` (every problem with its line; exit 1 on errors) · `list [SECTION]` · `get KEY` · `set KEY=VALUE …` (all of them or none) · `explain KEY` · `add\|remove profile\|peer\|mcp_user NAME` · `schema` (JSON). Keys are written `SECTION.key`, e.g. `ENGINE.context`. `--config FILE` picks another file. |

Keys in the full-screen configurator: arrows and Tab move, Enter changes
the focused key, `/` searches every section, `d` puts a key back to its
default, `u` undoes one change, `D` discards all, `s` reviews and saves,
`a` adds a profile, a peer or an MCP user, `p` shows the problems found in
the file, `?` lists every key, `q` leaves (asking first when changes
wait).

What both guarantee: a wrong value is refused with a sentence and nothing
is written; several changes are written together or not at all; the notes
and the order of the file stay; the earlier version is kept in
`.easyai.ini.history/` beside the file; a secret (passwords, keys, MCP
tokens) is never shown, only "set" or "not set". The server reads the
file when it starts, so a change needs a restart.

The text editor of the **Services** tab is still there for notes and for
keys the description does not know.

### File location

| Path | Notes |
| --- | --- |
| `/etc/easyai/easyai.ini` | Default — what the installer drops and what the systemd unit reads via `--config`. |
| `<other path>` | Pass `--config /path/to.ini` on the binary's command line. |

The file is owned `root:easyai`, mode `640` — readable by the
service user, world-unreadable.

### Precedence

```
   CLI flag  >  [MODEL_<match>]  >  [ENGINE]  >  hardcoded default
   (highest)     (per-model)        (this file)     (in the binary)
```

`[MODEL_<pattern>]` sections (see below) sit between CLI and
`[ENGINE]` — they let per-model overrides apply without touching the
global section. If the operator passed `--port 8080` in the systemd
unit AND the INI says `port = 9090`, the server listens on **8080**.
Drop the CLI flag and the INI value takes over.

Every flag in the tables below has its INI key, and every key is written
(commented, with its default) in `resources/easyai.ini.example` — the
complete reference INI. ctest `ini_keys` (`tests/test_ini_keys.sh`) fails
the build's tests when a flag's key is missing from that file or from this
page. An INI kept across `install_easyai_server.sh --upgrade` gets keys
added after it was written only where the installer says so (the
`memory_mode` / `expert_cache` / `no_expert_prefetch` trio, 2026-11-20).

### Sections

| Section | Purpose | Status |
| --- | --- | --- |
| `[SERVER]` | HTTP layer, paths, tool gating, MCP auth posture | active |
| `[ENGINE]` | Model loading + inference tunables | active |
| `[MODEL_<pattern>]` | Per-model `[ENGINE]` overrides matched by model filename | active |
| `[STT]` | Voice transcription: whisper model, language, threads | active |
| `[TTS]` | Text-to-speech for `POST /v1/audio/speech` and the assistant's voice: engine, Kokoro files and voices, fallbacks | active |
| `[ASSISTANT]` | The voice assistant built into the server (2026-11-14): `enabled`, wake name, devices, timings, brain | active |
| `[MCP_USER]` | Bearer-token auth for `/mcp` (one user per line) | active |
| `[TOOLS]` | Per-tool ACL (`mcp_allowed = …`) | reserved for a future release |

The `[TOOLS]` section is recognised by the parser but **not yet
consumed** by code. Populating it does no harm; the keys are ignored
until a future release wires them.

### Format quick reference

```ini
# comments start with # or ;
; both work

[Section]
key = value
key2 = "value with spaces or trailing whitespace"   ; quotes optional
empty_key =
```

- Whitespace around `=`, section names, keys, and values is trimmed.
- Boolean values accept: `on` / `off`, `true` / `false`, `yes` / `no`,
  `1` / `0`, `enable` / `disable`, `enabled` / `disabled`.
- Surrounding double-quotes on values are stripped, so values can
  preserve internal whitespace by being quoted.
- Duplicate keys within a section: last value wins.
- Missing file: server starts with hardcoded defaults.

### `[SERVER]`

The HTTP layer, paths, tool gating, MCP auth.

| Key | Type | CLI equivalent | Default | Notes |
| --- | --- | --- | --- | --- |
| `model` | path | `-m`, `--model` | (none) | GGUF file the engine loads, or an `ai.gguf` symlink (Slink target). **A missing or unloadable file no longer aborts start-up**: the server comes up with no model, every generation route answers `503 model_not_loaded`, the webui locks the prompt with a banner pointing at `/models`, and the first successful **Run** (or **Run + slink**) from the MODELS dashboard brings chat back without a restart. |
| `host` | string | `--host` | `127.0.0.1` | Bind address. `0.0.0.0` to listen on every interface. |
| `port` | int | `--port` | `8080` | TCP port. |
| `alias` | string | `-a`, `--alias` | basename of `model` | Public model id reported by `/v1/models` and `/api/tags`. |
| `sandbox` | path | `--sandbox` | (none) | Root directory for `bash` and `*_file` tools. **Auto-registers the `*_file` tools** when set (no need to also pass `--allow-fs`). `bash` still requires `--allow-bash`. |
| `system_file` | path | `-s`, `--system-file` | (none — uses built-in default) | File containing the server-default system prompt. |
| `system_inline` | string | `--system` | (none) | Inline system prompt. Beats `system_file` if both are set. |
| `external_tools` | path | `--external-tools` | (none — feature off) | Directory of `EASYAI-*.tools` manifests. See `EXTERNAL_TOOLS.md`. |
| `memory` | path | `--memory` | (none — feature off) | Directory of knowledge entries. Also triggers per-request injection of a compact `# MEMORY VOCABULARY` block into the AUTHORITATIVE preamble so the model sees its current keyword index without having to call `keywords_knowledge`. The legacy key `rag` (CLI `--RAG`) is still read for back-compat. See `RAG.md` §5 "Automatic vocabulary injection" and `design.md` §5c. |
| `webui_title` | string | `--webui-title` | `Deep` | Document title pinned in the embedded webui. |
| `webui_icon` | path | `--webui-icon` | (none) | `.ico` / `.png` / `.svg` / `.gif` / `.jpg` / `.webp`. |
| `webui_mode` | enum | `--webui` | `modern` | `modern` (embedded llama-server bundle) or `minimal` (inline). |
| `webui_placeholder` | string | `--webui-placeholder` | `Type a message…` | Input box hint. |
| `webui_password` | string | `--webui-password` | (none — open) | Password gate for the `/models` dashboard and its API. Empty leaves it open. A session cookie, separate from `api_key` (which still guards `/v1/*`). See §7 "MODELS dashboard". |
| `download_dir` | path | `--download-dir` | (directory of `--model`) | Where the MODELS download manager writes / lists / deletes GGUF weights, and the directory the dashboard introspects + hot-swaps from. Defaults to the folder the loaded model lives in. |
| `data_dir` | path | `--data-dir` | (`download_dir`) | Where the MODELS dashboard persists its HuggingFace catalog snapshot (`easyai_hf_catalog.json`), so a restart serves the last list instantly and the 1-hour refresh clock survives. The server creates it if missing. The installer sets it to `/var/lib/easyai/data`. |
| `catalog_size` | int | `--catalog-size` | `1000` | Size of each half of the `/models` catalog snapshot: the N **most-downloaded** GGUF repos (the stable backbone — unsloth, bartowski, Qwen, google, ggml-org…) plus the N **most-recently-updated** ones (today's releases), deduplicated with the popular list first. Paged from HuggingFace, refreshed on request once the snapshot is >1h old. Clamped to `[1, 1000]`. A non-empty `search` is not limited to the snapshot: it also queries HuggingFace's own index live (see `/models/api/models`). |
| `metrics` | bool | `--metrics` | `off` | Expose Prometheus `/metrics`. |
| `verbose` | bool | `-v`, `--verbose` | `off` | Noisy logs. Enables HTTP-level `→` / `←` lines per request (with status, duration, bytes, running totals). The periodic `METRICS` line is **independent of verbose** — see `metrics_interval` below. |
| `metrics_interval` | int | `--metrics-interval` | `300` | Periodic METRICS log line every N seconds, **ALWAYS ON regardless of `verbose`** since 2026-05-09. Reports CPU%, iowait%, load avg, process RSS + peak, system mem, GPU GTT (Linux/AMD), HTTP in-flight + cumulative reqs / err / bytes, fd usage, AND TCP state breakdown with **explicit `TIME_WAIT N/M ephemeral ports (X.X% [elevated\|HIGH\|CRITICAL])`** so socket exhaustion shows up before connections fail. `0` disables. Default `300` (5 min) — low-overhead enough to leave on permanently; bump down (60, 30, 5) when actively troubleshooting. Lives outside Prometheus `/metrics` so you can tail it from journalctl. |
| `allow_fs` | bool | `--allow-fs` | `off` | Register the unified `fs` tool (action=`read` / `write` / `list` / `glob` / `grep` / `check_path` / `cwd` / `sandbox`). **`--sandbox` ALONE no longer implies `--allow-fs`** (the sandbox is also the cwd / external-tools root / `fs(action="sandbox")` target — operators legitimately set it while keeping the `fs` tool off). Pass `--allow-fs` explicitly. `--allow-bash` still implies `fs` (bash strictly subsumes it). |
| `allow_bash` | bool | `--allow-bash` | `off` | Register the `bash` tool. **Not** a hardened sandbox. Note: on the server, `--allow-bash` alone does NOT auto-register `fs` — pass `--allow-fs` alongside if you want both. (The cli / local helpers DO auto-register `fs` whenever `--allow-bash` or `--allow-python` is on, since they treat the operator's intent as "let the model touch files".) |
| `allow_python` | bool | (no `--allow-python`; `--no-python` flips off) | `on` | Register the compute tool — runs Python 3 snippets via `python3 -I -S -E -c <code>`. **Model-facing name: `evaluate`** (renamed 2026-05-26 from `python3` to defeat the model's "python = write files" training prior; `canonical_tool_name("python3")` still aliases to `evaluate` for back-compat). **Defaults ON**, auto-registered whenever `--sandbox` is set or `--allow-bash` is on. Isolated stdlib-only interpreter: no PYTHON* env, no site-packages, no cwd on `sys.path`; third-party imports fail with ModuleNotFoundError. **READ-ONLY disk surface**: the Python preamble wraps `builtins.open` / `io.open` / `os.open` to reject (a) any path resolving outside the sandbox root AND (b) any write-mode call (`'w'/'a'/'x'/'+'` mode chars, or `O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND` flags) regardless of path. PermissionError points the model at the filesystem write tool registered this session. Defense-in-depth, not a hardened sandbox: `import os` / `import socket` / `import subprocess` / `import ctypes` all still work (closure-cell introspection also bypasses — see SECURITY_AUDIT §23.2). Pass `--no-python` (or `[SERVER] allow_python = off`) to skip registration. |
| `use_google` | bool | `--use-google` | `off` | Enable `engine="google"` inside the unified `web` tool (Google Custom Search JSON API), and let the default `engine="auto"` cascade try google as its first hop. Requires `GOOGLE_API_KEY` and `GOOGLE_CSE_ID` env vars. Counts against your Google quota (free tier: 100 queries/day per key). When either env var is missing the auto cascade silently skips google and falls through to brave → ddg-lite → bing → ddg, all four keyless. |
| `mcp` | string | `--mcp` | (none — MCP client off) | URL of an upstream MCP server to connect to as a CLIENT. Format: `http(s)://host:port` (the `/mcp` endpoint is appended). Tools fetched from the upstream are merged into the local catalogue; local-tool names take precedence on collision. Failure at startup logs a warning and continues with whatever local / knowledge tools were registered. |
| `mcp_token` | string | `--mcp-token` | (empty) | Bearer token sent on every request to the upstream `mcp` URL. Empty = no `Authorization` header — appropriate when the upstream is in open mode. Don't put a real token in the INI directly if you can help it; load it from a separate file (analogous to how `api_key` is wired through `${EASYAI_API_KEY}` in the systemd installer). |
| `http_retries` | int | `--http-retries` | `5` | Extra attempts on transient HTTP failures. Applies to the MCP client (`--mcp` upstream calls) and to the unified `web` tool's libcurl calls. 4xx never retries; 5xx + connect/read/write errors do. Each retry logs to stderr unconditionally (e.g. `[easyai-mcp] http://up:8089/mcp attempt 2/6 failed (Couldn't connect to server); retrying in 500ms`). 0 disables. |
| `http_timeout` | int | `--http-timeout` | `600` | Read/write timeout (seconds) for **both** the listen socket (cpp-httplib) AND the MCP-client connection. Bumped from llama-server's traditional 60 s default to give long-thinking models room to breathe before the network drops them. Echoed in the startup banner. HTTP 408/504 timeouts hit by the listen socket are logged unconditionally as `[easyai-server] WARN HTTP 408 timeout on POST /v1/chat/completions from CLIENT (check --http-timeout, …)`. |
| `local_tools` | bool | `--no-local-tools` (negative) | `on` | Master switch for the LOCAL built-in toolbelt (datetime, web, fs, bash, ...). Set `off` (or pass `--no-local-tools`) to register zero local default tools. Has no effect on the knowledge tools, external tools, or remote tools fetched via `mcp` — those have their own switches. `allow_fs` / `allow_bash` / `use_google` further opt in. **Renamed from `load_tools` / `--no-tools`** to make clear the MCP client (`mcp`) is unaffected. |
| `max_body` | int | `--max-body` | `8388608` (8 MiB) | Max HTTP request body size. |
| `api_key` | string | `--api-key` | (none — `/v1/*` open) | Bearer token for `/v1/*`. Don't put real keys in INI directly — use `/etc/easyai/api_key` (file-based, the installer wires `${EASYAI_API_KEY}`). |
| `mcp_auth` | enum | (no CLI; `--no-mcp-auth` overrides) | `auto` | `auto` (auth iff `[MCP_USER]` non-empty), `on` (force require), `off` (force open). |
| `no_think` | bool | `--no-think` | `off` | Strip `<think>` tags from responses. |
| `inject_datetime` | bool | `--inject-datetime` | `on` | Authoritative date + knowledge-cutoff injection in the system prompt. |
| `datetime_precision` | string | `--datetime-precision` | `day` | How exact that date is: `day` (date, weekday, time zone — the same text all day, so the prompt the model has read is reused; the time of day comes from the `datetime` tool), `minute`, or `second` (another prompt at every request: the whole prompt is read again each time, as before 2027). |
| `knowledge_cutoff` | string | `--knowledge-cutoff` | `2024-10` | YYYY-MM hint for the model. |
| `reasoning` | bool | `--reasoning on/off` | `on` | Honour the model's reasoning channel. |

### `[ENGINE]`

Model loading and inference tunables.

| Key | Type | CLI equivalent | Default | Notes |
| --- | --- | --- | --- | --- |
| `context` | int | `-c`, `--ctx` | `262144` | Context window size in tokens. |
| `ngl` | int | `--ngl` | `99` | GPU layers. `-1` = auto, `0` = CPU only, `99` = force all on GPU (will OOM if it doesn't fit). |
| `split_mode` | string | `-sm`, `--split-mode` | `none` | Multi-GPU split strategy. `none` (single GPU), `layer` (split layers across GPUs, llama.cpp default), `row` (tensor parallelism), `tensor` (full tensor parallelism). |
| `threads` | int | `-t`, `--threads` | `0` (lib default) | CPU threads for prompt processing. |
| `threads_batch` | int | `-tb`, `--threads-batch` | `0` (lib default) | CPU threads for batched inference. |
| `batch` | int | `--batch` | `0` (follows ctx) | Logical batch size. |
| `parallel` | int | `-np`, `--parallel` | `1` | Llama-server compat. |
| `preset` | string | `--preset` | `auto` | `auto` (model default — impose no preset; runs at the engine's default sampler) / `deterministic` / `precise` / `balanced` / `creative` / `wild`. See the [Sampling presets table](#sampling-presets--the-five-built-ins) below for what each implies. The installer drops `#preset = <name>` (commented) in the generated INI so the engine picks the name from `--preset` instead. |
| `flash_attn` | bool | `-fa`, `--flash-attn` | `off` | Free perf on every backend that supports it. |
| `mlock` | bool | `--mlock` | `off` | Pin model weights in RAM. Needs `LimitMEMLOCK=infinity` on the unit. |
| `no_mmap` | bool | `--no-mmap` | `off` | Required with `mlock` for portability. |
| `memory_mode` | enum | `--memory-mode` | `auto` | Where the weights live. `gpu` = everything in GPU memory (the historical path; `mlock`/`no_mmap`/`ngl` honoured). `paged` = a MoE model's routed experts stay in the mmap'd GGUF and are read from disk on demand, everything else (attention, shared experts, embeddings, KV) on the GPU; a dense model splits whole layers GPU/disk. `auto` = `paged` only when the tensors exceed RAM − max(4 GiB, RAM/16) (iGPU / CPU-only) or VRAM − max(512 MiB, VRAM/32) (discrete GPU). **An integrated GPU with memory of its own** (a BIOS setting; e.g. 16 GiB on a 680M; known on Linux with amdgpu): `auto` adds that memory and counts only half of what RAM can spare, so a model that fits there loads whole by itself — measured 11 → 27 tok/s (2026-12-31). See [Models larger than memory](#models-larger-than-memory-memory_mode). |
| `expert_cache` | string | `--expert-cache` | `auto` | GPU hot-expert cache for a paged MoE model (llama.cpp's MoE cache): `auto` (discrete GPU: the VRAM left after the dense weights, KV and compute buffers; iGPU / unified memory: off — the CPU computes the experts from the page cache, measured faster; **integrated GPU with memory of its own: what is free of that memory, and off when that would hold less than a quarter of the experts** (a third until 2027-01-01; 26 % measured a little better than none on Qwen4 35B at `context = 262144`) — Qwen4 35B on 16 GiB went from 7.6–9.0 to 12 (cold) and 17–18 tok/s (warm) with 56 % of its experts cached, and *below* no cache with 14 %, 2026-12-31), `off`, or a size in MiB. A large `context` takes the same GPU memory: 524288 tokens leave too little for a cache on 16 GiB. |
| `no_expert_prefetch` | bool | `--no-expert-prefetch` | `off` | Paged mode: no read-ahead of routed experts (removes the per-layer routing hook). |
| `no_prompt_reuse` | bool | `--no-prompt-reuse` | `off` | Empty the model's memory at every request. Default (off): the memory is kept and compared token by token with the new prompt, and only what differs is read; a model that cannot rewind its memory (hybrid, recurrent, sliding window) gets a checkpoint after the fixed part of the prompt and after the last message. The log says for every prompt how much was kept. |
| `no_kv_offload` | bool | `-nkvo`, `--no-kv-offload` | `off` | Keep KV cache on CPU even with GPU layers. |
| `kv_unified` | bool | `--kv-unified` | `off` | Single unified KV buffer across sequences. |
| `rope_scaling` | string | `--rope-scaling` | `yarn` | RoPE positional-encoding scaling for context extension beyond the model's training length. `none` (no scaling), `linear` (linear RoPE scaling), `yarn` (YaRN scaling). |
| `rope_freq_scale` | float | `--rope-scale` | `2` | Scaling factor for RoPE frequencies. A value of 2 doubles the effective context window. |
| `yarn_orig_ctx` | int | `--yarn-orig-ctx` | `131072` | The model's original training context length before YaRN extension. Needed when `rope_scaling=yarn` so the algorithm knows the boundary between trained and extended positions. |
| `cache_type_k` | enum | `-ctk`, `--cache-type-k` | `f16` | `f32 / f16 / bf16 / q8_0 / q4_0 / q4_1 / q5_0 / q5_1 / iq4_nl`. |
| `cache_type_v` | enum | `-ctv`, `--cache-type-v` | `f16` | Same options as K. Quantising V saves a lot of VRAM. |
| `numa` | string | `--numa` | (none) | Llama-server compat. |
| `override_kv` | list | `--override-kv` (repeat) | (empty) | GGUF metadata overrides. Comma-separated list of `key=type:value` triples (e.g. `tokenizer.ggml.eos_token_id=int:151645`). On the CLI, repeat `--override-kv` per entry; in INI, comma-separate. |
| `spec_type` | enum | `--spec-type` | `none` | Speculative decoding backend. `none` (off), `auto` (MTP when the model's file has the head, off when it has not), `draft-mtp` (MTP heads embedded in the main model; a model without them runs as `none`), `draft-simple` (classic standalone draft model — requires `--draft-model PATH`), `draft-eagle3` (Eagle3 draft model), `ngram-simple` / `ngram-map-k` / `ngram-map-k4v` / `ngram-mod` / `ngram-cache` (self-speculative via n-grams). **Only `draft-mtp` and `draft-simple` are connected in this version; the others run as `none`** (see "Speculative decoding" in section 8). Unknown strings are recorded in `Engine::last_error()` and leave speculation off. |
| `spec_draft_n_max` | int | `--spec-draft-n-max` | (llama.cpp default: 3) | Max draft tokens per speculation step. Measured with `2`; `4` was slower. Set to `0` to defer to llama.cpp's default; ignored when `spec_type=none`. |
| `spec_draft_model` | path | `--draft-model` | (empty) | GGUF path for the standalone draft model (`draft-simple` / `draft-eagle3`). Must share vocabulary with the target model. Ignored when `spec_type` is `none`, `draft-mtp`, or `ngram-*`. |
| `chat_template_file` | path | `--chat-template-file` | (empty → embedded) | Override the chat template embedded in the GGUF with a Jinja file on disk. Mirrors `llama-server --chat-template-file`. The file is read once at load. Useful for shipping a tuned Qwen3 thinking template (e.g. `qwen3-think.jinja`) without rebuilding the GGUF. Read errors abort startup. |
| `reasoning_format` | enum | `--reasoning-format` | `auto` | How to extract reasoning content: `none` (leave `<think>` inline), `auto` (default; currently behaves like `deepseek`), `deepseek` (extract `<think>…</think>` into `message.reasoning_content`, including during streaming — the Qwen3 / R1 default), `deepseek-legacy` (extract into `reasoning_content` for sync, leave inline for streaming — old behaviour). Unknown names fall back to `none`. |
| `reasoning_effort` | enum | `--reasoning-effort` | `max` | How hard the model thinks. Injected as the `reasoning_effort` chat-template kwarg (GPT-OSS et al.; the same channel llama-server uses), so a template that reads it adjusts its thinking depth. `auto` (model default — inject nothing) / `low` / `medium` / `high` / `xhigh` / `max` / `minimal`. The default `max` means "as deep as this template goes": the engine lowers it along the ladder to the first level the template accepts. A per-request `reasoning_effort` field in the `/v1/chat/completions` body overrides this for that request (any string, incl. model-specific levels). Templates that don't consult the kwarg simply ignore it. Templates that *reject* a level (e.g. one that only knows `xhigh`/`medium`/`low` and raises on `max`) don't fail the turn: the engine retries with the nearest well-known level (`minimal` < `low` < `medium` < `high` < `xhigh` < `max`, lower neighbour first), then with no kwarg, caches the remap for the loaded model and logs one warning per remapped level. Unknown startup values abort with a hint. |
| `temperature` | float | `--temperature`, `--temp` | `0.2` | Sampling temperature. |
| `top_p` | float | `--top-p` | `0.92` | Nucleus sampling threshold. |
| `top_k` | int | `--top-k` | `50` | Top-K sampling. |
| `min_p` | float | `--min-p` | `0.03` | Minimum probability threshold. |
| `repeat_penalty` | float | `--repeat-penalty` | `1.04` | Repetition penalty — *multiplicative* on logits of recently-seen tokens. Anti-loop safety net for thinking models that lock into rephrasing their own intent ("I'll write X / Let me write X / OK, creating X" forever). Set `1.0` to disable. Pairs naturally with `presence_penalty=0`; the production AI box flips that pairing (see next row). |
| `presence_penalty` | float | `--presence-penalty` | `0.1` | Presence penalty (OpenAI semantics, range `[-2.0, 2.0]`) — *additive*, fixed cost per token that has appeared *at all* in the recent window, regardless of count. Discourages topic stickiness without penalising literal tool-name repetition. The installer ships `1.5` paired with `repeat_penalty=1.0` because long agentic flows (10+ tool hops) tested better with that pairing than with `repeat_penalty=1.15` alone — `repeat_penalty` was making the model paraphrase tool names like `fs` after the third call, breaking dispatch. See [`design.md` §4b](design.md#4b-sampling-and-the-penalty-stack) for the full rationale. Persists across requests (no per-request override path). |
| `frequency_penalty` | float | `--frequency-penalty` | `0.05` | Per-token penalty proportional to how many times a token has already appeared (range `[0.0, 2.0]`). Unlike `presence_penalty` (flat cost per seen token), this scales with repetition count. `0.0` = disabled. |
| `max_tokens` | int | `--max-tokens` | `12288` | Per-turn cap. |
| `seed` | uint32 | `--seed` | `0` (random) | RNG seed. |
| `max_incomplete_retries` | int | `--max-incomplete-retries` | `10` | How many times the engine discards + nudges + retries when the model finishes a turn with no tool_call and only an "announce" snippet ("Let me…", "I'll…"). `0` disables retries (equivalent to `retry_on_incomplete = off`). Bump to 15-20 for weak / 1-bit-quant models that keep announcing-without-acting. Each retry surfaces in the webui Thinking panel as `↻ Retry N/max`. |

### Sampling presets — the built-ins

A **preset** is a named bundle of sampling parameters (`temperature`,
`top_p`, `top_k`, `min_p`). Six ship with easyai; the one the server
runs on comes from `--preset` / `[ENGINE] preset` and is exposed in
the webui as a `default` badge so operators don't have to remember
the specific numbers.

| Preset | temp | top_p | top_k | min_p | Behaviour |
|---|---|---|---|---|---|
| **`auto`** (default) | 0.7 | 0.95 | 40 | 0.05 | **Model default** — easyai imposes no opinion of its own; runs at the engine's built-in sampler. Pick this when you trust the model's own tuning. Numbers mirror `balanced`. |
| **`deterministic`** | 0.0 | 1.00 | 1 | 0.00 | Greedy — same prompt → identical answer every time. Reproducibility, regression tests, anything piped into a parser. |
| **`precise`** | 0.2 | 0.95 | 40 | 0.10 | High-confidence tokens only. Best for code, math, factual Q&A, tool-calling agents, structured output. |
| **`balanced`** | 0.7 | 0.95 | 40 | 0.05 | Some phrasing variety, still focused. General-purpose chat, summarisation. |
| **`creative`** | 1.0 | 0.95 | 40 | 0.05 | Wider phrasing, surprising word choices. Brainstorming, fiction, marketing copy. Code/math get worse. |
| **`wild`** | 1.4 | 0.98 | 60 | 0.00 | Maximum entropy. Frequent off-topic, contradictions, hallucinations. Pure exploration only. |

Aliases (case-insensitive, recognised by `easyai::find_preset()`):
`exact` → `precise`, `default` → `balanced` (library alias only —
NOT the same as the webui's "default" badge, which resolves
dynamically), `model` → `auto`, `fun` → `creative`, `chaos` →
`wild`, `greedy` → `deterministic`.

Where the preset name shows up across the server:

| Surface | What it does |
|---|---|
| `install_easyai_server.sh --preset NAME` | Bakes the chosen name into the INI template. The line itself stays commented (operator un-comments to pin); explicit `temperature`/`top_k`/... overrides below WIN when both are set. |
| `/etc/easyai/easyai.ini` `[ENGINE] preset` | Server reads at startup. Survives restarts. |
| `easyai-server --preset NAME` | Wins over INI for THIS launch. |
| `GET /health` `.preset` / `.preset_authoritative` fields | Liveness probe reports the active preset name and whether it overrides per-request sampling (`/props` reports the same pair). |
| `POST /v1/preset` body `{"preset":"NAME"}` | Live swap. Sets the server-wide ambient default for every subsequent request — no restart. |
| Webui **`default` badge** | First button in the tone bar. Resolves to the server's currently-active preset (read at page-load from the values baked into the bundle's injected JS). New sessions start here when `localStorage` has no prior choice; existing sessions keep whatever the user last cycled to. |
| Webui **effort chip** | Bundle webui only. A pill right after the model-name badge in the prompt box, labelled `effort <level>`. Click opens a popover with `auto` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max`; `auto` omits the field and the popover shows what the server default resolves to (baked at page render from `--reasoning-effort`). The choice persists per browser in `localStorage` (`easyai-effort`) and is injected as the `reasoning_effort` body field on every request this tab sends — never suppressed by an authoritative preset. |
| Webui named badges | `auto` / `deterministic` / `precise` / `balanced` / `creative` / `wild` — per-session client-side override. Affects only requests THIS browser tab sends; doesn't change the server's ambient default. Persists in `localStorage`. **Ignored server-side when the active preset is authoritative** (see below). The inline webui also carries a **reasoning effort** row (`auto` / `low` / `medium` / `high` / `xhigh` / `max`; `auto` = omit the field, so the server default applies) that sets the per-request `reasoning_effort` body field — this is *never* suppressed by an authoritative preset. |
| Inline preset command | First word in the user's message (`creative 0.9 …`, `precise …`). `parse_preset()` peels the prefix; the rest becomes the actual prompt. Per-turn override — but **its sampling has no effect when the active preset is authoritative** (the prefix is still stripped from the prompt). |

The explicit per-knob overrides (`temperature`, `top_p`, `top_k`,
`min_p`, …) WIN over the preset's baseline values when both are set,
so `preset = precise` + `temperature = 0.5` yields precise's
top_p/top_k/min_p with temperature bumped to 0.5. That's how the
installer's default config works — `preset` left commented, with
explicit `temperature = 0.5` / `top_k = 64` / `presence_penalty =
1.5` tuned for long agentic flows on the AI box (see
[`design.md` §4b](design.md#4b-sampling-and-the-penalty-stack)).

#### Authoritative presets (per-request precedence)

The rule above is **startup-time**: CLI / INI per-knob overrides shape the
*baseline* the server boots with. At **request time** the active preset
decides who wins:

- **`auto` (the default) — the client drives.** A request's
  `temperature` / `top_p` / `top_k` body fields override the baseline, and an
  inline preset (`creative 0.9 …`) overrides those in turn. Standard OpenAI
  behaviour.
- **Any concrete preset (`deterministic` / `precise` / `balanced` /
  `creative` / `wild`) — the server decides.** The preset is **authoritative**:
  its sampling numbers are imposed and a request's `temperature` / `top_p` /
  `top_k` and any inline preset are **ignored**. `GET /health` and `/props`
  report `preset_authoritative: true`, and the startup banner tags the preset
  line accordingly.

  Note this is exactly the operator's intent when pinning a preset on a shared
  server: clients can't quietly dial sampling away from the configured policy.
  To hand control back, set the preset to `auto` (`POST /v1/preset
  {"preset":"auto"}`, `--preset auto`, or `[ENGINE] preset = auto`).

**`reasoning_effort` is exempt from this switch.** A preset carries only
sampling numbers, never an effort level, so a per-request `reasoning_effort`
body field always wins over the server's ambient default — *regardless* of
which preset is pinned. Pinning an authoritative sampling preset never silently
changes or suppresses a client's reasoning effort.

### `[MODEL_<pattern>]` — per-model ENGINE overrides

A `[MODEL_<pattern>]` section lets you override any `[ENGINE]` key for
a specific model without touching the global section. The server
resolves the loaded model's filename (following symlinks), strips the
path and extension to get the **model name**, then scans all
`[MODEL_*]` sections. The `MODEL_` prefix is stripped to get a
pattern, and a **case-insensitive substring match** is performed
against the model name. When multiple sections match, the **longest
matching pattern wins**.

Keys inside a `MODEL_` section are the same as `[ENGINE]` keys — only
include keys you want to override; omitted keys keep their `[ENGINE]`
value.

**Precedence:** `CLI flags > [MODEL_<match>] > [ENGINE] > hardcoded defaults`

Example: loading `Qwen3-Coder-Next-Q6_K_M.gguf` with sections
`[MODEL_Qwen3]` and `[MODEL_Qwen3-Coder-Next]` — the latter wins
(longer match). The server logs:

```
[easyai-server] model profile: [MODEL_Qwen3-Coder-Next] matched for 'Qwen3-Coder-Next-Q6_K_M'
```

Worked example — aggressive context and conservative sampling for
large Qwen3 models, plus a general fallback for all Qwen3 variants:

```ini
[ENGINE]
context         = 262144
temperature     = 0.2
ngl             = 99

[MODEL_Qwen3]
temperature     = 0.3
top_k           = 40

[MODEL_Qwen3-Coder-Next]
context         = 131072
temperature     = 0.15
rope_scaling    = yarn
yarn_orig_ctx   = 131072
rope_freq_scale = 2
```

Loading `Qwen3-Coder-Next-Q6_K_M.gguf` applies the
`[MODEL_Qwen3-Coder-Next]` profile (longer match). Loading
`Qwen3-8B-Q8_0.gguf` applies `[MODEL_Qwen3]`. Loading a non-Qwen
model applies nothing — pure `[ENGINE]` values.

### `[STT]` — voice transcription

Speech-to-text runs beside the chat model on a [whisper.cpp](https://github.com/ggml-org/whisper.cpp)
model (`ggml-*.bin`, not GGUF). The chat UI gets a mic chip; any program
can POST audio to the OpenAI-shaped route. Build needs `../whisper.cpp`
next to `../llama.cpp` (`EASYAI_WITH_WHISPER=ON`, the default); without
it the route answers 503 and the Voice panel says so.

```mermaid
flowchart LR
  MIC[mic chip in the chat] --> REC[MediaRecorder]
  REC --> WAV[Web Audio: 16 kHz mono WAV]
  WAV -->|POST file=| EP["/v1/audio/transcriptions"]
  EXT[any OpenAI-audio client] -->|multipart or raw audio/wav| EP
  EP --> W[whisper.cpp\nggml-*.bin]
  W --> T["{text}"] --> BOX[prompt box / your app]
```

| Key | CLI | Default | Meaning |
| --- | --- | --- | --- |
| `model` | `--stt-model <path>` | (none) | whisper `ggml-*.bin`, or a symlink to one (the installer uses `/var/lib/easyai/models/stt.bin`). A failed load is not fatal: the server starts, `/health.stt_loaded` is `false`, and `/models` → Local models → **Voice transcription** downloads / runs / slinks one. |
| `language` | `--stt-language <code>` | `auto` | ISO-639-1 (`pt`, `en`, …) or `auto` (whisper detects). Per-request `language` overrides it. |
| `threads` | `--stt-threads <n>` | `0` | whisper threads; `0` = its default. |

Model choice: `large-v3-turbo-q5_0` (547 MB) is the recommended
multilingual pick for pt-BR + en; `small` (466 MB) when the box is
CPU-only and slow; `*.en` variants are English only. The Voice panel
lists the whole whisper.cpp table with sizes. Provenance, checksum,
license and data for the recommended file: `models/stt/README.md`;
the file itself is in the repo through Git LFS (`git lfs pull` turns the
pointer into the weights); `scripts/fetch_stt_model.sh [name]` downloads
it (checksum-verified) into `models/stt/` when git-lfs is not around:

```bash
git lfs pull                      # or: scripts/fetch_stt_model.sh
easyai-server -m ai.gguf --stt-model models/stt/ggml-large-v3-turbo-q5_0.bin
# or in the INI:  [STT]  model = /abs/path/models/stt/ggml-large-v3-turbo-q5_0.bin
```

**Browser microphone needs a secure context.** Browsers expose
`getUserMedia` only on `https://` or `localhost`. On a LAN host such as
`http://ai-pro.local:8080` the mic chip stays greyed with the reason.
Two ways out:

1. **TLS in the server** (recommended): `[SERVER] tls_cert` / `tls_key`
   (`--tls-cert` / `--tls-key`, PEM). Self-signed is fine on a LAN:

   ```bash
   openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
     -keyout /etc/easyai/tls.key -out /etc/easyai/tls.crt \
     -subj "/CN=ai-pro.local" -addext "subjectAltName=DNS:ai-pro.local"
   ```

   then accept the certificate once in the browser. Every route is the
   same under `https://`; the startup banner prints the scheme.
2. **Chrome flag**: `chrome://flags/#unsafely-treat-insecure-origin-as-secure`
   with `http://ai-pro.local:8080` — per browser, no server change.

### `[TTS]` — text-to-speech

The voice behind `POST /v1/audio/speech` and the built-in assistant.
Every key is also a flag `--tts-<key with dashes>`.

| Key | CLI | Default | Meaning |
| --- | --- | --- | --- |
| `engine` | `--tts-engine` | `auto` | `auto` / `kokoro` / `http` / `piper` / `say` / `espeak` / `none`. `auto` = kokoro when model + voices + onnxruntime + espeak-ng are found, else http when `url` answers, else piper, else `say` (macOS), else none — espeak-ng (robotic) is never chosen automatically, only by `engine = espeak`. kokoro and http keep piper / `say` as fallback. |
| `kokoro_model` | `--tts-kokoro-model` | | Kokoro-82M `kokoro-v1.0.onnx` (the installer: `/var/lib/easyai/tts/`). |
| `kokoro_voices` | `--tts-kokoro-voices` | | its `voices-v1.0.bin` (54 voices; `--list-voices` and `GET /v1/audio/voices` list them with language, gender and grade). |
| `kokoro_voice_pt`, `kokoro_voice_en` | `--tts-kokoro-voice-pt`, `--tts-kokoro-voice-en` | `pm_alex`, `am_michael` | the voice behind `voice: pt` / `en`; the Assistant panel's **Voice** pickers write these two keys. |
| `onnxruntime`, `espeak_lib`, `espeak_data` | `--tts-onnxruntime`, … | found | the shared libraries opened at run time (`/opt/easyai/onnxruntime/lib/libonnxruntime.so` from the installer; espeak-ng from apt / brew). |
| `url` | `--tts-url` | | engine `http`: another box's `/v1/audio/speech`. |
| `piper`, `voice_pt`, `voice_en` | `--tts-piper`, `--tts-voice-pt`, `--tts-voice-en` | | the fallback engine's binary and `.onnx` voices (`say` / espeak voice names for those engines). |

Provenance, sizes and SHA-256 of the two Kokoro files: `models/tts/README.md`.

### `[ASSISTANT]` — the voice assistant

Since 2026-11-14 the always-listening assistant ("hello Max" on the
box's own microphone) is a class inside easyai-server (`easyai::Assistant`),
not a second program. `enabled = on` starts it with the server; every key
is also a flag `--assistant-<key with dashes>` and a control of `/models`
→ **Assistant**. `easyai-server --assistant-options` prints every key with
the value in effect; the full table, the step-by-step and the panel are in
[`easyai-assistant.md`](easyai-assistant.md) §3–4.

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | `off` (installer: `on`) | start the assistant with the server |
| `name`, `call_words`, `name_aliases`, `greeting` | `max`, `hello, olá, alô, hallo, hola`, built-in, `en` | the wake phrase and the start-up greeting |
| `endpoint`, `api_key`, `model` | empty = this server over loopback with its own key, `default` | the chat brain (OpenAI shape: llama-server / OpenAI work too) |
| `stt_endpoint`, `tts_endpoint` | empty = in-process | another box for speech in / out |
| `wake_model` | `server` | every burst through the `[STT]` model, or a whisper ggml path for the name only |
| `mic`, `speaker`, `mic_gain_db` | `default`, `default`, `0` | ALSA device names (`--list-audio-devices`), software gain −30..30 dB |
| `tts`, `kokoro_model`, `kokoro_voices`, `voice_pt`, `voice_en`, `piper` | `auto`, … | `auto` / `server` = the `[TTS]` engine in-process; `kokoro` / `piper` / `espeak` / `say` = a local engine inside the assistant |
| `language`, `pause_ms`, `followup_ms`, `max_listen_ms` | `auto`, 1500, 2000, 20000 | transcription language and the timings |
| `tools`, `external_tools`, `system`, `history_turns`, `history_idle_s` | `datetime,web`, …, built-in, 6, 300 | tools run in the assistant, system prompt, memory |
| `verbose`, `tls_insecure` | off | |

### `[MCP_USER]`

Bearer-token authentication for `POST /mcp`. Each line registers one
user:

```ini
[MCP_USER]
gustavo  = abcdef0123456789...   ; openssl rand -hex 32
ci       = different-strong-token
claude   = token-for-claude-desktop
```

- The username on the matching line is logged per request:
  `[mcp] request from user 'gustavo'`. The token is never logged.
- If the section is missing or empty, `/mcp` is open (subject to
  `[SERVER] mcp_auth` and `--no-mcp-auth`).
- The first matching token wins. Duplicate tokens (operator config
  bug) silently take the alphabetically-first user.
- Generate strong tokens with `openssl rand -hex 32` or
  `python3 -c 'import secrets; print(secrets.token_hex(32))'`.
- Restart the server to pick up changes:
  `sudo systemctl restart easyai-server`.

Full per-client connection guides (Cursor / Continue / Claude Desktop
/ curl) live in `MCP.md` §4–7.

### `[TOOLS]` (RESERVED for a future release)

Per-tool ACL controlled by glob patterns. **Not yet consumed by
code** — the parser accepts the section, the binary ignores it.
Documented up-front so operators can plan / pre-populate.

```ini
[TOOLS]
mcp_allowed = rag, datetime, web
mcp_denied  = bash, fs
```

Future semantics (subject to refinement):

- `mcp_allowed` — comma-separated globs of tool names that may be
  exposed via `/mcp` and dispatched. Empty / missing = all tools
  allowed.
- `mcp_denied` — same shape; takes precedence over `mcp_allowed`.

### Worked examples

#### Minimal local-dev INI

```ini
[SERVER]
model = /home/me/models/qwen2.5-3b.gguf
host  = 127.0.0.1
port  = 8080

[ENGINE]
context = 32768
ngl     = -1
preset = precise
```

Runs on localhost only. MCP open (no `[MCP_USER]`). Auto-fit GPU.

#### Production server with auth

```ini
[SERVER]
model           = /var/lib/easyai/models/ai.gguf
host            = 0.0.0.0
port            = 80
alias           = EasyAi
sandbox         = /var/lib/easyai/workspace
system_file     = /etc/easyai/system.txt
external_tools  = /etc/easyai/external-tools
memory          = /var/lib/easyai/rag
webui_title     = EasyAi
metrics         = on
verbose         = off
mcp_auth        = on

[ENGINE]
context         = 262144
ngl             = 99
threads         = 16
threads_batch   = 16
preset = precise
flash_attn      = on
cache_type_k    = q8_0
cache_type_v    = q8_0
mlock           = on
no_mmap         = on
memory_mode     = auto
expert_cache    = auto
rope_scaling    = yarn
yarn_orig_ctx   = 131072
rope_freq_scale = 2

[MODEL_Qwen3-Coder]
temperature     = 0.15
context         = 131072

[MCP_USER]
gustavo  = REPLACE-WITH-OPENSSL-RAND-HEX-32
ci       = ANOTHER-STRONG-TOKEN
```

Systemd unit's `ExecStart` is just:

```
ExecStart=/usr/bin/easyai-server --config /etc/easyai/easyai.ini
```

(The installer additionally appends `-m <model>` and `--api-key
'${EASYAI_API_KEY}'` for runtime substitution from
`/etc/easyai/api_key`.)

#### Override one value via CLI

Operator wants to test a different model without editing the INI:

```
ExecStart=/usr/bin/easyai-server --config /etc/easyai/easyai.ini -m /tmp/test-model.gguf
```

CLI `-m` overrides INI `model`. Everything else still comes from
the INI.

#### Disable MCP auth temporarily

```
ExecStart=/usr/bin/easyai-server --config /etc/easyai/easyai.ini --no-mcp-auth
```

CLI flag wins over `[SERVER] mcp_auth = on` and over `[MCP_USER]`.

---

## 2. Command-line flags

The CLI accepts every key from the INI plus a handful of
binary-only flags (`--config`, `--no-mcp-auth`). Pass `--help` for
the full list at the version you're running.

```
easyai-server -m model.gguf [options]
```

Required:

```
  -m, --model <path>           GGUF model file
```

The full list mirrors the `[SERVER]` and `[ENGINE]` tables in §1 —
each row's "CLI equivalent" column is the CLI alias, and the "Default"
column is the value when neither CLI nor INI sets it.

Binary-only flags (no INI equivalent):

| Flag | Purpose |
| --- | --- |
| `--config <path>` | Override the default INI path (`/etc/easyai/easyai.ini`). |
| `--no-mcp-auth` | Force `/mcp` open even if `[MCP_USER]` populated. Emergency override. |
| `--show-system-prompt` | Resolve and print the persona (built-in `Deep` default OR `--system` OR `--system-file`, in the same precedence the running server uses) and exit before any port is bound or any model loads. Useful for operators inspecting the persona without bouncing the service. |
| `--list-audio-devices` | Print the microphones and speakers the OS knows (id, capture, playback, card, name; `default` marked) and exit before any model loads. Nothing is opened. The ids go into `[ASSISTANT] mic` / `speaker`. |
| `--list-voices` | Configure `[TTS]` from the INI and flags (the start-up code path), print `engine`, `fallback` and the voices (id, language, gender, grade; `*` on the current pt / en voice; a non-kokoro engine prints its `voice_pt` / `voice_en`) and exit. The installer's voice check. |
| `--assistant-options` | Print every `[ASSISTANT]` option: key, flag, value in effect after INI and flags, default, help; exit. |
| `--assistant-say "text"` | Configure `[TTS]` and the assistant from the INI, speak the text on the configured speaker, exit 0 / 1. `--assistant-say-lang pt\|en` picks the voice (default auto). |
| `--assistant-<key>` | One flag per `[ASSISTANT]` key with dashes for underscores (`--assistant-enabled on\|off`, `--assistant-mic plughw:1,0`, `--assistant-wake-model server`…); CLI wins over the INI like the other sections. |
| `-h`, `--help` | Print usage and exit. |

---

## 3. API endpoints

The server speaks **three** API dialects so most AI clients work
unchanged. Every path keeps the upstream name (OpenAI, Ollama, MCP),
and the `/models` **Status** tab prints this whole table as copy-ready
URLs for the host you are on ("Endpoints" card, also in
`GET /models/api/status` → `endpoints[]`).

| Verb | Path | Dialect | Auth | Notes |
| --- | --- | --- | --- | --- |
| GET | `/` | webui | (open) | Embedded SvelteKit chat UI. |
| GET | `/bundle.{js,css}` | webui | (open) | Bundle assets. |
| GET | `/loading.html` | webui | (open) | Loading splash. |
| GET | `/favicon` (+ `.ico`/`.svg`) | webui | (open) | Operator-supplied (`--webui-icon`) or the embedded AI Box logo SVG (compiled into the binary as `kBrandSvg`; canonical copy at `webui/AI-brain.svg`). |
| GET | `/health` | easyai | (open) | `{model, model_loaded, load_error?, stt_loaded, stt_model, tts_available, tts_engine, tts_fallback?, assistant_enabled, assistant_running, tls, backend, tools, preset, memory?, compat:{openai, ollama, mcp, stt}}` — liveness probe. `memory` (when a model is loaded) says where the weights live and, in paged mode, where the routed experts were served from — see [Models larger than memory](#models-larger-than-memory-memory_mode). `model_loaded:false` means the server is up without a model (`model` reads `(no model)`, `load_error` says why); `/props` carries the same `model_loaded`. |
| GET | `/metrics` | easyai | api_key | Prometheus exposition (only when `--metrics` is on). |
| GET | `/v1/models` | OpenAI | api_key | OpenAI-shape list-models. |
| GET | `/v1/tools` | easyai | api_key | Tool catalogue. Each entry: `{name, description, short_description}`. `description` is the full multi-line manual; `short_description` is the one-line trigger shipped in the per-turn `<tools>` block. `easyai-cli` reads `short_description` to render its prompt prefix; the webui popover reads `description`. Pre-Shape-C consumers see only the `description` field — backward compatible. |
| POST | `/v1/chat/completions` | OpenAI | api_key | The workhorse — streaming SSE, tools, sampling controls. |
| POST | `/v1/preset` | easyai | api_key | Swap the ambient preset. |
| POST | `/v1/audio/speech` | OpenAI | api_key | Text → voice. `{input, voice: pt \| en \| engine voice, response_format: wav}` → `audio/wav` PCM16 mono. Engine from `[TTS]`: `kokoro` = **Kokoro-82M run in-process** (C++; onnxruntime and espeak-ng opened at run time; installer default; natural male voices `pm_alex` pt-BR / `am_michael` en, 24 kHz) with piper as automatic fallback; `http` = another box's `/v1/audio/speech`; or piper / macOS `say` / espeak-ng alone. 503 `tts_not_available` without one, 415 for a non-wav format, 400 for empty or >4000-byte input. The built-in assistant uses the same engine in-process; any OpenAI client uses this route. |
| GET | `/v1/audio/voices` | easyai | api_key | `{engine, fallback, voices: [{id, lang, gender, grade, available}]}` — the 54 Kokoro voices (language tag `pt-br`, `en-us`, `en-gb`, `es`, `fr`, `hi`, `it`, `ja`, `zh`; upstream grade; `available` = the loaded voices file has it). When the engine in effect is not kokoro (piper, espeak, say, http) `voices` holds only that engine's pt and en voice (`[TTS] voice_pt` / `voice_en`), gender and grade empty. The OpenAI audio shape has no voice listing, so this one is kept simple. |
| POST | `/v1/audio/transcriptions` | OpenAI | api_key | Voice → text on whisper. Multipart `file` (WAV) + optional `language`, `prompt` (names/spellings whisper should prefer), `response_format` = `json` (default `{"text"}`) / `text` / `verbose_json` (`language`, `duration`, `segments[]`); or a raw body with `Content-Type: audio/wav` and the same names as query parameters. WAV only (PCM16 / float32, any rate, any channels — the webui converts the recording itself). 503 `stt_not_loaded` without a model, 415 for non-WAV, 400 for a bad file. |
| GET | `/api/tags` | Ollama | api_key | Ollama-shape list-models (LobeChat, OpenWebUI in Ollama mode, etc.). |
| GET/POST | `/api/show` | Ollama | api_key | Ollama-shape model detail. |
| POST | `/mcp` | MCP | `[MCP_USER]` | JSON-RPC 2.0 — full tool catalogue exposed to other AI apps. See `MCP.md`. |
| GET | `/mcp` | MCP | (open) | Reserved for future SSE notification stream; currently `405 Method Not Allowed`. |

### `POST /v1/chat/completions` — the killer feature

When a *client* (Claude Code, an OpenAI SDK, LiteLLM, LangChain…)
posts its **own** `system` message and/or **own** `tools`, those win
for that single request:

* Client provides `tools` → easyai forwards generated tool calls back
  to the client and *does not* dispatch them locally. The client
  controls the loop.
* Client provides no `tools` → easyai uses its own toolbelt and runs
  the multi-hop loop server-side, returning the final assistant
  message.

Either way the server-supplied `system.txt` is used **only** when the
request doesn't already include a `system` message.

**System-prompt ownership (since 2026-06-12):** a client-supplied
`system` message REPLACES the server default and is used **verbatim**
— the server splices nothing into it: no AUTHORITATIVE preamble, no
first-turn tool catalogue, no addenda. Agentic clients (easyai-cli,
opencode, Claude Code) compose their own complete prompt client-side,
and double-injection corrupted it. When the request has **no** system
message, the server default (`system.txt` / `--system`) plus the
AUTHORITATIVE preamble (§"Hardening" below) is used, exactly as
before. Thin clients that send their own persona but still want the
server's datetime / cutoff / memory-vocabulary blocks appended can opt
back in per-request with `X-Easyai-Inject: on`.

### `X-Easyai-Inject` — preamble control per request

Useful for A/B regression suites and for thin clients (see above):

```bash
curl -H "X-Easyai-Inject: off" ...
```

Header values: `off` (skip the preamble for this request only), `on`
(force injection on this request — also the opt-in that appends the
preamble to a client-supplied `system` message), or absent (defer to
the server flag; with a client-supplied `system` message absent means
verbatim, no preamble).

### `stream_options.easyai_prompt_progress: false` to skip per-batch progress events

easyai extension on top of OpenAI's `stream_options` envelope. When
the request body contains:

```json
{
  "model": "EasyAi",
  "messages": [...],
  "stream": true,
  "stream_options": { "easyai_prompt_progress": false }
}
```

…the server skips wiring the per-batch `easyai.prompt_progress` SSE
events for that request. The final `easyai.prompt_eval` summary
still fires. Trades the client's live "thinking N%" spinner for
less SSE wire chatter and lower per-batch llama_decode callback
overhead — useful for batched / scripted callers that don't render
a live gauge anyway.

Unknown keys inside `stream_options` are ignored, so older clients
that don't set this flag continue to receive per-batch events.

The `easyai-cli` client exposes this via `--no-prompt-progress` /
`[cli] prompt_progress = off`.

### `POST /mcp` — Model Context Protocol

JSON-RPC 2.0 over a single endpoint. Methods: `initialize`,
`tools/list`, `tools/call`, `ping`, plus the standard MCP
notifications. Full surface in `MCP.md`.

```sh
curl -fsS http://localhost/mcp \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | jq '.result.tools[] | .name'
```

Auth model: see §5 below. For a higher-throughput tool API without
the model in the loop, use [`easyai-mcp-server`](easyai-mcp-server.md).

---

## 4. Tool gating + sandbox

Default is **safe**: no filesystem access, no shell. Every privileged
opt-in is logged at startup with sanity warnings.

| Flag / INI key | What it enables |
| --- | --- |
| (no flag) | `datetime` and the unified `web` tool (action=`search` / `fetch`). |
| `--sandbox <dir>` (`[SERVER] sandbox`) | Sets the working root: cwd for the server process, root for the unified `fs` tool / `bash` when those are enabled, base for `$SANDBOX` placeholders in external-tool manifests, and target of `fs(action="sandbox")`. **`--sandbox` alone NO LONGER auto-registers `fs`** (operators legitimately set it for cwd / external-tools / sandbox-path while keeping the file tool off). Pass `--allow-fs` explicitly to register `fs`. `--allow-bash` still implies `fs`. |
| `--allow-fs` (`[SERVER] allow_fs`) | The unified `fs` tool (action=`read` / `write` / `list` / `glob` / `grep` / `check_path` / `cwd` / `sandbox`). The working root is `--sandbox <dir>` if given, else `.` (the server's cwd). Implied by `--allow-bash`. **Honored independently of `sandbox`** since the 2026-05-08 fix — `allow_fs = off` in the INI now genuinely disables `fs`, even with a sandbox set. |
| `--allow-bash` (`[SERVER] allow_bash`) | `bash` (run `/bin/sh -c`). cwd = sandbox if given, else the binary's CWD. NOT a hardened sandbox — runs with this process's user privileges. Also bumps the agentic-loop `max_tool_hops` to 99999 (bash flows naturally span many turns). On the server, does NOT auto-register `fs` — pair with `--allow-fs` if you want both. |
| `--no-python` / `[SERVER] allow_python = off` | Drop the compute tool (model-facing name `evaluate`, runtime `python3`). Defaults ON and auto-registers whenever `--sandbox` is set or `--allow-bash` is on. Isolated stdlib-only interpreter (no PYTHON* env, no site-packages, no cwd on `sys.path`); third-party imports fail with ModuleNotFoundError. **READ-ONLY disk + tool-name rename** (2026-05-26): the model now sees `evaluate` instead of `python3`, framed as "compute / algorithm prototyping only; FORBIDDEN: filesystem, subprocess, network, ctypes". The runtime sandbox rejects every write-mode open(); `PermissionError` points the model at the filesystem write tool. Defense-in-depth, NOT a hardened sandbox: `import os` / `import socket` / `import subprocess` / `import ctypes` all still work at the Python layer. Bumps `max_tool_hops` to 99999, same as `--allow-bash`. |
| `--use-google` (`[SERVER] use_google`) | Enables `engine="google"` inside the unified `web` tool (Google Custom Search JSON API), and lets the default `engine="auto"` cascade try google as its first hop. Requires `GOOGLE_API_KEY` and `GOOGLE_CSE_ID` env vars; the auto cascade silently skips google if either is missing (a key rotation that briefly drops the env doesn't take down the server). Counts against your Google quota (free tier: 100 queries/day per key). Without `--use-google`, the auto cascade starts at brave (keyless HTML, best query understanding for niche entities) and falls through to ddg-lite (keyless no-JS DDG with Netscape UA, page 1 only) → bing (keyless RSS) → ddg (keyless HTML scrape, often blocked from server IPs). |
| `--external-tools <dir>` (`[SERVER] external_tools`) | Load every `EASYAI-<name>.tools` file in `<dir>` as an operator-defined tool pack. Per-file fault isolation. Spawns via `fork`+`execve` — never a shell. **The supported way to give the model focused powers without flipping `--allow-bash`.** See [`EXTERNAL_TOOLS.md`](EXTERNAL_TOOLS.md). |
| `--memory <dir>` (`[SERVER] memory`) | Enable the agent's persistent **knowledge** (search / store / append / recall / update / forget) — a passive RAG technique over keyword-indexed Markdown files. Registers seven split tools — `knowledge_save`, `knowledge_append`, `search_knowledge`, `knowledge_load`, `knowledge_list`, `knowledge_delete`, `keywords_knowledge` — each entry one Markdown file in `<dir>`, operator-readable and hand-editable. Keywords are the identifier: sorted and joined by `_` they become the filename. Entries whose keywords resolve to a `fix-` prefix are immutable: save/append/delete refuse them. Pass `fix=true` (`knowledge_save`) to mint one. **Also triggers per-request injection** of a compact `# MEMORY VOCABULARY` block into the AUTHORITATIVE preamble (every distinct keyword + count, sorted by count desc / name asc, top 40) so the model can dispatch the right `search_knowledge` without first calling `keywords_knowledge`. Empty store → block omitted, no wasted tokens. The legacy flag `--RAG` (INI key `rag`) is still accepted as an alias. The systemd-installed server passes this by default (`/var/lib/easyai/rag`). See [`RAG.md`](RAG.md). |
| `--mcp <url>` (`[SERVER] mcp`) | Connect to a remote MCP server as a CLIENT. The upstream's tool catalogue is merged into ours via `tools/list` at startup; each remote tool's handler proxies `tools/call` over HTTP. Local-tool names take precedence on collision (warning logged, remote dup skipped). Pair with `--mcp-token` for bearer-auth servers. Transient failures (connect refused, read timeout, 5xx) retry per `--http-retries`; each retry is logged. Connect failure after the retry budget logs a warning and continues with whatever local / knowledge tools were registered. |
| `--mcp-token <token>` (`[SERVER] mcp_token`) | Bearer token attached to every `--mcp` request. Empty = no auth header. |
| `--http-retries N` (`[SERVER] http_retries`) | Default `5`. Extra attempts on transient HTTP failures, applied to the `--mcp` upstream calls AND to the unified `web` tool's libcurl calls. 4xx never retries; 5xx + connect/read/write errors retry with exponential backoff (250 ms → 500 ms → 1 s → 2 s → 4 s, capped). Set 0 to disable. Every retry logs to stderr (visible in journalctl without `--verbose`). |
| `--http-timeout SECONDS` (`[SERVER] http_timeout`) | Default `600`. Read/write timeout for **both** the listen socket AND the MCP-client connection. Bumped from llama-server's traditional 60 s to give long-thinking models room before the network drops them. The chosen value is echoed in the startup banner; HTTP 408 / 504 listen-side timeouts log unconditionally on stderr with the request method/path/peer. |
| `--no-local-tools` (`[SERVER] local_tools = off`) | Skip the LOCAL built-in toolbelt entirely (renamed from `--no-tools` / `load_tools`). Useful when you want ONLY external-tools, ONLY the knowledge tools, or ONLY tools fetched via `--mcp`. The MCP client remains active even with this flag set. |

Sandbox semantics: paths sent by the model are anchored to the root
by iterating path components and dropping any `..`, `.`, or absolute
markers before joining. Total containment by construction — there is
no path the model can construct that escapes. The model sees a
virtual `/`-rooted filesystem (`/report.md`, `/docs/spec.md`); the
real sandbox path is hidden from descriptions and result messages.

Concurrency: built-in tools that share state (the knowledge tools' index,
the web tool's fetch LRU cache) use lock-free or fine-grained synchronisation
internally. The knowledge tools specifically use `std::shared_mutex` so parallel
reads from multiple workers don't serialise — the same tools used by
[`easyai-mcp-server`](easyai-mcp-server.md) under thousands-of-clients
load. See [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) §16, §16.6b.

---

## 5. Authentication

Two auth surfaces, two mechanisms.

### `/v1/*` — single shared API key (`--api-key`)

`require_auth` checks every `/v1/*` request for `Authorization: Bearer
<key>`. When `--api-key` (or `[SERVER] api_key`) is set, every request
without a valid match returns 401. `/health` stays open so liveness
probes don't need a credential.

The Authorization header is capped at 4 KiB before string comparison
to defend against multi-megabyte headers being sent on every probe.

```bash
curl -H "Authorization: Bearer $TOKEN" http://localhost/v1/models
curl -H "Authorization: Bearer $TOKEN" -F file=@clip.wav http://localhost/v1/audio/transcriptions
```

The systemd installer wires `${EASYAI_API_KEY}` from
`/etc/easyai/api_key` (mode 600, owned by `easyai`) so the literal
key never appears in unit files.

### `/mcp` — per-user Bearer tokens (`[MCP_USER]`)

Three-way precedence on the gate:

1. `--no-mcp-auth` on the CLI (or `[SERVER] mcp_auth = off`) →
   force open; the `[MCP_USER]` table is cleared even if populated.
2. `[MCP_USER]` populated → Bearer required, looked up in the
   token→username map at request time. Audit log per request:
   `[mcp] request from user 'gustavo'`. The token is never logged.
3. `[MCP_USER]` empty/missing → open (zero-friction local-dev
   default).

The same 4 KiB header cap applies here. Generate strong tokens with
`openssl rand -hex 32` and rotate by editing `[MCP_USER]` and
restarting the server (no token cache, no in-memory survival of old
tokens after restart).

### Compensating controls for high-trust deployments

1. **Bind to LAN only** — `[SERVER] host = 127.0.0.1`; SSH-tunnel
   from clients.
2. **Reverse proxy with mTLS / IP allowlist** — nginx / Caddy in
   front, require client cert or restrict by source net.
3. **Token rotation** — `[MCP_USER]` edits land on next restart;
   old tokens are immediately invalid.
4. **Don't enable `--allow-bash` with auth-open mode** — the worst
   `/mcp` can dispatch is the knowledge tools + read-only `web_*` + your
   `--external-tools` allowlist.

Full security model: [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) §17.

---

## 6. The default persona — Deep

A fresh `easyai-server` boots up as **Deep** — an expert system
engineer who answers from CHECKED FACTS, not impressions. Built into
the default system prompt so a small open-weights model behaves like
an engineer instead of a chatbot from minute one.

Deep's operating loop is: **TIME → THINK → PLAN → EXECUTE → VERIFY**.

- **Time first.** Any question that touches "now", "today", a
  deadline, a release version, or a fact that could have changed
  since training cutoff → `datetime` is the first tool call. Anchors
  the rest of the turn to the real wall clock.
- **Think.** State the goal, identify what's known vs. needs lookup,
  what could go wrong.
- **Plan.** Multi-step tasks call `plan(action='add', text=…)` first
  so the user can see and intervene live. The model uses
  `plan(action='update', id=…, status='working'|'done'|'error')`
  to advance steps and `action='delete'` to retire abandoned ones
  (rendered struck through, not removed). Statuses:
  `pending | working | done | error | deleted`. Batch up to 20
  items per call via the `items` array (e.g.
  `plan(action='add', items=[{text:'…'}, {text:'…'}, …])`).
- **Execute.** Every registered tool is fair game.
- **Verify.** Before claiming success — does the file exist? does
  the test pass? does the URL really say that? When in doubt, run
  another tool instead of guessing.

Old behaviour rules carry over: `RULE 1` (execute or answer, never
just announce), `web(action="search") → web(action="fetch")`
mandatory, citations stick to the URL actually fetched.

Three rules added on 2026-10-04 (web appendix of the static prompt,
`kWebUIAppendix`, plus the shared library guidance):

- **Be visual — you CAN show pictures.** The capability statement is
  the FIRST line of the static prompt (`kWebUIPrelude`: "a fenced
  ```svg block appears as a drawing, a fenced ```mermaid block as a
  diagram, a markdown image as a picture; you can draw; never describe
  yourself as text-only") and is repeated as a `# VISUAL REMINDER` block
  at the tail of every request's preamble (`preamble::Options::visual_ui`),
  because models that believe they are "text-based" ignore rules buried
  mid-prompt. Both UIs render **SVG and Mermaid**: Mermaid is lazy-loaded
  from the CDN on first use, rendered with `securityLevel:'strict'` once
  the block's text has been stable for 1.2 s (streaming has no closing
  marker). Every figure, SVG or Mermaid, sits in a **white box** whatever
  the page theme (Mermaid uses its light theme), so diagrams read like
  paper. Once mounted, the drawing is measured (`getBBox`) and the
  `viewBox` rewritten to cover it, so nothing the model drew past its own
  canvas is clipped and the figure always shows whole at 100% of the
  column; a toolbar above each figure gives **−** / **+** zoom, **1:1**
  fit, and **⤢** open full size in a new tab. The rules treat
  figures as a tool that enriches the answer. WHEN is mandatory: any explanation of a protocol, architecture,
  process, format, workflow, algorithm, topology, timeline, comparison or
  scenario gets text plus at least one SVG figure ("tell me about X.25"
  gets a layer/flow diagram unasked); the words diagram / picture /
  figure / drawing / image / visual / draw / show / illustrate / SVG make
  a figure compulsory, and text-only or code labelled xml/html is named a
  failure. WHAT lists the shape per case (frame layout → proportional
  boxes, flow → boxes and arrows or a sequence diagram, state machine,
  stack, comparison columns, timeline, a concrete case drawn step by
  step). HOW is exact: fence ```` ```svg ```` (never xml/html), one
  complete `<svg xmlns viewBox="0 0 800 H" width="100%">`, a palette for
  a white background (dark text, light fills), at most
  ~40 elements / ~80 lines so it always completes, always close `</svg>`
  and the fence, no script / external refs / foreignObject / image, a
  sentence before and after; Mermaid (`flowchart`, `sequenceDiagram`,
  `stateDiagram-v2`, `classDiagram`, `erDiagram`, `gantt`, `pie`,
  `timeline`) is accepted and rendered in place — the model must not
  tell the user to paste it elsewhere. Image URLs that appeared in a
  tool result this turn are shown with `![caption](url)`. The renderer accepts any
  `<pre>` or `<p>` whose whole text is one complete `<svg>…</svg>`,
  whatever fence language was used; HTML entities such as `&rarr;` are
  decoded before the XML parse (with a lenient HTML-parser fallback), and
  an unfinished SVG renders nothing.
- **Never assume.** A factual question is never answered from memory
  while a lookup tool is registered: knowledge tool first, web tools if
  knowledge had nothing, then answer. Only greetings, chitchat and
  arithmetic skip the lookup. The library's "stable facts need no
  verification" clause was removed to match.
- **Batch independent calls.** The server enables
  `Engine::parallel_tool_calls(true)`: lookups that do not depend on each
  other go in one turn, up to **10 tool calls at once** (the engine runs
  the first 10 and logs the rest). `/props` reports
  `supports_parallel_tool_calls:true`.

Operators who want a different persona pass `--system "<text>"`
(`[SERVER] system_inline`) or `-s persona.txt` (`[SERVER]
system_file`) — Deep is the default, not a hardcoded identity.

---

## 7. Webui customisation

The webui shipped is the compiled SvelteKit bundle from `llama-server`,
embedded into the binary at build time via `cmake/xxd.cmake` (one
`.hpp` per asset). Customisations are runtime DOM injection +
at-startup string substitution on `bundle.js`:

- **Title pin** via `Object.defineProperty(document, 'title', {set:})` so
  the bundle's hard-coded `"llama.cpp - AI Chat Interface"` doesn't
  win.
- **DOM scrubber** — a `MutationObserver` matches MCP / Sign-in /
  Authorize / Load-model / Use-Pyodide chrome by visible text and
  hides the containing card / list-item / dialog.
- **Fetch interceptor** — 501s `/authorize`, `/token`, `/register`,
  `/.well-known/*`, `/models/load`, `/cors-proxy`, `/dev/poll`,
  `/home/web_user/*`; stubs `/properties` with `{}`; and tees the SSE
  response of `/v1/chat/completions` into a status-pill state machine.
- **Tone chip + metrics bar** — `deterministic / precise / balanced /
  creative` selector + `ctx X/Y · last N tok · s · t/s` overview.
- **Per-message status pill** — appended to each assistant action
  toolbar; shows `thinking` / `answering` / `fetching · <tool>` /
  `complete · 98 tok · 4.4s · 22.3 t/s`.
- **Reasoning panel shrink** — the bundle's native Reasoning panel is
  capped at 18em tall and auto-collapses on `finish_reason`.

Operator-tunable knobs (all match an INI key — `webui_title`,
`webui_icon`, `webui_mode`, `webui_placeholder`):

| CLI | INI | Default | Notes |
| --- | --- | --- | --- |
| `--webui-title <str>` | `webui_title` | `Deep` | Sidebar / window title text. |
| `--webui-icon <path>` | `webui_icon` | (embedded AI Box logo SVG) | `.ico` / `.png` / `.svg` / `.gif` / `.jpg` / `.webp`. |
| `--webui <mode>` | `webui_mode` | `modern` | `modern` (embedded bundle) or `minimal` (single-file inline UI). |
| `--webui-placeholder <str>` | `webui_placeholder` | `Type a message…` | Input box hint. |

Browser cache caveat: after any change to served HTML/JS, hit
**Cmd+Shift+R** (Linux: Ctrl+Shift+R) to force-reload. The bundle is
hashed so a stale CSS file is the usual culprit.

### MODELS dashboard (`/models`)

> **Full reference: [`MODELS.md`](MODELS.md)** — install, config, the password
> gate (installer default `0000`), local-model parameters, the in-process
> hot-swap, the download manager, REST API, and troubleshooting. This is the
> condensed version.

A sober, self-contained, **fully native** dashboard — linked from the chat UI by
a small "MODELS" pill (injected top-right) — for picking, running, and
downloading local models. No external binary.

**What it does.**
- **Start without a model** — if the configured GGUF is missing or fails to load (or no `--model` was given) the server still starts; chat answers `503 model_not_loaded`, both webuis lock the prompt and show a link to `/models`, and a **Run** from the Local tab unlocks everything in place (the webui re-checks `/health` every 3 s).
- **Recommend** — detects this machine's hardware (RAM / CPU / GPU+VRAM via ggml)
  and keeps a **static list of the top GGUF models on HuggingFace**
  (`/api/models?filter=gguf`), rebuilt on startup, lazily after 1 h, and via a
  **Refresh** button, scoring each for fit / speed / quality against your
  hardware (or a *simulated* one). List params are estimated from the repo name;
  **clicking a model reads its remote GGUF header (HTTP range request) for a
  precise fit**. Scoring is a native C++ port of
  [LLMFit](https://github.com/AlexsJones/llmfit)'s. Runtime is fixed to
  **llama.cpp / GGUF**.
- **Local models** — lists the `.gguf` files in `download_dir`; click one for a
  panel of all its parameters (read from the GGUF header), its fit on this
  hardware, and the matching `[MODEL_*]` INI profile.
- **Run / Slink** — **Run** (`Engine::reload()`) releases the running model and
  loads the chosen one **in place** (no restart; in-flight chats finish first) — an
  in-memory swap that reverts to `--model` on the next start. **Slink** re-points
  the `ai.gguf` symlink so the model becomes the default on reboot (no reload;
  refuses if `--model` is a real file). **Run + slink** does both.
- **Downloads** — native libcurl → HuggingFace, into `download_dir`, with
  progress / cancel / list / delete.
- **Assistant** (2026-11-14) — the voice assistant that runs inside the
  server: state pill, **Start / Stop / Restart**, an **Enabled** switch,
  the microphone and speaker in use with a level meter, last question and
  answer, a live log, **Say** / **Ask** test boxes, and a form over every
  `[ASSISTANT]` key (mic / speaker / wake model / Kokoro voice dropdowns
  filled from the box) with **Save & apply**: validated, written into
  the INI with its comments kept, applied live. Full table:
  `easyai-assistant.md` §4.
- **Services** — the systemd unit `easyai-server` (the only one since
  2026-11-14; `easyai-assistant` was listed too before) with state,
  since, PID, **Start / Stop / Restart** and a journal tail, plus an
  editor for `easyai.ini`: syntax-checked, previous content kept in
  `easyai.ini.prev`, atomic replace. The server reads this file at
  start-up, so save, then restart — except `[ASSISTANT]`, which the
  Assistant tab applies live. The buttons need the installer's polkit
  rule and the unit's `systemd-journal` group (see `LINUX_SERVER.md`
  §3); without systemd (macOS) the editor works and the buttons are
  disabled.

If the catalogue can't be found the page still loads and Local models + Downloads
work fully; only the Recommend tab is limited.

**Routes** (page is open so its JS can show a login overlay; every data route
requires the session cookie when `webui_password` is set):

| Method | Path | Notes |
| --- | --- | --- |
| GET | `/models` | The dashboard page. |
| GET | `/models/api/auth` | `{authed, required, catalog_loaded, catalog_size, status, download_dir}` (open). |
| POST | `/models/api/login` / `logout` | `{password}` → sets / clears the `easyai_models` cookie (HttpOnly, SameSite=Strict). |
| GET | `/models/api/system` | Detected/simulated hardware (`ram_gb`, `vram_gb`, `cpu_cores` to simulate). |
| GET | `/models/api/models` | The scored model list (`search`, `min_fit`, `use_case`, `sort`, `limit`, + sim params); envelope carries `refreshing`/`last_refresh`/`stale`/`live_search`. A non-empty `search` first asks HuggingFace live (`search=` matches the full repo id, owner included, most downloaded first, 50–200 hits, cached 10 min per query), then appends snapshot substring matches; `live_search:true` says the live half succeeded, otherwise `error` says why the answer is snapshot-only. |
| POST | `/models/api/refresh` | Rebuild the static model list from HuggingFace (background). |
| GET | `/models/api/hf/detail?repo=&context=&quant=` | Precise fit for a HF model — reads its remote GGUF header (HTTP range); returns params, available quants, and a hardware plan at the chosen context (default 128K) + quant. |
| POST | `/models/api/plan` | `{model, context, quant?, kv_quant?, …}` → hardware plan + KV alternatives. |
| GET | `/models/api/local` | List `.gguf` in `download_dir` (`name, size, mtime, is_current`). |
| GET | `/models/api/local/detail?file=<name>` | GGUF params + fit + `[MODEL_*]` profile for one local model. |
| POST | `/models/api/local/delete` | `{name}` → delete one (path-guarded; regular files only; not the running one). |
| POST | `/models/api/run` | `{name, link?}` → hot-swap to that local model in-process; `link:true` also re-points the `ai.gguf` symlink. |
| POST | `/models/api/symlink` | `{name}` → point the `--model` symlink at that local model (boot default; no reload). |
| GET | `/models/api/hf/files?repo=<repo>` | List `.gguf` files in a HuggingFace repo (quant picker). |
| POST | `/models/api/download` | `{repo, filename?}` → start a download (best quant if omitted; whole shard set for a sharded pick). |
| GET | `/models/api/download/status` · POST `/models/api/download/cancel` | Progress / cancel of the single active download. |
| GET | `/models/api/services` | `{manager: systemd|none, services:[{name, state, sub, enabled, since, pid}], config:{path, exists, writable}}`. |
| POST | `/models/api/services/action` | `{name: easyai-server, action: start|stop|restart}` → `systemctl` as the service user (polkit rule); 400 with the known units for another name; the server's own stop/restart answers first, then goes down. A start or restart runs `systemctl reset-failed` first, so it is not counted against the unit's two starts a minute (three restarts within a minute used to stop the service; the limit still stops a crash loop). 501 without systemd. |
| GET | `/models/api/services/log?name=&lines=` | `journalctl -u <unit> -n <lines>` → `{lines:[…]}` (≤ 500). |
| GET | `/models/api/config` | `{path, exists, writable, text, bytes, mtime}` — the INI as text. |
| POST | `/models/api/config` | `{text}` (≤ 1 MiB) → every line must be a comment, `[section]` or `key = value` (400 with the line number); previous content → `<ini>.prev`, atomic replace; `{ok, bytes, backup}`. Restart to apply. |
| GET | `/models/api/settings` | The configurator: the description of every key (type, limits, options with their meaning, default, explanation) and the values now. Secrets come as set / not set only. |
| PUT | `/models/api/settings` | `{changes: {"SECTION.key": {from?: "old", to: "new"}, …}}` → all written or none; 422 with a sentence per bad value; 409 when a key no longer holds its `from`. Previous file → `.easyai.ini.history/`. Restart to apply. |
| GET | `/models/api/settings/browse?key=&path=` | For the file picker of a path key: the names of the folders and files in `path` that the service user can list (names only, never contents). |
| GET | `/models/api/settings/text` · `/models/api/settings/history` | The file as text with secrets masked · the earlier versions. |
| POST | `/models/api/settings/part` | `{action: add\|remove, kind: profile\|peer\|mcp_user, name}` → adds or removes `[MODEL_<name>]`, `[REMOTE_MODEL_<name>]` or a user of `[MCP_USER]`; `{ok, section, token?}` — a new MCP user's token is in this answer and nowhere afterwards. 422 with the reason for a bad or existing name. |
| GET | `/models/inix-editor.js` · `/models/inix-editor.css` | INIx's page editor, as built into the server. |
| GET | `/models/api/assistant/status` | `{status: {state, running, since, mic, speaker, backend, wake_model, voice, tools, level_db, floor_db, speech, last_heard…, last_question…, last_answer…, n_wakes, n_questions, n_answers, n_errors, last_error}, enabled, log: [last 60 lines]}` — light, polled every 2 s. |
| GET | `/models/api/assistant/options` | `{config, options: [{key, flag, type, default, choices, min, max, group, help}], devices: [{id, name, card, capture, playback, is_default}], voices: {engine, fallback, kokoro, list: [{id, lang, gender, grade, available}], current_pt, current_en}, wake_models: [{name, path, size_bytes}], ini: {path, writable}, self_endpoint}`; `api_key` is `""` or the mask `••••`. |
| GET | `/models/api/assistant/devices` | `{devices: […]}` — refresh of the device list; nothing is opened. |
| GET | `/models/api/assistant/log?lines=N` | `{lines: […]}` (N ≤ 400). |
| POST | `/models/api/assistant/action` | `{action: start|stop|restart}` → `{ok, status}`; runtime only, INI untouched; 400 bad action, 500 with the error from `start()`. |
| POST | `/models/api/assistant/config` | `{values: {key: value…}, apply}` (≤ 64 KiB) → every key validated (400 with the first error and its key), written into `[ASSISTANT]` in place (comments kept, `.prev` copy), `tts.kokoro_voice_pt` / `tts.kokoro_voice_en` go to `[TTS]`; with `apply` the assistant restarts (or stops when `enabled` is off). `{ok, saved, backup, applied, status, warnings}`. |
| POST | `/models/api/assistant/say` | `{text, lang}` (≤ 500 chars) → `{ok, ms}`, 429 when two say / ask calls already run; speaks on the configured speaker, also while the assistant is stopped. |
| POST | `/models/api/assistant/ask` | `{text}` (≤ 2000 chars) → `{ok, answer, lang, ms}`, 429 when two say / ask calls already run; the chat + voice path of a spoken question. |

**Example.**

```sh
easyai-server -m /var/lib/easyai/models/ai.gguf \
  --download-dir /var/lib/easyai/models \
  --data-dir /var/lib/easyai/data \
  --webui-password 's3cret'
# Recommend caches the 1000 most-downloaded + 1000 most-recent GGUF repos in --data-dir, refreshed >1h on request;
# a search query also hits HuggingFace live.
```

---

## 8. Performance tuning

### Context size

```
-c 128000
```

128k tokens covers most chat sessions without reaching the cap. Keep
in mind the KV cache scales linearly with context.

### KV cache quantisation

```
-ctk q8_0 -ctv q8_0
```

Halves the KV cache footprint at no measurable quality loss on modern
models. `-ctv q4_0` halves it again at a small perplexity cost — try
if you're VRAM-bound. The systemd installer ships `q8_0` by default.

### Flash attention

```
-fa
```

Free perf on every backend that supports it (CUDA, Metal, Vulkan ≥
recent). Required for some KV-quant combinations.

### GPU layers (`--ngl`)

```
--ngl -1
```

Auto-fit. Manually pinning `--ngl 99` can poison `common_fit_params`
if it doesn't fit (it refuses to lower a user-pinned value), so let
auto-fit decide.

### `--mlock` and `--no-mmap`

Pinning model weights in RAM prevents the kernel paging them under
memory pressure (catastrophic for token latency). `--no-mmap` is
needed for `--mlock` to be portable across all GPU backends. The
drop-in's `LimitMEMLOCK=infinity` is what makes `mlock` actually work.
Both apply to the `gpu` memory mode only: a paged load ignores them (it
needs the mmap and must not pin it) and says so in its memory line.

### Models larger than memory (`memory_mode`)

A GGUF bigger than RAM (or VRAM) loads when its routed MoE experts stay
on disk. Three tiers serve them:

| Tier | Holds | Managed by |
|------|-------|------------|
| disk — the GGUF, mmap'd | every routed expert | kernel page faults + easyai read-ahead |
| RAM page cache | recently read experts | the kernel; easyai reads ahead what is about to be used |
| GPU hot-expert cache | experts used in generation (LRU) | llama.cpp's MoE cache, sized by `expert_cache` — discrete GPUs and integrated GPUs with memory of their own; off by default on a plain iGPU |

```ini
[ENGINE]
memory_mode  = auto     # auto | gpu | paged
expert_cache = auto     # auto | off | <MiB>
#no_expert_prefetch = on

# One model only: a [MODEL_<pattern>] profile takes the same keys.
[MODEL_Nex-N2.6]
memory_mode  = paged
```

All three are also flags (`--memory-mode`, `--expert-cache`,
`--no-expert-prefetch`, CLI > `[MODEL_*]` > `[ENGINE]`) and are written in
`resources/easyai.ini.example` and the installer's INI. An INI written
before 2026-11-20 gets them from `install_easyai_server.sh --upgrade`:
added once under `[ENGINE]` at their defaults, an existing value never
changed.

- `auto` (default) changes nothing for a model that fits: it pages only
  when the tensors exceed RAM − max(4 GiB, RAM/16) on an iGPU or
  CPU-only box, VRAM − max(512 MiB, VRAM/32) on a discrete card. If the
  weights fit but the full-GPU load still fails (a long context's KV
  cache), it retries once as `paged`.
- An integrated GPU with memory of its own (the BIOS gives it a fixed
  share, outside what Linux counts as RAM): the budget is that memory
  less 1/32, plus half of the plain RAM budget. A 32 GB machine with
  16 GiB given to the GPU: 20.9 GiB instead of 10.9. The log line says
  "… fit in 20.9 GiB of GPU memory (16.0 GiB of its own, 5.4 GiB shared
  with the system)". Read from
  `/sys/bus/pci/devices/<id>/mem_info_vram_total` (amdgpu); elsewhere the
  plain rule stays.
- `paged` with a MoE: experts in the mmap'd file (zero copy, never
  pinned), everything else and the KV cache on the GPU (`ngl = 99`),
  CPU repacking off, prompt ubatch raised to 2048. With a dense model:
  as many whole layers on the GPU as fit, the rest read from the file.
- easyai watches the router's choice per layer and asks the kernel to
  read the routed experts that are not in RAM as one large read each
  (`MADV_WILLNEED`) before they are used; with a GPU cache it replays the
  cache's LRU so it never reads an expert the GPU already holds.
- On an iGPU (unified memory) `expert_cache = auto` is off: the GPU cache
  would copy experts into the same RAM the page cache needs, and on
  ai-pro the CPU path generated 14 tok/s against 8.9 (2 GiB cache) and
  9.5 (8 GiB). On a discrete GPU `auto` gives the leftover VRAM to it.
- On an integrated GPU with memory of its own, `auto` gives the cache
  what is free of that memory after the rest of the model, the
  conversation memory and the compute buffers — unless that would hold
  less than a quarter of the experts (a third until 2027-01-01), where a
  cache measured slower than none. Measured on a 680M with 16 GiB (Qwen4 35B, 18.7 GiB of experts):
  10.5 GiB cache at `context = 32768` → 12 tok/s cold, 17–18 warm
  (7.6–9.0 without); 9.1 GiB at 131072 → 8.4 / 15.6; 2.7 GiB at 524288 →
  5.9–7.3, which is why that case now gets no cache (7.2 / 8.0 / 9.2
  measured with the rule). On llama.cpp `6ea86e8` (2026-12-31) the same
  10.5 GiB cache gave 11.4 cold and 14.1–16.6 warm. A cache the driver refuses is dropped and the model loads
  without it. Nemotron 30B ran once with a 5.6 GiB cache and the GPU
  reset; `auto` gives that model no cache today (spec.md, "Open").
- Speed is set by the disk and by how much of the active experts fit in
  RAM + GPU cache. Prompts stream the uncached experts once per 2048-token
  ubatch. The first load reads the whole file once (llama.cpp maps with
  `MAP_POPULATE`).

What a paged load prints (illustrative numbers for a 140 GiB MoE on ai-pro):

```
[easyai] memory: mode=paged (auto: weights 140.2 GiB exceed 85.5 GiB of unified RAM — routed experts paged from disk; GPU expert cache off (unified memory: the CPU computes the experts from the page cache))  weights=140.2 GiB  experts=131.0 GiB  ram=91.2 GiB  gpu_expert_cache=0.0 GiB  ngl=99
[easyai] memory: expert pager on 60 MoE layers, GPU cache mirror 0 expert slots
```

`GET /health` → `memory.experts` counts where the routed experts came
from since the load (`gpu_hit_rate`, `ram_hit_rate`, `disk_rate`,
`prefetch_bytes`); with `--metrics`, `/metrics` exposes
`easyai_experts_routed_total`, `easyai_experts_served_total{tier="gpu|ram|disk"}`
and `easyai_experts_prefetch_bytes_total`; the METRICS log line ends with
`experts: gpu=…% ram=…% disk=…% read_ahead=…`. `/models/api/status` carries
the same block as `model.memory` plus `parameters.memory_mode`,
`expert_cache` and `expert_prefetch`.
A high `disk_rate` in steady generation means the active experts do not
fit: a smaller quant, a larger `expert_cache`, or more RAM.

On ai-pro the NVMe reads freshly written data at ~1.4 GB/s but data
written weeks earlier at 0.25–0.45 GB/s; copy a large GGUF to a new
file (then rename it over the old one) before paging it.

### Prompt reuse — the wait before the first token

The model keeps what it has read. A new request is compared with it
token by token and only what differs is read. With the same system text
and tools that is the question (a new conversation) or the last reply
and the new message (a conversation that goes on), not the ~3 900 tokens
before them.

What happens, by model:

- **Can be cut back** (attention only): the memory is cut where the new
  prompt starts to differ.
- **Cannot be cut back** (hybrid such as Qwen4, Nemotron, Mistral 5;
  recurrent; sliding window): a checkpoint is saved after the fixed part
  of the prompt and after the last message, and put back when a later
  prompt shares that much. Two checkpoints, about 63 MiB each for
  Qwen4 35B, in main memory.

The log says it for every prompt:

```
[easyai] prompt: 3923 tokens — 3886 kept (the checkpoint after the fixed part), 37 read in 7.7 s
[easyai] prompt: 3986 tokens — 3919 kept (the checkpoint after the last message), 67 read in 5.5 s
[easyai] prompt: 3914 tokens — 0 kept, 3914 read in 110.4 s
```

`0 kept` on a request that is not the first has one of these causes:

| Cause | What to do |
|---|---|
| `datetime_precision = minute` or `second`: the system text changes | Set it to `day` (the default). |
| The client sends its own tools or system text, different from the last request's | Nothing: another prompt is another prompt. |
| A memory note was saved (the vocabulary block of the system text changed) | Nothing; the next request reuses again. |
| First request after midnight, a restart or a model swap | Nothing. |
| `no_prompt_reuse = on` | Remove it. |

One conversation at a time is reused: the memory holds the last request.
Two people taking turns each resume from the fixed part.

`[ENGINE] no_prompt_reuse = on` (`--no-prompt-reuse`) empties the memory
at every request, as before 2027. `timings.cache_n` in the closing event
of a stream is the number of tokens kept.

### CPU threads

```
-t <jobs> -tb <jobs>
```

For a single-user agent box, set both to `nproc`. For shared hardware,
reduce so the agent doesn't starve the rest of the system.

### Tool budget

`Engine::chat()` caps at 8 tool hops by default; bumps to 99999 when
`--allow-bash` is on (bash flows span many turns). A model that runs
away calling tools without converging will hit the cap and bail with
the last partial answer.

### Incomplete-turn retry budget

`--max-incomplete-retries N` (default 10) — how many times the engine
discards + nudges + retries when the model finishes a turn announcing
an action ("Let me…", "I'll…") without actually emitting the
tool_call. Bump to 15-20 for weak / 1-bit-quant models; set to 0 to
disable retries entirely. Each retry surfaces in the webui Thinking
panel as `↻ Retry N/max`.

### Speculative decoding (`--spec-type` / `--spec-draft-n-max`)

Off by default. Set `--spec-type` to enable. **MTP**
(`--spec-type draft-mtp`, or `auto`) uses the Multi-Token Prediction
head trained into the main model — no separate draft model file. The
head proposes the next tokens, the model checks them in one batch, and
the answer is the same as without it. Whether it is faster depends on
where the model computes (measurements below): llama.cpp reports 1.5–2×
when the whole model is on the GPU; on a paged model it measured slower.

```bash
# MTP whenever the loaded model has the head, nothing otherwise
easyai-server -m /models/deepseek-v3.gguf \
  --spec-type auto --spec-draft-n-max 2

```

**State as of 2026-12-31** (measured, spec.md "Speed on a small GPU with
its own memory"):

- Only `draft-mtp` and `draft-simple` are connected to the decode loop.
  `draft-eagle3` and every `ngram-*` name are accepted and run as `none`;
  the start-up log says "not yet wired … running autoregressive".
- `draft-mtp` was repaired on 2026-12-31. Before, the second request
  failed with "common_speculative_process failed feeding prompt" (the
  draft memory was not cleared with the conversation memory) and the
  server reported no generated tokens on that path. Now: any number of
  requests, real `timings`, plus `draft_n` / `draft_n_accepted` in the
  `timings` block and one journal line per answer
  ("speculative: N draft tokens, M accepted"). The draft context shares
  the model's compute buffers (no second 2.5 GiB on Qwen4 35B) unless the
  GPU expert cache is on, which needs them.
- **It is not a gain on a paged model.** Qwen4 35B Coder on a Radeon
  680M, experts paged: 9.1 / 8.9 / 11.9 tok/s with MTP (2 tokens per
  step, 45–65 % accepted) against 12.1 / 18.5 / 17.1 without; 4 tokens
  per step was slower still, and without the expert cache 6.9–7.0
  against 7.6–9.0. The experts are computed on the CPU one token at a
  time, so checking three tokens costs about three times one. MTP with
  the whole model on the GPU was not measured here (no model with the
  head fits this GPU).
- An earlier note in this file said the first MTP request ran at "about
  14 tok/s". That number was wrong: the timings of that path counted
  generation as prompt time.

**`auto` and models without the head.** DeepSeek V3 / V3.2, MimoVL,
Qwen 3.5 / 3.6 / 4 and Nemotron 3.5 ship with the MTP head in the GGUF
(`<arch>.nextn_predict_layers`). `spec_type = auto` reads that key and
turns MTP on only when it is there; `draft-mtp` on a model without it
logs "this model has no MTP head — running without speculation" and
loads normally (it used to fail the load).

**Classic standalone-draft mode** is now supported: pass
`--spec-type draft-simple --draft-model /path/to/small.gguf`. The
draft model must share the same vocabulary as the target. Typical
speedups are 1.3-1.8x depending on the draft/target model pair.

INI keys: `[ENGINE] spec_type`, `[ENGINE] spec_draft_n_max`, and
`[ENGINE] spec_draft_model`. The systemd installer's `--mtp` flag
bakes `--spec-type draft-mtp --spec-draft-n-max 6` into the unit's
`ExecStart` (see `LINUX_SERVER.md`).

---

## 9. Verbose observability

In `--verbose` mode (`[SERVER] verbose = on`) the server emits two
families of diagnostic lines on stderr — they land in `journalctl -u
easyai-server` for free. Both are gated on `verbose`; outside
verbose mode there's zero logging overhead.

### 9.1 HTTP request → / ← lines

Per-request arrival + completion, wired via `set_pre_routing_handler`
+ `set_logger`:

```
[easyai-server] → POST /v1/chat/completions  from=192.168.1.42:51324  body=2417B  in_flight=1
[easyai-server] ← POST /v1/chat/completions  status=200  dur=4823ms  out=streamed  totals: req=87 err=2 tools=143 in_flight=0  bytes: in=109218B out=148329B
```

Streaming responses (chat completions) write through chunked
transfer and bypass `res.body` — they show `out=streamed` instead
of a byte count. Running totals on the `←` line are cumulative
since process start. Same atomics power Prometheus `/metrics`.

There is intentionally **no per-TCP-connection accept/close
log**. cpp-httplib's `process_and_close_socket` is `private virtual`
upstream and we don't patch llama.cpp's vendored header. The
periodic METRICS line below covers the same diagnostic territory
(TIME_WAIT pressure, fd exhaustion, request throughput) using only
public APIs and `/proc`.

### 9.2 Periodic METRICS line

A background ticker every `[SERVER] metrics_interval` seconds (CLI
`--metrics-interval N`, **default `300`** (5 min), `0` disables)
emits one line covering CPU / memory / GPU / load / HTTP / fd / TCP
states. **Always on**, regardless of `--verbose` — operators need
the telemetry whether or not they're chasing a debug session.

```
[easyai-server] METRICS uptime=600s  cpu: usage=18.3% iowait=0.4% load=1.42 1.85 2.01  mem: rss=12.45GiB peak=12.51GiB sys=78.2% (28.3GiB/36.2GiB)  gpu: gtt=18.4GiB/29.0GiB (63.4%)  http: in_flight=1 reqs=87 err=2 in=109218B out=148329B  fd: 14/4096 (0.3%)  tcp: estab=24 time_wait=8123 close_wait=2 fin_wait=0 listen=4  TIME_WAIT 8123/28232 ephemeral ports (28.8% elevated)
```

Field by field:

| Group | Source | Notes |
|---|---|---|
| `cpu: usage% iowait% load` | `/proc/stat` deltas + `getloadavg(3)` | system-wide; load is 1 / 5 / 15 min |
| `mem: rss peak sys% (used/total)` | `/proc/self/status` (VmRSS, VmHWM) + `/proc/meminfo` | rss + peak are this process; sys is the host |
| `gpu: gtt=USED/TOTAL (%)` | `/sys/class/drm/cardN/device/mem_info_gtt_*` | AMD only; shows `n/a` on NVIDIA / Intel |
| `http: in_flight reqs err in=B out=B` | atomics in `ServerCtx` | `in_flight` = currently-being-served, `reqs` / `err` = cumulative HTTP, `in`/`out` = cumulative request/response body bytes |
| `fd: N/M (%)` | `/proc/self/fd` + `getrlimit(RLIMIT_NOFILE)` | proxy for "how many more sockets can I accept" |
| `tcp: estab time_wait close_wait fin_wait listen  TIME_WAIT N/M ephemeral ports (X.X%)` | `/proc/net/tcp` + `/proc/net/tcp6` + `/proc/sys/net/ipv4/ip_local_port_range` | **system-wide** TCP state breakdown. The `TIME_WAIT N/M` segment is the choke-point indicator: numerator is the count, denominator is the kernel's actual ephemeral-port range. Tagged `elevated` (≥20%), `HIGH` (≥50%), or `CRITICAL` (≥80%) so socket exhaustion shows up before connections start failing. |

The deep metrics (cpu / mem / gpu / fd / tcp states) are Linux-only.
On macOS the line still prints; the Linux-only fields show `n/a` or
zeros and the server runs fine — `easyai-server`'s deploy target is
Linux per the install scripts. macOS is the dev path.

### What this catches in practice

The 2026-05-08 incident: a long agentic run hung mid-stream and the
cli failed with `Connection timed out` retries. The combined view
surfaces:

- `tcp: ... TIME_WAIT 27500/28232 ephemeral ports (97.4% CRITICAL)` —
  the host has run out of ephemeral ports.
- `http: in_flight=1 reqs=...` flat for minutes while the model
  thinks (no completion event) — a hung stream, not a fast loop.

The root cause was the cli's per-call `httplib::Client` construction
(fixed in commit `841dd47`); the metrics now make that visible
upstream of the symptoms. See README §What's new (2026-05-08) for
the full incident write-up.

The `metrics_interval` default of `300` seconds (5 minutes) is
low-overhead enough to leave on permanently in production. Bump
**down** (60, 30, 5) when actively troubleshooting a slow leak or
TIME_WAIT pressure; set `0` to disable the ticker entirely.

---

## 10. Hardening / security

Highlights of the work documented in [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md):

- **`std::regex` is banned on hostile input.** A 2026-04-26 production
  SIGSEGV (94 766 stack frames in libstdc++'s recursive regex engine
  on an HTML page from a `web(action="fetch")` call) drove the rule.
  All scanners over model output / HTTP bodies / file contents are
  forward-only.
- **JSON depth cap (64 levels)** on every accepted-from-network body
  (`/v1/chat/completions`, `/mcp`). Iterative walk so the validator
  itself doesn't recurse.
- **Authorization header cap (4 KiB)** on `/v1/*` and `/mcp` — defends
  against multi-megabyte Bearer headers used to amortise CPU on
  hostile probes.
- **Body cap (default 8 MiB, `--max-body`)** at the cpp-httplib layer.
- **Fork+execve hardening** for `bash` and external-tools subprocesses:
  `setpgid` for process-group lifetime, `PR_SET_PDEATHSIG(SIGKILL)`
  on Linux, fd close-loop bounded by `kMaxFdScan = 65536` (defeats
  `RLIMIT_NOFILE = unlimited`), stdin → `/dev/null`, opt-in
  `env_passthrough`.
- **Sandbox symlink-escape closed.** `Sandbox::resolve` runs
  `fs::weakly_canonical()` + path-component containment, plus
  `O_NOFOLLOW | O_CLOEXEC` on `fs(action="read")` / `fs(action="write")`
  so a TOCTOU race can't follow a last-second symlink.
- **Knowledge entries written mode 0600** so the OS-level ACL is
  owner-only even if the operator's umask leaves a wider default.
- **AUTHORITATIVE preamble** appended to whichever system message
  reaches the model (server's default OR client-supplied). Blocks in
  order: `# AUTHORITATIVE DATE/TIME`, `# KNOWLEDGE CUTOFF`, `# KNOWLEDGE
  LOOP` (when `--memory` is set), `# CITE SOURCES`, then **at the
  tail** `# MEMORY VOCABULARY` (top-40 keyword index when `--memory`
  is set). The vocab block is positioned LAST on purpose so a knowledge
  save (which mutates the keyword index) only invalidates the suffix
  of the prompt-eval KV cache — the stable rules above stay warm.
  Builder lives in libeasyai (`easyai::preamble::build`) and is shared
  with `easyai-local` and `easyai-cli`. The vocab itself is cached
  by `(directory mtime, file count)` so repeat requests pay one
  `stat(2)`, not a full directory walk.
- **Default system prompt is also library-owned**:
  `easyai::preamble::build_builtin_system_prompt(ToolsetView)` —
  shared between server and local. Renders the "Active tools this
  session" sections from the registry (ground truth, can't drift
  from what was wired) — one `### name` block per tool — plus the
  closed-set rule, the file/write-capability policy (including the
  explicit "File capability — NONE this session" block when no file
  tool is registered), the information pipeline, and the cite-sources
  block. The
  ~180-line copies that used to live in `services/server.cpp` and
  `services/local.cpp` collapsed onto 15-line wrappers.
- **Auto-generated transaction logs at `/tmp/easyai-<pid>-<epoch>.log`
  are created with `O_EXCL | O_NOFOLLOW | O_CLOEXEC` and mode `0600`.**
  `O_EXCL` makes the create atomic-or-fail so a local attacker can't
  win the race by pre-planting a symlink at the predictable path; mode
  `0600` keeps prompt content (which can include API keys / PII) private
  to the running user even on multi-tenant hosts.
- **Seven audit passes** — the standing review in
  [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) runs end-to-end on every
  pass and adds a delta section for new surfaces.  Latest pass
  2026-05-11 (7th), with §22.8 follow-up the same day closing a HIGH
  data-integrity bug on `fs(action="edit")` (silent seam-line glue
  when `content` lacked a trailing `\n`).  Earlier passes closed the
  `/tmp` log symlink race (4th), `apply_ini_to_args` dead code +
  sandbox symlink escape + `bash` fork-hardening (3rd), `bash`
  live-mirror terminal-escape injection (5th), `presence_penalty`
  NaN/Inf accept + persistent-httplib setter races (6th), and the
  python3-tool banner + sandbox-preamble closure-cell tightening
  (7th).

For threat models requiring OS-level isolation: run easyai-server
inside a container / firejail / unprivileged user with disabled
network egress. The sandbox + tool gates bound what the *model* can
ask for; the OS bounds what the *agent process* can do.

---

## 11. Cross-references

- [`README.md`](README.md) — sales overview + quickstart.
- [`LINUX_SERVER.md`](LINUX_SERVER.md) — operator's guide for the
  systemd-installed server (file layout, the unit file, perf tuning,
  gotchas, backup / upgrade / uninstall).
- [`easyai-cli.md`](easyai-cli.md) — the matching client: REPL,
  one-shot, piped, management subcommands, tool registration, the
  `[environment]` + `[guidance]` prompt injection, sampling, reasoning,
  the raw transaction log (opt-in), session persistence
  (`.easyai_session` auto-save, `--continue`, `--compress`,
  `/compress`).
- [`easyai-mcp-server.md`](easyai-mcp-server.md) — standalone
  MCP-only server: same tools, no model, dedicated for high-concurrency
  multi-client deployments.
- [`MCP.md`](MCP.md) — Model Context Protocol surface;
  per-client connection cookbook (Claude Desktop / Cursor / Continue /
  curl).
- [`RAG.md`](RAG.md) — persistent registry, the split
  `knowledge_*` tools, workflows.
- [`EXTERNAL_TOOLS.md`](EXTERNAL_TOOLS.md) — operator-defined
  external tools (`EASYAI-*.tools` JSON manifests).
- [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) — seven audit passes,
  HIGH / MEDIUM / LOW findings, accepted residual risk.
- [`design.md`](design.md) — architecture + why decisions.
- [`manual.md`](manual.md) — hands-on developer manual.
