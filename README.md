# easyai

> **A C++17 framework anyone can use to build AI agents that talk to
> their own services — no llama.cpp, JSON-Schema, or template-engine
> knowledge required.**

easyai turns [llama.cpp](https://github.com/ggml-org/llama.cpp) into an
*agent engine* you can drop into any program in a dozen lines.  You give
it C++ functions; it gives the model the ability to call them.  That's
the whole pitch.

It ships **one unified library** (`libeasyai`) you can
`find_package(easyai)` and link against — **plus a complete set of
ready-to-run applications** built on it: a private, OpenAI-compatible
**AI server** with a polished web dashboard, a full-screen agent
**CLI/TUI**, an **MCP provider**, and a local **REPL** — all backed by a
**batteries-included toolset** (web search & fetch, sandboxed files,
shell, Python, memory/RAG, MCP). See [`LIB_GUIDE.md`](LIB_GUIDE.md) for
the OpenAI-Python-SDK-shaped `easyai::Session` quickstart and the tour of
the lib surface.

| Library             | Purpose                                                                                                                                       |
|---------------------|-----------------------------------------------------------------------------------------------------------------------------------------------|
| `libeasyai`         | Everything in one shared object — `easyai::Engine` (local llama.cpp), `easyai::Client` (OpenAI-protocol HTTP), `easyai::Session` (one-call agent), `easyai::Tool` + built-ins (datetime/web/fs/bash/python/memory/tool_lookup), external-tool loader, RAG store, MCP server/client, the `preamble` composer. Linked via `easyai` (alias `easyai::easyai`). Legacy aliases `easyai::engine` and `easyai::cli` still resolve to the same target. |

| Binary               | What it gives you                                                                                                                                  |
|----------------------|----------------------------------------------------------------------------------------------------------------------------------------------------|
| `easyai-local`       | Local-only REPL: loads a GGUF in-process via `easyai::Engine` (driven through `easyai::Session`). Drop-in `llama-cli` replacement — one-shot scripting (`-p`), tools, presets, optional `<think>` strip, sandboxed `*_file` tools, opt-in `bash` tool. |
| `easy-code`          | **Your AI helper in the terminal** (formerly `easyai-cli`) — talks to any OpenAI-protocol server, no local model.  Works like a coding agent in the folder you start it in: reads and changes files and runs commands, **asking before it changes anything** (four modes: ask / edits / plan / auto).  Full-screen [Graphicx](https://github.com/solariun/Graphicx) app with a first-run Setup page, Settings (F2), Help (F1) and the Models manager (F3); markdown, diffs, `/`-commands, `@`-files, themes.  `--plain` line REPL, `--shell` hybrid AI shell, `-p` one-shot.  Full sampling control, plan tool, server-management subcommands (`--list-models`, `--list-tools`, `--health`, `--props`, `--metrics`, `--set-preset`).  HTTPS via OpenSSL.  Full doc: [`easy-code.md`](easy-code.md). |
| `easyai-config`      | **The configurator of `easyai.ini` in the terminal.**  A full-screen [Graphicx](https://github.com/solariun/Graphicx) app: every section and every key has a control fit for its type, with its explanation beside it; a key with a fixed set of values offers only those, each with what it means; a wrong value is refused with a sentence before anything is written; the file keeps its notes and its earlier versions.  Also works in scripts (`check`, `list`, `get`, `set`, `explain`, `add`, `remove`, `schema`).  Drawn from the same description as the dashboard's **Settings** tab ([INIx](https://github.com/solariun/INIx)), so both always offer the same keys with the same rules. |
| `easyai-server`      | Drop-in `llama-server` replacement: OpenAI-compat HTTP **with full SSE streaming**, embedded SvelteKit webui, Bearer auth, Prometheus `/metrics`, KV-cache controls, flash-attn, mlock, **models larger than memory** (MoE experts paged from disk with a GPU hot-expert cache — `memory_mode`).  Built-in **[MODELS dashboard](MODELS.md)** (`/models`) — native hardware-aware model recommendations, local-model parameters + in-process hot-swap, a GGUF download manager and a whisper voice-model panel, password-gated.  Speaks MCP, OpenAI, Ollama and OpenAI audio (`/v1/audio/transcriptions`, `/v1/audio/speech` with Kokoro-82M in C++, mic chip in the chat) from one process; optional TLS.  Carries the always-listening **voice assistant** ("hello Max" / "olá Max" on the box's own mic and speaker, Linux ALSA / macOS CoreAudio, no third-party libs; 1.5 s pause, three sounds, answer spoken with a male pt-BR / en voice, thinking off, tools run inside; `[ASSISTANT] enabled = on`, a dashboard tab with every device, voice and key) — a separate `easyai-assistant` binary until 2026-11-14.  Full docs: [`easyai-server.md`](easyai-server.md), [`easyai-assistant.md`](easyai-assistant.md). |
| `easyai-mcp-server`  | **Standalone Model Context Protocol provider — no model loaded.** Same tool catalogue as `easyai-server` (built-ins + knowledge tools + external-tools), exposed over `POST /mcp` with a configurable cpp-httplib worker pool (`--threads`) and an in-flight `tools/call` cap (`--max-concurrent-calls`) for thousands-of-clients deployments.  Full doc: [`easyai-mcp-server.md`](easyai-mcp-server.md). |
| `easyai-library-demo`| Five-line `easyai::Session` template — pair with [`LIB_GUIDE.md`](LIB_GUIDE.md).  The smallest "build an agent, register a tool, chat" program in the repo. |
| `easyai-agent`       | A demo agent showing every built-in tool plus an inline custom tool.                                                                                |
| `easyai-recipes`     | Tutorial agent paired with `manual.md` — implements `today_is` and `weather` (HTTP-calling) from scratch.                                          |
| `easyai-chat`        | A bare-bones REPL with no tools — useful as a sanity check.                                                                                          |

## ⭐ Applications & a batteries-included toolset

easyai is more than a library — it's a **complete, self-hostable AI stack** with a
**rich set of tools** the model can use out of the box.

**The applications**

- 🖥️ **easyai-server** — your own private, **OpenAI-compatible AI server** with a
  polished chat web UI and the **[MODELS dashboard](MODELS.md)** (`/models`): browse &
  fit-score HuggingFace models against *your* hardware, read a model's GGUF
  parameters, **hot-swap the running model in one click**, and download weights — all
  password-gated. The dashboard keeps the **1000 most-downloaded plus the 1000
  most-recently-updated GGUF repos** in a catalog cached on disk (`--data-dir`, default
  `/var/lib/easyai/data`), refreshed from HuggingFace on request once it is >1h old, and
  **searches HuggingFace live** (`unsloth`, `google gemma`, …). A missing or broken model
  file no longer stops the server: it comes up, locks the prompt, and lets you download,
  run or slink a model from `/models` without a restart. Full SSE streaming,
  Prometheus `/metrics`, Bearer auth, KV-cache / flash-attn knobs. Speaks **MCP, OpenAI
  and Ollama** from one process. A drop-in `llama-server`, supercharged.
- 💬 **easy-code** — your **AI helper in the terminal**, for everyone, no developer
  skills needed: say what you want in plain words and it reads, changes and runs
  things in the current folder — **asking you first**. Setup, Settings, Help and the
  Models manager are all on screen ([how to use it](#-easy-code--your-ai-helper-in-the-terminal)).
- 🔌 **easyai-mcp-server** — expose the **entire toolset as an MCP provider** that any
  agent (Claude Desktop, Cursor, …) can call, with a tunable worker pool for
  thousands-of-clients deployments.
- ⚡ **easyai-local** — a local GGUF **REPL** (`llama-cli`++) with tools, presets, and
  sandboxing — no server required.

**The toolset** — registered with a single flag, available to every app and the MCP
server:

| Tool | What it does |
|------|--------------|
| 🌐 **web** | Live internet **search + fetch** (SearXNG / Google CSE / direct URL). |
| 📁 **fs** | Sandboxed **read / write / list / grep** over a directory. |
| 🐚 **bash** · 🧮 **evaluate** | Run shell commands, or **isolated stdlib-only Python** for compute. |
| 🧠 **memory + RAG** | Persistent knowledge store with **automatic vocabulary injection** ([`RAG.md`](RAG.md)). |
| 🔗 **MCP client** | Consume tools from **any remote MCP server** ([`MCP.md`](MCP.md)). |
| 🛠️ **external tools** | Wire up **your own CLIs** from a JSON manifest — zero code ([`EXTERNAL_TOOLS.md`](EXTERNAL_TOOLS.md)). |
| 🧩 **plan · datetime · tool_lookup · remote-model** | Planning, authoritative time, large-catalogue tool discovery, peer-model delegation. |

Full catalogue and safety model: **[`AI_TOOLS.md`](AI_TOOLS.md)**.

> **Status** — used in production on a Linux Vulkan box (Radeon 680M)
> as a self-hosted ChatGPT-style assistant.  Apple Silicon (Metal),
> Linux/Windows Vulkan, NVIDIA CUDA, and AMD ROCm are all wired up out
> of the box.  `scripts/install_easyai_server.sh` handles the whole
> Debian/Ubuntu deployment in one command (systemd-coredump,
> hardened unit, optional `--enable-verbose`, drop-in compat with
> `install_llama_server.sh`).

## 💬 easy-code — your AI helper in the terminal

`easy-code` (formerly `easyai-cli`) works like a coding agent: start it in a
folder, say what you want in plain words, and it reads the files, changes them
and runs commands to get it done. **It asks before it changes anything.**
Everything is on screen — no flags to learn.

<p align="center">
  <img src="resources/screenshots/easy-code-setup.png" width="48%" alt="first start: Setup page">
  <img src="resources/screenshots/easy-code-welcome.png" width="48%" alt="welcome screen">
</p>

### 1. Start it

```bash
cd ~/my-project
easy-code
```

The first time, a **Setup** page asks for the server address (for example
`http://ai-box.local:8080`), an optional API key and the model. **Test
connection**, then **Save and start** — it is saved to
`~/.easyai/easy-code.ini` (readable only by you). Next time it starts straight
in the chat. Already have a server? `easy-code --url http://ai-box.local:8080`.

### 2. Ask

Type what you want and press **Enter**: *"explain what this folder contains"*,
*"change the greeting in main.cpp"*, *"build it and run the tests"*. Answers come
with markdown, tables and code. Before a file changes you see the **diff with
real line numbers**; before a command runs you see the **exact command**:

<p align="center">
  <img src="resources/screenshots/easy-code-edit.png" width="48%" alt="edit permission with diff">
  <img src="resources/screenshots/easy-code-command.png" width="48%" alt="command permission">
</p>

Pick **1. Yes**, **2. Yes, and don't ask again** (this session), or **3. No**
(Esc) and type what to do instead. When the assistant needs a decision it asks
you with choices:

<p align="center">
  <img src="resources/screenshots/easy-code-result.png" width="48%" alt="finished task">
  <img src="resources/screenshots/easy-code-question.png" width="48%" alt="question from the assistant">
</p>

### 3. What it may do without asking — Shift+Tab

| Mode | Reads, searches | Changes files | Runs commands |
|------|-----------------|---------------|---------------|
| **ask** (default) | yes | asks | asks |
| **edits** | yes | yes | asks |
| **plan** | yes | no — read-only | no |
| **auto** | yes | yes | yes (throw-away folders only) |

"Don't ask again" for a command covers only **simple** commands with the same
first word (`ls`, `cmake …`) — never ones chained with `;`, `&&`, `|`, `$( )` or
redirections.

### 4. Keys and shortcuts

| Key | What it does |
|-----|--------------|
| Enter | send |
| Shift+Enter / Ctrl+J (or `\` at the end) | new line |
| ↑ / ↓ | earlier prompts |
| Esc | stop the answer · back to the chat |
| Shift+Tab | change the mode (table above) |
| Ctrl+P | all commands |
| Ctrl+R / Ctrl+O | show/hide thinking / full tool output |
| Ctrl+C | clear the prompt; twice to quit |
| PgUp / PgDn, mouse wheel | scroll |
| F1 / F2 / F3 | Help / Settings / Models |

Start a line with **`/`** for a command, **`@`** to name a file (Tab completes),
**`!`** to run a shell command yourself (its output goes with your next
message), or **`#`** to add a note to `AGENTS.md` (instructions it reads at start).

<p align="center">
  <img src="resources/screenshots/easy-code-commands.png" width="48%" alt="slash command completion">
  <img src="resources/screenshots/easy-code-models.png" width="48%" alt="Models page">
</p>

| Command | What it does |
|---------|--------------|
| `/help` | keys, commands and modes |
| `/model` | choose the model |
| `/mode` | ask, edits, plan or auto |
| `/init` | write `AGENTS.md` describing this folder |
| `/memory` | edit `AGENTS.md` in your editor |
| `/compact` | summarize the conversation to free context |
| `/todos` | show the todo list |
| `/tools` | list the tools the assistant can use |
| `/manager` | the Models page: status, local models, recommendations, downloads |
| `/settings` | server, key, model, colours, default mode |
| `/theme` | choose the colours |
| `/export` | save the conversation as markdown |
| `/clear` | start a new conversation |
| `/exit` | quit |

### 5. Scripts and other ways in

```bash
easy-code -p "summarise the last commit"
```

```bash
{ echo "review this change:"; git diff; } | easy-code
```

```bash
easy-code --plain
```

```bash
easy-code --chat-only
```

`-p` answers once and exits; with no `-p`, piped input is the question; `--plain` is the line-by-line REPL;
`--shell` is the hybrid AI shell; `--chat-only` turns off files and commands;
`--permission-mode edits` picks the starting mode. All options:
[`easy-code.md`](easy-code.md).

---

## What's new

A running log of user-facing changes. Latest first — keep this list
current as features land so anyone returning to the repo (or
landing on it for the first time) sees what shipped recently.

### 2027-01-01 — the model no longer reads the whole prompt again at every request

**Before.** Every request made the model read its system text and tool
list from zero — about 3 900 tokens, close to a minute on a small GPU —
before the first word of the answer. Also for the second question in the
same conversation.

**Now.** The model keeps what it has read. A new request is compared
with it token by token and only what differs is read: the question, or
the last reply and the new message when a conversation goes on. Models
that cannot rewind their memory (Qwen4, Nemotron, Mistral 5) get a small
checkpoint after the fixed part and after the last message.

Measured on the installed server (`ai`, Qwen4 35B paged, Vulkan):

| Request | Read | Wait before the first token |
|---|---|---|
| First question after a start | 4 099 tokens | 70.8 s |
| Another question, new conversation | 37 | 6.1 s |
| The conversation goes on | 62 | 3.6 s |
| The same request again | 4 | 0.4 s |

The answer is the same as without reuse: at fixed sampling, the same 210
tokens character for character.

**What changed for you.**

- The system prompt now carries the **date, not the time of day**
  (`[SERVER] datetime_precision = day`). A time that changed every second
  made every prompt new. The model calls the `datetime` tool when it
  needs the time — asked "what time is it", it did, and was right.
  `minute` or `second` bring the old text back, and with it the full read.
- `[ENGINE] no_prompt_reuse = on` switches the whole thing off.
- The log has one line per prompt that says how much was kept:
  `[easyai] prompt: 3923 tokens — 3886 kept (the checkpoint after the
  fixed part), 37 read in 7.7 s`.
- One conversation at a time is reused. A request with other tools or
  another system text reads everything again, and so does the first one
  after midnight.

Rules, decisions and every number: [`spec.md`](spec.md), "2027-01-01 —
prompt reuse".

### 2027-01-01 — restarting from the dashboard is safe; what a large context costs

**Restart.** Three restarts of `easyai-server` within a minute from the
dashboard (Services tab, or `/models/api/services/action`) used to stop
the service: systemd allows the unit two starts a minute, meant for a
crash loop, and counts a restart you ask for as well. The server now
clears that counter (`systemctl reset-failed`) before a start or restart
you ask for. A crash loop is still stopped after two tries. Tried with a
throwaway unit on systemd 257 (three restarts failed before, six in a
row pass now) and on the installed server: four restarts in 18 s, the
service stayed up. It takes effect with the next `--upgrade`.

**`--upgrade`, run for real.** With the box one easyai commit behind
GitHub, llama.cpp on the old pin and the INIx submodule one commit back,
`--upgrade` brought all three to the tested versions, built, passed the
tests and installed; the settings file was left alone.

**ARM builds.** The aarch64 and armhf CI jobs failed since the
configurator came in: the build compiled a small program and ran it, which
a cross build cannot do. A CMake script writes the same file now
(`cmake/inix_embed.cmake`). Checked on x86; the ARM jobs are the proof.

**Context.** The context is paid in GPU memory, and on a small GPU that
memory is what makes a paged model fast (the expert cache). Qwen4 35B
UD-Q4_K_M on a Radeon 680M with 16 GiB of its own:

| `context` | GPU expert cache | Generation | Before the first token (4 100-token prompt) |
|---|---|---|---|
| 524288 | off | 7.0 / 6.6 tok/s | 92 / 70 s |
| 262144 | off | 6.5 / 7.9 | 91 / 71 s |
| 262144 | 5.1 GiB, forced (`expert_cache = 5200`) | 7.6 / 8.0 | 72 / 52 s |
| 262144, quarter rule | 6.0 GiB, automatic | 7.5 / 9.5 | 58 / 56 s |
| 131072 | 8.2 GiB, automatic | 10.0 / 10.3 | 51 / 39 s |

Halving 524288 to 262144 changed nothing by itself: the automatic rule
wanted a cache of at least a third of the experts, and 262144 leaves room
for 26 %. Since that 26 % cache measured a little better than none, **the
rule is now a quarter**, so `expert_cache = auto` turns the cache on at
262144 for this model. Measured on the installed server: a 6.0 GiB cache
by itself, **7.5 / 9.5 tok/s and 58 / 56 s before the first token**
(6.5 / 7.9 and 91 / 71 s without), no GPU reset, two questions. The
third had a second reason, which stays a risk: another model (Nemotron
30B, on the llama.cpp of 2026-12-19) crawled and reset the GPU with a
26 % cache. `expert_cache = off` turns the cache off. Details:
[`spec.md`](spec.md), "2027-01-01 — context 262144 on the box".

### 2026-12-31 — llama.cpp of 2026-12-31, Mistral 5 Nano, one way to upgrade

easyai is now built on llama.cpp `6ea86e8` (2026-12-31; it was `6e57182`
of 2026-12-19). The reason was **Mistral 5 Nano** (`NemoChonk`, 95B with
7B active): on the old version it stalled after 191 tokens or reset the
GPU after 15; on the new one it answers.

Measured again on the same machine (Ryzen 9 6900HX, Radeon 680M with
16 GiB of its own; generation speed, `context = 32768` unless said):

| Model | Loaded how | Now | Before |
|---|---|---|---|
| Gemma 4 26B QAT q4_0 | whole in GPU memory | 27.2 / 26.6 tok/s | 27.1 / 26.6 |
| Gemma 4 26B UD-Q4_K_M | whole in GPU memory | 15.2 / 15.0 | 15.4 / 15.4 |
| Jumping Coder Gemma 4 26B Q4_K_M | whole in GPU memory | 18.6 | not measured |
| Qwen4 35B Coder | paged, 10.5 GiB GPU cache | 11.4 cold, 14.1–16.6 warm | 12.1 cold, 17.1–18.5 warm |
| Qwen4 35B Coder, `context = 524288` | paged, no cache | 6.8 / 8.1 | 7.2–9.2 |
| Qwen4 35B UD, `context = 524288` | paged, no cache | 7.0 / 6.6 | not measured |
| Qwen4 35B Coder with MTP | paged, 8.0 GiB cache | 9.2 / 11.1 / 11.3 | 9.1 / 8.9 / 11.9 |
| Mistral 5 Nano Concise v2 Q4_K_M (49.4 GiB) | paged, no cache | 2.3 / 2.5, complete answers | did not run |
| Mistral 5 Nano Concise with MTP | paged, no cache | 1.9 / 2.0 | did not run |
| Qwen3.8 Flash 177B Q4_K_M (111 GiB) | paged, no cache | 1.1, complete answer; 415 s before the first token | not measured this way |
| Nemotron 3.5 Super VL 120B (80.9 GiB) | paged, no cache | about 0.4; no answer in 15 minutes (413 s for the prompt) | not measured this way |

- **Mistral 5 Nano works and is slow here**: about 2.4 tok/s, and 164 s
  before the first token. The original preview thought for 1 731 tokens
  without answering; the *Concise* fine-tune answered in about 1 200.
  MTP makes it slower, as on Qwen4.
- **Nothing else moved by a clear margin.** Qwen4 with the GPU cache came
  out 2–3 tok/s lower when warm; whether that is the new llama.cpp or the
  spread between runs is open.
- **`--latest` is gone; `--upgrade` is the one way to update**: easyai,
  llama.cpp and whisper.cpp at the tested versions, every submodule down
  the line at the commit easyai records, then build and install. The
  newest llama.cpp did not build until one call was changed, which is why
  "newest" now arrives as a tested version inside an easyai commit.
  `--llama-ref latest` is still there for trying one by hand.
- **Known weakness, fixed on 2027-01-01 (entry above)**: three restarts
  of the service within a minute stopped it until
  `sudo systemctl reset-failed easyai-server && sudo systemctl start easyai-server`.

Method and every number: [`spec.md`](spec.md), "Moved to llama.cpp
`6ea86e8`".

### 2026-12-31 — a configurator for `easyai.ini`, in the browser and in the terminal

`easyai.ini` has about 280 keys. Until now the only way to change one was
a text editor and the notes in the file. Now every key has a control fit
for its type, with its explanation beside it, in two places that are drawn
from **one description** of the file
([INIx](https://github.com/solariun/INIx), `src/settings.cpp`):

- **`/models` → Settings** in the dashboard;
- **`easyai-config`** in the terminal, full screen
  ([Graphicx](https://github.com/solariun/Graphicx)).

What both do:

- a switch is a switch, a number has its range and its step, a key with a
  fixed set of values offers **only those, each with what it means**;
- the explanation says what the key does, what a lower and a higher value
  change, the default, and when the change applies;
- a wrong value is refused with a sentence and **nothing is written**;
  several changes are written together or not at all;
- the file keeps its notes and its order, and the earlier version is kept
  beside it (`.easyai.ini.history/`);
- passwords, keys and MCP tokens are never shown, only "set" / "not set";
- model profiles (`[MODEL_<pattern>]`), peer models and MCP users are
  added and removed there; a new MCP user's token is shown once;
- a key added to the description appears in both, with the same rules. A
  test fails when the server reads a key the description does not have.

```bash
sudo -u easyai easyai-config            # full screen
easyai-config check                     # every problem with its line
easyai-config explain ENGINE.memory_mode
sudo -u easyai easyai-config set ENGINE.context=65536 ENGINE.temperature=0.7
```

The server reads the file when it starts: both say so after a save, and
the page has a **Restart now** button. The text editor of the Services tab
is still there.

Not done yet: the Settings page was built and its requests tested, but
nobody has looked at it in a browser so far; the terminal configurator was
tested by driving it with keys and reading the screen, not by a person at
a terminal.

Details: [`spec.md`](spec.md) "Configurator — one description, two
editors", [`easyai-server.md`](easyai-server.md) section 1.

### 2026-12-31 — speed, measured: what makes a model fast on a small GPU

Measured on a Ryzen 9 6900HX with a Radeon 680M that has 16 GiB of its own
memory (generation speed, same two questions, `context = 32768`):

| Model | Loaded how | Speed |
|---|---|---|
| Gemma 4 26B, unsloth UD-Q4_K_M (15.8 GiB) | paged from disk — what `auto` picked then | 11.2 tok/s |
| same | `memory_mode = gpu` | 16.2 tok/s |
| Gemma 4 26B, Google QAT q4_0 (13.4 GiB) | `memory_mode = gpu`, whole in the GPU's own memory | **28.3 tok/s** |
| Qwen4 35B Coder (33.6 GiB) | paged — what `auto` picked then | 7.6–9.0 tok/s |
| same | paged + `expert_cache = 12000` | 10.7 cold, **19.2 tok/s** warm |
| Nemotron 3.5 Lightning 30B (23.5 GiB) | paged / `memory_mode = gpu` | 3.5 / 4.8 tok/s |

**Built from those measurements, the same day** — nothing to set, the
defaults do it:

| Model | What `auto` now chooses | Speed |
|---|---|---|
| Gemma 4 26B QAT q4_0 | whole in GPU memory | **27 tok/s** (was 11) |
| Gemma 4 26B UD-Q4_K_M | whole in GPU memory | 15.4 tok/s (was 11.2) |
| Qwen4 35B Coder | paged, 10.5 GiB of hot experts in the GPU | 12 cold, **17–18 tok/s** warm (was 7.6–9.0) |
| Nemotron 3.5 Lightning 30B | paged, no cache | 3.6 tok/s (unchanged) |

- **`memory_mode = auto` counts the memory an integrated GPU has of its
  own** (plus half of what the main memory can spare): a model that fits
  there loads whole.
- **`expert_cache = auto` uses that memory** for a model that does not
  fit — unless it would hold less than a quarter of the experts (a third
  until 2027-01-01), where a cache measured slower than none. A very large `context` takes the same
  memory: with `context = 524288` Qwen4 fell to 5.9–7.3 tok/s with the
  small cache that was left (7.2–9.2 now that the rule leaves it off),
  with 131072 it kept 8.4 / 15.6.
- **MTP (`spec_type = draft-mtp`) is repaired**: any number of requests
  (the second one used to fail), real timings, `draft_n` /
  `draft_n_accepted` in the `timings` block, no extra GPU memory, and a
  model without the head just runs without it.
- **New `spec_type = auto`**: MTP when the model's file has the head,
  nothing otherwise — one setting for every model.
- **MTP is not a speed-up on a paged model**: Qwen4 35B measured 9 tok/s
  with it against 12–18 without (the experts are computed one token at a
  time, so checking three tokens costs three times one). The first notes
  in `spec.md` and the server manual said "about 14 tok/s" for MTP; that
  number was wrong and is corrected there.

Still open: prompt reuse between requests (10 to 100 s before the first
token, every time), profiles that follow a model swap, and one GPU reset
seen with Nemotron 30B and an expert cache. All of it, with the method, in
[`spec.md`](spec.md) "Speed on a small GPU with its own memory".
`spec_type = ngram-*` still does nothing in this version.

Also fixed: **a model download no longer starts over when the connection
drops.** It keeps what arrived and asks for the rest; the finished file
must have the size HuggingFace lists.

### 2026-12-30 — tool calls no longer show up as the answer (token ids for the parser)

In the web UI a Qwen4 tool call was printed as raw text in the answer
(`<tool_call> <function=search_web> …`). The tools did run, but only because
easyai's own repair pass picked the calls out of the text afterwards.

Cause: with a model loaded, llama.cpp's chat parser recognises the markers
`</think>`, `<tool_call>` and `</tool_call>` by **token id**, not by their
characters, so that the same characters written as plain text are not taken
for a marker. easyai handed the parser the reply as plain text, without ids.
The parser then read every reply as answer text only: no thinking, no tool
calls. This held for every model whose markers are special tokens, since the
llama.cpp pin of 2026-12-19.

Now the engine keeps the id of every generated token next to its text and
gives both to the parser — in the engine's own parse of a finished turn and
in the server's stream (`Engine::on_parser_chunk`,
`Engine::parser_params_for`). Decision and details: [`spec.md`](spec.md),
"Token ids for the chat parser".

What changes for a user:

- Streamed: a tool call shows in the Reasoning box as before and no longer in
  the answer.
- Not streamed (`"stream": false`): `content` is the answer alone. The
  thinking is no longer at its start as `<think>…</think>`; a non-streamed
  reply does not return the thinking at all.
- The server log line `recovered N tool call(s) from malformed output` no
  longer appears for well-formed Qwen4 calls.

Also fixed on the way: a non-streamed request that followed a streamed one
called the streamed request's callbacks, which point into a handler that has
already returned. The non-streamed path now clears them first.

Correction to the entry below: its test ran the parser without a model's
vocabulary, where markers are matched by their characters, so it passed
while the installed server behaved differently. There the thinking was split
off by a safety net in the server's stream, not by the parser. The test now
sets the special tokens the way a loaded model does.

Proven: `tests/test_reasoning_effort.cpp` on the real Qwen4 template, with
special tokens set — with ids the reply splits into thinking, answer and
tool call, and while it streams no part of the call shows as answer text;
without ids the same reply has no tool call and the markup is in `content`
(the fault, reproduced). All 9 test groups pass.

Proven on the installed server with the Qwen4 35B Coder build: a streamed
request that needs tools ran 4 tool calls over 4 hops; the answer (156
characters) held no tool-call or think markup, the thinking came as
`reasoning_content`, `incomplete: false`. The server log shows the parser's
own result per hop (`reasoning=863 tool_calls=2`, …) where it showed
`reasoning=0` and "recovered … from malformed output" before. A non-streamed
"hello there" right after it returned `Hello! How can I help you today?`
with no tag; the service did not restart. Not checked by eye in the browser.

Open: llama.cpp's parser drops a Qwen4 tool call whose parameters are not in
the order of the tool's schema (seen once in that run: `format`, `limit`,
`url` for `fetch_web`; reproduced offline). easyai's repair pass then picks
the call up, it runs, and nothing shows in the answer — but the log line
"recovered 1 tool call(s) from malformed output" still appears for such a
call.

### 2026-12-30 — Qwen4: thinking no longer shows up as the answer

With Qwen4 models every reply came out as one block starting with `<think>`,
the Reasoning box stayed empty, and short replies ended with the
"(incomplete response …)" banner. Cause: Qwen4 marks `</think>` (and its
tool-call markers) as **control tokens**, and the engine dropped every
control token when it turned the model's output into text. Without the
closing marker the parser counted the whole reply as thinking and the answer
as empty.

The engine now keeps the special tokens the chat template asks for
(llama.cpp's `preserved_tokens`, the same rule `llama-server` uses) and
still hides all the others. Older models, whose markers are ordinary tokens,
behave as before. Test: `tests/test_reasoning_effort.cpp` renders the real
Qwen4 template (`tests/fixtures/qwen4_chat_template.jinja`) and checks the
split. Decision and details: [`spec.md`](spec.md), "Special tokens kept in
the generated text".

Proven on the installed server with Qwen4 35B and the Qwen4 35B Coder build:
a streamed "hello there" now delivers the thinking as `reasoning_content`,
the answer as `content` with no tag in it, and `incomplete: false`. The non-streamed reply
that still carried the thinking inline is fixed by the entry above.

### 2026-12-30 — installer: `--uninstall`, `--uninstall-all`, GPU memory 27 GiB in all

`install_easyai_server.sh --uninstall` takes easyai out of the system —
service, programs, libraries, the mDNS / limits / polkit files, the power
timer, the GPU memory limit in GRUB — and **keeps** the models, the settings
(`/etc/easyai`) and the data (`/var/lib/easyai`: RAG notes, workspace), so
the next install finds them. `--uninstall-all` deletes those too, with the
service user. Both show what goes and what stays and ask first (`--yes`
skips that); running one twice is no error. System packages, ROCm, the
hostname and `llama-*` binaries of a distribution package are never
touched. Table: [`LINUX_SERVER.md`](LINUX_SERVER.md) §13.

`--gtt` now means the memory an AMD built-in chip may use **in all**
(BIOS share + GTT), default **27 GiB** (was 29 GiB of GTT). On a box whose
BIOS already gives the chip 16 GiB, the old way of counting let it borrow
more than Linux has.

**Fix: the service refused to start after the 2026-12-19 pin.** The unit's
start check looked for `libllama-common.so.0`, but that llama.cpp builds
`libllama-common.so.1`, so every fresh install or upgrade ended with
`missing /usr/lib/easyai/libllama-common.so.0`. The unit now takes the name
from the installed library. Run the installer once more to rewrite the unit.

Proven on a Ryzen 9 6900HX box (16 GiB BIOS share, 15.5 GB for Linux):
real install, real `--uninstall` and reinstall, Qwen4 35B Q4_K_M answering at
7.8 tok/s in `paged` memory mode. `--uninstall-all` ran only against a
stand-in system. On the same box Qwen 3.8 Flash 177B Q4_K_M (119 GB, 75 GiB
of experts left on the SSD) loads in 7 s in `paged` mode and answers at
1.0–1.45 tok/s, reading the prompt at 19 tok/s; the disk is the limit
(about 900 MB/s read, processor mostly idle).

Open:
- A GGUF with a tensor type llama.cpp does not know (seen: type 65 in an
  IQ1_M of Qwen 3.8 Flash 177B) fails to load, and the memory line wrongly
  blames it on "did not fit".
- The `/models` downloader does not resume: on 100 GB files a dropped
  connection ends the download and the partial file is deleted (seen twice).
  It also refuses files in a sub-folder of a repo and `.partNofM` pieces.
- With `qwen4exp` models the expert pager reports "0 MoE layers … read-ahead
  idle", so its read-ahead and counters do nothing there; the experts are
  paged by the plain mmap.

### 2026-12-19 — llama.cpp pin moved: Qwen4 loads

Qwen4 GGUFs (architecture `qwen4exp`) stopped at `unknown pre-tokenizer type:
'qwen4'` because the installer pinned llama.cpp at 2026-10-15. The pin is now
`6e57182` (2026-12-19), which knows the `qwen4` tokenizer and the newer
`qwen4exp` tensors; whisper.cpp stays pinned. `--upgrade` picks it up.

`--llama-ref latest` now really moves a pinned checkout (it used to stay on
the old pin).

**2026-12-31: `--latest` is gone; `--upgrade` is the one way to update.**
`install_easyai_server.sh --upgrade` pulls easyai, puts llama.cpp and
whisper.cpp at the commits easyai was tested with, brings **every submodule,
down the line** (a submodule's own submodules too) to the commit the pulled
checkout records, rebuilds and reinstalls. `--latest` (newest llama.cpp,
whisper.cpp and submodules, untested) is refused with a line that says so.
The reason: on the same day the newest llama.cpp did not build with easyai
until one call was changed, so "newest" must arrive as a tested pin in an
easyai commit. The pin is now `6ea86e8` (2026-12-31). To try a newer
llama.cpp by hand there is still `--llama-ref latest`.

### 2026-12-13 — `easyai-cli` is now `easy-code`, rebuilt on Graphicx

The terminal client is renamed **`easy-code`** and rebuilt as a full-screen
[Graphicx](https://github.com/solariun/Graphicx) app (git submodule in
`third_party/Graphicx`; every CMake configure runs `git submodule sync` +
`update --init --recursive`, opt out with `-DEASYAI_SUBMODULE_UPDATE=OFF`).
It works like a coding agent in the folder it starts in and **asks before
changing anything** (modes ask / edits / plan / auto, Shift+Tab). New: a
first-run Setup page, Settings (F2), Help (F1), the Models manager as a page
(F3, was `--llm-manager`), question dialogs, `!` shell, `#` notes, `/init`.
Every flag and INI key of `easyai-cli` still works; the INI is now
`easy-code.ini`, with new keys `chat_only` and `permission_mode`. See
[how to use it](#-easy-code--your-ai-helper-in-the-terminal).

### 2026-11-22 — `--upgrade` follows a `glslc` change on its own

- **The first `--upgrade` with the SDK `glslc` failed in `ggml-vulkan`**
  (`mul_mat_vec_q4_0_q8_1_f32_data was not declared`): llama.cpp kept the
  shader header made by the old `glslc`. The installer now records which
  `glslc` a build dir was made with and, whenever that changes,
  regenerates every Vulkan shader itself — no manual cleanup. Details:
  [`LINUX_SERVER.md`](LINUX_SERVER.md) "Vulkan shader features".

### 2026-11-21 — every Vulkan shader feature compiled in

- **Ubuntu's `glslc` silently dropped llama.cpp's int8 dot-product, bf16,
  fp8 and fp4 shaders** (ai-pro logged `int dot: 0` on a GPU that has int8
  dot hardware). The installer now runs llama.cpp's own shader feature
  tests; when the distro `glslc` fails one, it fetches the pinned LunarG
  Vulkan SDK (sha256-checked, only its 10 MB `glslc` kept in
  `~/opt/vulkan-sdk/`) and builds with it. Applies to every Vulkan GPU;
  `--no-vulkan-sdk` opts out, `--vulkan-sdk <ver>` picks another SDK.
  Details: [`LINUX_SERVER.md`](LINUX_SERVER.md) "Vulkan shader features",
  `spec.md` "Vulkan shader compiler".

### 2026-11-20 — models larger than memory (`memory_mode`)

- **A GGUF bigger than RAM now loads.** `[ENGINE] memory_mode = auto |
  gpu | paged` (`--memory-mode`, `Engine::memory_mode()`). `paged` keeps a
  MoE model's routed experts in the mmap'd GGUF and reads them from disk
  on demand; attention, shared experts, embeddings and the KV cache stay
  on the GPU. A dense model gets as many whole layers on the GPU as fit.
- **`auto` (default) changes nothing for a model that fits**: it pages
  only when the weights exceed RAM − max(4 GiB, RAM/16) (VRAM − max(512
  MiB, VRAM/32) on a discrete GPU), and retries once paged if a full-GPU
  load fails.
- **Hot experts**: easyai reads the router's choice per layer and has the
  kernel read the experts not yet in RAM as one large read each
  (`--no-expert-prefetch` turns it off; +3–10 % measured). The page cache
  keeps the hot ones in RAM. `expert_cache = auto | off | <MiB>`
  (`--expert-cache`) sizes llama.cpp's GPU hot-expert cache — the leftover
  VRAM on a discrete GPU, **off on an iGPU**, where it measured slower
  (ai-pro: 14 tok/s without it, 8.9 with 2 GiB, 9.5 with 8 GiB).
- **Visible**: a `memory:` banner line, `/health` → `memory`,
  `/models/api/status` → `model.memory`, `easyai_experts_*` in `/metrics`,
  expert tiers on the METRICS line.
- **INI**: the three keys are in the installer's INI and in
  `resources/easyai.ini.example`; `--upgrade` adds them once to an existing
  INI at their defaults. A `[MODEL_<pattern>]` profile can set them for
  one model. New ctest `ini_keys` fails when any flag's INI key is missing
  from the example or from `easyai-server.md`.
- Measured on ai-pro beside the live 122B server (~20 GiB free): a
  321B-total / 18B-active MoE (Nex-N2.6 IQ1_M, 77 GiB) ran at 0.65 tok/s
  with 67–75 % of its experts read from disk; a 35B-A3B MoE at 14 tok/s.
  Full reference: [`easyai-server.md`](easyai-server.md) "Models larger
  than memory", [`manual.md`](manual.md) 8.10, `spec.md`.

### 2026-11-14 — the voice assistant moves into easyai-server

- **`easyai::Assistant`** replaces the separate `easyai-assistant`
  program: one process, one unit, one INI. Transcription and speech use
  the server's own whisper and Kokoro in-process; the chat still goes
  through the OpenAI-shaped `/v1/chat/completions` (loopback by default,
  llama-server / OpenAI by `endpoint`), tools run in the assistant.
  `[ASSISTANT] enabled = on` starts it with the server; every key is a
  flag `--assistant-<key>`.
- **`/models` → Assistant** tab: state, Start / Stop / Restart, Enabled
  switch, mic / speaker / wake model / Kokoro voice dropdowns filled from
  the box, every `[ASSISTANT]` key with Save & apply (written into the
  INI with comments kept, applied live), Say / Ask test boxes, live log.
  API under `/models/api/assistant/*`; public `GET /v1/audio/voices`.
- **CLI**: `easyai-server --list-audio-devices`, `--list-voices`,
  `--assistant-options`, `--assistant-say "text"`.
- **Installer**: builds and runs the tests, gives the server unit the
  `audio` group, pins the SHA-256 of every default download, checks the Kokoro voice
  is the engine in use, and **purges the old binary and the stale units**
  (`/usr/bin/easyai-assistant`, `easyai-assistant.service`,
  `easyai-tts-kokoro.service`) on every run and `--upgrade`.
  Docs: `easyai-assistant.md`, `LINUX_SERVER.md` §2, §3, §12.

### 2026-10-16 — easyai-assistant + `/v1/audio/speech`

- **`easyai-assistant`**: a separate service that listens on the machine's
  own microphone, wakes on "hello Max" / "olá Max", records until a 1.5 s
  pause, transcribes through `/v1/audio/transcriptions`, answers through
  `/v1/chat/completions` with a short-answer system prompt (same language,
  thinking off, says when it uses a tool) and speaks each sentence as it
  arrives. ALSA on Linux, CoreAudio on macOS. `[ASSISTANT]` in the INI;
  the installer writes `easyai-assistant.service`. Doc: `easyai-assistant.md`.
  (Folded into easyai-server on 2026-11-14, see above.)
- **`POST /v1/audio/speech`** on easyai-server (OpenAI shape). Natural
  voice: **Kokoro-82M in C++** (`easyai::Kokoro`: onnxruntime and
  espeak-ng opened with `dlopen`, male `pm_alex` pt-BR / `am_michael`
  en, 24 kHz); piper / macOS `say` as child-process fallbacks (`[TTS]`);
  espeak-ng is never chosen automatically.
  `chat_template_kwargs.enable_thinking` is honoured per request.

### 2026-10-15 — llama.cpp chat-API port, pinned installer

- `/models` Local and Downloads tabs and the TUI manager now show
  **running** (in memory) and **default** (what `ai.gguf` points at for
  the next start) as separate marks, show symlink targets, and warn when
  the two differ after a Run or a Slink.

- Ported to llama.cpp `fd55cb98f` (chat parser takes a `common_chat_input`,
  the PEG arena travels as a value, the rendered prompt is parts with
  `str()`). The Linux installer now checks out that sha for llama.cpp and
  `0c7be69` for whisper.cpp instead of floating main; `--llama-ref latest`
  / `--whisper-ref latest` opt back into upstream main.

### 2026-10-15 — Voice transcription (whisper) + endpoint directory

- **`POST /v1/audio/transcriptions`** — OpenAI-shaped speech-to-text on a
  [whisper.cpp](https://github.com/ggml-org/whisper.cpp) model loaded next
  to the chat model (`[STT] model` / `--stt-model`). WAV in (multipart or
  raw `audio/wav`), `json` / `text` / `verbose_json` out. Own lock, so a
  transcription never waits behind a chat generation.
- **Mic chip in the chat** (bundle and minimal webui): click to record,
  click to stop; the browser converts to 16 kHz WAV, the server
  transcribes, the text lands in the prompt box for you to check. Needs
  `https://` or `localhost` — new `--tls-cert` / `--tls-key` serve TLS
  from the same binary.
- **`/models` → Local models → Voice transcription**: download from the
  whisper.cpp catalogue, Run / Run + slink / Slink / Delete, same flow
  as GGUFs.
- **`/models` → Status → Endpoints**: every route the server speaks
  (OpenAI, Ollama, Voice, MCP, Health, Web UI, Models API) as
  copy-ready URLs with auth posture — connect any other tool by
  pasting.
- Library: `easyai::Stt` + model-free `decode_wav` / `resample_linear`
  (`tests/test_stt.cpp`, ctest `stt`). Build: `EASYAI_WITH_WHISPER`
  (default ON) picks up `../whisper.cpp` and links the ggml already built.
- Recommended voice model `ggml-large-v3-turbo-q5_0` documented in
  `models/stt/README.md` (source, commit, SHA-256, license, data) and
  shipped in the repo via Git LFS (`git lfs pull` after a clone, or
  `scripts/fetch_stt_model.sh` to download instead); the installer copies
  it from the checkout and links `stt.bin`. The Kokoro voice model and
  its voices ship the same way in `models/tts/` (see its README). Enable with `--stt-model
  <file>` or `[STT] model = <file>`.
- **Model finder** in `/models` and `easyai-cli --llm-manager`: a search
  now shows every HuggingFace match (multi-word, any order), most
  downloaded first, fit informational — and fixes the bug where any query
  with a space returned nothing (query strings were not percent-decoded).

### 2026-05-27 — Unified library + `easyai::Session` (OpenAI-Python-SDK shape)

Single library now — `libeasyai` carries everything (Engine, Client,
every tool, the system-prompt composer, Session). The previous split
into `libeasyai` + `libeasyai-cli` is gone. Demos all link a single
target (`easyai`). Legacy aliases (`easyai::engine`, `easyai::cli`)
still resolve to it so existing CMakeLists keep working.

The new `easyai::Session` (in `easyai/session.hpp`) is the
recommended entry point — five fluent lines for "build an agent,
register a tool, chat", mirroring the OpenAI Python SDK call site:

```cpp
auto session = easyai::Session::remote("http://localhost:8080");
session.with_default_tools()
       .system_append("Speak in plain English.")
       .on_token([](const std::string & p){ std::fputs(p.c_str(), stdout); });
std::string err;
session.init(err);
session.chat("hello");
```

Pair with `easyai::Tool::builder(...).system_addendum("...")` to let a
custom tool ship its own system-prompt guardrails — Session
auto-concatenates them. Full reference in
[`LIB_GUIDE.md`](LIB_GUIDE.md); minimum demo in `services/library_demo.cpp`
(binary `easyai-library-demo`). `services/local.cpp` has been
migrated to Session as a reference for in-process agents; `cli.cpp`
and `server.cpp` follow in a later pass and continue to work via the
existing Engine/Client paths.

### 2026-05-26 — `python3` model-facing rename to `evaluate` (back-compat alias)

Final fix to a stubborn failure mode: models with a strong "Python
writes files / runs subprocesses / fetches URLs" training prior were
reaching for the `python3` tool to do exactly those system-side
things even when the system prompt, the tool description, and the
sandbox PermissionError all said *don't*. The lighter fixes (Shape-C
short triggers, write/edit policy block, runtime sandbox enforcement)
took the failure rate down but didn't kill it.

**The rename:** the **model-facing** tool name changed from
`python3` → `evaluate`. The runtime is still Python 3 (operators
still see `--no-python`, `[SERVER] allow_python`, the Python sandbox
preamble, etc.). The split is deliberate:

| Surface | Name |
|---|---|
| Tool name in `<tools>` / `tools/list` / what the model dispatches | `evaluate` |
| Tool short description | `"Evaluate Python 3 code for compute / algorithm prototyping. FORBIDDEN: filesystem, subprocess, network, ctypes. Stdlib compute only."` |
| Operator CLI flag | `--no-python` (unchanged) |
| Operator INI key | `[SERVER] allow_python` (unchanged) |

`canonical_tool_name("python3")` returns `"evaluate"` so resumed chat
sessions, external-tools manifest reservation lists, and any caller
that dispatches `python3` by name still work — the dispatcher routes
the legacy name to the new tool, no second schema shipped.

Reframing: model now sees an "evaluate" affordance with an explicit
**FORBIDDEN: filesystem, subprocess, network, ctypes** list, not a
"python3" affordance with a "don't write files" caveat. The first
non-generic word the model parses on the bullet line is "evaluate" —
no "python = open(f, 'w')" training prior to override.

### 2026-05-26 — Shape-C tools wire shape, `evaluate` read-only, `fs.ops` 50/20

Five linked changes refactor how tools reach the model:

* **Shape-C wire shape.** Per-turn `<tools>` blocks now ship
  `name + short_description + schema` (~2 000 tokens saved per
  session on a typical catalogue). Full multi-line manual stays
  in libeasyai and is returned by `tool_lookup(name="<x>")` on
  demand. `Tool::short_description` + `wire_description()` are
  new; tools without an explicit short trigger fall back to the
  first 120 chars of `description`.

* **`tool_lookup` gains a MANUAL view.** No-arg call returns the
  INDEX (numbered `name: short trigger` list); `name="<substr>"`
  returns the FULL description for every match. The model uses
  the index to scan and drills in only when it needs the manual.

* **`evaluate` (formerly `python3`) is now read-only on disk.**
  `kPythonSandboxPreamble` rejects any write-mode `open()` (mode
  `'w'/'a'/'x'/'+'` or `os.open` with
  `O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND`) regardless of path.
  Read-only opens inside the sandbox still work. `PermissionError`
  points the model at the filesystem write tool registered this
  session. Defense-in-depth — adversarial bypasses (`ctypes`,
  `subprocess`, `_io.FileIO`, closure-cell introspection) are
  documented residuals.

* **`fs(action="ops")` batch caps raised to 50 ops / 20 files.**
  One call can land up to 50 file operations across up to 20
  distinct files. Same-path edits auto-reorder bottom-up so every
  `start_line` refers to the file's ORIGINAL line numbers — no
  manual offset math. Report header names the touched files;
  successful `read` ops in a batch clip at 2 KiB; failed ops show
  the full diagnostic so the model can self-correct without
  re-running.

* **`fs(action="ops")` batch lives on the unified `fs` surface.**
  Default `ToolMode` stays `Split` (one focused tool per action —
  small models drive it more reliably). To pick up the batch, run
  with `--tools-mode unified` (or `--tools-mode both`).

Plus: MCP server adds an `initialize.instructions` field carrying
the closed-set rule
plus the same write/edit policy; memory vocabulary block moved to
the preamble tail and cached by `(mtime, file count)` so prompt-
eval KV stays warm across memory writes.

Security audit: see [SECURITY_AUDIT.md §23 (eighth pass)](SECURITY_AUDIT.md#23-eighth-pass--2026-05-26-shape-c-tools-refactor).
One MEDIUM finding (`tools_block` rendered untrusted fields verbatim
— fixed by `sanitize_for_prompt`), two LOW residuals documented.

### 2026-05-17 — MTP speculative decoding (`--spec-type draft-mtp`) + installer `--mtp`

llama.cpp's Multi-Token Prediction merged upstream on 2026-05-16; we
bumped our vendored llama.cpp checkout to `39cf5d619` (same-day HEAD,
all 262 commits since the previous pin) and wired the MTP path
through the three layers in one go.

**Library API** ([include/easyai/engine.hpp](include/easyai/engine.hpp)):
```cpp
engine.spec_type("draft-mtp")      // or: none (default), draft-simple,
                                    //     draft-eagle3, ngram-simple,
                                    //     ngram-map-k, ngram-map-k4v,
                                    //     ngram-mod, ngram-cache
       .spec_draft_n_max(6);        // max draft tokens per step
```
Unknown strings land in `Engine::last_error()` and leave speculation
off (no silent default switch).

**Server CLI**:
```bash
easyai-server -m /path/to/mtp-model.gguf \
  --spec-type draft-mtp --spec-draft-n-max 6
```
INI keys: `[ENGINE] spec_type` and `[ENGINE] spec_draft_n_max`.

**Installer shortcut**:
```bash
./install_easyai_server.sh --mtp                # n_max=6 (default)
./install_easyai_server.sh --mtp --mtp-n-max 8  # override
```
The installer bakes the two flags into the systemd `ExecStart` so the
service inherits MTP without `systemctl edit`.

**Caveat**: MTP needs a model TRAINED with MTP heads (DeepSeek V3,
MimoVL, and similar). Plain models will refuse to load with
`--spec-type draft-mtp`. The installer's `--mtp` flag is the operator
saying "I know what I'm doing"; there's no validation.

Classic standalone-draft-model speculative decoding (the
`--draft-model PATH` path) is not yet wired — only MTP, which doesn't
need a separate model file. The old installer compat lines for
`--draft-model` / `--draft-max` / `--draft-min` still warn and skip.

### 2026-05-16 — Memory vocabulary auto-injection + shared `easyai::preamble::build()`

Every binary that loads `--memory <dir>` now auto-injects a compact
keyword-vocabulary block into the system prompt so the model knows
what it has tagged without having to call `keywords_knowledge`
first. The block looks like:

```
# MEMORY VOCABULARY (the keywords your private memory currently
has tagged — the FIRST place to look for anything you might
already know)
12 entries (most-common first; call search_knowledge(
keywords=["<name>", ...]) to recall):
easyai(8) claude(5) bitnet(3) build(3) iteration(2) …
```

Sorted count desc / name asc, capped at top 40. Empty store →
block omitted, no wasted tokens.

| Binary | When the vocab is computed |
| --- | --- |
| `easyai-server` | Every request (fresh disk scan, ~10-50ms — rounding error vs. inference). New saves visible on the next request. |
| `easyai-local`  | Once at startup, appended to the system prompt. New saves visible after restart. |
| `easyai-cli`    | Once when building the system prefix sent to the remote server. |

The AUTHORITATIVE preamble used to live as a `build_authoritative_
preamble` inside `services/server.cpp` with parallel partial
copies in `local.cpp` and nothing in `cli.cpp`. That drift is gone:
the builder is now public in libeasyai —

```cpp
// include/easyai/preamble.hpp
namespace easyai::preamble {
    struct Options {
        bool        inject_datetime  = true;
        std::string knowledge_cutoff = "2024-10";
        std::string memory_root;        // empty → vocab block omitted
    };
    std::string build(const Options & opt);
}
```

— and all three binaries call it. Change the renderer once, every
binary updates. Third-party hosts of libeasyai get the same
behaviour out of the box.

See `RAG.md` §5 "Automatic vocabulary injection" and `design.md`
§5c for the full design.

### 2026-05-15 — `split` is the new tools-mode default

Same-day follow-up to the morning's `--tools-mode` landing: **`split`
is now the out-of-the-box default**, not `unified`.

Reason: smaller / quantised tool-callers (Llama 3 8B, Qwen 2.5 7B,
Phi-3.5, GPT-OSS-20B) dispatch much more reliably against flat
one-verb-per-tool schemas than against a `fs(action="...")`
discriminated-union dispatcher.  Large models handle either shape
fine.  The split surface costs ~15-20% extra system-prompt tokens for
a 30-50% reduction in retry / "unknown action" hops in practice —
worth it for everyone, surprising for nobody.

| Surface | Registered out of the box | Old behaviour | New default |
| --- | --- | --- | --- |
| Multi-action families | `fs`, `web` | 2 dispatchers + 7 knowledge tools | `read_file`, `write_file`, `append_file`, `edit_file`, `list_file`, `glob_file`, `grep_file`, `check_path_file`, `cwd_file`, `sandbox_path_file`, `search_web`, `fetch_web`, `knowledge_save`, `knowledge_append`, `search_knowledge`, `knowledge_load`, `knowledge_list`, `knowledge_delete`, `keywords_knowledge` — 19 focused tools |

```bash
# new default (no flag)
easyai-cli --url http://ai.local:8080 --sandbox ~/proj

# opt back in to the legacy dispatcher (3 tools instead of 19)
easyai-cli --tools-mode unified --url ai.local:8080 --sandbox ~/proj

# best of both worlds — costs more tokens, lets the model pick
easyai-cli --tools-mode both --url ai.local:8080 --sandbox ~/proj
```

Library callers: `Toolbelt::tool_mode_` now defaults to
`ToolMode::Split`; pass `ToolMode::Unified` explicitly if your prompt
relies on the legacy tool names.

INI: `[cli] tools_mode = unified|split|both` (default `split`).

### 2026-05-15 — `--tools-mode` lets small models work with one-verb-per-tool

`fs` and `web` ship as **unified dispatchers** with an
`action` parameter (e.g. `fs(action="read", ...)`).  That shape keeps
the system prompt small and lets a large model batch many actions, but
**smaller / quantised tool-callers** (Llama 3 8B, Qwen 2.5 7B, Phi-3.5,
GPT-OSS-20B) gravitate toward one-purpose tools — `read_file`, `edit_file`,
etc. — because the verb IS the tool name and the parameter schema is
flat.

Three modes, selected by the new flag (defaults flipped to `split` in
the same-day follow-up entry above):

```
easyai-cli --tools-mode unified     # legacy: one dispatcher per family
easyai-cli --tools-mode split       # one focused tool per action
easyai-cli --tools-mode both        # register both surfaces side-by-side
```

| Mode | Tools registered (with `--sandbox` + `--memory`) |
| --- | --- |
| `unified` | `fs`, `web` — 2 dispatchers + 7 `knowledge_*` tools |
| `split` (new default) | `read_file`, `write_file`, `append_file`, `edit_file`, `list_file`, `glob_file`, `grep_file`, `check_path_file`, `cwd_file`, `sandbox_path_file`, `search_web`, `fetch_web`, `knowledge_save`, `knowledge_append`, `search_knowledge`, `knowledge_load`, `knowledge_list`, `knowledge_delete`, `keywords_knowledge` — 19 focused tools |
| `both` | unified + split, same handlers under both names |

Same handlers under the hood — behaviour is identical to the unified
surface; only the registration shape changes.  Library API:

```cpp
easyai::cli::Toolbelt()
    .sandbox("/srv/data")
    .tool_mode(easyai::cli::ToolMode::Split)   // or Both, or Unified
    .apply(client);
```

INI: `[cli] tools_mode = unified|split|both`.

### 2026-05-13 — `easyai-cli` session resume flips back to opt-in

Reverts the 2026-05-12 default flip: loading the existing
`.easyai_session` is **opt-in again** via `--continue`.  Without the
flag, any file in cwd is ignored and overwritten on the first turn
— matching the behaviour shipped originally on 2026-05-12 morning
before the auto-on flip.

Why: the auto-on default surprised operators who opened a project
directory expecting a fresh agent and instead picked up history
from a previous experiment.  An explicit opt-in matches the rest
of the cli's surface (nothing else implicitly carries state across
invocations) and removes the silent action-at-a-distance.

| | Previous (2026-05-12 → 2026-05-13) | Now |
| --- | --- | --- |
| Resume on launch | default ON | opt-in via `--continue` |
| Start fresh | opt-in via `--no-continue` | **default** |
| `--compress` without `--continue` | no-op (warning) | no-op (warning) |

Saving is unchanged: every turn (and every tool round-trip) still
rewrites `.easyai_session` atomically.  `--no-continue` stays as the
explicit form of the default — useful for scripts overriding an
operator's `[cli] auto_continue = on` INI line.

Default for `[cli] auto_continue` flips to `false`.  Operators who
prefer the auto-on behaviour can opt in once via INI:

```ini
[cli]
auto_continue = true
```

Full doc: [`easyai-cli.md`](easyai-cli.md) §10.

### 2026-05-13 — Installer: cap `easyai-server` restart attempts at 2

The systemd unit now carries `StartLimitBurst=2` +
`StartLimitIntervalSec=60` in `[Unit]`, so the service attempts to
start at most **twice** in any 60-second window before giving up and
leaving the unit in the `failed` state.

Before, `Restart=on-failure` + `RestartSec=10` with no burst cap
would retry indefinitely — a missing model file, a bad CLI flag, or
a GPU that wasn't exposed to the container produced an infinite
restart loop that filled journald and never surfaced the real
problem.

Now:

| State | Behaviour |
| --- | --- |
| Initial start fails | Wait `RestartSec=10`, retry once |
| Retry also fails | Unit enters `failed` state; no further attempts |
| Long-running service fails after running > 60 s | Burst counter has reset → still gets one retry (not penalised for late failures) |

Recovery: `journalctl -u easyai-server` to inspect the two failed
attempts, fix the root cause, then
`sudo systemctl reset-failed easyai-server`
+ `sudo systemctl start easyai-server`.

Existing installs: re-run `install_easyai_server.sh --force` (or
`--upgrade`) to refresh the unit file.  `Restart=on-failure` and
`RestartSec=10` are unchanged.

### 2026-05-13 — Installer: ship only `system.txt_template`; default install uses the binary's built-in prompt

`scripts/install_easyai_server.sh` no longer drops an active
`/etc/easyai/system.txt` on first install.  Out-of-the-box, only the
template `/etc/easyai/system.txt_template` ships (the canonical
"factory" copy of the Deep persona, refreshed on every `--upgrade`),
and `SERVER.system_file` is left commented out in `easyai.ini` — so
the server uses the binary's built-in prompt, which is **already
gated on actually-registered tools**: it never advertises `fs` /
`bash` if those are off in the INI.

The template file was also renamed `system.txt_modelo` →
`system.txt_template` (English-only convention).

| State | Before (≤ 2026-05-12) | Now (2026-05-13+) |
| --- | --- | --- |
| Template file at `/etc/easyai/` | `system.txt_modelo` (Portuguese) | `system.txt_template` |
| Active `/etc/easyai/system.txt` on first install | dropped (Deep persona) | **NOT installed** |
| `--force` rewrites `system.txt` | yes | no (file isn't there) |
| `SERVER.system_file` in `easyai.ini` | commented out | commented out (unchanged) |
| Out-of-the-box prompt | active `system.txt` (same Deep body) | binary's built-in, tool-gated |

To activate a custom persona — same one-liner as before:

```bash
sudo cp /etc/easyai/system.txt_template /etc/easyai/system.txt
sudoedit /etc/easyai/system.txt              # tweak as needed
sudoedit /etc/easyai/easyai.ini              # uncomment SERVER.system_file
sudo systemctl restart easyai-server
```

Existing installs are unaffected: the installer still **preserves**
any existing `/etc/easyai/system.txt` across `--upgrade` and `--force`
runs (it just no longer creates one when it doesn't exist).

Full doc: [`LINUX_SERVER.md`](LINUX_SERVER.md) §6
("`/etc/easyai/system.txt` (operator-supplied) + `system.txt_template`")
and §12 ("Upgrading").

### 2026-05-12 — Installer: `ttm.pages_limit` updated in place on re-run

`scripts/install_easyai_server.sh` used to print
`ttm.pages_limit already present; skipping` when `/etc/default/grub`
already had a `ttm.pages_limit=N` token — even if N differed from
the value the operator just passed via `--gtt`.  Result: re-running
the installer with a new GTT size was silently a no-op on the
GRUB side, and the next reboot kept the stale page count.

The patch now compares the existing token's page count against the
target, rewrites it in place when they differ (via `sed -i`), and
runs `update-grub` so the change lands in `/boot/grub/grub.cfg`.
The reboot reminder also points at `/proc/cmdline` so operators
can verify the new value boots cleanly.

No flag change.  Operators who pass the same `--gtt` value on every
run see the same idempotent "already present; skipping" message.

### 2026-05-12 — AI Box logo: softer two-layer aura

Tuned the aura halo on the AI Box mark so it reads as a quiet
emission instead of a neon outline.  The earlier tuning was
described internally as "loud"; this pass cuts both stacked
Gaussian blurs to subtler values:

| Layer | Before (07c2347) | Now (cc92d51) |
| --- | --- | --- |
| Outer halo `stdDeviation` | 14 | **10** |
| Outer halo `flood-opacity` | 0.5 | **0.3** |
| Inner halo `stdDeviation` | 4  | **3**  |
| Inner halo `flood-opacity` | 1.0 | **0.6** |

Gradient, mark geometry, viewBox headroom and filter cyan flood
(`#00bcd4`) all unchanged.  Both `webui/AI-brain.svg` (the
canonical SVG source) and the inline `constexpr kBrandSvg` in
[`services/server.cpp`](services/server.cpp) updated in lockstep,
so the favicon route serves the same softened version every
embedder sees.

### 2026-05-12 — `easyai-cli` session: per-tool checkpoint survives force-exit

The previous save points covered every interruption mode **except
force-exit** — triple rapid Ctrl-C triggers the force-exit handler
(`_exit(130)`), which bypasses `atexit` and the post-`chat()`
save in `run_one()`.  Operators reported that a long agentic turn
that got force-exited left no `.easyai_session` on disk.

Fix: layer an additional save into the `on_tool` callback so
`.easyai_session` is rewritten **after every tool round-trip** in a
turn, not just at the end of the turn.  Only the in-flight partial
reply since the last completed tool is lost; everything earlier
(file edits, bash output, plan steps, RAG queries) is on disk and
re-loadable.

Wiring: `easyai::ui::Streaming::notify_tool(call, result)` is now a
public forwarder for the private on_tool UI handler, so external
embedders can compose extra behaviour onto the `on_tool` slot
(checkpoint to disk, telemetry, audit log) without losing the
streaming output (tool indicators, dim styling, plan rendering).
The cli's binary uses it as:

```cpp
cli.on_tool([&](const ToolCall & c, const ToolResult & r) {
    streaming.notify_tool(c, r);   // canonical UI
    save_session(cli, &err);       // disk checkpoint
});
```

Pattern is documented inline in
[`include/easyai/ui.hpp`](include/easyai/ui.hpp) above the
`notify_tool` declaration.  No flag / INI change.

### 2026-05-12 — Session resume default-ON + every session knob now in `[cli]` INI

Iteration on yesterday's session-persistence feature: loading the
existing `.easyai_session` is now the **default** (you don't need
`--continue` to pick up where you left off).  The semantics flip:

| | Previous (2026-05-12 morning) | Now |
| --- | --- | --- |
| Resume on launch | opt-in via `--continue` | **default ON** |
| Start fresh | default | opt-in via `--no-continue` |
| `--compress` without `--continue` | hard error | warning (no-op when combined with `--no-continue`) |

The cli also now exposes every session-related knob plus the raw-log
knobs through `[cli]` in `/etc/easyai/easyai-cli.ini`:

```ini
[cli]
auto_continue = true       # default; load .easyai_session if present
auto_compress = false      # default; recap on every load when on
log_file      =            # default empty; path enables --log-file equivalent
auto_log      = false      # default; when true, restores the library's legacy /tmp auto-log
show_bash     = true       # default; mirror bash subprocess output to the operator terminal
show_python   = true       # default; same for python3
```

CLI flag precedence is unchanged: explicit flag > INI > hardcoded
default.  All `--continue` / `--no-continue` / `--compress` /
`--log-file` flags continue to work and override the INI for that
invocation.

`--continue` is kept as a no-op alias for backward compat (useful in
scripts that want to force resume even when an operator's INI flipped
`auto_continue` off).

Full doc: [`easyai-cli.md`](easyai-cli.md) §10.

### 2026-05-12 — easyai-cli session persistence + raw log default OFF

Every `easyai-cli` invocation now writes a `.easyai_session` file in
the current working directory after each chat turn (atomic tempfile
+ rename, mode 0600).  Three control points:

| Surface | What it does |
| --- | --- |
| (no flag) | Start fresh, overwrite on first turn, save every turn |
| `--continue` | Resume the `.easyai_session` in cwd; warn + start fresh if none |
| `--continue --compress` | Resume + ask the model for one lossless recap; replace history with the recap before the first prompt |
| `/compress` (REPL) | Same recap flow, fired mid-session |

The file is the raw OpenAI-shape message array (greppable, diffable,
re-loadable).  Two new methods on the public `Client` API
(`dump_history()` / `load_history()`) make the same persistence
available to library embedders.

**Raw log default flipped to OFF.**  Prior versions created
`/tmp/easyai-cli-remote-<pid>-<epoch>.log` whenever `--verbose` was
set, AND the library opened a separate `/tmp/easyai-client-<pid>-<epoch>.log`
on every Client construction.  Both are now opt-in:

* The binary's transaction log opens **only** when `--log-file PATH`
  is given (mode 0600 at PATH).  `--verbose` is now stderr-only.
* The library's auto-log is suppressed by setting
  `EASYAI_NO_AUTO_LOG=1` in the cli binary's `main()` before the
  Client is constructed.  Operator override
  (`EASYAI_NO_AUTO_LOG=0` in the env) still wins.

Net: a default invocation leaves nothing in `/tmp`.  See
[`easyai-cli.md`](easyai-cli.md) §9 and §10 for full docs.

### 2026-05-11 — fs(action="edit") seam-line corruption fix (HIGH, post-publish correction)

A user-reported bug: `fs(action="edit")` was silently corrupting
files when the model passed `content` without a trailing `\n`.
The last byte of `content` got glued onto the first preserved line
after the edit range — turning `int b = 22;\n    return a + b;`
into `int b = 22;    return a + b;`.  When the deleted range
happened to contain the only `}` between two function bodies,
this silently swallowed the brace and the file failed to compile
with "function definition is not allowed here" + "expected '}'"
on the next build.

Root cause: the tool description said "include a trailing `\n`
yourself" but the model consistently forgot.  Fix:
`make_fs_edit_handler` now auto-inserts a `\n` separator on each
side of `content` if and only if one is needed to keep the seam
lines apart.  Both guards no-op when `content` is already
correctly terminated (or empty for a pure delete), so the change
is invisible to model calls that were already doing the right
thing.

Tool description updated to drop the "include trailing `\n`"
advice — line semantics are now preserved automatically.

Verified against a 9-case smoke matrix (middle-replace with/without
trailing newline, multi-line content lacking newline, pure delete,
pure insert, append-at-EOF on files with and without trailing
newline, replace-last-line on a file without trailing newline,
whole-file replacement) — all nine pass.

Documented as §22.8 (post-publish correction) in
[`SECURITY_AUDIT.md`](SECURITY_AUDIT.md); §22.4's "no findings"
claim for the fs.edit/append/ops batch surface has been amended
with a forward-pointer to §22.8.  No CLI / INI / library API
changes; rebuild to pick up the fix.

### 2026-05-11 — Security audit 7th pass (1 HIGH, 1 MEDIUM, 1 LOW; no public-interface change)

Re-applied the standing audit on the ~5,000 LoC added since the 6th
pass (2026-05-08). Three findings, all closed in this commit:

* **HIGH — `run_capped_subprocess` banner sanitization.** The
  `[bash] $ …` / `[python3] $ …` opening banner used to print the
  model-supplied command/code through `fprintf` verbatim, so a
  snippet that embedded an ANSI/OSC sequence could repaint the
  operator's terminal (window title, screen wipe, OSC 52
  clipboard write) one line before any child output arrived. The
  live mirror channel was already hardened in §20.1; the banner
  is now sanitized the same way (CR/LF/TAB pass; ESC rendered as
  visible `^[` marker; other C0/DEL dropped). For `python3` the
  banner now shows the *user's code* only — the 25-line sandbox
  preamble was previously included, cluttering every transcript.
* **MEDIUM — python3 sandbox preamble closure tightening.** The
  preamble that wraps `open()` to pin disk access to the sandbox
  used to leave `_e_open_orig`, `_e_chk`, and `_e_root` at module
  scope, so user code could trivially call the raw `_e_open_orig`
  by name and bypass the check — the comment claimed "closure cell"
  protection that the implementation didn't actually provide.
  Restructured into an `_e_make_wrappers` factory whose function-
  local names become real lexical closure cells; the wrappers
  still work, but the originals are no longer reachable from
  module scope. (Adversarial bypass via `ctypes` / `subprocess` /
  `_io.FileIO` is unchanged and still documented as out-of-scope.)
* **LOW — installer INI-shape validation widened.** §20.4 / §21.4
  already validated `--temperature`, `--top-p`, `--frequency-penalty`, `--ctx-size` etc.
  via `require_numeric` to defeat heredoc injection. Today
  extended the integer roster (`--service-port`, `--threads`,
  `--threads-batch`, `--ngl`) and added a new `require_no_injection`
  helper that rejects `\n` / `\r` / `=` / `[` / `]` in the
  non-numeric knobs (`--service-host`, `--alias`, `--webui-title`,
  `--cache-type-k`, `--cache-type-v`). Same operator-typo /
  hostile-CI threat model as §20.4.

Full narrative in [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) §22.
Rebuild to pick up the fixes — no INI, CLI, or library API changes.

### 2026-05-10 — CLI "thinking" label: static dark gray, no shimmer sweep

The CLI's prompt-eval indicator no longer animates. While the server
is ingesting the prompt the spinner shows a steady `thinking[ N%]`
in 256-colour grayscale 244 (mid-gray, RGB 128/128/128) — bright
enough to read on a dark terminal, dim enough to clearly signal "in
progress, not the model's output." Replaces the 10 Hz spotlight
sweep that landed in `d7e7202`. Drops the dual-cadence heartbeat —
the heartbeat now runs at one cadence (250 ms) and skips its
repaint entirely while the thinking label is up; only
`set_thinking_pct()` (driven by the server's `easyai.prompt_progress`
SSE event) triggers a redraw when the % suffix changes.

### 2026-05-09 — `python3` tool result rendered with the executed snippet

The tool result returned by `python3` now opens with a fenced
```python ...``` block carrying the snippet that just ran, followed
by a `[python3 executed]` notification line, then the exit code and
captured output. Chat UIs that render markdown (the embedded webui,
typical clients) display the code with syntax highlighting, so an
operator skimming the conversation transcript can see what executed
without having to expand the raw tool-call JSON.

The model's `code` argument is what gets rendered — the
`kPythonSandboxPreamble` (the disk-restriction monkey-patch) is
deliberately stripped from the displayed source so the transcript
isn't cluttered with the same 25 lines on every call.

Result shape:

```
```python
<the snippet>
```
[python3 executed]
exit=0
<captured stdout+stderr>
```

Spawn-side errors (pipe / fork failure — the interpreter never
ran) still surface unwrapped, so the error message stays the
actual cause and isn't dressed up with a misleading "executed"
notice.

### 2026-05-09 — METRICS line: always on, default every 5 minutes

The periodic METRICS log line in `easyai-server` is now emitted
**unconditionally** — no longer gated on `--verbose`. Operators
need the CPU / mem / GPU / TCP-state / TIME_WAIT-pressure telemetry
in journalctl whether or not they're chasing a debug session.

* `metrics_interval` default raised from `1` second to `300`
  seconds (5 minutes). Low-overhead enough to leave on permanently
  in production; bump **down** (60, 30, 5) when actively
  troubleshooting.
* The systemd installer's `easyai.ini` template was bumped from
  `metrics_interval = 60` to `metrics_interval = 300` to match.
* `--verbose` no longer claims the METRICS line in its description
  or banner — only the request-level `→` / `←` lines remain
  verbose-only.

Existing operators who pinned `[SERVER] metrics_interval` in their
INI keep their value; only the unspecified default shifts.

### 2026-05-09 — `python3` is default-on with a sandboxed disk surface

Promoting `python3` from explicit-opt-in (--allow-python) to
auto-on whenever the operator has signalled "the model can touch
files" — same gate as `fs`: --sandbox set OR --allow-bash on. The
embedded webui inherits this for free since the systemd unit ships
with --sandbox /var/lib/easyai/workspace.

* **`--allow-python` removed; `--no-python` is the new opt-out.**
  Mirrors `--no-web` / `--no-datetime`: the tool defaults on and
  operators who don't want it pass the `--no-*` flag (or set
  `[SERVER] allow_python = off` in the INI).
* **Disk access auto-restricted to the sandbox root.** Every
  snippet is auto-prefixed with a short Python preamble that
  monkey-patches `builtins.open`, `io.open`, and `os.open` to
  reject any path resolving outside the cwd Python was chdir'd
  into. `open("/etc/passwd")` raises `PermissionError`;
  `pathlib.Path("/etc/hostname").read_text()` raises through
  `pathlib`'s internal `open()` call.
* **Description rewritten to forbid disk use.** "USE FOR: testing,
  calculation, data processing, networking, information gathering.
  NEVER USE FOR DISK — every disk operation has a fs(action=...)
  equivalent." The preamble is defense-in-depth; the description
  is the primary contract.
* **Defense-in-depth, not a real sandbox.** The model can still
  escape via `import ctypes; ctypes.CDLL("libc.so.6").open(...)`,
  `subprocess.run(["cat", "/etc/passwd"])`, or `os.system(...)` —
  the protection is against accident, not adversarial intent. Same
  threat model as `bash`: explicit operator opt-in, not a real
  sandbox.

### 2026-05-09 — `python3` tool: isolated Python 3 snippet runner

A second shell-class executor alongside `bash`, gated by its own
`--allow-python` flag (off by default — same threat model as bash).
The model gets one extra tool when enabled:

* `python3(code, timeout_sec?)` — runs the snippet via
  `python3 -I -S -E -c <code>`. Isolated mode: no `PYTHON*` env vars,
  no `site.py` / no .pth files / no site-packages, no cwd on
  `sys.path`. The standard library is available; `import requests`
  fails with `ModuleNotFoundError`, by design — predictable behaviour
  regardless of host Python configuration.
* Same hardening as `bash`: cwd pinned to `--sandbox`, fds 3+ closed
  before exec, SIGTERM/SIGKILL deadline, 50 KB / 2000-line
  stdout+stderr cap, optional operator-facing live mirror via
  `--no-show-python` to opt out (default ON when `--allow-python`
  is on).
* Internally, `bash` and `python3` now share one `run_capped_subprocess`
  helper — the fork/fd-close/chdir/drain/wait machinery only lives in
  one place.

When to reach for `python3` vs `bash`: data manipulation (JSON, regex,
Decimal math, statistics, date arithmetic) is one Python snippet; shell
pipelines / build runners / git / package managers stay in `bash`.

`--allow-python` flag is wired through every binary (`easyai-cli`,
`easyai-local`, `easyai-server`, `easyai-mcp-server`) plus the INI
`[SERVER] allow_python` key. `EASYAI-*.tools` manifests cannot shadow
the new `python3` reserved name.

### 2026-05-09 — One tool per concept: unified `web`, unified `fs`, RAG `--split-rag` removed

A consolidation pass on the built-in tool surface. Three loose
collections (web, filesystem, rag) collapsed to one tool each, all
shaped the same way — single `Tool` with an `action` parameter and a
flat schema (every parameter optional except `action`). Pattern
mirrors the rag dispatcher introduced 2026-05-04.

* **`web` tool** — `web(action="search"|"fetch")`. Replaces the
  separate `search_web`, `fetch_web`, and `web_google` tools. Search
  takes an `engine` parameter (`"auto"` default — cascades through
  google → brave → ddg-lite → bing → ddg, returning the first that
  succeeds; explicit picks: `"google"` opt-in via `--use-google` plus
  the GOOGLE_API_KEY / GOOGLE_CSE_ID env vars, `"brave"` keyless HTML
  scrape with the best understanding of niche named entities,
  `"ddg-lite"` keyless no-JS DDG endpoint with a Netscape UA (page 1
  only — bypasses the anti-bot wall the modern DDG endpoint applies),
  `"bing"` keyless RSS feed, `"ddg"` keyless HTML scrape but
  increasingly blocked from server IPs). Both actions take `page` for
  pagination; `fetch` takes `start` + `limit` for byte-window control.
* **`fs` tool** — `fs(action="read"|"write"|"list"|"glob"|"grep"|"check_path"|"cwd"|"sandbox")`.
  Replaces seven separate factories plus `get_current_dir` and
  `get_sandbox_path`. `--allow-fs` now registers one tool, not seven.
* **`--split-rag` removed.** The legacy seven `rag_*` tools and the
  `--split-rag` flag are gone everywhere — CLI, INI, examples, all
  four binaries. The single `rag(action=...)` dispatcher (default
  since 2026-05-04) is the only RAG layout. On-disk format unchanged.
* **Public-API breakage.** Anyone consuming `libeasyai` directly: the
  individual `easyai::tools::search_web()` / `fetch_web()` /
  `web_google()` / `fs_read_file()` / `fs_write_file()` / `fs_list_dir()`
  / `glob_file()` / `grep_file()` / `check_path_file()` / `get_current_dir()`
  / `get_sandbox_path()` factories are removed. Switch to
  `easyai::tools::web(google_enabled)`,
  `easyai::tools::fs(root)`, and
  `easyai::tools::knowledge_split_tools(root)`.
* **Why.** Three matching surfaces with the same shape make the
  catalogue smaller (one entry per capability instead of nine), tool
  prose can use one consolidated description style across all three,
  and the model reasons about each capability as ONE thing with sub-
  actions. The flat-schema-with-runtime-validation choice is the
  same one the unified rag tool already validated against weak /
  1-bit-quant tool callers.

### 2026-05-08 — Server observability + connection-pool fix + prompt cleanup

Driven by a real production failure: an agentic session hung mid-stream,
the cli retried six times, and we had no visibility into what the
TCP stack was doing on the server. Fixes landed across the cli's
HTTP transport, the server's verbose logging, the system prompts,
and the build.

* **Cli keep-alive bug fixed (the actual root cause).**
  `stream_chat()` / `simple_get()` / `simple_post()` were each
  constructing a fresh `httplib::Client` per call. The Client's
  TCP socket dropped at function end, so `set_keep_alive(true)` had
  nothing to keep alive — every agentic hop opened a new connection.
  An N-tool-call session piled up N sockets in `TIME_WAIT`,
  eventually exhausting the client's ephemeral port range or
  per-process fd ceiling. **Hoisted a single persistent `httplib::Client`
  onto the `Impl` struct; all three call sites now reuse it.** ONE
  TCP connection per session instead of N. Cancellation and
  server-restart paths are preserved (cpp-httplib reconnects
  internally on dead-socket errors).
* **Server: HTTP-level `→` / `←` log per request (verbose mode).**
  `set_pre_routing_handler` + `set_logger` emit arrival and
  completion lines with method/path/peer/body size, status,
  duration, response bytes (or `streamed` for SSE), and running
  totals (req / err / tools / in_flight / bytes_in / bytes_out).
* **Server: periodic `METRICS` line with TCP state breakdown.**
  Background ticker every `metrics_interval` seconds
  (`--metrics-interval N` or `[SERVER] metrics_interval` to tune,
  `0` disables — **default raised to 300 / always-on as of
  2026-05-09**, see entry above) emits one
  line with: CPU% + iowait%, load 1/5/15, process RSS + peak,
  system memory total/used/%, AMD GTT used/total/% (Linux + AMD
  only), in-flight requests, cumulative requests / errors / bytes,
  fd usage vs RLIMIT_NOFILE, AND an explicit TCP state breakdown
  (ESTABLISHED / TIME_WAIT / CLOSE_WAIT / FIN_WAIT / LISTEN)
  parsed from `/proc/net/tcp{,6}` with
  `TIME_WAIT N/M ephemeral ports (X.X% [elevated|HIGH|CRITICAL])`
  so socket exhaustion shows up in `journalctl` long before
  connections start failing. Linux-only for the deep metrics;
  macOS prints `n/a` and the server runs fine — easyai-server's
  deploy target is Linux.
* **Tool dispatch timing in every visible log.** Engine wraps
  `tool->handler()` with `steady_clock` and writes `duration_ms`
  into `ToolResult`. CLI shows `🔧 search_web (412ms)({"query":...})`
  and the webui's reasoning panel shows the same. The
  `easyai.tool_result` SSE event also gains a `duration_ms` field
  so future external SSE consumers can render their own timing UI.
* **`allow_fs = off` in the INI is now honoured.** The server read
  the flag but never propagated it to the toolbelt — a non-empty
  `[SERVER] sandbox` re-enabled `*_file` regardless. Default install
  ships `allow_fs = off` + `sandbox = /var/lib/easyai/workspace`,
  which hit exactly this. Now `allow_fs` and `allow_bash` are
  honoured independently of `sandbox`. **Behaviour change:**
  `--sandbox /foo` alone NO LONGER implies `--allow-fs`; pass
  `--allow-fs` explicitly to register *_file.
* **Built-in system prompt is tool-aware.** The hardcoded prompt
  used to list `*_file` / `bash` / `plan` / host-metric tools by name
  whether or not they were registered. Models hallucinated calls to
  unregistered tools (especially `bash` after the `allow_fs` fix
  above). The `Tool notes:` section is now built dynamically:
  each bullet is gated on the same flag that controls registration,
  and the entries for tools the server NEVER registers (`plan`,
  host metrics) are removed entirely. Same fix in
  easyai-local's built-in prompt.
* **RAG tool descriptions spell out "model-only store".** Added a
  `PRIVATE — MODEL-ONLY STORE` paragraph to `knowledge_save` /
  `knowledge_append`, telling the model that the user has no UI /
  command / API to read what's saved there. Forbids `"check the
  knowledge for the code"` / `"I saved it to memory"` answers and
  tells the model to `knowledge_load` and put the body inline when
  the user asks for stored content.
* **Stay-in-scope replaces "PROTOTYPE FIRST".** The old 1./2./3.
  ritual ("build → verify → ASK which next step") was making the
  agent stop after step 1 and ask, even when the user wanted the
  simplest end-to-end thing. Collapsed to a single
  `## Stay strictly in scope` paragraph that keeps the no-extras /
  no-defensive-scaffolding / no-while-I'm-at-it-cleanups specifics
  and drops the build-then-ask dance. Updated everywhere the
  wording lived: server.cpp built-in prompt, local.cpp built-in
  prompt, cli.cpp [guidance] block, installer's
  `/etc/easyai/system.txt` template.
* **Installer GTT default 28 → 29 GiB.** `gtt_gb=29` in
  `scripts/install_easyai_server.sh`. Matches `ttm.pages_limit=7602176`.
  Leaves headroom for a Q5_K_M / MXFP4_MOE 30B MoE plus a 32k KV
  cache fully on the iGPU.
* **Quick-start editor section added to `LINUX_SERVER.md`.** New
  section 0 with copy-paste shell snippets for VSCode + Continue.dev,
  OpenCode, and VSCode + Cline, all pointing at `http://ai.local:80/v1`.
  Plus a quick-reference table for other OpenAI-compatible clients.
* **No patches or derivatives of llama.cpp.** A short-lived
  experiment subclassed `httplib::Server` to log per-TCP-connection
  accept/close events — that needed widening the access on a
  private virtual in the vendored cpp-httplib header. Backed out
  entirely: no CMake patch script, no `#define private protected`
  trick, no derivative copies. The HTTP `→`/`←` lines and the
  periodic METRICS line (with system-wide TCP state breakdown
  including TIME_WAIT pressure) cover the same diagnostic ground
  using only public APIs and `/proc`.

### 2026-05-08 — `tool_lookup` builtin + tool-discipline rule

Builds on the same-day "Built-in system prompt is tool-aware" work
above with a complementary affordance: the model gets a runtime
introspection tool so it can verify what's wired up before
dispatching, and an authoritative discipline rule that points at
that tool. Driven by the same failure mode the prompt-cleanup
addressed (`write` / `read` / `ls` etc. invented by the model);
this layer makes the closure explicit and gives the model a
recovery path when it's uncertain.

* **New `tool_lookup` builtin.** Read-only introspection over the
  agent's live tool registry. Call it with no args to get a numbered
  catalogue of every registered tool (1..N), or pass
  `name="<substring>"` to filter — case-insensitive, partial match.
  Output is plain numbered text the model parses naturally; only
  active tools are returned. Wired into every binary
  (`easyai-cli`, `easyai-server`, `easyai-mcp-server`, `easyai-local`,
  `easyai-agent`, `easyai-recipes`) and the `LocalBackend` library
  wrapper. Always registered last so its snapshot covers every
  other tool, including itself. Public C++ API:
  `easyai::tools::tool_lookup(getter)` where `getter` is a callable
  returning `std::vector<std::pair<std::string,std::string>>` of
  (name, description) pairs.
* **Authoritative `[tools]` / "Tool discipline" prompt block.**
  Layered on top of the closed-set rule from the prompt-cleanup
  commit: *"This catalogue is the SINGLE SOURCE OF TRUTH; training
  data is NOT; if a name isn't in this list IT DOES NOT EXIST;
  call `tool_lookup` first when uncertain; do not retry an
  unknown-tool call."* Common hallucinated names called out by
  example: `write`, `read`, `ls`, `cat`, `curl`, `python`, `sed`,
  `grep`, `find`, `mkdir`. Same wording in `easyai-cli` (the
  `[tools]` block injected into the dynamic prefix), `easyai-server`
  and `easyai-local` (the `## Tool discipline` section in their
  `kBuiltinSystem` strings).

### 2026-05-08 — Fifth-pass security hardening (no behaviour change)

A fresh static review of the ~5,000 lines that landed in the last 30
commits. Two HIGH, three MEDIUM, two LOW findings — all closed in
this commit; every public interface (CLI flags, tool names, library
headers, INI keys) is unchanged.

* **bash live-mirror is now control-byte stripped and byte-capped.**
  When the model calls `bash`, the merged stdout/stderr was being
  mirrored verbatim to the operator's terminal. A model could emit
  `\e]0;HACKED\a` to retitle the operator's window or `\e[2J` to wipe
  the screen — neither showed up in the model-facing tool result.
  Now: ESC is rendered as a visible `^[`, all other C0 controls are
  dropped, and the mirror channel is capped at 128 KiB (model still
  gets the full 32 KiB it always did). Set `[cli] show_bash = false`
  or `--no-show-bash` to silence the mirror entirely.
* **`plan` tool render strips control bytes from item text.** Same
  hijack class, narrower budget — a `plan add` with embedded `\e[…`
  no longer reaches the operator's terminal raw.
* **`get_array` parser now caps stringified-array recursion depth.**
  Tool-args parsing tolerates `"items": "[…]"` (the array escaped
  into a JSON string — small models double-escape sometimes). The
  unwrap path was recursive without a depth cap; a hostile model
  emitting deeply-nested escapes blew the stack. Capped at depth 4
  (legitimate cases stay under depth 2).
* **`get_sandbox_path` now uses `fs::weakly_canonical`.** Was using
  `realpath()` with a "fall back to the unresolved input" branch
  that could leak relative-path shape into the model on transient
  errors. Cosmetic but correct; matches the canonicalisation the
  sandbox containment check uses.
* **`--mcp <url>` rejects non-`http(s)://` schemes up front.** The
  libcurl protocol filter still blocks `file://`, `gopher://` etc.
  at transport time, but the operator now gets a clear error
  instead of a curl diagnostic, and embedders using
  `easyai::mcp::fetch_remote_tools` get the same defence-in-depth.
* **Installer validates numeric sampling/timeout flags.**
  `--temperature`, `--top-p`, `--top-k`, `--min-p`,
  `--repeat-penalty`, `--frequency-penalty`, `--max-tokens`, `--http-timeout`, `--ctx-size`
  must match `^-?[0-9]+(\.[0-9]+)?$` before they flow into the INI
  via heredoc. Closes a defence-in-depth gap where a crafted value
  containing `\n` could inject extra INI keys.
* **`/etc/easyai/easyai.ini.bak` (created by `--force`) gets
  explicit `chmod 640` and `chown root:easyai`.** Previously
  inherited whatever the live INI had; matches the new file's
  posture so a token leak via a backup with looser perms is
  impossible.

Full write-up: [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) §0 (operator
TL;DR) and §20 (this pass's findings). Read §0 if you operate easyai
in production — it's the 60-second summary of what easyai does and
doesn't protect for you.

### 2026-05-05 — Tool surface + system prompt overhaul

Driven by a production "models drift, use bash for file work, ignore
tools" report. The fix landed across the tool descriptions, the
default prompts, and the CLI flag wiring at once.

* **`--sandbox` and `--allow-bash` now imply `*_file`.** The previous
  matrix had operators passing `--allow-bash --sandbox DIR` and ending
  up with bash but no file tools — so the model fell back to
  `cat > file` / `cat <<EOF` / `sed -i` for everything. Bash is
  strictly more permissive than `*_file`, so requiring an extra flag
  was inverted. Both flags now register the full file set (and the
  new `get_sandbox_path` companion) at once. `--allow-fs` still works
  for the no-sandbox / no-bash case; otherwise it's redundant.
* **New `get_sandbox_path` tool.** Returns the absolute path of the
  sandbox root, pinned at registration time — distinct from
  `get_current_dir` which is the live process cwd and can drift.
  Lets the model resolve where its work actually lands without a
  wasted `pwd` tool hop.
* **`bash` description rewritten.** Now leads with **PREFER fs tools**
  and lists the exact bash anti-patterns (`cat > file`, `cat <<EOF`,
  `echo > file`, `mkdir`, `sed -i`) with the dedicated tool that
  replaces each. Reserves bash for shell features the dedicated
  tools don't have — pipelines, `find | xargs`, build runners
  (make / cmake / cargo / npm), git, package managers, sed/awk for
  in-place edits.
* **System prompts inject `[environment]` + `[guidance]`.** When
  any create/mutate affordance is registered (*_file / bash / plan),
  the cli prepends two short blocks to the user's `--system` content:
  the absolute sandbox path (saves a "where am I" tool hop on turn 1)
  and a stay-in-scope behavioral rule (build EXACTLY what the user
  asked — no extras, no defensive scaffolding, no "while I'm at it"
  cleanups). The same guidance lives in the server's Deep persona
  and easyai-local's built-in prompt.
* **Default sampling preset → `precise`** (was `balanced`).
  Temp 0.2, top_p 0.92, top_k 50, min_p 0.03. Tuned for code,
  math, and factual Q&A — the dominant use case for a tool-calling
  agent. Flipped across server, local, cli, webui, library
  fallbacks, and the systemd installer's INI templates. README's
  preset table now includes a Behaviour column and a "Pick when…"
  column to make the choice explicit.
* **`--show-system-prompt`** added to all four binaries
  (`easyai-cli`, `easyai-server`, `easyai-local`, `easyai-chat`).
  Resolves the system prompt the binary would actually use (built-in
  default → `--system-file` → `--system`, plus the cli's injected
  blocks), prints, exits. No model load, no port bind, no network.
  Useful for confirming the persona before bouncing a service.
* **Graceful `Ctrl-C` in `easyai-cli`.** In interactive mode (no
  `--quiet`), the first `Ctrl-C` mid-turn prints
  `<exiting: waiting for the ai session to be finished. Ctrl-C
  again to force.>` and lets the in-flight chat finish naturally
  (rc=0). Conversation isn't truncated mid-stream. Second `Ctrl-C`
  is the hard-cancel escape hatch (rc=130). `--quiet` keeps the
  existing immediate-cancel for batch scripts.
* **Plan tool tolerance shims.** `args::get_array` now accepts a
  stringified JSON array (`"items": "[...]"`) — small/quantised
  models repeatedly emit this shape. The handler infers a missing
  `action` from the items' fields plus current plan state, and
  maps common synonyms (`create` → `add`, `remove` → `delete`,
  etc.). `add` honours an optional per-item `status` so create +
  mark "working" lands in one call. Errors include the correct
  shape inline so the model can copy-fix.
* **Plan re-renders coalesce.** A new `Plan::Batch` RAII guard
  collapses N per-item `on_change` callbacks across one tool call
  into a single fire — the UI's "── plan ──" block now prints once
  per batch, not once per item.
* **New doc: [`easyai-cli.md`](easyai-cli.md)** mirrors
  `easyai-server.md`. 14 sections covering connection, modes, full
  flag reference, tool registration, system prompt + injection,
  sampling, reasoning streams, the raw transaction log, RAG,
  external tools, management subcommands, worked examples,
  cross-references.
* **Tool authoring guide.** New `design.md §5 Writing tool
  descriptions reliably` (architectural) and `manual.md §3.2.1`
  (cookbook) document the rag-style multi-action pattern, the
  per-`.param()` "Used by add / update / …" idiom, and the
  lenient-handler tolerance shims. `AI_TOOLS.md` Chapter 9 has a
  pointer.

### 2026-05-04 — Single-tool RAG is now the default; concise system prompt

* **Default RAG layout flipped: one `rag(action=...)` tool.** The
  unified single-tool dispatcher used to be opt-in behind
  `--experimental-rag`; it is now the default for every binary
  (`easyai-server`, `easyai-cli`, `easyai-local`, `easyai-mcp-server`).
  One catalog entry instead of seven keeps the model's tool list
  short and saves a few hundred tokens per turn. On-disk format,
  locking, and fix-memory rules are unchanged.
* **`--split-rag` opts back into the legacy seven `rag_*` tools.**
  Replaces `--experimental-rag`. Same semantics, opposite default.
  Wired as a CLI flag on every binary AND as `[SERVER] split_rag`
  in the INI overlay (`easyai.ini` / `easyai-mcp.ini`; per-model
  overrides via `[MODEL_<pattern>]` sections). Useful for
  weak / 1-bit-quant tool callers (Bonsai-class) that handle many
  flat schemas more reliably than one discriminated schema.
* **Default system prompts trimmed.** `easyai-server` and
  `easyai-local` now ship a much shorter built-in prompt focused on
  a tight **plan → act → iterate** loop with one small concrete
  next step at a time, finishing as soon as the answer is useful so
  the user has room to refine. Cuts about three quarters of the old
  prompt's length while keeping the no-announce-without-call rule
  and the search → fetch discipline.

### 2026-05-02 (later) — RAG `knowledge_append` + user-focus prompts

* **`knowledge_append` — new RAG tool.** Adds new content to the end
  of an existing memory without losing the previous body. Read-modify-
  write under one `unique_lock` on the store's `shared_mutex`, so
  concurrent appenders queue cleanly (no lost appendix, no torn
  merge for any reader); on disk the new content is separated from
  the old by a Markdown horizontal rule (`---`) so the operator
  reading the `.md` file sees exactly where each appendix starts.
  Refuses on entries that don't exist (use `knowledge_save`), on
  fixed memories (`fix-*`), and when the merged size would exceed
  256 KiB. Optional `keywords[]` parameter merges into the existing
  keyword list (deduped, capped at 8). Wired into every consumer
  (server, MCP server, CLI, local backend). Full doc:
  [`RAG.md`](RAG.md) §4.
* **User-focus prompt update.** `knowledge_save` and
  `knowledge_append` tool descriptions now explicitly tell the model
  to prioritise notes about the user themselves — name, role,
  hardware, projects, working style, corrections, likes, dislikes —
  and to grow that memory across sessions with `knowledge_append`
  instead of rewriting it with `knowledge_save`. The next
  conversation (tomorrow, three months from now) starts with the
  user already known, so they don't have to explain themselves
  twice. The lib ships the canonical seven knowledge tools
  (`knowledge_save`, `knowledge_append`, `search_knowledge`,
  `knowledge_load`, `knowledge_list`, `knowledge_delete`,
  `keywords_knowledge`); all CLI help text, help comments, and docs
  updated to match.

### 2026-05-02 — Fourth-pass security audit + readability batch

* **`/tmp` log file hardened (security, MEDIUM).** The auto-generated
  raw transaction log at `/tmp/easyai-<pid>-<epoch>.log` is now
  created with `O_EXCL | O_NOFOLLOW | O_CLOEXEC` and mode `0600`. The
  predictable path used to follow symlinks on `fopen("w")`, so a
  local attacker on a multi-tenant host could plant a symlink
  pointing at any user-writable file (`~/.bashrc`, `~/.ssh/…`) and
  have the next `easyai-*` process truncate-and-overwrite it.
  Mode `0644` (process umask) also leaked prompts — which can
  contain API keys or PII — to other accounts on the same box.
  `O_EXCL` makes the create atomic-or-fail and `0600` keeps logs
  private. Caller-supplied paths (`--log-file PATH`) keep `O_TRUNC`
  for log rotation but still gain `O_NOFOLLOW + 0600`. Full
  write-up in [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) §19.
* **Internal readability batch (no public API change).** Three
  inline patterns were lifted into named helpers so the call sites
  read top-to-bottom: `file_mtime_unix()` (replaces three copies of
  the C++17 file_clock→system_clock idiom in `rag_tools.cpp`),
  `glob_to_regex()` + `kGlobRegexMetachars` (lifts the wildcard
  state machine out of `glob_file` in `builtin_tools.cpp`), and
  `looks_like_announce_phrase()` (lifts the 30-line retry predicate
  out of `Engine::chat_continue` in `engine.cpp`, where it was
  used twice). All seven binaries build clean.

### 2026-05-01 — MCP CLIENT, RAG memory framing, web_google, macOS installer fix

* **`easyai-server` is now also an MCP client.** Pass `--mcp <url>`
  (and `--mcp-token <token>` if needed) and at startup the server
  connects to the upstream's `/mcp`, runs `tools/list`, and merges
  the catalogue into its own. Each remote tool's handler proxies
  `tools/call` over HTTP. Local tool names win on collision. The
  implementation is `easyai::mcp::fetch_remote_tools()` in libeasyai
  — public API, so anything built on the engine library can stack
  remote MCP catalogues. See [`MCP.md`](MCP.md) §9.5.
* **`--no-tools` renamed to `--no-local-tools` (server only).** Now
  that the server can be both an MCP server AND an MCP client, the
  flag's scope had to be unambiguous: it disables only the LOCAL
  built-in toolbelt. RAG, external tools, and tools fetched via
  `--mcp` are unaffected. INI key `load_tools` → `local_tools` to
  match. The `easyai-local` and `easyai-mcp-server` binaries keep
  their `--no-tools` spelling — they have no MCP client, so the
  original name is still accurate.
* **RAG reframed as memory + fixed memories.** Tool descriptions
  rewritten in memory verbs (search / store / recall / update /
  forget). New `fix=true` argument on `knowledge_save` mints an
  immutable memory: keywords are auto-prefixed with `fix-`, and from
  then on `knowledge_save` refuses to overwrite it and
  `knowledge_delete` refuses to
  remove it. Use this to seed system designs, hard rules, ground-
  truth definitions the model must not rewrite. Search / load /
  list output gain a human-readable `modified` date and a `[FIXED]`
  / `fixed: yes/no` marker. See [`RAG.md`](RAG.md).
* **Single-tool RAG dispatcher is the default.** One
  `rag(action=...)` tool exposes save / append / search / load /
  list / delete / keywords as sub-actions. Same store, same
  handlers, same on-disk format. Saves a few hundred catalog tokens
  per turn and keeps the model's tool list short. Pass `--split-rag`
  (or `[SERVER] split_rag = on` in the INI) to opt back into the
  legacy seven separate `rag_*` tools — useful for weak / 1-bit-
  quant tool callers (Bonsai-class) that handle many flat schemas
  more reliably than one discriminated schema.
* **`web_google` builtin.** Google Custom Search JSON API. Gated by
  `--use-google` (also `[SERVER] use_google`). Reads
  `GOOGLE_API_KEY` and `GOOGLE_CSE_ID` from env at call time so a
  rotation doesn't drop the tool. Free tier is 100 queries/day.
* **macOS installer fix: OpenSSL via brew.** Modern macOS no longer
  ships usable libssl in `/usr/lib`, so `find_package(OpenSSL)`
  half-detected and broke configure for both `easyai_cli` and the
  vendored `cpp-httplib`. The installer + `build_macos.sh` now pass
  `-DOPENSSL_ROOT_DIR=$(brew --prefix openssl@3)` and the cmake
  guards `TARGET OpenSSL::SSL` so a half-detected OpenSSL degrades
  to "HTTPS not in this build" instead of erroring out.

### 2026-04-30 — `easyai-mcp-server` (standalone MCP provider)

* **New binary `easyai-mcp-server`.** Same tool catalogue as
  `easyai-server` (built-ins + RAG + operator-defined external-tools)
  exposed over `POST /mcp` with **no GGUF model loaded** — designed
  for high-concurrency multi-client deployments. Configurable
  cpp-httplib worker pool (`--threads`, default 256) and a separate
  in-flight `tools/call` cap (`--max-concurrent-calls`, default 256)
  that returns 503 + `Retry-After` on saturation instead of unbounded
  queueing. Full doc: [`easyai-mcp-server.md`](easyai-mcp-server.md).
* **RAG concurrency upgrade.** `RagStore::mu` is now
  `std::shared_mutex`; `search_knowledge` / `knowledge_load` /
  `knowledge_list` / `keywords_knowledge` take `std::shared_lock` so
  parallel readers don't serialise on the write path. Benefits every
  consumer of libeasyai — `easyai-server`, `easyai-cli` with
  `--RAG`, any third-party program calling
  `knowledge_split_tools()`. Atomic-rename writes already
  made on-disk reads tear-free; the lock relaxation is safe.
* **Doc restructure.** `INI_KFlags.md` content has moved to the top
  of the new [`easyai-server.md`](easyai-server.md) so the chat
  server's INI / CLI / API / persona / hardening reference lives in
  one file. `LINUX_SERVER.md` is unchanged — it remains the
  systemd-installer-specific operator's guide.

### 2026-04-30 — Tunable incomplete-retry budget + live retry visibility

* **`--max-incomplete-retries N` (also `[ENGINE] max_incomplete_retries`).**
  Default 10 — how many times the engine discards + nudges + retries
  when the model finishes a turn announcing an action ("Let me…",
  "I'll…") without actually emitting the tool_call. Bump to 15-20
  for weak / 1-bit-quant models (Bonsai-8B-Q1_0 frequently needs
  the extra budget); set to 0 to disable retries entirely.
* **Retries now visible in the Thinking panel.** Engine fires a new
  `on_incomplete_retry(attempt, max, reason)` callback per retry,
  the server pipes it into the SSE `reasoning_content` channel, and
  the webui renders `↻ Retry 3/10: model said: "Let me search…" (no
  tool_call) — nudging.` while it happens. No more frozen UI for 10
  silent retries followed by a blank bubble.
* **Engine warnings always log** (regardless of `--verbose`):
  cancellation, thought-only retry, reasoning→content fallback,
  incomplete-retry, empty final content. `--verbose` is for raw
  per-token / per-hop diagnostic noise; actionable warnings stay on
  so operators see them in `journalctl` without flipping a flag.

### 2026-04-30 — Bonsai 8B Q1_0 onboarding + security pass

* **One-shot installers for macOS and Raspberry Pi 4/5.**
  `scripts/install_easyai_macos.sh` builds with Metal/AMX, drops the
  model, prints the run command. `scripts/install_easyai_pi.sh` does
  the full Pi appliance: systemd unit, mDNS so the box answers as
  **`pi-ai.local`** on your LAN, port 80 with
  `CAP_NET_BIND_SERVICE`. Both clone the **PrismML fork** of
  llama.cpp (the only one with the Q1_0 kernel — upstream loads the
  GGUF then fails at decode).
* **Security third-pass audit** — 3 HIGH and 7 MEDIUM findings fixed.
  The INI overlay used to be silently ignored (every `[ENGINE]` /
  `[SERVER]` key was a no-op); `--no-mcp-auth` was disconnected from
  the gate; the sandbox could be escaped by a symlink planted via
  `bash`. All closed. The `bash` tool now gets the same
  fork-hardening as external tools — `PR_SET_PDEATHSIG`, fd
  close-loop bounded against `RLIMIT_NOFILE = unlimited`, process-
  group kill on timeout. Plus JSON-depth caps on every parser, a
  bounded INI parser, mode 0600 on RAG entries, and a
  body-size-bounded auth header. See [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) §18.
* **MCP server.** `easyai-server` is now a Model Context Protocol
  provider on `POST /mcp` (protocol 2024-11-05). Claude Desktop,
  Cursor, Continue list and dispatch every registered tool — your
  built-ins, your RAG, your `--external-tools` manifests — over a
  single endpoint. Bearer auth via `[MCP_USER]` in the INI; a
  Python stdio bridge ships at `scripts/mcp-stdio-bridge.py` for
  Claude Desktop. See [`MCP.md`](MCP.md).
* **Single INI config — `/etc/easyai/easyai.ini`.** Every CLI flag
  has an INI key (FlagDef table refactor); precedence is CLI > INI
  > hardcoded default. Edit the file, `systemctl restart`, done.
  Full reference in [`easyai-server.md`](easyai-server.md) §1.
* **RAG: persistent memory.** Seven keyword-only knowledge tools
  (`knowledge_save`, `knowledge_append`, `search_knowledge`,
  `knowledge_load`, `knowledge_list`, `knowledge_delete`,
  `keywords_knowledge`).
  Multi-keyword search (first keyword required, rest rank by overlap)
  + pagination. One Markdown file per entry — operator-readable,
  hand-editable. See [`RAG.md`](RAG.md).

### 2026-04-29 — External tools v2

* **Operator-defined tool packs** via `EASYAI-<name>.tools` JSON
  manifests dropped in `/etc/easyai/external-tools/`. Per-file
  fault isolation, sanity warnings (shell-wrapper detection,
  world-writable binaries, `LD_*` env passthrough), full
  `fork`+`execve` hardening — never a shell. Give the model
  focused powers without flipping `--allow-bash`. See
  [`EXTERNAL_TOOLS.md`](EXTERNAL_TOOLS.md).
* **`get_current_dir` builtin** — the model can ask where it is,
  so relative paths in `bash` / `*_file` calls land where you expect.
* **Cancel-on-disconnect on the server** — closing the browser
  tab actually stops the decode loop. No more zombie generation
  eating tokens after the user walked away.
* **Tolerant tool output** — non-UTF-8 bytes in tool results no
  longer abort the SSE stream; the bytes get a U+FFFD substitute
  and the stream stays alive.

---

## All options at a glance

Every CLI flag, INI key, and library setter the project ships
today, in tables. Skim once to learn the surface; come back when
you want to tune something specific. Deeper reference is linked
per row.

This repo builds seven binaries. Two are production daemons
(`easyai-server`, `easyai-mcp-server`), two are user CLIs
(`easyai-cli`, `easyai-local`), three are example apps the lib
ships to demonstrate the API (`easyai-chat`, `easyai-agent`,
`easyai-recipes`).

### `easyai-server` — chat HTTP server (also speaks MCP)

Full reference: [`easyai-server.md`](easyai-server.md).
INI defaults under `/etc/easyai/easyai.ini` — every flag below
has a matching INI key (see [`easyai-server.md`](easyai-server.md) §1).

| Flag | Default | What it does |
|---|---|---|
| `-m, --model PATH` | (none) | GGUF model file or an `ai.gguf` symlink. Missing / unloadable → the server still starts; chat answers `503 model_not_loaded` until a model is run from `/models`. |
| `--reasoning-effort LVL` | `max` | `auto` / `minimal` / `low` / `medium` / `high` / `xhigh` / `max`; `max` = the deepest level the model's template accepts (unknown levels fall back along the ladder instead of failing the turn). |
| `--config PATH` | `/etc/easyai/easyai.ini` | Central INI; CLI > INI > hardcoded. |
| `--host ADDR` | `127.0.0.1` | Bind address (`0.0.0.0` = any iface). |
| `--port N` | `8080` | TCP port. |
| `--max-body N` | 8 MiB | Cap on request body. |
| `-s, --system-file PATH` | — | Default system prompt, from file. |
| `--system TEXT` | — | Default system prompt, inline. |
| `--no-local-tools` | off | Don't expose the local built-in toolbelt. |
| `--mcp URL` | — | Connect upstream MCP server as client; merge catalogue. |
| `--mcp-token TOK` | — | Bearer for `--mcp`. |
| `--no-mcp-auth` | off | Force `/mcp` open even with `[MCP_USER]` populated. |
| `--http-retries N` | 5 | Extra attempts on transient HTTP failures (MCP client + web tools). 0 disables. Logged on stderr. |
| `--http-timeout SECONDS` | 600 | Read/write timeout for the listen socket AND the MCP-client connection. Bumped from llama-server's 60 s default to accommodate long thinking turns. |
| `--sandbox DIR` | server cwd | Root for `fs` / `bash` / `python3` / external `$SANDBOX`. |
| `--allow-fs` | off | Register the unified `fs` tool (action=read / write / list / glob / grep / check_path / cwd / sandbox). |
| `--allow-bash` | off | Register `bash` (NOT a hardened sandbox). |
| `--no-python` | python3 on | Drop the `python3` tool. By default it's auto-registered alongside `fs` whenever `--sandbox` is set or `--allow-bash` is on. Stdlib-only interpreter; disk access auto-restricted to the sandbox root. |
| `--use-google` | off | Enable engine=`"google"` inside the unified `web` tool (needs `GOOGLE_API_KEY` + `GOOGLE_CSE_ID`). |
| `--external-tools DIR` | — | Load every `EASYAI-*.tools` manifest in `DIR`. |
| `--memory DIR` | — | Enable persistent memory: registers seven keyword-only knowledge tools (`knowledge_save`, `knowledge_append`, `search_knowledge`, `knowledge_load`, `knowledge_list`, `knowledge_delete`, `keywords_knowledge`) — a passive RAG technique. `--RAG` is still accepted as a back-compat alias. |
| `--preset NAME` | `precise` | Ambient sampling preset. See [Sampling presets](#sampling-presets) for what each implies. |
| `--temperature F` | per preset | Override temperature (0.0–2.0). |
| `--top-p F` | per preset | Nucleus sampling p. |
| `--top-k N` | per preset | Top-k cutoff. |
| `--min-p F` | per preset | Min-p threshold. |
| `--repeat-penalty F` | 1.04 | Repetition penalty (multiplicative on recent logits) — anti-loop safety net for thinking models that lock into rephrasing their own intent. `--repeat-penalty 1.0` disables. |
| `--frequency-penalty F` | 0.05 | Frequency penalty (additive, scales with count of each token already generated, OpenAI semantics, `[0.0, 2.0]`). Discourages verbatim repetition proportionally to how often a token has already appeared. |
| `--presence-penalty F` | 0.1 | Presence penalty (additive, fixed cost per token-already-seen, OpenAI semantics, `[-2.0, 2.0]`). Discourages topic stickiness without penalising literal tool-name repetition; pairs well with `--repeat-penalty 1.0` on long agentic flows. See [`design.md` §4b](design.md#4b-sampling-and-the-penalty-stack). |
| `--max-tokens N` | 12288 | Cap tokens per request. |
| `--seed U32` | random | RNG seed (0 = random). |
| `--max-incomplete-retries N` | 10 | Retry budget for "announce-only" turns; 0 disables. |
| `-c, --ctx N` | 262144 (binary) / 1048576 (installer INI) | Context size. The systemd installer writes `[ENGINE] context = 1048576` paired with YaRN ×4 over a 128K base; per-model `[MODEL_*]` profiles override it. |
| `--batch N` | = ctx | Logical batch size. |
| `--ngl N` | 99 | GPU layers (0 = CPU only). |
| `--split-mode, -sm MODE` | `none` | Multi-GPU split strategy: `none`, `layer`, `row`, `tensor`. |
| `--rope-scaling MODE` | `yarn` | RoPE scaling method: `none`, `linear`, `yarn`. |
| `--rope-scale F` | 2 | RoPE frequency scale factor. |
| `--yarn-orig-ctx N` | 131072 | YaRN original context size for scaling. |
| `-t, --threads N` | hw cores | CPU threads. |
| `-ctk, --cache-type-k TYPE` | `f16` | K-cache dtype (`f32`,`f16`,`bf16`,`q8_0`,`q4_0`,`q4_1`,`q5_0`,`q5_1`,`iq4_nl`). |
| `-ctv, --cache-type-v TYPE` | `f16` | V-cache dtype (same set). |
| `-nkvo, --no-kv-offload` | off | Keep KV cache on CPU even with GPU layers. |
| `--kv-unified` | off | Single unified KV buffer across sequences. |
| `--override-kv K=T:V` | — | GGUF metadata override (`int`,`float`,`bool`,`str`); repeatable. |
| `-a, --alias NAME` | `easyai` | Public model id reported by `/v1/models`. |
| `--api-key KEY` | — | Require Bearer auth on every `/v1` route. |
| `-fa, --flash-attn` | auto | Force flash attention on. |
| `-tb, --threads-batch N` | = threads | Threads for prompt-eval batches. |
| `-np, --parallel N` | 1 | Compat-only; warns when >1. |
| `--mlock` | off | mlock model weights into RAM. |
| `--no-mmap` | off | Disable mmap (read GGUF into RAM). |
| `--memory-mode auto\|gpu\|paged` | auto | Models larger than memory: `paged` keeps a MoE's routed experts in the mmap'd GGUF (read from disk on demand) and the rest on the GPU; `auto` pages only when the weights do not fit. INI `[ENGINE] memory_mode` (also per `[MODEL_*]`). |
| `--expert-cache auto\|off\|MiB` | auto | GPU hot-expert cache for a paged MoE (llama.cpp's MoE cache); `auto` = leftover VRAM on a discrete GPU, off on an iGPU. INI `[ENGINE] expert_cache`. |
| `--no-expert-prefetch` | off | Paged mode: no read-ahead of routed experts. INI `[ENGINE] no_expert_prefetch = on`. |
| `--numa STRATEGY` | off | `distribute`,`isolate`,`numactl`,`mirror`. |
| `--metrics` | off | Expose Prometheus `/metrics`. |
| `--reasoning on\|off` | on | Enable model thinking. |
| `--no-think` | off | Strip `<think>…</think>` from replies. |
| `--inject-datetime on\|off` | on | Append authoritative date/time to system prompt. |
| `--knowledge-cutoff YYYY-MM` | `2024-10` | Cutoff hint used by `--inject-datetime`. |
| `-v, --verbose` | off | Engine logs raw model output + parser actions. |
| `--webui MODE` | `modern` | `modern` (embedded SvelteKit) or `minimal` (inline). |
| `--webui-title TEXT` | `Box EasyAI` | Browser tab + sidebar brand. |
| `--webui-icon PATH` | — | Favicon (`.ico`,`.png`,`.svg`,`.gif`,`.jpg`,`.webp`). |
| `--webui-placeholder S` | `Type a message…` | Input box placeholder. |

### `easyai-mcp-server` — standalone MCP provider (no model)

Same tool catalogue as `easyai-server` but no GGUF loaded —
designed for high-concurrency multi-client deployments. Full
reference: [`easyai-mcp-server.md`](easyai-mcp-server.md).

| Flag | Default | What it does |
|---|---|---|
| `--config PATH` | `/etc/easyai/easyai-mcp.ini` | Central INI. |
| `--host ADDR` | `127.0.0.1` | Bind address. |
| `--port N` | `8089` | TCP port. |
| `-n, --name ID` | `easyai-mcp` | Server identity on `/health` + MCP `initialize`. |
| `--max-body N` | 1 MiB | Cap on request body. |
| `-t, --threads N` | 256 | cpp-httplib worker pool. |
| `--max-concurrent-calls N` | 256 | In-flight `tools/call` cap (503 on saturation). |
| `--sandbox DIR` | cwd | Root for `*_file` / `bash` / `$SANDBOX`. |
| `--allow-fs` | off | Register `*_file` tools. |
| `--allow-bash` | off | Register `bash`. |
| `--no-tools` | off | Skip the built-in toolbelt entirely. |
| `--external-tools DIR` | — | Load `EASYAI-*.tools` manifests. |
| `--memory DIR` | — | Enable the seven `knowledge_*` tools (alias `--RAG`). |
| `--api-key TOK` | — | Bearer required for `/health`, `/metrics`, `/v1/tools`. |
| `--no-mcp-auth` | off | Force `/mcp` open. |
| `--metrics` | off | Enable Prometheus `/metrics`. |
| `-v, --verbose` | off | Log every dispatch to stderr. |

### `easyai-cli` — interactive remote CLI

Talks to any OpenAI-compatible endpoint (our `easyai-server`,
upstream `llama-server`, OpenAI itself, etc.). Interactive terminal
runs open a full-screen chat **TUI** (opencode-style look & feel —
markdown rendering, live per-tool rows with diff views, todo
checklists, `/`-command and `@`-file completion, `opencode` /
`opencode-light` themes, `esc esc` interrupt); `--plain` (or
`[cli] tui = off`) keeps the legacy line REPL, and every non-TTY /
one-shot / `--quiet` path falls back automatically.

| Flag | Default | What it does |
|---|---|---|
| `--url URL` | `$EASYAI_URL` | OpenAI-compat endpoint. |
| `--api-key KEY` | `$EASYAI_API_KEY` | Bearer auth. |
| `--model NAME` | `$EASYAI_MODEL` | Request body `model` field. |
| `--timeout SECONDS` | 86400 (24h) | Read+write timeout — sized for multi-hour agentic sessions. Only fires on TRUE silence (every SSE delta resets it). `EASYAI_TIMEOUT` env also accepted. |
| `--http-retries N` | 5 | Extra attempts on transient HTTP failures (connect refused, read timeout, 5xx). 0 disables. Logged on stderr without `--verbose`. `EASYAI_HTTP_RETRIES` env also accepted. |
| `--insecure-tls` | off | Skip peer cert check (DEV ONLY). |
| `--ca-cert PATH` | system | Custom CA bundle (PEM). |
| `--system TEXT` | — | Inline system prompt. |
| `--system-file PATH` | — | System prompt from file. |
| `--temperature F` | server | Sampling temperature. |
| `--top-p F` | server | Nucleus top-p. |
| `--top-k N` | server | Top-k cutoff. |
| `--min-p F` | server | min-p (llama-server / easyai). |
| `--repeat-penalty F` | 1.04 | Repetition penalty — anti-loop default; pass 1.0 to disable. |
| `--frequency-penalty F` | server | Frequency penalty (OpenAI standard, `[0.0, 2.0]`). |
| `--presence-penalty F` | server | Presence penalty (OpenAI standard, `[-2.0, 2.0]`). |
| `--seed N` | random | Deterministic sampling seed. |
| `--max-tokens N` | server | Cap reply length. |
| `--stop SEQ` | — | Add a stop string (repeatable). |
| `--extra-json '{…}'` | — | Free-form JSON merged into the request body. |
| `--tools LIST` | datetime,plan,web,system_* | Comma list of locally-registered tools. |
| `--sandbox DIR` | — | Enable the unified `fs` tool (action=read/write/list/glob/grep/check_path/cwd/sandbox) scoped to `DIR`. |
| `--allow-bash` | off | Register `bash` (uses `--sandbox` as cwd, else current dir). |
| `--no-python` | python3 on | Drop the auto-registered `python3` tool (default-on whenever `--sandbox` or `--allow-bash` is set). |
| `--use-google` | off | Enable engine=`"google"` inside the unified `web` tool. |
| `--external-tools DIR` | — | Load `EASYAI-*.tools` manifests. |
| `--memory DIR` | — | Enable persistent memory (seven `knowledge_*` tools; alias `--RAG`). |
| `--tools-mode MODE` | `split` | How `fs` / `web` are exposed. Default `split` (since 2026-05-15): one focused tool per action — `read_file`, `edit_file`, …, `search_web`, `fetch_web`. Knowledge tools are always split (seven separate tools). `unified` registers the legacy single dispatcher per `fs`/`web` family with `action=`. `both` registers both surfaces. INI: `[cli] tools_mode`. |
| `--no-plan` | off | Don't auto-register the planning tool. |
| `-p, --prompt TEXT` | (REPL) | One-shot prompt; without it you get a REPL. |
| `--no-reasoning` | shown | Hide `delta.reasoning_content`. |
| `--max-reasoning N` | 0 (off) | Abort SSE when accumulated reasoning > N chars. |
| `--no-retry-on-incomplete` | retry on | Disable auto-retry-with-nudge. |
| `--verbose` | off | Log HTTP+SSE traffic to stderr (stderr only — no file). |
| `-q, --quiet` | off | Disable spinner glyph + ctx-fill gauge. |
| `--log-file PATH` | off | Opt in to a raw transaction log at PATH (mode 0600). Implies `--verbose`. No `/tmp` file is created by default. |
| `--continue` | off | Load `.easyai_session` from cwd before the first prompt. Default OFF (since 2026-05-13): without this flag any existing session file is ignored and overwritten on the first turn. Session is always saved per turn regardless. INI: `[cli] auto_continue`. |
| `--no-continue` | — | Explicit form of the default — ignore any existing `.easyai_session` and overwrite on the first turn. Useful to override `[cli] auto_continue = on` set in INI. |
| `--compress` | off | Ask the model for a lossless recap, replace history with it, save. No-op without `--continue` (nothing in memory to recap). Also `/compress` mid-REPL. INI: `[cli] auto_compress`. |
| `--list-tools` | — | Print local tools (no chat). |
| `--list-remote-tools` | — | `GET /v1/tools` (no chat). |
| `--list-models` | — | `GET /v1/models`. |
| `--health` | — | `GET /health`. |
| `--props` | — | `GET /props`. |
| `--metrics` | — | `GET /metrics` (Prometheus text). |
| `--set-preset NAME` | — | `POST /v1/preset {preset:NAME}`. |

### `easyai-local` — local-engine REPL

Loads a GGUF model in-process (no server). For remote endpoints
use `easyai-cli`.

| Flag | Default | What it does |
|---|---|---|
| `-m, --model PATH` | (required) | GGUF file. |
| `-p, --prompt TEXT` | (REPL) | One-shot: run prompt, print, exit. |
| `-s, --system-file PATH` | — | System prompt from file. |
| `--system TEXT` | — | Inline system prompt. |
| `--preset NAME` | `precise` | Initial preset. See [Sampling presets](#sampling-presets). |
| `--no-think` | off | Strip `<think>…</think>` from output. |
| `-q, --quiet` | off | Disable spinner glyph + ctx-fill gauge. |
| `--temperature F` | per preset | Override temperature. |
| `--top-p F` | per preset | top-p. |
| `--top-k N` | per preset | top-k. |
| `--min-p F` | per preset | min-p. |
| `--repeat-penalty F` | 1.04 | Repetition penalty — anti-loop default; pass 1.0 to disable. |
| `--frequency-penalty F` | 0.05 | Frequency penalty (`[0.0, 2.0]`). |
| `--presence-penalty F` | 0.1 | Presence penalty (`[-2.0, 2.0]`). |
| `--max-tokens N` | 12288 | Cap tokens per turn. |
| `--seed U32` | random | RNG seed. |
| `-c, --ctx N` | 262144 | Context size. |
| `--batch N` | = ctx | Logical batch size. |
| `--ngl N` | 99 | GPU layers. |
| `--split-mode, -sm MODE` | `none` | Multi-GPU split strategy: `none`, `layer`, `row`, `tensor`. |
| `--rope-scaling MODE` | `yarn` | RoPE scaling method: `none`, `linear`, `yarn`. |
| `--rope-scale F` | 2 | RoPE frequency scale factor. |
| `--yarn-orig-ctx N` | 131072 | YaRN original context size for scaling. |
| `-t, --threads N` | hw cores | CPU threads. |
| `--no-tools` | off | Skip the built-in toolbelt. |
| `--sandbox DIR` | — | Enable the unified `fs` tool scoped to `DIR`. |
| `--allow-bash` | off | Register `bash`. |
| `--no-python` | python3 on | Drop the auto-registered `python3` tool. |
| `--external-tools DIR` | — | Load `EASYAI-*.tools` manifests. |
| `--memory DIR` | — | Enable persistent memory (alias `--RAG`). |
| `-ctk, --cache-type-k TYPE` | `f16` | K-cache dtype. |
| `-ctv, --cache-type-v TYPE` | `f16` | V-cache dtype. |
| `-nkvo, --no-kv-offload` | off | Keep KV cache on CPU. |
| `--kv-unified` | off | Single unified KV buffer. |
| `--override-kv K=T:V` | — | GGUF metadata override (repeatable). |

### Example apps (lib API demos)

Three small binaries under `services/` show the lib API in
context. They take minimal flags — the real config happens in
the C++ source as fluent setter chains. Read these as the
canonical "how do I use the lib?" answer.

| Binary | Min flags | Purpose |
|---|---|---|
| `easyai-chat` | `-m PATH` OR `--url BASE`, `[--system TEXT]` | One-shot chat over Engine OR Client (auto-picks). |
| `easyai-agent` | `-m PATH`, `[-c CTX]`, `[-ngl N]` | Tiny agentic-loop demo with tool registration. |
| `easyai-recipes` | `-m PATH` | Five recipes (chat, persona, REPL, tools, agent loop). |

### Library API — `easyai::Agent`

The 30-second front door. Construct, optionally chain a few
fluent setters, call `ask()`. Header:
[`include/easyai/agent.hpp`](include/easyai/agent.hpp).

| Method | Type | Default | What it does |
|---|---|---|---|
| `Agent(model_path)` | ctor | — | Local model. |
| `Agent::remote(base_url, api_key="")` | static | — | Remote endpoint. |
| `.system(prompt)` | `string` | — | System prompt. |
| `.sandbox(dir)` | `string` | — | Enable `*_file` scoped to `dir`. |
| `.allow_bash(on=true)` | `bool` | off | Register `bash`. |
| `.preset(name)` | `string` | `precise` | Sampling profile. |
| `.remote_model(id)` | `string` | — | Remote model id (remote mode only). |
| `.temperature(t) / .top_p(p) / .top_k(k) / .min_p(p)` | scalar | per preset | Sampling overrides. |
| `.on_token(cb)` | `function` | — | Streaming-token callback. |
| `.ask(text)` | call | — | One-shot turn; runs tool dispatch inline. |
| `.reset()` | call | — | Wipe history. |
| `.last_error()` | accessor | — | Diagnostic. |
| `.backend()` | accessor | — | Escape hatch to the underlying `Backend &`. |

### Library API — `easyai::Engine` (local llama.cpp)

Full local engine. Header:
[`include/easyai/engine.hpp`](include/easyai/engine.hpp).

| Method | Type | Default | What it does |
|---|---|---|---|
| `.model(gguf_path)` | `string` | — | GGUF file. |
| `.context(n) / .batch(n)` | `int` | 262144 / = ctx | KV / logical batch size. |
| `.gpu_layers(n)` | `int` | 99 | 99 = all layers offloaded, 0 = CPU only. |
| `.threads(n) / .threads_batch(n)` | `int` | hw / = threads | CPU threads. |
| `.seed(u32)` | `uint32_t` | random | RNG seed. |
| `.system(prompt)` | `string` | — | System prompt. |
| `.temperature(t) / .top_p(p) / .top_k(k) / .min_p(p)` | scalar | 0.2 / 0.92 / 50 / 0.03 | Sampling. |
| `.repeat_penalty(r)` | `float` | 1.04 | Repetition penalty (multiplicative on recent logits) — anti-loop default. Set to 1.0 to disable. |
| `.frequency_penalty(f)` | `float` | 0.05 | Frequency penalty (additive, scales with count, `[0.0, 2.0]`). |
| `.presence_penalty(p)` | `float` | 0.1 | Presence penalty (additive, fixed cost per token-already-seen, OpenAI semantics, range `[-2.0, 2.0]`). Pairs well with `repeat_penalty=1.0` on long agentic flows. See [`design.md` §4b](design.md#4b-sampling-and-the-penalty-stack). |
| `.max_tokens(n)` | `int` | 12288 | Per-turn cap. |
| `.tool_choice_auto / .tool_choice_required / .tool_choice_none` | call | auto | Tool-choice mode. |
| `.parallel_tool_calls(on)` | `bool` | off | Run every tool call the model emits in one turn (max 10, extras dropped with a log line) instead of only the first. easyai-server turns this on. |
| `.verbose(on)` | `bool` | off | Engine debug logs. |
| `.max_tool_hops(n)` | `int` | 8 | Agentic-loop cap (bumped to 99999 with `bash`). |
| `.retry_on_incomplete(on)` | `bool` | on | Auto-retry "announce-only" turns. |
| `.max_incomplete_retries(n)` | `int` | 10 | Retry budget; 0 disables. |
| `.stop_at_ctx_pct(pct)` | `int` | 100 | Hard ceiling on context fill; 0 disables. |
| `.cache_type_k(name) / .cache_type_v(name)` | `string` | `f16` | KV-cache dtype. |
| `.no_kv_offload(on) / .kv_unified(on)` | `bool` | off | KV placement / layout. |
| `.add_kv_override(spec)` | `string` | — | GGUF metadata override (repeatable). |
| `.flash_attn(on) / .use_mlock(on) / .use_mmap(on)` | `bool` | auto/off/on | Compute / memory. |
| `.memory_mode(mode)` | `string` | `auto` | `gpu` (all weights in GPU memory), `paged` (MoE experts read from the mmap'd GGUF on demand, GPU cache of hot experts), `auto` (paged only when the weights exceed memory). `memory_info()` reports the outcome and the pager's counters. |
| `.expert_cache_mb(mb) / .expert_prefetch(on)` | `long long` / `bool` | -1 / on | Paged mode: GPU hot-expert cache size (-1 auto, 0 off) and read-ahead of routed experts. |
| `.numa(strategy)` | `string` | off | `distribute` / `isolate` / `numactl` / `""`. |
| `.split_mode(mode)` | `string` | `none` | Multi-GPU split: `none`, `layer`, `row`, `tensor`. |
| `.rope_scaling(mode)` | `string` | `yarn` | RoPE scaling: `none`, `linear`, `yarn`. |
| `.rope_freq_scale(f)` | `float` | 2 | RoPE frequency scale factor. |
| `.yarn_orig_ctx(n)` | `int` | 131072 | YaRN original context size. |
| `.enable_thinking(on)` | `bool` | on | Chat-template thinking flag. |
| `.add_tool(t) / .clear_tools()` | call | — | Tool registration. |
| `.on_token(cb) / .on_tool(cb) / .on_hop_reset(cb) / .on_incomplete_retry(cb)` | callback | — | Streaming hooks. |
| `.load() / .reset() / .clear_kv()` | call | — | Lifecycle. |
| `.set_sampling(t,p,k,m)` | call | — | Re-sample mid-conversation. |
| `.push_message(role, content, [tool_name, tool_call_id])` | call | — | Append history without generating. |
| `.replace_history(messages)` | call | — | Full-fidelity history replay. |
| `.chat(text) / .chat_continue() / .generate_one() / .generate()` | call | — | Inference primitives. |
| `.request_cancel() / .clear_cancel() / .cancel_requested()` | call | — | Thread-safe cancel. |
| `.last_error() / .last_was_ctx_full() / .turns() / .tools() / .backend_summary() / .n_ctx() / .model_path() / .perf_data() / .perf_reset()` | accessor | — | Introspection. |

### Library API — `easyai::Client` (remote OpenAI-compat)

Remote counterpart of `Engine`. Tools execute LOCALLY in the
consumer process. Header:
[`include/easyai/client.hpp`](include/easyai/client.hpp).

| Method | Type | Default | What it does |
|---|---|---|---|
| `.endpoint(url)` | `string` | — | `http(s)://host[:port]`. |
| `.api_key(key)` | `string` | — | Bearer token. |
| `.timeout_seconds(s)` | `int` | 86400 (24h) | Connect+read timeout — sized for multi-hour agentic sessions. |
| `.http_retries(n)` | `int` | 5 | Extra attempts on transient HTTP failures (pre-stream only — never retries mid-stream). 0 disables. Each retry logs to stderr. |
| `.verbose(v)` | `bool` | off | Log SSE lines to stderr. |
| `.log_file(fp)` | `FILE*` | — | Tee every HTTP transaction. |
| `.max_reasoning_chars(n)` | `int` | 0 (off) | Abort SSE when reasoning > N chars. |
| `.retry_on_incomplete(v)` | `bool` | on | Auto-retry "announce-only" turns. |
| `.stop_at_ctx_pct(pct)` | `int` | 100 | Bail when server-reported `ctx_used/n_ctx` exceeds. |
| `.max_tool_hops(n)` | `int` | 8 | Agentic-loop cap. |
| `.tls_insecure(v) / .ca_cert_path(path)` | `bool` / `string` | off / system | HTTPS-only TLS knobs. |
| `.model(id)` | `string` | — | Request body `model` field. |
| `.system(prompt)` | `string` | — | System prompt(s). |
| `.temperature(t) / .top_p(v) / .top_k(v) / .min_p(v)` | scalar | server | Sampling. |
| `.repeat_penalty(v)` | float | 1.04 | Repetition penalty — anti-loop default; `1.0` disables. |
| `.frequency_penalty(v) / .presence_penalty(v)` | float | server | OpenAI-shape penalties. |
| `.seed(s)` | `long long` | -1 | -1 = randomise. |
| `.max_tokens(n)` | `int` | server | Cap. |
| `.stop(sequences)` | `vector<string>` | — | Stop strings. |
| `.extra_body_json(raw)` | `string` | — | Free-form JSON merged into request body. |
| `.add_tool(t) / .clear_tools() / .tools()` | call | — | Tool registration. |
| `.on_token(cb) / .on_reason(cb) / .on_tool(cb)` | callback | — | Streaming hooks. |
| `.chat(text) / .chat_continue() / .clear_history()` | call | — | Inference + history. |
| `.list_models / .list_remote_tools / .health / .metrics / .props / .set_preset` | call | — | Direct endpoint helpers. |
| `.request_cancel() / .clear_cancel() / .cancel_requested()` | call | — | Thread-safe cancel. |
| `.last_error() / .last_turn_was_incomplete() / .last_ctx_used() / .last_n_ctx() / .last_ctx_pct() / .last_was_ctx_full()` | accessor | — | Introspection. |

### Library API — `easyai::cli::Toolbelt`

Canonical agent toolset, fluently configured. Replaces the
"copy the same `if (sandbox.empty()) … else …` block five times"
pattern. Header: [`include/easyai/cli.hpp`](include/easyai/cli.hpp).

| Method | Default | What it does |
|---|---|---|
| `.sandbox(dir)` | `""` | Root for the unified `fs` tool (empty = no fs tool). |
| `.allow_fs(on)` | on | Register the unified `fs` tool (off in server unless `--allow-fs`). |
| `.allow_bash(on)` | off | Register `bash` (also bumps `max_tool_hops` to 99999). |
| `.with_plan(plan)` | — | Register the planning tool backed by a `Plan&`. |
| `.no_web(on)` | off | Drop the unified `web` tool. |
| `.no_datetime(on)` | off | Drop `datetime`. |
| `.use_google(on)` | off | Enable engine=`"google"` inside `web` (env vars required at apply-time). |
| `.tools()` | — | Materialise `vector<Tool>`. |
| `.apply(engine) / .apply(client)` | — | Register on the consumer + bump hops if bash. |

### Sampling — what each knob does

At every step the model emits a probability distribution over the whole
vocabulary (~100k+ tokens). These knobs decide how a token is picked
from it. They work in sequence: the *cutters* (`top_k`, `top_p`,
`min_p`) narrow the candidate pool over the raw distribution, then
`temperature` controls how randomly the final token is drawn from the
survivors.

* **`temperature`** — the focus-vs-risk dial; divides the logits before
  softmax. `→ 0` is greedy (always the top token: deterministic, can
  repeat). `0.2–0.5` keeps the model tight on format, syntax, and
  facts. `1.0` is the model's unmodified distribution. `> 1.0` flattens
  the curve so unlikely tokens get a real chance — more varied and
  creative, but more prone to error and incoherence. This is the main
  *behaviour* dial.
* **`top_k`** — a *fixed* cut of the tail: keep only the K
  most-probable tokens, discard the rest. Non-adaptive — it always cuts
  at K whether the model is certain or unsure. A cheap guardrail
  against ever picking junk from the long tail.
* **`top_p`** (nucleus) — an *adaptive* cut: keep the smallest set of
  top tokens whose probabilities sum to P. Adapts to confidence — when
  the model is sure (one token at 0.9) the nucleus is tiny; when it's
  unsure (mass spread wide) the nucleus is large. Cuts the tail
  proportionally.
* **`min_p`** — also adaptive, but anchored to the *top* token instead
  of cumulative mass: keep tokens with `prob ≥ min_p × prob_of_top`.
  `min_p 0.1` keeps anything within 10× of the best; `min_p 0.5` keeps
  only what's within 2× — aggressive, very focused output.

**How they interact.** They stack. Tightening all of them at once (low
`top_k` + low `top_p` + low `temperature`) is redundant — they do the
same job and you over-constrain into robotic output. Practical rule:
pick *one* adaptive cutter (`top_p ~0.9–0.95` **or** `min_p ~0.05–0.1`),
leave `top_k` generous as a cheap backstop, and use `temperature` as
the real behaviour dial.

**How to tune.**
* *Code, agentic / tool-calling, structured output, factual Q&A* — low
  `temperature` (0.2–0.6) and a tight tail cut. High temperature on
  code means syntax errors, hallucinated APIs, broken tool calls.
* *Creative writing, brainstorming* — higher `temperature` (0.8–1.2),
  looser cutters.
* *Heavily quantised models* — be more conservative (lower
  `temperature`, tighter cut). Quantisation already adds noise to the
  logits; high temperature amplifies that noise into real errors.

The presets below are just curated combinations of these four knobs —
e.g. `precise` (the project default) encodes `temp 0.2, top_p 0.92,
top_k 50, min_p 0.03`.

### Sampling presets

Named profiles applied via `--preset NAME` (binaries) or
`Engine::set_sampling()` / `easyai::find_preset()` (lib). Numbers are
baselines; `<preset> <number>` overrides temperature only. The
project-wide **default is `precise`** — tuned for code, math, and
factual Q&A, the dominant use case for a tool-calling agent. Override
when you need looser sampling.

| Name | temp | top_p | top_k | min_p | Behaviour | Pick when… |
|---|---|---|---|---|---|---|
| `deterministic` | 0.0 | 1.0 | 1 | 0.00 | Greedy: always picks the single most likely token. Same prompt → byte-identical answer every time. No randomness, no exploration. | You need reproducibility (CI, benchmarks, eval harnesses), or when even tiny variation breaks downstream parsing. |
| `precise` (default) | 0.2 | 0.92 | 50 | 0.03 | Sticks to high-confidence tokens. Concise, follows instructions tightly, rarely contradicts itself or invents facts. Slightly wider candidate pool than before (top_k 50, min_p 0.03) for more natural phrasing while staying deterministic enough for stable tool calls. | Code generation, math, factual Q&A, knowledge tools, tool-calling agents, structured output (JSON/SQL/cypher), anything you'd want to be "right" rather than "interesting". |
| `balanced` | 0.7 | 0.92 | 50 | 0.03 | A bit of variety while still mostly committing to the most-likely answer. Phrasing varies between runs; the substance shouldn't. | General-purpose chat, summarisation, casual Q&A, anywhere you want natural-sounding prose without surprises. |
| `creative` | 1.0 | 0.92 | 50 | 0.03 | More phrasing variety, occasional surprising word choices, willingness to take a less-obvious angle. | Brainstorming, fiction, marketing copy, ideation, anything where "interesting" beats "literal". |
| `wild` | 1.4 | 0.98 | 60 | 0.00 | Maximum entropy. Frequently picks low-probability tokens; can wander off-topic, contradict itself, hallucinate. | Pure exploration, "show me something I wouldn't have thought of", stylistic experiments. Don't ship it. |

Aliases (case-insensitive) recognised by `find_preset()`:
`exact`→`precise`, `default`→`balanced`, `fun`→`creative`,
`chaos`→`wild`, `greedy`→`deterministic`.

Switching at runtime — three paths, same effect:

```bash
# CLI flag (start or restart)
easyai-server --preset creative
easyai-local  --preset balanced

# Server endpoint (live, no restart)
curl -s -X POST http://localhost:8080/v1/preset \
     -H 'Content-Type: application/json' \
     -d '{"preset":"creative"}'

# easyai-cli helper
easyai-cli --url $URL --set-preset creative
```

The webui's preset bar uses the same endpoint — clicking a button
shifts every subsequent request server-wide. INI form for persistence
is `[ENGINE] preset = precise` (see
[`easyai-server.md`](easyai-server.md) §1).

Header: [`include/easyai/presets.hpp`](include/easyai/presets.hpp).

---

## Why try it

**Your assistant. Your tools. Your hardware. No cloud subscription,
no API bill, no data leaving the box.**

* **Runs on a Raspberry Pi.** Bonsai 8B Q1_0 weighs in at ~1.2 GB
  resident. A Pi 4 (8 GB) or any Pi 5 holds it with a 4 K context
  comfortably — and one install script puts a chat server at
  `http://pi-ai.local` for everyone on your home network.

* **Runs on your Mac.** Same one-script flow, Metal on Apple
  Silicon, full webui at `http://localhost:8080`. No Docker, no
  Conda, no Python venv. Uninstall is `rm -rf` of the checkout.

* **Plugs into the AI apps you already use.** OpenAI-compatible
  (`/v1/chat/completions`) — Claude Code, the OpenAI SDK,
  LiteLLM, LangChain, LobeChat, OpenWebUI all point at it without
  any easyai-specific configuration. Ollama-compat shims
  (`/api/tags`, `/api/show`) cover clients that prefer that shape.

* **Speaks MCP.** Claude Desktop, Cursor, Continue and any other
  Model Context Protocol client auto-discovers the tool catalogue.
  **Write one tool — every AI app on your machine can call it.**

* **Long-term memory built in.** Seven keyword-only knowledge tools
  (`knowledge_save`, `knowledge_append`, `search_knowledge`,
  `knowledge_load`, `knowledge_list`, `knowledge_delete`,
  `keywords_knowledge`) the agent uses to save, append (grow what
  you already know about the user without losing the previous body),
  search, load, list, delete, and inventory its own knowledge. It's
  a passive RAG technique — one human-readable Markdown file per
  entry, `cat`, `vim`, `grep` it. No vector DB to babysit.

* **Operator-defined tool packs.** Drop a JSON manifest in
  `/etc/easyai/external-tools/`, the agent picks it up at startup.
  Give the model exactly the powers it needs (a database probe, a
  deploy command, a metrics query) without ever flipping
  `--allow-bash`.

* **Safe defaults.** No filesystem, no shell, no writes — until
  you opt in. Every privileged opt-in is logged at startup with
  sanity warnings (shell wrappers, world-writable binaries,
  dynamic-linker env passthrough). Three rounds of security
  audits in [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md).

* **A C++17 framework, not a wrapper.** Three lines wrap
  llama.cpp into a real agent. Fluent builder for tools, full
  sampling control, streaming callbacks, plan tool, named
  sampling presets. Link `libeasyai`, ship one binary.

* **Ops-ready.** Prometheus `/metrics`, Bearer auth, systemd unit
  with `mlock` + `LimitMEMLOCK=infinity`, flash-attn, KV-cache
  quantisation (`q8_0` / `q4_0` / `iq4_nl`), per-request body
  cap, slow-loris timeouts. The Linux installer handles the whole
  Debian/Ubuntu deploy in one command.

### Get going in 60 seconds

```sh
# Raspberry Pi 4 / Pi 5 (Pi OS 64-bit) — your LAN's AI appliance:
git clone https://github.com/solariun/easy && cd easy
sudo ./scripts/install_easyai_pi.sh
# → http://pi-ai.local on every device on your network

# Mac (Apple Silicon or Intel):
git clone https://github.com/solariun/easy && cd easy
./scripts/install_easyai_macos.sh
# → http://localhost:8080

# Linux server (Debian / Ubuntu):
git clone https://github.com/solariun/easy && cd easy
sudo ./scripts/install_easyai_server.sh --model /path/to/your.gguf
# → http://0.0.0.0:80 with full systemd + auth + Prometheus metrics
```

Then open the URL in any browser, or point your favourite OpenAI
client at the same address. That's it.

---

## At a glance

The pitch in three lines:

```cpp
#include "easyai/easyai.hpp"

int main() {
    easyai::Agent a("models/qwen2.5-1.5b-instruct.gguf");
    std::cout << a.ask("What time is it in Tokyo right now?") << "\n";
}
```

That's the whole thing.  Construct an `Agent`, ask, print.  Default
toolset (datetime + the unified `web` tool) is already wired in;
the `fs` tool and `bash` stay off until you opt in.  Remote endpoints
work the same way:

```cpp
auto a = easyai::Agent::remote("http://127.0.0.1:8080/v1");
a.system("Be terse.")
 .on_token([](auto p){ std::cout << p << std::flush; });
a.ask("Summarise this commit.");
```

When you outgrow the 3-line shape, the same library exposes every
layer below — Tier 2 fluent builders (`Toolbelt`, `Streaming`),
Tier 3 explicit composables (`Engine`, `Client`, `Backend`,
`Tool::builder`), Tier 4 raw escape hatches (`Agent::backend()`,
llama.cpp handles).  Higher tiers are implemented on top of lower
ones — no parallel codepaths — so Tier 1 stays trustworthy as the
project evolves.

```cpp
// Tier 2 example: wire the canonical toolset onto an Engine in
// three fluent lines instead of seven add_tool calls.
easyai::Engine engine;
engine.model("models/qwen2.5-1.5b-instruct.gguf").gpu_layers(99).context(4096);

easyai::cli::Toolbelt()
    .sandbox   ("/srv/data")    // enables the unified `fs` tool (read/write/list/glob/grep)
    .allow_bash()                // enables bash + bumps max_tool_hops to 99999
    .apply     (engine);

engine.load();
engine.chat("Find all .md files larger than 1 KB and summarise them.");
```

`Engine::chat()` runs the **full** tool-call/tool-result loop for you — up to
8 hops by default (lift the cap with `engine.max_tool_hops(N)` for shell-driven
flows, or just register `bash` and the helpers do it for you).

Tool definitions are 6 lines:

```cpp
engine.add_tool(
    easyai::Tool::builder("flip_coin")
        .describe("Returns 'heads' or 'tails' uniformly at random.")
        .handle([](const easyai::ToolCall &) {
            return easyai::ToolResult::ok((std::rand() & 1) ? "heads" : "tails");
        })
        .build());
```

---

## What's in the box

### Library (`libeasyai`, link target `easyai::engine`)

* `easyai::Engine` — high-level wrapper around llama.cpp's model + context +
  sampler + chat templates. Fluent setters, RAII-owned native resources.
* `easyai::Tool` — name + description + JSON-schema params + handler. Builder
  API generates the schema for you.
* `easyai::Plan` — agent-friendly checklist with one multi-action tool
  (add / start / done / list).  Pluggable into `Engine` or `Client`; fires a
  callback on every mutation so you can render live.
* `easyai::tools::*` — built-in tools:
  * `datetime` (no deps)
  * `web` — unified search + fetch (`action="search"` / `"fetch"`).
    Search engine selectable: `"auto"` (default; cascades google →
    brave → ddg-lite → bing → ddg, returning the first that succeeds
    — Brave carries the keyless niche-query case since Bing RSS
    ignores quoted phrases and rare named entities, DDG Lite picks up
    when Brave's burst budget is gone, and Bing carries the keyless
    workhorse case for ordinary queries), or pin one explicitly:
    `"google"` (Google Custom Search JSON API, opt-in via the
    `google_enabled` ctor flag and the GOOGLE_API_KEY + GOOGLE_CSE_ID
    env vars), `"brave"` (Brave HTML scrape, keyless), `"ddg-lite"`
    (DuckDuckGo Lite endpoint with a Netscape Communicator 4.79 UA,
    keyless, page 1 only), `"bing"` (Bing RSS feed, keyless),
    `"ddg"` (DuckDuckGo HTML scrape, keyless). Page-based pagination
    on search; byte-window pagination on fetch. libcurl required at
    build time.
  * `fs` — unified filesystem (`action="read"` / `"write"` / `"list"`
    / `"glob"` / `"grep"` / `"check_path"` / `"cwd"` / `"sandbox"`),
    sandboxed to a root directory you provide; the model sees a
    virtual `/`-rooted filesystem (real sandbox path is hidden).
  * `bash` — shell command runner. `/bin/sh -c`, cwd pinned to the
    sandbox root, stdout/stderr merged + capped, configurable timeout.
    Honest about what it is: NOT a hardened sandbox — runs with your
    user privileges. Opt-in.
* `easyai::presets` — named sampling profiles
  (`deterministic / precise / balanced / creative / wild`) plus a tiny parser
  that turns chat lines like `"creative 0.9"` or `"/temp 0.5"` into sampling
  overrides.
* `easyai::ui` — terminal UI helpers (`Style`, `Spinner`, `StreamStats`).
  Auto-detect TTY, honour `NO_COLOR`, heartbeat-driven spinner so the
  glyph keeps animating during long tool calls.
* `easyai::text` — small string helpers (`punctuate_think_tags`,
  `slurp_file`, `prompt_wants_file_write` heuristic).
* `easyai::log` — `set_file(FILE*)` + `write(fmt, ...)`: tee diagnostic
  output to stderr **and** an optional log file.
* `easyai::cli` — CLI infrastructure:
  * `Toolbelt` — fluent builder that registers the canonical agent
    toolset on an `Engine` or `Client` and bumps `max_tool_hops` to
    99999 when bash is enabled.
  * `open_log_tee / close_log_tee` — open `/tmp/<prefix>-<pid>-<epoch>.log`
    with header, register as the global log sink.
  * `validate_sandbox(path, &err)` — uniform "exists? is a dir?" check.
  * `client_has_tool(client, name)`, `print_models / print_local_tools /
    print_remote_tools / print_health / print_props / print_metrics /
    set_preset` — management subcommand helpers that drive an
    `easyai-server` from a one-line dispatcher.
* `easyai::Backend` (+ `LocalBackend`, `RemoteBackend`) — common
  interface for "give me a model, local or remote, with the same
  chat/reset/set_system shape".  Linking only `easyai::engine` gets
  you LocalBackend; adding `easyai::cli` adds RemoteBackend without
  duplicating the abstraction.
* `easyai::Agent` — the friendly Tier-1 façade over Backend.  3-line
  hello-world, fluent setters for system/sandbox/allow_bash/preset,
  and `backend()` as the escape hatch back to Tier 3 power.

### Library (`libeasyai-cli`, link target `easyai::cli`)

* `easyai::Client` — same fluent API shape as `Engine`, but the model runs on
  a remote `/v1/chat/completions` endpoint and **tools execute locally**.
  Configures HTTP transport (`endpoint`, `api_key`, `timeout_seconds`,
  `verbose`) plus the full sampling/penalty surface (`temperature`, `top_p`,
  `top_k`, `min_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`,
  `seed`, `max_tokens`, `stop(vector)`, `extra_body_json`).
  Engine-side also exposes `split_mode`, `rope_scaling`, `rope_freq_scale`,
  `yarn_orig_ctx` for multi-GPU and context-extension tuning.  Streaming
  callbacks (`on_token`, `on_reason`, `on_tool`) and an agentic multi-hop
  loop mirror `Engine::chat_continue` semantics.
* Direct-endpoint helpers — `list_models`, `list_remote_tools`, `health`,
  `metrics`, `props`, `set_preset` — let downstream apps script and
  introspect an `easyai-server` without ever touching curl.

### Binaries

#### Tool gating across all three CLIs

All three example CLIs (`easyai-local`, `easyai-cli`, `easyai-server`)
follow the same gating model. Default is **safe**: no filesystem access,
no shell.

| Flag                  | What it enables                                                         |
|-----------------------|-------------------------------------------------------------------------|
| (no flag)             | `datetime` and the unified `web` tool (action=`search` / `fetch`) only. |
| `--sandbox <dir>`     | The unified `fs` tool (action=`read` / `write` / `list` / `glob` / `grep` / `check_path` / `cwd` / `sandbox`), all scoped to `<dir>`. The CLIs `chdir` into `<dir>` so `fs(action="cwd")` reports the sandbox path back to the model. |
| `--allow-bash`        | `bash` (run `/bin/sh -c`). cwd = `--sandbox <dir>` if given, otherwise the binary's CWD. NOT a hardened sandbox — runs with your user privileges. Also bumps the agentic-loop `max_tool_hops` to 99999 (bash flows naturally span many turns). |
| `--use-google`        | Enables `engine="google"` inside the unified `web` tool (Google Custom Search JSON API), and lets the default `engine="auto"` cascade try google as its first hop. Requires `GOOGLE_API_KEY` and `GOOGLE_CSE_ID` env vars. Counts against your Google quota — free tier is 100 queries/day per key. Without this flag (or without the env vars), the auto cascade silently skips google and falls through to brave → ddg-lite → bing → ddg. |
| `--external-tools <dir>` | Load every `EASYAI-<name>.tools` file in `<dir>` as an operator-defined tool pack. Per-file fault isolation (a bad file is logged + skipped, the agent still starts). Spawns via `fork`+`execve` — never a shell. **This is the supported way to give the model focused powers without flipping `--allow-bash`.** See [`EXTERNAL_TOOLS.md`](EXTERNAL_TOOLS.md). |
| `--memory <dir>`      | Enable the agent's persistent **memory** (search / store / append / recall / update / forget) — a passive RAG technique over keyword-indexed Markdown files. Registers seven keyword-only knowledge tools: `knowledge_save`, `knowledge_append` (grow an existing memory without losing its body), `search_knowledge`, `knowledge_load`, `knowledge_list`, `knowledge_delete`, `keywords_knowledge` — each memory one Markdown file in `<dir>`. Keywords are sorted and joined by `_` to form the filename. Entries whose keywords start with `fix-` are immutable: pass `fix=true` on `knowledge_save` to mint one. `--RAG` is still accepted as a back-compat alias. The systemd-installed server passes this by default (`/var/lib/easyai/rag`). See [`RAG.md`](RAG.md). |
| `--mcp <url>`         | Connect to a remote MCP server as a CLIENT (e.g. another `easyai-server` or `easyai-mcp-server`). The upstream's tool catalogue is fetched via `tools/list` and merged into the local one; each remote tool's handler proxies `tools/call` back to it. Local tool names win on collision (remote dup skipped with a warning). Pair with `--mcp-token <token>` when the upstream requires bearer auth. |
| `--no-local-tools`    | Skip the LOCAL built-in toolbelt entirely (datetime, web, fs, bash, ...). Useful when you want ONLY external tools, ONLY the knowledge tools, or ONLY tools fetched via `--mcp`. Does NOT disable the MCP client — that's controlled by `--mcp`. **Renamed from `--no-tools`.** |

#### Single config file: `/etc/easyai/easyai.ini`

The systemd-installed server reads every operator-tunable knob —
host, port, alias, sandbox, memory dir, KV cache types, mlock, flash-attn,
threads, MCP auth, the works — from one INI file. **CLI flags on the
unit override INI values; INI overrides hardcoded defaults.** So
tweak the file + restart, no `systemctl edit` cadence:

```ini
[SERVER]
host       = 0.0.0.0
port       = 80
alias      = EasyAi
mcp_auth   = on              ; require Bearer on /mcp

[ENGINE]
ngl        = 99              ; offload all layers to GPU
flash_attn = on
mlock      = on
ctx_size   = 262144
cache_type_k = q8_0
cache_type_v = q8_0
frequency_penalty = 0.05
split_mode     = none         ; none | layer | row | tensor
rope_scaling   = yarn         ; none | linear | yarn
rope_freq_scale = 2
yarn_orig_ctx  = 131072

[MODEL_deepseek]              ; per-model profile — matches any GGUF
temperature = 0.15            ; whose resolved filename contains
top_k       = 30              ; "deepseek" (case-insensitive)

[MODEL_qwen]
temperature = 0.25
repeat_penalty = 1.08

[MCP_USER]
gustavo    = REPLACE-WITH-OPENSSL-RAND-HEX-32
```

`[MODEL_<pattern>]` sections let you override any `[ENGINE]` key for
specific models. The `<pattern>` is matched case-insensitively as a
substring against the resolved model filename; when multiple sections
match, the longest pattern wins. Precedence: CLI > MODEL_ > ENGINE >
hardcoded default.

Full key reference + worked examples: [`easyai-server.md`](easyai-server.md) §1.

#### easyai-server speaks **MCP** — every tool also reachable from Claude Desktop / Cursor / Continue

`easyai-server` exposes its full tool catalogue (built-ins + the knowledge tools + every operator-defined `--external-tools` pack) via the **Model Context Protocol** at `POST /mcp`. Other AI applications connect, list, and dispatch:

```
Claude Desktop ──► [stdio bridge] ──► POST /mcp ──┐
Cursor          ─────────────────────► POST /mcp ──┤── easyai-server
Continue        ─────────────────────► POST /mcp ──┘   (one tool catalogue,
                                                        many consumers)
```

You build the tools once. Your knowledge tools, your deploy CLI, your monitoring queries — written ONCE for your easyai-server — become available in every AI app you already use. No plugin per app.

```sh
# List tools the server is exposing right now
curl -fsS http://localhost/mcp -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | jq '.result.tools[] | .name'
```

It also speaks the **OpenAI** (`/v1/chat/completions`, `/v1/models`) and **Ollama** (`/api/tags`, `/api/show`) list-models APIs so OpenAI-SDK, LangChain, LiteLLM, LobeChat, OpenWebUI, etc. auto-discover the loaded model and chat without any easyai-specific configuration.

Full guide: [`MCP.md`](MCP.md). Bridge script for Claude Desktop: `scripts/mcp-stdio-bridge.py`.

#### Why `--memory` makes the agent useful

Without long-term memory, every session starts from zero: the model
re-derives your preferences, re-learns your project, re-asks the same
questions. With `--memory`, the model decides what's worth remembering
and writes it to a directory of small Markdown files — a passive RAG
technique, no embedding model or vector store. Next session, it
searches by keyword, finds what its past self saved, and picks up
where you left off.

```
> "I prefer terse responses in PT-BR."
[model: knowledge_save(keywords=["user","prefs","locale"], content="...")]

[next session]
> "build easyai on the AI box"
[model: search_knowledge(keywords=["easyai"]) → finds your saved build recipe]
[model loads it and answers in your style]
```

The dir is at `/var/lib/easyai/rag/` on the installed server. You
can `cat`, `vim`, `grep`, hand-author entries, back it up with `tar`
— it's a directory of plain text files. The model is the curator;
you, the operator, can read and edit anything it decided to keep.
(`--RAG` still works as a back-compat alias for `--memory`.)

Future evolution (see `RAG.md`): progressive recall on session start,
automatic document ingestion, per-user namespaces. The on-disk format
won't change.

#### Why `--external-tools` is the answer to "give the model more power"

Most agent frameworks force a binary choice: either you ship the model
with the tools the framework's authors thought of, or you give it a
generic shell. The framework's authors don't know about your internal
deploy CLI, your jq wrappers, your monitoring queries — and a generic
shell is a structurally unsafe surface no matter how careful you are.

easyai's `--external-tools` is the missing third option. Drop a JSON
file in the configured directory:

```json
{
  "version": 1,
  "tools": [
    {
      "name": "deploy_status",
      "description": "Status of one of our services in the control plane.",
      "command": "/opt/internal/bin/deploy-cli",
      "argv": ["status", "--", "{service}"],
      "parameters": {
        "type": "object",
        "properties": { "service": {"type":"string"} },
        "required": ["service"]
      },
      "timeout_ms": 10000,
      "max_output_bytes": 32768,
      "cwd": "$SANDBOX",
      "env_passthrough": ["DEPLOY_TOKEN"]
    }
  ]
}
```

Restart the server. The model can now ask for `deploy_status(service:"billing-api")`. The framework guarantees:

- **No shell.** `fork` + `execve` directly. The model's argument fills exactly one argv slot — `; rm -rf /` cannot escape it.
- **No PATH-hijack.** Absolute command paths are mandatory and validated at load.
- **No quoting bugs.** Whole-element placeholders only; `--flag={x}` is rejected at load (split into `["--flag","{x}"]`).
- **Schema-validated arguments.** Type errors rejected before `fork()`.
- **Bounded resources.** Timeout, output size, env-var inheritance, fd inheritance — every channel capped.
- **Per-file fault isolation.** A typo in `EASYAI-experimental.tools` doesn't prevent `EASYAI-system.tools` from loading.
- **Operator/user collaboration.** Drop additional `EASYAI-*.tools` files in the dir and they appear after a restart. Different teams can own different files. `chmod o-w` enforced at the directory level.
- **Sanity-check warnings at load.** Wrap a shell? Let the model influence `LD_PRELOAD`? Manifest world-writable? You'll see it in the startup log.

The default install creates `/etc/easyai/external-tools/` empty — drop your first `.tools` file in and you're live. Full guide and ten worked recipes in [`EXTERNAL_TOOLS.md`](EXTERNAL_TOOLS.md).

#### `easyai-local`

```
easyai-local -m model.gguf [-s system.txt] [--ngl 99] [--no-tools]
              [--sandbox DIR] [--allow-bash]
```

Local-only REPL.  Type any line to talk; type any of these to control the engine:

| Command                | Effect                                                                |
|------------------------|-----------------------------------------------------------------------|
| `precise`              | Switch to the `precise` preset                                        |
| `creative 0.9`         | Switch to `creative`, override temperature to 0.9                     |
| `/temp 0.5`            | Set temperature only                                                  |
| `/system <text>`       | Replace system prompt and clear history                               |
| `/reset`               | Clear conversation history                                            |
| `/tools`               | List currently-registered tools                                       |
| `/help`                | Show all presets                                                      |
| `/quit`                | Leave                                                                 |

Loads a `system.txt` if you pass `-s`; this is the *server-default* system
prompt (in the CLI's case, just the system prompt for that REPL session).

#### `easyai-server`

```
easyai-server -m model.gguf [-s system.txt] [--port 8080] [--ngl 99]
              [--sandbox DIR] [--allow-bash]
```

OpenAI-compatible HTTP server. Endpoints:

| Verb | Path                       | Notes                                                                                         |
|------|----------------------------|-----------------------------------------------------------------------------------------------|
| GET  | `/`                        | Embedded single-file webui (chat + preset bar)                                                |
| GET  | `/health`                  | JSON status (model, backend, tool count, ambient preset)                                      |
| GET  | `/v1/models`               | Lists the loaded model in OpenAI format                                                       |
| POST | `/v1/chat/completions`     | OpenAI-shape request, including optional `tools`, `temperature`, `top_p`, `top_k` overrides   |
| POST | `/v1/preset`               | `{"preset":"creative"}` — change the ambient preset for the webui                             |

**The killer feature** — when a *client* (Claude Code, an OpenAI SDK, LiteLLM,
LangChain…) posts its **own** `system` message and/or **own** `tools` to
`/v1/chat/completions`, those win for that single request:

* Client provides `tools` → easyai forwards generated tool calls back to the
  client and *does not* dispatch them locally. The client controls the loop.
* Client provides no `tools` → easyai uses its own toolbelt and runs the
  multi-hop loop server-side, returning the final assistant message.

Either way the server-supplied `system.txt` is used **only** when the request
doesn't already include a `system` message.

This makes `easyai-server` look like a real OpenAI-compatible backend to any
client that expects one.

---

## Meet Deep — the default assistant persona

A fresh `easyai-server` boots up as **Deep** — an expert system
engineer who answers from CHECKED FACTS, not impressions.  Built into
the default system prompt so a small open-weights model behaves like
an engineer instead of a chatbot from minute one.

Deep's operating loop is: **TIME → THINK → PLAN → EXECUTE → VERIFY**.

- **Time first.** Any question that touches "now", "today", a
  deadline, a release version, or a fact that could have changed
  since training cutoff → `datetime` is the first tool call.  Anchors
  the rest of the turn to the real wall clock.
- **Think.** State the goal, identify what's known vs. needs lookup,
  what could go wrong.
- **Plan.** Multi-step tasks call `plan(action='add', text=…)` first
  so the user can see and intervene live.  The model uses
  `plan(action='update', id=…, status='working'|'done'|'error')`
  to advance steps and `action='delete'` to retire abandoned ones
  (rendered struck through, not removed). Statuses:
  `pending | working | done | error | deleted`. Batch via the
  `items` array (max 20).
- **Execute.** Every registered tool is fair game.
- **Verify.** Before claiming success — does the file exist? does
  the test pass? does the URL really say that?  When in doubt, run
  another tool instead of guessing.

Old behaviour rules carry over: `RULE 1` (execute or answer, never
just announce), `web(action="search") → web(action="fetch")`
mandatory, citations stick to the URL actually fetched.

Operators who want a different persona pass `--system "<text>"` or
`-s persona.txt` — Deep is the default, not a hardcoded identity.

---

## Quick start

```
develop/
├── easyai/        # this project
├── llama.cpp/     # cloned next to it (https://github.com/ggml-org/llama.cpp)
└── whisper.cpp/   # optional, voice transcription (https://github.com/ggml-org/whisper.cpp)
```

```bash
cd easyai
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # see "Build for your hardware" below
cmake --build build -j

# Local REPL with everything wired up
./build/easyai-local -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf

# Agentic REPL talking to a remote OpenAI-compatible endpoint
./build/easyai-cli --url http://127.0.0.1:8080
./build/easyai-cli --url https://api.openai.com/v1 \
                   --api-key $OPENAI_API_KEY --model gpt-4o-mini

# One-shot mode (great in scripts — banners on stderr, model text on stdout)
./build/easyai-local -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf -p "What is 2+2?"
result=$(./build/easyai-cli --url http://127.0.0.1:8080 --no-reasoning -p "summarise this commit")

# Open http://127.0.0.1:8080 in a browser
./build/easyai-server -m models/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

Point any OpenAI client at it:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"easyai","messages":[{"role":"user","content":"Hi!"}]}'
```

For Claude Code (or any tool that takes an OpenAI-compatible base URL), set
`http://127.0.0.1:8080/v1` as the base. Any tools the client declares will
be forwarded; any tools it doesn't declare will use the server's toolbelt.

### Selective builds — only what you need

Every target is independent.  Configure once, then build whichever
subset matters for your situation:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release           # configure once

# Just the engine library (libeasyai.so + headers):
cmake --build build -j --target easyai

# Just the OpenAI-protocol client library (libeasyai-cli.so):
cmake --build build -j --target easyai_cli

# Just the agentic remote CLI (links libeasyai-cli):
cmake --build build -j --target easyai-cli

# Just the local-only REPL (links libeasyai):
cmake --build build -j --target easyai-local

# Just the server:
cmake --build build -j --target easyai-server

# Drop the service apps entirely (lib-only consumers):
cmake -S . -B build -DEASYAI_BUILD_SERVICES=OFF
cmake --build build -j

# Drop the embedded webui from easyai-server (smaller binary):
cmake -S . -B build -DEASYAI_BUILD_WEBUI=OFF
cmake --build build -j

# Drop libcurl-using tools (the `web` tool's search and fetch actions):
cmake -S . -B build -DEASYAI_WITH_CURL=OFF

# Model-free unit tests (reasoning-effort ladder against real Jinja templates):
cmake -S . -B build -DEASYAI_BUILD_TESTS=ON && cmake --build build && ctest --test-dir build
cmake --build build -j

# Clean rebuild from scratch:
rm -rf build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Just delete object files but keep configuration:
cmake --build build --target clean
```

After `cmake --install build --prefix /usr/local`, downstream projects
can `find_package(easyai 0.1 REQUIRED)`:

```cmake
# Your CMakeLists.txt:
find_package(easyai 0.1 REQUIRED)
add_executable(myapp main.cpp)
target_link_libraries(myapp PRIVATE
    easyai::engine    # libeasyai.so — local llama.cpp wrapper
    easyai::cli       # libeasyai-cli.so — OpenAI-protocol client
)
```

Both targets export their public include directory and `cxx_std_17`
feature, so consumers don't need any extra include flags.

### Build for your hardware

Pick the matching configure command for your machine; rebuild with
`cmake --build build -j`.

| Hardware                                  | Configure command                                                                  | Notes                                                                                |
|-------------------------------------------|------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------|
| **Apple Silicon / Intel Mac (Metal)**     | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`                                   | Metal is auto-detected on macOS — nothing extra to set.                              |
| **NVIDIA GPU (CUDA)**                     | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON`                    | Needs the CUDA Toolkit (`nvcc`). Optionally pin GPU arch with `-DCMAKE_CUDA_ARCHITECTURES=89`. |
| **AMD / Intel / cross-vendor (Vulkan)**   | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON`                  | Needs the Vulkan SDK on Linux/Windows. Works on AMD RX/Pro, Intel Arc, NVIDIA too. A distro `glslc` that is too old silently drops llama.cpp's int8-dot / bf16 / fp8 / fp4 shaders (`int dot: 0` in the log); add `-DVulkan_GLSLC_EXECUTABLE=<LunarG SDK>/x86_64/bin/glslc` — the installer does this for you. |
| **AMD on Linux (ROCm/HIP)**               | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1100` | Replace the gfx ID with your card's. Requires ROCm 6+.                                |
| **CPU-only (any OS)**                     | `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release`                                   | Then run with `-ngl 0` (CLI/server) or `.gpu_layers(0)` (lib).                       |

Add `-DGGML_OPENBLAS=ON` (Linux) or `-DGGML_BLAS=ON` (macOS uses Accelerate
automatically) for a faster CPU prompt-eval path.

If both Metal and CUDA libraries are present (rare), keep one and disable
the other explicitly with `-DGGML_METAL=OFF` / `-DGGML_CUDA=OFF`.

### Web search

`web(action="search")` with the default `engine="auto"` cascades through
five backends and returns the first one that succeeds:

1. **Google CSE** — only if `--use-google` is passed AND `GOOGLE_API_KEY`
   + `GOOGLE_CSE_ID` are set; if any are missing this hop is silently
   skipped (not a failure).
2. **Brave HTML** — `search.brave.com/search?q=…`. Keyless HTML SSR,
   ~20 results per page. The keyless engine that best understands the
   full query — unlike Bing RSS (which strips quoted phrases and rare
   named entities, returning Wikipedia about Santiago de Compostela
   for `"Santiago Cavalcante" PNUD`), Brave honours the whole query.
   Downside: throttles single IPs aggressively (HTTP 429 after a
   small burst), and its Svelte CSS classes rotate between deploys
   (the scraper anchors on stable hooks, so hash rotation alone
   won't break it; a structural markup rewrite will).
3. **DDG Lite** — `lite.duckduckgo.com/lite/?q=…` accessed with a
   Netscape Communicator 4.79 (Windows NT 5.0) User-Agent. Keyless,
   ~10 results per query, **page 1 only**. The Netscape UA matters:
   DDG Lite is the no-JS endpoint maintained for old browsers and
   accessibility, so DDG serves it without the anti-bot challenge
   when the UA obviously can't run JS. Result quality is comparable
   to Brave for entity queries (returns the actual LinkedIn / Google
   Scholar / Brazilian profile hits for `"Santiago Cavalcante" PNUD`)
   and isn't rate-limited the way Brave is — so it's the workhorse
   when Brave's burst budget runs out.
4. **Bing RSS** — `www.bing.com/search?q=…&format=rss`. Keyless,
   captcha-free XML feed maintained for legitimate feed consumers.
   Caps at ~10 results per query and ignores pagination, but stable
   and fast for ordinary keyword queries.
5. **DuckDuckGo HTML scrape** — `html.duckduckgo.com/html/`. Keyless,
   the historical default, kept as last resort because DDG's anti-bot
   heuristics now return an "anomaly" page (HTTP 202, no results) for
   most server IPs (the modern endpoint is gated even though the Lite
   endpoint isn't).

Pin a specific backend with `engine="google"` / `"brave"` /
`"ddg-lite"` / `"bing"` / `"ddg"` when you want to bypass the cascade
(useful for diagnosis: "does ddg still work from this box?"). The
output's `engine: <name>` header line tells the model which backend
actually answered.

---

## Documentation

* [`manual.md`](manual.md) — hands-on developer manual.  Includes a
  step-by-step **"Recipe book — write your first tools"** chapter
  (section 3.8) that walks through `services/recipes.cpp` line by
  line in a friendly, accessible style.  Best place to start if you
  want to extend easyai with your own services.
* [`design.md`](design.md) — architecture, data flow, why we build on top of
  `common/` instead of just `include/llama.h`.
* [`scripts/install_easyai_server.sh`](scripts/install_easyai_server.sh) —
  one-shot Debian/Ubuntu installer; **drop-in replacement** for the
  `install_llama_server.sh` workflow. Clones llama.cpp + easyai, builds
  with the right backend (auto-detects Vulkan / CUDA / ROCm / CPU),
  creates a system user + `/var/lib/easyai`, drops a hardened systemd
  unit with mlock + flash-attn + q8_0 KV cache + Bearer auth +
  Prometheus `/metrics`. Accepts every flag the original took
  (`--with-mcp`, `--draft-model`, `--webui-title`, etc.) — built-in
  features become no-ops with a friendly warning so existing automation
  keeps working.

---

## Memory hygiene

Every native resource is owned by a smart pointer or a value type with a
custom destructor:

* `Engine` — `std::unique_ptr<Impl>` pImpl pattern. The `Impl` destructor
  frees the sampler explicitly; the model, context, and chat-templates are
  unique-pointer-owned.
* `easyai-server` — single `std::unique_ptr<ServerCtx>` lives for the
  process lifetime. A `std::mutex` serialises the engine across httplib's
  worker threads.
* HTTP handlers cap request bodies at 8 MiB (configurable via `--max-body`)
  and catch every `std::exception` at the boundary so a malformed request
  cannot tear down the server.
* No raw `new`/`delete` anywhere in `src/` or `services/`.

---

## License

Inherits the MIT license of llama.cpp. See `LICENSE`.
