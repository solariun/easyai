// =============================================================================
//  easyai-server — OpenAI-compatible HTTP server backed by an easyai::Engine.
//
//  Goals
//  -----
//   * Drop-in compatibility with anything that speaks /v1/chat/completions
//     (Claude Code's `--api-base`, OpenAI clients, LiteLLM, LangChain…).
//   * "Competitor" semantics: when the *client* posts its own `system` message
//     and `tools`, those win for that single request — the server-side defaults
//     are only used when the request omits them.
//   * Built-in toolbelt (datetime / web / fs / bash / rag) auto-
//     dispatched server-side when the client does NOT provide tools.
//   * Friendly preset commands ("precise", "creative 0.9", "/temp 0.5") inside
//     the user message — the server peels them off, applies them, then
//     forwards the rest of the message to the model.
//   * Tiny single-file webui at GET /  with a slider + preset buttons.
//
//  Memory hygiene
//  --------------
//   * One Engine, guarded by std::mutex so requests serialise cleanly across
//     httplib's worker threads (no concurrent llama_decode allowed).
//   * Per-request: history is *replaced*, not appended — no unbounded growth
//     across HTTP calls.
//   * Default tool list is owned by the Server (a vector<Tool> built once),
//     and we never share Tool objects across mutated requests; we copy the
//     vector contents into the engine before each call.
//   * Maximum request body size is clamped (default 8 MiB) so a hostile or
//     buggy client cannot RAM-bomb the process.
//   * Catches std::exception at every HTTP boundary so a malformed request
//     can never tear down the server.
//   * No raw new/delete anywhere in this file.  shared_ptr only where lambdas
//     actually need to extend lifetime past handler return.
// =============================================================================

#include "easyai/easyai.hpp"
#include "easyai/models_dashboard.hpp"   // native MODELS dashboard engine
#include "easyai/stt.hpp"                // voice transcription (whisper.cpp)
#include "easyai/tts.hpp"                // text-to-speech (piper / say / espeak-ng child process)
#include "easyai/assistant.hpp"          // the built-in voice assistant ([ASSISTANT]), audio devices, Kokoro voice catalogue

#include <random>             // session-token generation for the /models gate
#include <filesystem>         // ai.gguf symlink re-point on model hot-swap

// llama.cpp common — for incremental chat parsing during SSE streaming.
// Not part of easyai's public API; the server is allowed to reach in.
#include "chat.h"
#include "common.h"

#include "httplib.h"          // vendored by llama.cpp
#include "nlohmann/json.hpp"  // vendored by llama.cpp

#if defined(EASYAI_BUILD_WEBUI)
// Each *.hpp declares  unsigned char NAME[]  +  unsigned int NAME_len
// where NAME is the filename with '.' / '-' replaced by '_' (xxd convention).
#include "webui_index.html.hpp"
#include "webui_bundle.js.hpp"
#include "webui_bundle.css.hpp"
#include "webui_loading.html.hpp"
#include "webui_models.html.hpp"
#include "easyai/settings.hpp"     // the one description of easyai.ini (src/settings.cpp)
#include "inix/Editor.h"           // third_party/INIx: the configurator's requests   // the sober MODELS dashboard, served at /models
#endif

// Brand asset — the AI Box favicon, served at /favicon[.ico|.svg]. Kept
// inline as a raw string literal (not xxd-generated) so the bytes are
// auditable in source and the build skips one codegen step. The canonical
// copy lives at `webui/AI-brain.svg` for external use (docs, external
// rebrand, etc.); this constant is the build-baked source of truth.
constexpr std::string_view kBrandSvg = R"SVG(<svg xmlns="http://www.w3.org/2000/svg" viewBox="-50 -50 300 300" width="300" height="300" role="img" aria-label="AI BOX">
  <title>AI BOX</title>
  <defs>
    <linearGradient id="ai_box_gradient" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%"   stop-color="#1de9b6"/>
      <stop offset="100%" stop-color="#2196f3"/>
    </linearGradient>
    <filter id="ai_box_aura" x="-10%" y="-10%" width="120%" height="120%">
      <feGaussianBlur in="SourceAlpha" stdDeviation="1" result="haloBlur"/>
      <feFlood flood-color="#00bcd4" flood-opacity="0.6" result="haloColor"/>
      <feComposite in="haloColor" in2="haloBlur" operator="in" result="halo"/>
      <feMerge>
        <feMergeNode in="halo"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
  </defs>

  <g filter="url(#ai_box_aura)">
    <!-- Outer rounded-square ring (transparent middle via even-odd fill) -->
    <path fill="url(#ai_box_gradient)" fill-rule="evenodd" d="M 50 0 H 150 A 50 50 0 0 1 200 50 V 150 A 50 50 0 0 1 150 200 H 50 A 50 50 0 0 1 0 150 V 50 A 50 50 0 0 1 50 0 Z M 56 31 H 144 A 25 25 0 0 1 169 56 V 144 A 25 25 0 0 1 144 169 H 56 A 25 25 0 0 1 31 144 V 56 A 25 25 0 0 1 56 31 Z"/>

    <!-- Center mark -->
    <rect x="69" y="69" width="62" height="62" rx="13" ry="13" fill="url(#ai_box_gradient)"/>
  </g>
</svg>
)SVG";

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <initializer_list>
#include <map>
#include <thread>
#include <dirent.h>      // opendir/readdir for fd-count
#include <sys/resource.h>// getrusage, RLIMIT_NOFILE
#include <sys/time.h>    // gettimeofday for /proc/stat deltas
#include <unistd.h>      // chdir
#include <vector>

// chat.h used to leak a `using json = nlohmann::ordered_json` alias;
// upstream llama.cpp no longer does, so declare it here explicitly.
// ordered_json keeps object keys in insertion order — matters for the
// stable field ordering llama-server-compatible clients expect.
using nlohmann::ordered_json;
using json = nlohmann::ordered_json;

// ============================================================================
// Inline webui
// ----------------------------------------------------------------------------
// A self-contained <500-line single-file chat UI. Talks to /v1/chat/completions
// via the OpenAI shape (no streaming for simplicity — it polls one full reply
// per submit).  The preset bar applies its values CLIENT-SIDE — it sets the
// slider numbers and sends them as temperature/top_p/top_k in each request
// body; it does NOT POST /v1/preset. So if the server was launched with a
// concrete (authoritative) preset, these sliders are ignored server-side.
// ============================================================================
constexpr char kWebUI[] = R"HTML(<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__EASYAI_TITLE__</title>
<link rel="icon" href="/favicon">
<!-- Optional rich-rendering libs (used when reachable; fallback otherwise) -->
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark.min.css">
<style>
:root {
  --bg: #0b0d10;
  --bg-elev: #14181e;
  --bg-elev2: #1a1f27;
  --bg-input: #0f1318;
  --bg-hover: #1c2129;
  --border: #2a313b;
  --border-hi: #3a414b;
  --text: #e6edf3;
  --text-dim: #8b949e;
  --text-faint: #5b626a;
  --accent: #1f6feb;
  --accent-hi: #2f7ffb;
  --accent-dim: #1f6feb33;
  --tool: #4fb0ff;
  --tool-bg: #102230;
  --think: #b97df3;
  --think-bg: #1a1330;
  --good: #3fb950;
  --bad: #f85149;
  --warn: #d29922;
  --shadow: 0 4px 20px rgba(0,0,0,.4);
}
*, *::before, *::after { box-sizing: border-box; }
html, body { margin: 0; height: 100vh; overflow: hidden; }
body {
  font: 14px/1.5 -apple-system, BlinkMacSystemFont, "SF Pro Text", system-ui,
        "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  background: var(--bg);
  color: var(--text);
  -webkit-font-smoothing: antialiased;
}

/* ---------- layout shell ------------------------------------------------ */
#app { display: grid; grid-template-columns: 260px 1fr; height: 100vh; }
#app.no-sidebar { grid-template-columns: 0 1fr; }
@media (max-width: 760px) {
  #app { grid-template-columns: 0 1fr; }
  #app.show-sidebar { grid-template-columns: 240px 1fr; }
}

/* ---------- sidebar ----------------------------------------------------- */
aside#sidebar {
  background: var(--bg-elev);
  border-right: 1px solid var(--border);
  display: flex; flex-direction: column;
  overflow: hidden;
  transition: width .15s ease;
}
.no-sidebar #sidebar { display: none; }
@media (max-width: 760px) { #sidebar { display: none; } .show-sidebar #sidebar { display: flex; } }

#sidebar .head {
  padding: .55rem .55rem; border-bottom: 1px solid var(--border);
  display: flex; gap: .4rem; align-items: center;
}
#newChatBtn {
  flex: 1; background: transparent; color: var(--text);
  border: 1px dashed var(--border-hi); border-radius: 6px;
  padding: .45rem .6rem; font: inherit; cursor: pointer;
  display: flex; align-items: center; gap: .4rem;
  transition: background .12s, border-color .12s;
}
#newChatBtn:hover { background: var(--bg-hover); border-color: var(--accent); }
#newChatBtn .plus { font-weight: 700; color: var(--accent); }

#convList { list-style: none; margin: 0; padding: .35rem; overflow-y: auto; flex: 1; }
.conv-item {
  display: flex; align-items: center; gap: .4rem;
  padding: .45rem .55rem; border-radius: 6px;
  cursor: pointer; color: var(--text-dim); font-size: .85rem;
  position: relative;
}
.conv-item:hover { background: var(--bg-hover); color: var(--text); }
.conv-item.active { background: var(--accent-dim); color: var(--text); }
.conv-item .title { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.conv-item .stamp { font-size: .68rem; color: var(--text-faint); flex-shrink: 0; }
.conv-item .del {
  display: none; background: none; border: 0; color: var(--text-dim);
  font-size: .9rem; cursor: pointer; padding: 0 .2rem; line-height: 1;
}
.conv-item:hover .del { display: inline-block; }
.conv-item .del:hover { color: var(--bad); }

#sidebar .foot {
  border-top: 1px solid var(--border); padding: .45rem .55rem;
  font-size: .7rem; color: var(--text-faint);
  display: flex; align-items: center; gap: .4rem;
}

/* ---------- main / header ----------------------------------------------- */
main { display: flex; flex-direction: column; min-width: 0; }
header.topbar {
  padding: .55rem .85rem;
  background: var(--bg-elev);
  border-bottom: 1px solid var(--border);
  display: flex; align-items: center; gap: .55rem; flex-wrap: wrap;
}
header.topbar h1 { font-size: 1rem; margin: 0; font-weight: 600; letter-spacing: .01em; }
.pill {
  font-size: .7rem; color: var(--text-dim);
  padding: .15rem .55rem; border: 1px solid var(--border); border-radius: 999px;
  white-space: nowrap;
}
.icon-btn {
  background: transparent; color: var(--text-dim); border: 1px solid transparent;
  border-radius: 6px; padding: .25rem .45rem; cursor: pointer; font-size: 1rem;
  transition: background .12s, color .12s, border-color .12s;
}
.icon-btn:hover { background: var(--bg-hover); color: var(--text); border-color: var(--border); }
.spacer { flex: 1; }

/* ---------- chat area --------------------------------------------------- */
#chat { flex: 1; overflow-y: auto; padding: 1.2rem 0 .8rem; }
.empty {
  height: 100%; display: flex; flex-direction: column; align-items: center; justify-content: center;
  color: var(--text-faint); padding: 2rem; text-align: center; gap: .6rem;
}
.empty h2 { color: var(--text-dim); font-weight: 500; margin: 0; }
.empty .ex { display: flex; flex-wrap: wrap; gap: .4rem; justify-content: center; max-width: 540px; }
.empty .ex button {
  background: var(--bg-elev); color: var(--text-dim);
  border: 1px solid var(--border); border-radius: 999px;
  padding: .35rem .8rem; font-size: .8rem; cursor: pointer;
}
.empty .ex button:hover { color: var(--text); border-color: var(--accent); }

.msg { max-width: 78ch; margin: 0 auto 1.4rem; padding: 0 1.2rem; }
.msg .role {
  font-size: .68rem; color: var(--text-faint); text-transform: uppercase;
  letter-spacing: .08em; margin-bottom: .25rem;
  display: flex; align-items: center; gap: .5rem;
}
.msg .role .actions { margin-left: auto; opacity: 0; transition: opacity .12s; }
.msg:hover .role .actions { opacity: 1; }
.msg .role .actions button {
  background: none; border: 0; color: var(--text-dim); padding: 0 .3rem;
  cursor: pointer; font-size: .75rem; border-radius: 3px;
}
.msg .role .actions button:hover { color: var(--text); background: var(--bg-hover); }

.msg.user .body {
  background: #0d2543; border: 1px solid #1f4a77;
  padding: .6rem .85rem; border-radius: 8px;
  white-space: pre-wrap; word-wrap: break-word;
}

.msg.assistant .content { padding: .15rem 0; word-wrap: break-word; overflow-wrap: anywhere; }
.msg.assistant .content p { margin: .35rem 0; }
.msg.assistant .content p:first-child { margin-top: 0; }
.msg.assistant .content p:last-child  { margin-bottom: 0; }
.msg.assistant .content h1, .msg.assistant .content h2, .msg.assistant .content h3 {
  font-size: 1rem; margin: 1rem 0 .35rem; font-weight: 600;
}
.msg.assistant .content h1 { font-size: 1.15rem; }
.msg.assistant .content h2 { font-size: 1.05rem; }
.msg.assistant .content ul, .msg.assistant .content ol { padding-left: 1.4rem; margin: .35rem 0; }
.msg.assistant .content li { margin: .15rem 0; }
.msg.assistant .content blockquote {
  border-left: 3px solid var(--border); margin: .4rem 0; padding: .1rem .8rem; color: var(--text-dim);
}
.msg.assistant .content pre {
  background: #0a0d11; border: 1px solid var(--border);
  padding: .65rem .8rem; border-radius: 6px;
  overflow-x: auto; font-size: .85em; line-height: 1.45; margin: .5rem 0;
}
.msg.assistant .content code {
  background: var(--bg-input); padding: .1rem .35rem;
  border-radius: 3px; font-size: .88em;
  font-family: ui-monospace, "SF Mono", Menlo, monospace;
}
.msg.assistant .content pre code { background: transparent; padding: 0; font-size: 1em; }
.msg.assistant .content img { max-width: 100%; height: auto; border-radius: 6px; margin: .4rem 0; }
.msg.assistant .content a { color: var(--accent); text-decoration: none; }
.msg.assistant .content a:hover { text-decoration: underline; }
.msg.assistant .content table { border-collapse: collapse; margin: .5rem 0; }
.msg.assistant .content th, .msg.assistant .content td {
  border: 1px solid var(--border); padding: .25rem .5rem; font-size: .9em;
}
.msg.assistant .content th { background: var(--bg-elev); font-weight: 600; }

/* thinking + tool cards keep their own visual identity */
.thinking {
  border: 1px solid var(--think-bg); background: var(--think-bg);
  border-left: 3px solid var(--think); border-radius: 6px;
  margin: .5rem 0; padding: .35rem .6rem; font-size: .85em; color: var(--text-dim);
}
.thinking summary {
  cursor: pointer; color: var(--think); font-weight: 600;
  outline: none; user-select: none; list-style: none;
}
.thinking summary::-webkit-details-marker { display: none; }
.thinking summary::before { content: "▸ "; color: var(--think); font-weight: 700; }
.thinking[open] summary::before { content: "▾ "; }
.thinking[open] summary { margin-bottom: .4rem; }
.thinking .think-body {
  white-space: pre-wrap; font-family: ui-monospace, "SF Mono", Menlo, monospace;
  font-size: .82rem; line-height: 1.5; max-height: 24em; overflow-y: auto;
}

.tool-card {
  border: 1px solid var(--tool-bg); background: var(--tool-bg);
  border-left: 3px solid var(--tool); border-radius: 6px;
  margin: .5rem 0; padding: .45rem .65rem;
  font-family: ui-monospace, "SF Mono", Menlo, monospace; font-size: .8rem;
}
.tool-card.error { border-left-color: var(--bad); background: #22151a; }
.tool-card .head { display: flex; align-items: baseline; gap: .4rem; flex-wrap: wrap; }
.tool-card .name { color: var(--tool); font-weight: 600; }
.tool-card.error .name { color: var(--bad); }
.tool-card .args { color: var(--text-dim); word-break: break-all; }
.tool-card .result {
  color: var(--text); margin-top: .35rem; white-space: pre-wrap;
  max-height: 16em; overflow-y: auto; padding-top: .35rem;
  border-top: 1px dashed var(--border);
}
.tool-card .result.pending { color: var(--text-dim); font-style: italic; }

.cursor {
  display: inline-block; width: .5em; height: 1em;
  background: var(--text); animation: blink 1s steps(1, end) infinite;
  vertical-align: text-bottom; margin-left: 1px;
}
@keyframes blink { 50% { opacity: 0; } }

.stats {
  font-size: .68rem; color: var(--text-faint); margin-top: .35rem;
  font-family: ui-monospace, "SF Mono", Menlo, monospace;
}
.error-msg {
  color: var(--bad); background: #22151a;
  border: 1px solid #6a2a31; border-radius: 6px;
  padding: .5rem .7rem; font-size: .9em;
}

/* ---------- input bar --------------------------------------------------- */
#inputWrap {
  border-top: 1px solid var(--border); background: var(--bg-elev);
  padding: .55rem .85rem .7rem; position: relative;
}
#inputBar { display: flex; gap: .45rem; align-items: flex-end; }
#textArea {
  flex: 1; resize: none; min-height: 2.4rem; max-height: 30vh;
  padding: .55rem .7rem;
  background: var(--bg-input); color: var(--text);
  border: 1px solid var(--border); border-radius: 8px;
  font: inherit; line-height: 1.5;
}
#textArea:focus { outline: 2px solid var(--accent-dim); border-color: var(--accent); }
#micBtn {
  background: var(--bg-elev, #222); color: var(--text); border: 1px solid var(--border, #444);
  border-radius: 8px; padding: 0 .7rem; cursor: pointer; height: 2.4rem; align-self: flex-end;
}
#micBtn.rec { background: #b42318; color: #fff; border-color: #b42318; }
#micBtn:disabled { opacity: .45; cursor: not-allowed; }
#sendBtn, #stopBtn {
  background: var(--accent); color: #fff; border: 0;
  border-radius: 8px; padding: 0 1.05rem; cursor: pointer; font-weight: 600;
  height: 2.4rem; align-self: flex-end;
}
#sendBtn:hover { background: var(--accent-hi); }
#sendBtn:disabled { opacity: .55; cursor: wait; }
#stopBtn { background: var(--bad); }
#stopBtn:hover { filter: brightness(1.1); }
#settingsToggle, #sidebarToggle {
  background: var(--bg-input); color: var(--text-dim);
  border: 1px solid var(--border); border-radius: 8px;
  padding: 0 .65rem; cursor: pointer; font-size: 1rem;
  height: 2.4rem; align-self: flex-end;
}
#settingsToggle:hover, #sidebarToggle:hover { background: var(--bg-hover); color: var(--text); }
#settingsToggle.active { color: var(--accent); border-color: var(--accent); }

#settingsHint {
  color: var(--text-faint); font-size: .68rem; padding-top: .3rem;
  display: flex; gap: 1rem; flex-wrap: wrap;
}
#settingsHint .pill { font-size: .65rem; padding: .05rem .45rem; cursor: pointer; }
#settingsHint .pill:hover { color: var(--text); border-color: var(--border-hi); }

/* settings popover */
#settingsPanel {
  position: absolute; bottom: calc(100% + 2px); right: .85rem;
  width: min(380px, calc(100vw - 1.7rem));
  background: var(--bg-elev2); color: var(--text);
  border: 1px solid var(--border-hi); border-radius: 10px;
  box-shadow: var(--shadow); padding: .7rem .85rem;
  display: none; z-index: 50;
}
#settingsPanel.open { display: block; }
#settingsPanel h3 {
  font-size: .82rem; margin: 0 0 .55rem; font-weight: 600;
  color: var(--text-dim); text-transform: uppercase; letter-spacing: .06em;
}
.preset-row {
  display: flex; flex-wrap: wrap; gap: .25rem;
  margin-bottom: .65rem;
}
.preset-row button {
  background: transparent; color: var(--text-dim);
  border: 1px solid var(--border); border-radius: 999px;
  padding: .25rem .65rem; cursor: pointer; font-size: .75rem;
}
.preset-row button:hover { background: var(--bg-hover); color: var(--text); }
.preset-row button.active { background: var(--accent); border-color: var(--accent); color: white; }
.slider-row {
  display: grid; grid-template-columns: 80px 1fr 56px;
  gap: .55rem; align-items: center; margin: .35rem 0;
  font-size: .82rem;
}
.slider-row label { color: var(--text-dim); }
.slider-row input[type=range] { width: 100%; accent-color: var(--accent); }
.slider-row input[type=number] {
  width: 100%; background: var(--bg-input); color: var(--text);
  border: 1px solid var(--border); border-radius: 4px; padding: .15rem .3rem;
  font: inherit; font-size: .82rem; text-align: right;
}
#settingsPanel .reset-link {
  font-size: .72rem; color: var(--text-dim); text-decoration: underline;
  background: none; border: 0; cursor: pointer; padding: 0; margin-top: .3rem;
}

/* small helper: invisible on narrow screens */
.hide-narrow { display: inline-flex; }
@media (max-width: 760px) { .hide-narrow { display: none; } }
</style></head>
<body>
<div id="app" class="show-sidebar">
  <aside id="sidebar">
    <div class="head">
      <button id="newChatBtn"><span class="plus">+</span> New chat</button>
    </div>
    <ul id="convList"></ul>
    <div class="foot">
      <span id="model" class="pill">…</span>
      <span id="backend" class="pill"></span>
      <span id="ntools" class="pill"></span>
    </div>
  </aside>

  <main>
    <header class="topbar">
      <button class="icon-btn" id="sidebarToggle" title="Toggle sidebar">☰</button>
      <h1>__EASYAI_TITLE__</h1>
      <span class="spacer"></span>
      <button class="icon-btn hide-narrow" id="thinkToggleHdr" title="Show / hide reasoning blocks">◐ thinking</button>
    </header>

    <div id="chat"></div>

    <div id="inputWrap">
      <div id="settingsPanel">
        <h3>preset</h3>
        <div class="preset-row" id="presetRow">
          <button data-p="auto" class="active">auto</button>
          <button data-p="deterministic">deterministic</button>
          <button data-p="precise">precise</button>
          <button data-p="balanced">balanced</button>
          <button data-p="creative">creative</button>
          <button data-p="wild">wild</button>
        </div>
        <h3>reasoning effort</h3>
        <div class="preset-row" id="effortRow">
          <button data-e="auto" class="active">auto</button>
          <button data-e="low">low</button>
          <button data-e="medium">medium</button>
          <button data-e="high">high</button>
          <button data-e="xhigh">xhigh</button>
          <button data-e="max">max</button>
        </div>
        <h3>sampling</h3>
        <div class="slider-row">
          <label for="sTemp">temperature</label>
          <input type="range" id="sTemp" min="0" max="2" step="0.05" value="0.7">
          <input type="number" id="sTempN" min="0" max="2" step="0.05" value="0.7">
        </div>
        <div class="slider-row">
          <label for="sTopP">top_p</label>
          <input type="range" id="sTopP" min="0" max="1" step="0.01" value="0.95">
          <input type="number" id="sTopPN" min="0" max="1" step="0.01" value="0.95">
        </div>
        <div class="slider-row">
          <label for="sTopK">top_k</label>
          <input type="range" id="sTopK" min="1" max="100" step="1" value="40">
          <input type="number" id="sTopKN" min="1" max="100" step="1" value="40">
        </div>
        <div class="slider-row">
          <label for="sMinP">min_p</label>
          <input type="range" id="sMinP" min="0" max="0.5" step="0.01" value="0.05">
          <input type="number" id="sMinPN" min="0" max="0.5" step="0.01" value="0.05">
        </div>
        <div class="slider-row">
          <label for="sMaxTok">max_tokens</label>
          <input type="range" id="sMaxTok" min="0" max="4096" step="64" value="0">
          <input type="number" id="sMaxTokN" min="0" max="32768" step="1" value="0">
        </div>
        <button class="reset-link" id="settingsReset">reset to balanced</button>
      </div>

      <div id="inputBar">
        <button id="settingsToggle" title="Sampling settings">⚙</button>
        <textarea id="textArea" rows="1" placeholder="Type a message…"></textarea>
        <button id="micBtn" title="Voice input (whisper)">🎤</button>
        <button id="stopBtn" hidden>stop</button>
        <button id="sendBtn">send</button>
      </div>

      <div id="settingsHint">
        <span>Ctrl/⌘+Enter to send</span>
        <span class="pill" data-quick="0">temp 0.0 (deterministic)</span>
        <span class="pill" data-quick="0.7">temp 0.7 (balanced)</span>
        <span class="pill" data-quick="1.0">temp 1.0 (creative)</span>
        <span style="color:var(--text-faint)">or inline: <code>creative 0.9 …</code></span>
      </div>
    </div>
  </main>
</div>

<!-- markdown lib (loaded async, with graceful fallback) -->
<script>__EASYAI_VISUAL_JS__</script>
<script>__EASYAI_VOICE_JS__</script>
<script src="https://cdn.jsdelivr.net/npm/marked@12/marked.min.js" defer></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js" defer></script>

<script>
"use strict";

// ============================================================================
//  helpers
// ============================================================================
const $  = (s, r=document) => r.querySelector(s);
const $$ = (s, r=document) => Array.from(r.querySelectorAll(s));
const escHTML = s => String(s).replace(/[&<>"']/g, c => ({
  '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'
}[c]));

function relTime(ts){
  const s = (Date.now() - ts) / 1000;
  if (s < 60)        return Math.floor(s) + 's';
  if (s < 3600)      return Math.floor(s/60) + 'm';
  if (s < 86400)     return Math.floor(s/3600) + 'h';
  if (s < 86400*7)   return Math.floor(s/86400) + 'd';
  return new Date(ts).toLocaleDateString();
}

// Tiny markdown fallback used when marked.js failed to load (offline boxes).
function tinyMD(s){
  if (!s) return '';
  let html = escHTML(s);
  const parked = [];
  const park = f => (parked.push(f), `\u0001${parked.length-1}\u0001`);
  html = html.replace(/```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g, (_, l, c) =>
    park(`<pre><code class="lang-${escHTML(l)}">${c}</code></pre>`));
  html = html.replace(/`([^`\n]+)`/g, (_, c) => park(`<code>${c}</code>`));
  html = html.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, t, u) =>
    park(`<a href="${u}" target="_blank" rel="noopener">${t}</a>`));
  html = html.replace(/\*\*([^\*\n]+?)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/(^|[^\*])\*([^\*\n]+?)\*(?!\*)/g, '$1<em>$2</em>');
  html = html.replace(/(\bhttps?:\/\/[^\s<]+?)([.,;:!?)\]]*)(?=\s|$)/g,
    (_, u, t) => park(`<a href="${u}" target="_blank" rel="noopener">${u}</a>`) + t);
  html = html.replace(/\n/g, '<br>');
  html = html.replace(/\u0001(\d+)\u0001/g, (_, i) => parked[+i]);
  return html;
}

function renderMD(s){
  if (window.marked) {
    try {
      // Configure once.
      if (!window._mdReady) {
        window.marked.setOptions({ breaks: true, gfm: true });
        window._mdReady = true;
      }
      let html = window.marked.parse(s || '');
      // Run highlight.js on freshly built code blocks, then turn complete
      // ```svg blocks into inline figures (see kEasyaiVisualJs).
      const tmp = document.createElement('div');
      tmp.innerHTML = html;
      if (window.hljs) {
        $$('pre code', tmp).forEach(b => {
          try { window.hljs.highlightElement(b); } catch {}
        });
      }
      return tmp.innerHTML;
    } catch (e) {
      console.warn('markdown fallback', e);
    }
  }
  return tinyMD(s);
}

// ============================================================================
//  IndexedDB-backed conversation storage
// ============================================================================
const DB_NAME = 'easyai';
const STORE   = 'conversations';

function openDB(){
  return new Promise((res, rej) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: 'id' });
    req.onsuccess = () => res(req.result);
    req.onerror   = () => rej(req.error);
  });
}
async function dbAll(){
  const db = await openDB();
  return new Promise((res, rej) => {
    const tx = db.transaction(STORE, 'readonly');
    const req = tx.objectStore(STORE).getAll();
    req.onsuccess = () => res(req.result || []);
    req.onerror   = () => rej(req.error);
  });
}
async function dbPut(conv){
  const db = await openDB();
  return new Promise((res, rej) => {
    const tx = db.transaction(STORE, 'readwrite');
    tx.objectStore(STORE).put(conv);
    tx.oncomplete = () => res();
    tx.onerror    = () => rej(tx.error);
  });
}
async function dbDel(id){
  const db = await openDB();
  return new Promise((res, rej) => {
    const tx = db.transaction(STORE, 'readwrite');
    tx.objectStore(STORE).delete(id);
    tx.oncomplete = () => res();
    tx.onerror    = () => rej(tx.error);
  });
}

// ============================================================================
//  app state
// ============================================================================
const state = {
  convs:        [],           // [{id, title, created, updated, messages, settings}]
  currentId:    null,
  showThinking: true,
  abort:        null,         // current AbortController
  settings: loadSettings(),   // sampling defaults persisted in localStorage
};

const PRESETS = {
  // `auto` mirrors the engine's default sampler — selecting it means
  // "let the model run at its own default". Same numbers as balanced.
  auto:          { temperature: 0.7, top_p: 0.95, top_k: 40, min_p: 0.05 },
  deterministic: { temperature: 0.0, top_p: 1.0, top_k: 1,  min_p: 0.0  },
  precise:       { temperature: 0.2, top_p: 0.95, top_k: 40, min_p: 0.10 },
  balanced:      { temperature: 0.7, top_p: 0.95, top_k: 40, min_p: 0.05 },
  creative:      { temperature: 1.0, top_p: 0.95, top_k: 40, min_p: 0.05 },
  wild:          { temperature: 1.4, top_p: 0.98, top_k: 60, min_p: 0.0  },
};

function loadSettings(){
  try {
    const j = JSON.parse(localStorage.getItem('easyai-settings') || '{}');
    return Object.assign({
      preset:       'auto',
      reasoning_effort: 'auto',   // 'auto' = server default (field omitted; server default is max)
      temperature:  PRESETS.auto.temperature,
      top_p:        PRESETS.auto.top_p,
      top_k:        PRESETS.auto.top_k,
      min_p:        PRESETS.auto.min_p,
      max_tokens:   0,            // 0 = no client cap
    }, j);
  } catch { return loadDefaultSettings(); }
}
function loadDefaultSettings(){
  return Object.assign({ preset:'auto', reasoning_effort:'auto', max_tokens: 0 }, PRESETS.auto);
}
function saveSettings(){ localStorage.setItem('easyai-settings', JSON.stringify(state.settings)); }

function newConv(){
  return {
    id: (crypto && crypto.randomUUID) ? crypto.randomUUID() : (Date.now() + '-' + Math.random()),
    title: 'New chat',
    created: Date.now(),
    updated: Date.now(),
    messages: [],
  };
}

async function loadAllConvs(){
  state.convs = (await dbAll().catch(() => [])).sort((a,b) => b.updated - a.updated);
  if (state.convs.length === 0) {
    const c = newConv();
    state.convs.push(c);
    state.currentId = c.id;
    await dbPut(c).catch(()=>{});
  } else {
    state.currentId = state.convs[0].id;
  }
}

const currentConv = () => state.convs.find(c => c.id === state.currentId);

// ============================================================================
//  rendering — sidebar
// ============================================================================
function renderSidebar(){
  const list = $('#convList');
  list.innerHTML = '';
  for (const c of state.convs) {
    const li = document.createElement('li');
    li.className = 'conv-item' + (c.id === state.currentId ? ' active' : '');
    li.innerHTML = `
      <span class="title"></span>
      <span class="stamp"></span>
      <button class="del" title="Delete">×</button>`;
    $('.title', li).textContent = c.title || 'untitled';
    $('.stamp', li).textContent = relTime(c.updated);
    li.onclick = e => {
      if (e.target.classList.contains('del')) return;
      switchConv(c.id);
    };
    $('.del', li).onclick = async () => {
      if (!confirm('Delete this conversation?')) return;
      await dbDel(c.id).catch(()=>{});
      state.convs = state.convs.filter(x => x.id !== c.id);
      if (state.currentId === c.id) {
        if (state.convs.length === 0) {
          const nc = newConv(); state.convs.push(nc); state.currentId = nc.id;
          await dbPut(nc).catch(()=>{});
        } else state.currentId = state.convs[0].id;
      }
      renderSidebar(); renderChat();
    };
    list.appendChild(li);
  }
}

function switchConv(id){
  if (state.abort) state.abort.abort();
  state.currentId = id;
  renderSidebar();
  renderChat();
}

async function startNewConv(){
  if (state.abort) state.abort.abort();
  const c = newConv();
  state.convs.unshift(c);
  state.currentId = c.id;
  await dbPut(c).catch(()=>{});
  renderSidebar();
  renderChat();
  $('#textArea').focus();
}

// ============================================================================
//  rendering — chat
// ============================================================================
const chatEl = $('#chat');

function renderChat(){
  const c = currentConv();
  chatEl.innerHTML = '';
  if (!c || c.messages.length === 0) {
    chatEl.innerHTML = `
      <div class="empty">
        <h2>How can I help?</h2>
        <div class="ex">
          <button data-pp="What time is it now?">What time is it now?</button>
          <button data-pp="Search the web for the latest llama.cpp release and summarise.">Latest llama.cpp release</button>
          <button data-pp="creative 0.9 write me a haiku about silicon">creative 0.9 haiku</button>
          <button data-pp="List the files in the current directory.">List files</button>
        </div>
      </div>`;
    $$('.empty .ex button').forEach(b => b.onclick = () => {
      $('#textArea').value = b.dataset.pp;
      $('#textArea').focus();
    });
    return;
  }
  for (const m of c.messages) renderMessage(m);
  chatEl.scrollTop = chatEl.scrollHeight;
}

function appendUserMsg(text){
  const el = document.createElement('div');
  el.className = 'msg user';
  el.innerHTML = `<div class="role">you</div><div class="body"></div>`;
  $('.body', el).textContent = text;
  chatEl.appendChild(el);
  chatEl.scrollTop = chatEl.scrollHeight;
  return el;
}

function renderMessage(m){
  if (m.role === 'user') {
    appendUserMsg(m.content);
    return;
  }
  if (m.role === 'assistant') {
    const turn = new AssistantTurn(state.showThinking, /*live=*/false);
    turn.raw = m.content || '';
    if (m.toolCards) {
      for (const t of m.toolCards) turn.replayToolCard(t);
    }
    turn.finish('stop');
  }
}

// ============================================================================
//  AssistantTurn — one streaming reply
// ============================================================================
class AssistantTurn {
  constructor(showThinking, live=true){
    this.raw = '';
    this.tokens = 0;
    this.startMs = performance.now();
    this.showThinking = showThinking;
    this.toolCards = [];          // {name, args, result, error}
    this.pendingByName = new Map();
    this._done = !live;

    this.el = document.createElement('div');
    this.el.className = 'msg assistant';
    this.el.innerHTML = `
      <div class="role">
        <span>assistant</span>
        <span class="actions">
          <button class="copy" title="Copy">copy</button>
        </span>
      </div>
      <div class="content"></div>
      <div class="stats"></div>`;
    this.contentEl = $('.content', this.el);
    this.statsEl   = $('.stats',   this.el);
    chatEl.appendChild(this.el);
    chatEl.scrollTop = chatEl.scrollHeight;

    $('.copy', this.el).onclick = () => {
      const t = this.finalText();
      navigator.clipboard?.writeText(t).catch(()=>{});
    };
  }

  addContent(piece){
    this.tokens += 1;
    this.raw += piece;
    this.render();
  }

  render(){
    // Split out <think>...</think> blocks; render content with markdown.
    let cleaned = '';
    const thinks = [];
    const re = /<think(?:ing)?>([\s\S]*?)(?:<\/think(?:ing)?>|$)/g;
    let m, last = 0;
    while ((m = re.exec(this.raw)) !== null) {
      cleaned += this.raw.slice(last, m.index);
      thinks.push(m[1]);
      last = m.index + m[0].length;
    }
    cleaned += this.raw.slice(last);

    let thinkEl = $(':scope > .thinking', this.el);
    if (thinks.length) {
      const txt = thinks.join('\n\n— —\n\n');
      if (!thinkEl) {
        thinkEl = document.createElement('details');
        thinkEl.className = 'thinking';
        if (this.showThinking) thinkEl.open = true;
        thinkEl.innerHTML = '<summary>Thinking</summary><div class="think-body"></div>';
        this.el.insertBefore(thinkEl, this.contentEl);
      }
      $('.think-body', thinkEl).textContent = txt;
    }

    this.contentEl.innerHTML = renderMD(cleaned) +
        (this._done ? '' : '<span class="cursor"></span>');
    // ```svg → inline figure now; ```mermaid → figure once the block has
    // settled (async, cached by text — see kEasyaiVisualJs).
    if (window.__easyaiRenderFigures) {
      try { window.__easyaiRenderFigures(this.contentEl); } catch {}
    }
    chatEl.scrollTop = chatEl.scrollHeight;
  }

  // server-side prompt-eval completion (mirrors llama-server's
  // "prompt eval time" stderr line).  Renders a single dim line
  // above the content area so the user sees the moment ingestion
  // finished and generation starts.  Replaces a previous prompt-
  // eval line in the same turn (multi-hop turns get one event per
  // generate() call; only the most recent matters for the user).
  addPromptEval(evt){
    let el = $(':scope > .prompt-eval', this.el);
    if (!el) {
      el = document.createElement('div');
      el.className = 'prompt-eval';
      el.style.cssText = 'margin:.4rem 0;padding:.2rem .55rem;'
        + 'border-left:2px solid #d29922;'
        + 'background:rgba(210,153,34,.08);'
        + 'border-radius:4px;font-size:.75rem;color:#d29922;'
        + 'font-family:ui-monospace,SFMono-Regular,Menlo,monospace;';
      this.el.insertBefore(el, this.contentEl);
    }
    const tps = evt.tokens_per_second || 0;
    const ms  = evt.prompt_ms || 0;
    const n   = evt.n_tokens   || 0;
    const cached = evt.n_cached || 0;
    el.textContent = '*  ' + n + ' tok'
      + (cached > 0 ? ' (' + cached + ' cached)' : '')
      + ' · ' + Math.round(ms) + ' ms · ' + tps.toFixed(1) + ' t/s';
  }

  // server-side tool dispatch — card with running placeholder
  addToolCall(evt){
    const card = document.createElement('div');
    card.className = 'tool-card';
    let argStr = '';
    try { argStr = JSON.stringify(JSON.parse(evt.arguments)); }
    catch { argStr = evt.arguments || ''; }
    card.innerHTML = `
      <div class="head">
        <span class="name"></span>
        <span class="args"></span>
      </div>
      <div class="result pending">…running…</div>`;
    $('.name', card).textContent = evt.name;
    $('.args', card).textContent = '(' + argStr + ')';
    this.el.insertBefore(card, this.contentEl);
    this.toolCards.push({ el: card, name: evt.name, args: argStr });
    if (!this.pendingByName.has(evt.name)) this.pendingByName.set(evt.name, []);
    this.pendingByName.get(evt.name).push(card);
    chatEl.scrollTop = chatEl.scrollHeight;
  }

  addToolResult(evt){
    const stack = this.pendingByName.get(evt.name);
    if (!stack || !stack.length) return;
    const card = stack.shift();
    const resEl = $('.result', card);
    resEl.classList.remove('pending');
    resEl.textContent = evt.content || '';
    if (evt.is_error) card.classList.add('error');
    // Keep a record for replay/persistence.
    const rec = this.toolCards.find(t => t.el === card);
    if (rec) { rec.result = evt.content || ''; rec.error = !!evt.is_error; }
  }

  // For client-tools mode (rare from the webui).
  addClientToolCalls(tcs){
    for (const tc of tcs) {
      if (!tc.function) continue;
      this.addToolCall({
        name: tc.function.name || '?',
        arguments: tc.function.arguments || '{}',
        id: tc.id || ''
      });
      const stack = this.pendingByName.get(tc.function.name);
      if (stack && stack.length) {
        const card = stack.shift();
        $('.result', card).classList.remove('pending');
        $('.result', card).textContent = '(forwarded to client for execution)';
        $('.result', card).style.fontStyle = 'italic';
      }
    }
  }

  // Used during conversation replay (loading from IDB).
  replayToolCard(t){
    const card = document.createElement('div');
    card.className = 'tool-card' + (t.error ? ' error' : '');
    card.innerHTML = `
      <div class="head">
        <span class="name"></span>
        <span class="args"></span>
      </div>
      <div class="result"></div>`;
    $('.name', card).textContent = t.name;
    $('.args', card).textContent = '(' + (t.args || '') + ')';
    $('.result', card).textContent = t.result || '';
    this.el.insertBefore(card, this.contentEl);
    this.toolCards.push(t);
  }

  finish(reason){
    this._done = true;
    const elapsed = (performance.now() - this.startMs) / 1000;
    if (this.tokens > 0) {
      const tps = this.tokens / Math.max(elapsed, 0.001);
      this.statsEl.textContent = `${this.tokens} chunks · ${elapsed.toFixed(2)}s · ${tps.toFixed(1)} chunks/s · ${reason}`;
    }
    this.render();
  }
  fail(msg){
    this._done = true;
    this.contentEl.innerHTML = `<div class="error-msg">⚠︎ ${escHTML(msg)}</div>`;
  }

  // Strip <think> blocks — what we save into history for the next request.
  finalText(){
    return this.raw.replace(/<think(?:ing)?>[\s\S]*?<\/think(?:ing)?>/g, '').trim();
  }
}

// ============================================================================
//  SSE consumer
// ============================================================================
async function streamChat(messages, settings, handlers, signal){
  const body = {
    model: 'easyai',
    messages,
    stream: true,
    temperature: settings.temperature,
    top_p:       settings.top_p,
    top_k:       settings.top_k,
    min_p:       settings.min_p,
  };
  if (settings.max_tokens > 0) body.max_tokens = settings.max_tokens;
  // 'auto' means model default — omit the field so the server/template decides.
  if (settings.reasoning_effort && settings.reasoning_effort !== 'auto')
    body.reasoning_effort = settings.reasoning_effort;

  const res = await fetch('/v1/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`HTTP ${res.status}: ${txt.slice(0, 400)}`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = '';
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    while (true) {
      const idx = buf.indexOf('\n\n');
      if (idx === -1) break;
      const event = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      let evtType = 'message';
      const dataLines = [];
      for (let line of event.split('\n')) {
        if (line.endsWith('\r')) line = line.slice(0, -1);
        if (line.startsWith('event:')) evtType = line.slice(6).trim();
        else if (line.startsWith('data:')) dataLines.push(line.slice(5).replace(/^ /, ''));
      }
      const data = dataLines.join('\n');
      if (!data) continue;
      if (data === '[DONE]') return;
      try {
        const j = JSON.parse(data);
        if (evtType === 'easyai.tool_call')   { handlers.onToolCall && handlers.onToolCall(j); continue; }
        if (evtType === 'easyai.tool_result') { handlers.onToolResult && handlers.onToolResult(j); continue; }
        if (evtType === 'easyai.prompt_eval') { handlers.onPromptEval && handlers.onPromptEval(j); continue; }
        const ch = j?.choices?.[0];
        if (!ch) continue;
        if (ch.delta?.content)    handlers.onContent && handlers.onContent(ch.delta.content);
        if (ch.delta?.tool_calls) handlers.onClientToolCalls && handlers.onClientToolCalls(ch.delta.tool_calls);
        if (ch.finish_reason)     handlers.onFinish && handlers.onFinish(ch.finish_reason);
        if (j.error) throw new Error(j.error.message || 'server error');
      } catch (e) {
        if (e.name === 'AbortError') throw e;
        console.warn('SSE parse', data, e);
      }
    }
  }
}

// ============================================================================
//  send pipeline
// ============================================================================
async function send(text){
  const c = currentConv();
  if (!c) return;
  c.messages.push({ role: 'user', content: text });
  if (c.messages.length === 1) c.title = (text.slice(0, 40) || 'New chat');
  c.updated = Date.now();
  appendUserMsg(text);
  // remove the empty placeholder if present
  $$('.empty', chatEl).forEach(e => e.remove());
  await dbPut(c).catch(()=>{});
  renderSidebar();

  const turn = new AssistantTurn(state.showThinking);
  $('#sendBtn').hidden = true;
  $('#stopBtn').hidden = false;
  state.abort = new AbortController();

  // Build the API messages: include past assistant content sans tool cards.
  const apiMsgs = c.messages.map(m =>
    m.role === 'assistant' ? { role: 'assistant', content: m.content || '' }
                           : { role: m.role, content: m.content });

  try {
    await streamChat(apiMsgs, state.settings, {
      onContent:         p => turn.addContent(p),
      onToolCall:        e => turn.addToolCall(e),
      onToolResult:      e => turn.addToolResult(e),
      onPromptEval:      e => turn.addPromptEval(e),
      onClientToolCalls: t => turn.addClientToolCalls(t),
      onFinish:          r => turn.finish(r),
    }, state.abort.signal);
    c.messages.push({
      role: 'assistant',
      content: turn.finalText(),
      toolCards: turn.toolCards.map(t => ({ name: t.name, args: t.args, result: t.result, error: t.error })),
    });
    c.updated = Date.now();
    await dbPut(c).catch(()=>{});
    renderSidebar();
  } catch (e) {
    if (e.name === 'AbortError') {
      turn.fail('stopped');
    } else {
      turn.fail(e.message || String(e));
    }
  } finally {
    $('#sendBtn').hidden = false;
    $('#stopBtn').hidden = true;
    state.abort = null;
    $('#textArea').focus();
  }
}

function stopGeneration(){
  if (state.abort) state.abort.abort();
}

// ============================================================================
//  settings UI wiring
// ============================================================================
function syncSettingsUI(){
  $('#sTemp').value  = $('#sTempN').value  = state.settings.temperature;
  $('#sTopP').value  = $('#sTopPN').value  = state.settings.top_p;
  $('#sTopK').value  = $('#sTopKN').value  = state.settings.top_k;
  $('#sMinP').value  = $('#sMinPN').value  = state.settings.min_p;
  $('#sMaxTok').value = $('#sMaxTokN').value = state.settings.max_tokens;
  $$('#presetRow button').forEach(b => b.classList.toggle('active', b.dataset.p === state.settings.preset));
  $$('#effortRow button').forEach(b => b.classList.toggle('active', b.dataset.e === (state.settings.reasoning_effort || 'auto')));
}

function applyPreset(name){
  const p = PRESETS[name];
  if (!p) return;
  state.settings.preset = name;
  Object.assign(state.settings, p);
  saveSettings();
  syncSettingsUI();
}

function bindSlider(rangeId, numId, key, min, max){
  const r = $('#' + rangeId), n = $('#' + numId);
  const update = v => {
    let f = parseFloat(v);
    if (isNaN(f)) return;
    if (f < min) f = min; if (f > max) f = max;
    state.settings[key] = f;
    state.settings.preset = 'custom';
    $$('#presetRow button').forEach(b => b.classList.remove('active'));
    saveSettings();
    r.value = f; n.value = f;
  };
  r.addEventListener('input', () => update(r.value));
  n.addEventListener('change', () => update(n.value));
}
bindSlider('sTemp',  'sTempN',  'temperature', 0,    2);
bindSlider('sTopP',  'sTopPN',  'top_p',       0,    1);
bindSlider('sTopK',  'sTopKN',  'top_k',       1,    1024);
bindSlider('sMinP',  'sMinPN',  'min_p',       0,    0.5);
bindSlider('sMaxTok','sMaxTokN','max_tokens',  0,    65536);

$$('#presetRow button').forEach(b => {
  b.onclick = () => applyPreset(b.dataset.p);
});

$$('#effortRow button').forEach(b => {
  b.onclick = () => {
    state.settings.reasoning_effort = b.dataset.e;
    saveSettings();
    syncSettingsUI();
  };
});

$('#settingsReset').onclick = () => {
  state.settings.reasoning_effort = 'auto';
  applyPreset('auto');   // applyPreset saves + syncs the UI
};

$('#settingsToggle').onclick = e => {
  $('#settingsPanel').classList.toggle('open');
  e.currentTarget.classList.toggle('active');
};
document.addEventListener('click', e => {
  if (!e.target.closest('#settingsPanel') && !e.target.closest('#settingsToggle')) {
    $('#settingsPanel').classList.remove('open');
    $('#settingsToggle').classList.remove('active');
  }
});

// quick-temp pills under the textarea
$$('#settingsHint .pill[data-quick]').forEach(p => {
  p.onclick = () => {
    const v = parseFloat(p.dataset.quick);
    state.settings.temperature = v;
    state.settings.preset = 'custom';
    saveSettings(); syncSettingsUI();
  };
});

// ============================================================================
//  app wiring
// ============================================================================
const ta = $('#textArea');

ta.addEventListener('input', () => {
  ta.style.height = 'auto';
  ta.style.height = Math.min(ta.scrollHeight, window.innerHeight * 0.3) + 'px';
});
ta.addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
    e.preventDefault();
    submitMsg();
  }
});

function submitMsg(){
  const text = ta.value.trim();
  if (!text || state.abort) return;
  ta.value = ''; ta.style.height = 'auto';
  send(text);
}

$('#sendBtn').onclick = submitMsg;
$('#micBtn').onclick = () => {
  const V = window.__easyaiVoice; const b = $('#micBtn');
  if (!V) return;
  if (!V.available()) { alert(V.why() || 'microphone unavailable'); return; }
  V.toggle(s => {
    if (s.state === 'recording') { b.classList.add('rec'); b.textContent = '● ' + (s.seconds || 0) + 's'; return; }
    if (s.state === 'transcribing') { b.classList.remove('rec'); b.textContent = '…'; return; }
    b.classList.remove('rec'); b.textContent = '🎤';
    if (s.state === 'done') V.insertIntoTextarea(ta, s.text);
    if (s.state === 'error') alert('voice: ' + s.error);
  });
};
$('#stopBtn').onclick = stopGeneration;
$('#newChatBtn').onclick = startNewConv;
$('#sidebarToggle').onclick = () => {
  $('#app').classList.toggle('show-sidebar');
  $('#app').classList.toggle('no-sidebar');
};
$('#thinkToggleHdr').onclick = () => {
  state.showThinking = !state.showThinking;
  $$('details.thinking').forEach(d => d.open = state.showThinking);
  $('#thinkToggleHdr').textContent = (state.showThinking ? '◐' : '○') + ' thinking';
};

// /health pills + no-model gate (prompt locked until a model is loaded;
// re-checked every 3 s so a Run from /models unlocks it without a reload)
const NO_MODEL_MSG = 'No model loaded — open /models to download, run or slink one';
function pollHealth(){
  fetch('/health').then(r => r.json()).then(j => {
    $('#model').textContent   = j.model || '?';
    $('#backend').textContent = j.backend ? 'backend: ' + j.backend : '';
    $('#ntools').textContent  = (j.tools ?? 0) + ' tools';
    const ta = $('#textArea'), noModel = j.model_loaded === false;
    const mic = $('#micBtn');
    if (mic && !window.__easyaiVoice?.recording()) {
      const V = window.__easyaiVoice;
      const ok = !!j.stt_loaded && V && V.available();
      mic.disabled = !ok;
      mic.title = !j.stt_loaded ? 'No voice model — open /models → Voice transcription'
                : (V && !V.available() ? V.why() : 'Voice input (whisper)');
    }
    if (noModel && !ta.disabled) {
      ta.dataset.prevPlaceholder = ta.placeholder; ta.placeholder = NO_MODEL_MSG;
      ta.disabled = true; $('#sendBtn').disabled = true;
    } else if (!noModel && ta.placeholder === NO_MODEL_MSG) {
      ta.placeholder = ta.dataset.prevPlaceholder || 'Type a message…';
      ta.disabled = false; $('#sendBtn').disabled = false;
    }
  }).catch(()=>{});
}
pollHealth();
setInterval(pollHealth, 3000);

// ============================================================================
//  bootstrap
// ============================================================================
(async () => {
  syncSettingsUI();
  await loadAllConvs();
  renderSidebar();
  renderChat();
  ta.focus();
})();
</script>
</body></html>
)HTML";

// ============================================================================
// Helpers
// ============================================================================

// ---------------------------------------------------------------------------
// Read a small text file fully into a string. Capped to 1 MiB to avoid the
// "oops --system pointed at /dev/random" footgun.
// ---------------------------------------------------------------------------
static std::string read_text_file(const std::string & path,
                                  size_t max_bytes = 1u << 20) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    f.seekg(0, std::ios::end);
    auto sz = f.tellg();
    if (sz <= 0) return {};
    if ((size_t) sz > max_bytes) sz = (std::streamoff) max_bytes;
    f.seekg(0, std::ios::beg);
    std::string out((size_t) sz, '\0');
    f.read(out.data(), sz);
    out.resize((size_t) f.gcount());
    return out;
}

// ---------------------------------------------------------------------------
// HTML escape — used to keep an operator-supplied --webui-title string from
// breaking out of the <title> / <h1> elements (defense in depth: only the
// admin can set this flag, but better safe than embarrassed).
// ---------------------------------------------------------------------------
static std::string html_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '<':  out += "&lt;";   break;
            case '>':  out += "&gt;";   break;
            case '&':  out += "&amp;";  break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&#39;";  break;
            default:   out += c;
        }
    }
    return out;
}

// Substitute every occurrence of `from` with `to`. Returns a copy.
static std::string str_replace_all(std::string s,
                                   const std::string & from,
                                   const std::string & to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

// Read a small binary file fully (icon).  Capped at 256 KiB — anything
// larger is almost certainly a mistake (a webfont or a hi-res splash).
static std::string read_binary_file(const std::string & path,
                                    size_t max_bytes = 256u * 1024u) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    f.seekg(0, std::ios::end);
    auto sz = f.tellg();
    if (sz <= 0) return {};
    if ((size_t) sz > max_bytes) sz = (std::streamoff) max_bytes;
    f.seekg(0, std::ios::beg);
    std::string out((size_t) sz, '\0');
    f.read(out.data(), sz);
    out.resize((size_t) f.gcount());
    return out;
}

// Lower-case the file extension to pick a Content-Type for the favicon.
static std::string mime_for_icon(const std::string & path) {
    auto dot = path.find_last_of('.');
    if (dot == std::string::npos) return "application/octet-stream";
    std::string ext = path.substr(dot + 1);
    for (auto & c : ext) c = (char) std::tolower((unsigned char) c);
    if (ext == "ico")           return "image/x-icon";
    if (ext == "png")           return "image/png";
    if (ext == "svg")           return "image/svg+xml";
    if (ext == "gif")           return "image/gif";
    if (ext == "jpg" ||
        ext == "jpeg")          return "image/jpeg";
    if (ext == "webp")          return "image/webp";
    return "application/octet-stream";
}

// ---------------------------------------------------------------------------
// Build an OpenAI-compatible error envelope.
// ---------------------------------------------------------------------------
static std::string error_json(const std::string & msg, const char * type = "invalid_request_error") {
    json j;
    j["error"]["message"] = msg;
    j["error"]["type"]    = type;
    return j.dump();
}

// ---------------------------------------------------------------------------
// Serialize a generated turn into an OpenAI chat-completion response.
// ---------------------------------------------------------------------------
static std::string build_chat_response(const std::string & model_id,
                                       const std::string & content,
                                       const std::vector<std::pair<std::string, std::string>> & tool_calls,
                                       const std::vector<std::string> & tool_call_ids,
                                       const std::string & finish_reason) {
    using clock = std::chrono::system_clock;
    ordered_json msg;
    msg["role"] = "assistant";
    msg["content"] = content;
    if (!tool_calls.empty()) {
        ordered_json tcs = json::array();
        for (size_t i = 0; i < tool_calls.size(); ++i) {
            ordered_json tc;
            tc["id"] = i < tool_call_ids.size() && !tool_call_ids[i].empty()
                          ? tool_call_ids[i]
                          : ("call_" + std::to_string(i));
            tc["type"] = "function";
            tc["function"]["name"]      = tool_calls[i].first;
            tc["function"]["arguments"] = tool_calls[i].second;
            tcs.push_back(tc);
        }
        msg["tool_calls"] = tcs;
    }
    ordered_json choice;
    choice["index"]         = 0;
    choice["message"]       = msg;
    choice["finish_reason"] = finish_reason;

    ordered_json env;
    env["id"]      = "chatcmpl-easyai";
    env["object"]  = "chat.completion";
    env["created"] = std::chrono::duration_cast<std::chrono::seconds>(
                        clock::now().time_since_epoch()).count();
    env["model"]   = model_id;
    env["choices"] = json::array({choice});
    env["usage"]   = { {"prompt_tokens", 0}, {"completion_tokens", 0}, {"total_tokens", 0} };
    return env.dump();
}

// ---------------------------------------------------------------------------
// Build a "tool" with a stub handler so the engine can register the schema
// without ever invoking it.  Used when the *client* provides its own tools —
// we only forward tool_calls back to the client, never dispatch them here.
// ---------------------------------------------------------------------------
static easyai::Tool make_stub_tool(const std::string & name,
                                   const std::string & description,
                                   const std::string & params_json) {
    return easyai::Tool::make(name, description, params_json,
        [name](const easyai::ToolCall &) {
            return easyai::ToolResult::error(
                "tool '" + name + "' must be executed by the client");
        });
}

// ============================================================================
// ServerCtx — owns the engine and the HTTP server. RAII & mutexed.
// ============================================================================
struct ServerCtx {
    easyai::Engine             engine;
    std::mutex                 engine_mu;       // protects every engine_* call
    std::vector<easyai::Tool>  default_tools;   // copied into engine per request
    std::string                default_system;
    bool                       inject_datetime    = true;        // server-side authoritative date/time injection
    std::string                datetime_precision = "day";       // day|minute|second — only "day" keeps the prompt reusable
    std::string                knowledge_cutoff   = "2024-10";   // model training-data cutoff hint
    std::string                memory_root;     // --memory dir; empty if no memory tool; used to render the per-request vocabulary
    bool                       verbose            = false;       // mirror of args.verbose for HTTP-layer logs
    easyai::Preset             default_preset;  // current "ambient" preset
    std::string                model_id;        // basename of model file; "(no model)" while nothing is loaded
    std::string                load_error;      // why the start-up load failed; empty once a model is loaded
    std::string                api_key;         // empty = auth disabled
    bool                       tls = false;     // listener is https (--tls-cert/--tls-key)
    // Voice transcription. Its own lock: a transcription is short and must
    // never wait behind a long chat generation (engine_mu); whisper contexts
    // are single-run, so stt_mu serialises transcriptions and STT hot-swaps.
    easyai::Stt                stt;
    std::mutex                 stt_mu;
    std::string                stt_error;       // why the STT load failed; empty once loaded
    std::string                stt_language = "auto";
    std::string                stt_model_arg;   // --stt-model path (symlink target for Slink)
    std::atomic<uint64_t>      n_transcriptions{0};
    // Text-to-speech (POST /v1/audio/speech): a child-process engine (piper /
    // say / espeak-ng); one synthesis at a time, independent of the chat lock.
    easyai::Tts                tts;
    std::mutex                 tts_mu;
    std::string                tts_error;       // why no engine is usable; empty when one is
    easyai::Tts::Config        tts_cfg;         // the [TTS] values in effect (the Assistant tab re-configures the voices)
    std::atomic<uint64_t>      n_speech{0};
    // The built-in voice assistant ([ASSISTANT], spec.md rules 13-16): one
    // instance owned by the server. start/stop and assistant_cfg (the INI
    // values in effect) are serialised by assistant_mu; the hooks lend it
    // stt / tts / log and the loopback endpoint.
    easyai::Assistant          assistant;
    easyai::Assistant::Config  assistant_cfg;
    easyai::Assistant::Hooks   assistant_hooks;
    std::mutex                 assistant_mu;
    bool                       default_enable_thinking = true;   // --reasoning; per-request chat_template_kwargs overrides
    bool                       no_think = false;// strip <think> from responses
    // Ambient reasoning-effort level applied to every request unless the
    // request body overrides it. Empty = model default (inject nothing).
    std::string                default_reasoning_effort;  // "" = model default

    // Webui customisation (built once at start-up so the / handler can just
    // hand back the prebuilt buffer).
    std::string                webui_html;      // HTML with title substituted
    std::string                webui_bundle_js; // bundle.js with brand strings substituted
    std::string                webui_icon;      // raw icon bytes (empty = none)
    std::string                webui_icon_mime; // "image/x-icon" etc.

    // MODELS dashboard engine — native catalog scoring + GGUF introspection +
    // download manager. null-checked by handlers. webui_password gates /models;
    // session_token is a random per-process value handed out as the auth cookie.
    std::unique_ptr<easyai::ModelsEngine> models;
    std::string                webui_password;  // empty = /models auth disabled
    std::string                session_token;   // random; expected cookie value
    std::string                config_path;     // the INI the dashboard's Services tab edits

    // INI config (default: /etc/easyai/easyai.ini). Loaded at start-up;
    // empty if the file is missing. The MCP auth lookup table is built
    // from `[MCP_USER]` once and cached in `mcp_keys` so the auth check
    // doesn't re-hash the section on every request.
    easyai::config::Ini                  ini_config;
    std::map<std::string, std::string>   mcp_keys;   // token -> username

    // /metrics counters (atomics so /metrics can read without holding engine_mu)
    std::atomic<uint64_t>      n_requests{0};
    std::atomic<uint64_t>      n_errors{0};
    std::atomic<uint64_t>      n_tool_calls{0};
    std::atomic<uint64_t>      n_in_flight{0};   // currently being served
    std::atomic<uint64_t>      n_bytes_in{0};    // total request bodies received
    std::atomic<uint64_t>      n_bytes_out{0};   // total response bodies sent (streamed = 0)
    std::chrono::steady_clock::time_point started_at{std::chrono::steady_clock::now()};  // for uptime

    // sampling defaults that survive across requests (set via /v1/preset)
    float def_temperature = 0.7f;
    float def_top_p       = 0.95f;
    int   def_top_k       = 40;
    float def_min_p       = 0.05f;

    // ---------------------------------------------------------------------
    // Apply server defaults to the engine. Always called BEFORE handling
    // a request so we start from a known state.
    // ---------------------------------------------------------------------
    void reset_engine_defaults() {
        // An empty conversation, but NOT an empty model memory: the request
        // that follows brings its own conversation, and the engine keeps
        // what that one shares with what the model has already read
        // (easyai/prompt_reuse.hpp). With no_prompt_reuse the engine empties
        // the memory here, as it always did before 2027.
        engine.replace_history(std::vector<easyai::Engine::HistoryMessage>{});
        engine.system(default_system);
        engine.set_sampling(def_temperature, def_top_p, def_top_k, def_min_p);

        engine.clear_tools();
        for (const auto & t : default_tools) engine.add_tool(t);
    }

    // ---------------------------------------------------------------------
    // Update the *ambient* defaults (used by the webui preset bar).
    // ---------------------------------------------------------------------
    void apply_preset(const easyai::Preset & p) {
        def_temperature = p.temperature;
        def_top_p       = p.top_p;
        def_top_k       = p.top_k;
        def_min_p       = p.min_p;
        default_preset  = p;
    }

    // True when the operator has pinned a CONCRETE sampling preset — anything
    // other than `auto` (--preset / [ENGINE] preset / POST /v1/preset). Such a
    // preset is AUTHORITATIVE: it overrides a request's temperature/top_p/top_k
    // and any inline preset peeled from the message. `auto` (model_default) is
    // non-authoritative — clients drive sampling, as before. This switch never
    // governs reasoning_effort (a preset carries no effort level).
    bool preset_authoritative() const { return !default_preset.model_default; }
};

// ============================================================================
// Request handlers
// ============================================================================

// ---------------------------------------------------------------------------
// Chat-completions request — parsed once, used by both sync and stream paths.
// ---------------------------------------------------------------------------
struct ChatRequest {
    // FULL-FIDELITY history.  Each entry preserves tool_calls (for
    // assistant), tool_call_id + name (for tool messages), and
    // reasoning_content (when persisted).  The chat template renders
    // <tool_call>…</tool_call> markup off `tool_calls`, so dropping
    // it flattens the conversation into "tool result with no preceding
    // call" which Qwen3 / Hermes / DeepSeek templates do not handle
    // well — that was the root cause of malformed multi-hop turns
    // from external clients (cli-remote, OpenAI SDK, Claude-Code).
    std::vector<easyai::Engine::HistoryMessage>       hist;
    std::string                                       last_user;    // peeled-off (only valid when !last_is_tool)
    bool                                              last_is_tool = false;  // tool-result-injection turn
    bool                                              client_tools = false;
    json                                              tools_blob;   // raw OpenAI tools[]
    double                                            temp_override  = -1.0;
    double                                            top_p_override = -1.0;
    double                                            top_k_override = -1.0;
    bool                                              stream = false;
    easyai::PresetResult                              preset_inline; // applied=true if peeled
    // Per-request reasoning-effort override (OpenAI-style `reasoning_effort`
    // body field). `set` is false when the field is absent → fall back to
    // the server's ambient default; when present (incl. "auto") it wins.
    bool                                              reasoning_effort_set = false;
    std::string                                       reasoning_effort;
    // Per-request chat_template_kwargs.enable_thinking (llama-server
    // compatible). Absent → server default (--reasoning).
    bool                                              enable_thinking_set = false;
    bool                                              enable_thinking     = true;
    // Per-request override of the server-side --inject-datetime flag,
    // populated from the X-Easyai-Inject HTTP header.  Empty leaves
    // the server default in effect; "on" forces injection on; "off"
    // forces it off.  Use sparingly — disabling the preamble removes
    // a real safety net (the model will start hallucinating "today"
    // and post-cutoff facts without it).
    std::string                                       inject_override;
    // easyai extension on top of OpenAI's stream_options envelope:
    // when stream_options.easyai_prompt_progress is false, the server
    // skips wiring the per-batch on_prompt_progress callback for this
    // request — no easyai.prompt_progress SSE events fire. The final
    // easyai.prompt_eval summary still fires. Defaults true (legacy
    // clients keep getting per-batch updates).
    bool                                              emit_prompt_progress = true;
};

// Returns false on bad request (and writes the error to `res`).
static bool parse_chat_request(const httplib::Request & req,
                               httplib::Response & res,
                               ChatRequest & out) {
    json body;
    try {
        body = json::parse(req.body);
        // Reject pathologically-deep JSON. nlohmann's recursive descent
        // would otherwise stack-overflow on a hostile body like
        // `{"a":{"a":...}}` 100 000 levels deep before we get to
        // typecheck anything. 64 levels is far past any legitimate
        // OpenAI / MCP / chat shape; iterative walk so the validator
        // itself doesn't recurse.
        constexpr int kMaxJsonDepth = 64;
        struct Frame { const json * v; int d; };
        std::vector<Frame> stk;
        stk.push_back({ &body, 1 });
        while (!stk.empty()) {
            Frame f = stk.back(); stk.pop_back();
            if (f.d > kMaxJsonDepth) {
                throw std::runtime_error("JSON nesting exceeds "
                    + std::to_string(kMaxJsonDepth) + " levels");
            }
            if (f.v->is_object()) {
                for (auto it = f.v->begin(); it != f.v->end(); ++it) {
                    stk.push_back({ &it.value(), f.d + 1 });
                }
            } else if (f.v->is_array()) {
                for (const auto & e : *f.v) {
                    stk.push_back({ &e, f.d + 1 });
                }
            }
        }
    } catch (const std::exception & e) {
        res.status = 400;
        res.set_content(error_json(std::string("invalid JSON: ") + e.what()),
                        "application/json");
        return false;
    }

    if (!body.contains("messages") || !body["messages"].is_array() ||
        body["messages"].empty()) {
        res.status = 400;
        res.set_content(error_json("'messages' is required and must be a non-empty array"),
                        "application/json");
        return false;
    }

    out.hist.reserve(body["messages"].size());
    // OpenAI-style request shape: messages MUST end with role='user' on a
    // fresh turn, OR with role='tool' when the client has already dispatched
    // a previous turn's tool_calls and is now feeding the results back so
    // the model can produce the next visible reply.
    //
    // FULL-FIDELITY parse — mirrors llama-server's
    // common_chat_msgs_parse_oaicompat.  Assistant `tool_calls` and
    // tool `tool_call_id` / `name` are preserved so the chat template
    // can render <tool_call>…</tool_call> markup against the matching
    // tool result.  This is the upstream-tested behaviour; without it,
    // Qwen3 / Hermes / DeepSeek templates render an orphan tool result
    // and the model produces malformed output.
    std::string last_role;
    // Multi-part content stats — text parts are coalesced; non-text
    // parts (image_url, input_audio, …) are silently dropped by this
    // text-only path, so we count them and surface the loss below.
    std::size_t mp_messages = 0, mp_text_parts = 0, mp_dropped_parts = 0;
    std::string mp_dropped_types;   // unique type names, comma-joined
    for (const auto & m : body["messages"]) {
        easyai::Engine::HistoryMessage hm{};
        hm.role = m.value("role", "user");

        if (m.contains("content")) {
            const auto & content = m["content"];
            if (content.is_string()) {
                hm.content = content.get<std::string>();
            } else if (content.is_array()) {
                ++mp_messages;
                for (const auto & part : content) {
                    const std::string ptype = part.value("type", "");
                    if (ptype == "text") {
                        hm.content += part.value("text", "");
                        ++mp_text_parts;
                    } else {
                        ++mp_dropped_parts;
                        const std::string label =
                            ptype.empty() ? "(no type)" : ptype;
                        if (mp_dropped_types.find(label) == std::string::npos) {
                            if (!mp_dropped_types.empty())
                                mp_dropped_types += ", ";
                            mp_dropped_types += label;
                        }
                    }
                }
            }
            // content.is_null() → leave hm.content empty (assistant
            // turn with tool_calls only).
        }

        if (hm.role == "assistant"
                && m.contains("tool_calls")
                && m["tool_calls"].is_array()) {
            for (const auto & tc : m["tool_calls"]) {
                easyai::Engine::ToolCallSpec spec{};
                if (tc.contains("function") && tc["function"].is_object()) {
                    const auto & fn = tc["function"];
                    if (fn.contains("name") && fn["name"].is_string()) {
                        spec.name = fn["name"].get<std::string>();
                    }
                    if (fn.contains("arguments")) {
                        // OpenAI spec says arguments is a string, but
                        // tolerant clients pass an object — accept both.
                        if (fn["arguments"].is_string()) {
                            spec.arguments_json = fn["arguments"].get<std::string>();
                        } else {
                            spec.arguments_json = fn["arguments"].dump();
                        }
                    }
                }
                if (tc.contains("id") && tc["id"].is_string()) {
                    spec.id = tc["id"].get<std::string>();
                }
                if (!spec.name.empty()) hm.tool_calls.push_back(std::move(spec));
            }
        }

        if (hm.role == "tool") {
            if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
                hm.tool_call_id = m["tool_call_id"].get<std::string>();
            }
            if (m.contains("name") && m["name"].is_string()) {
                hm.tool_name = m["name"].get<std::string>();
            }
        }

        if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
            hm.reasoning_content = m["reasoning_content"].get<std::string>();
        }

        last_role = hm.role;
        if (hm.role == "user") out.last_user = hm.content;
        out.hist.push_back(std::move(hm));
    }
    if (last_role != "user" && last_role != "tool") {
        res.status = 400;
        res.set_content(error_json(
            "the final message must have role='user' or role='tool' "
            "(got role='" + last_role + "')"),
                        "application/json");
        return false;
    }
    out.last_is_tool = (last_role == "tool");

    out.client_tools = body.contains("tools") && body["tools"].is_array() &&
                        !body["tools"].empty();
    if (out.client_tools) out.tools_blob = body["tools"];

    // Light per-request log of multi-hop carryover so the operator can
    // confirm full-fidelity round-trip on long sessions.  No banner —
    // this is the healthy case; we just record the counts.
    if (auto * fp = easyai::log::file()) {
        size_t carried_tool_calls = 0;
        size_t carried_tool_msgs  = 0;
        for (const auto & hm : out.hist) {
            carried_tool_calls += hm.tool_calls.size();
            if (hm.role == "tool") ++carried_tool_msgs;
        }
        if (carried_tool_calls || carried_tool_msgs) {
            std::fprintf(fp,
                "history carryover: assistant tool_calls=%zu tool messages=%zu\n",
                carried_tool_calls, carried_tool_msgs);
            std::fflush(fp);
        }
    }

    // Multi-part content report. Text-only coalescing is the healthy
    // case → quiet line in the raw log. Dropped non-text parts are DATA
    // LOSS the text-only model never sees → surface on stderr too.
    if (mp_messages) {
        if (mp_dropped_parts) {
            easyai::log::write(
                "easyai-server: multi-part content in %zu message(s): "
                "%zu text part(s) coalesced, %zu non-text part(s) DROPPED "
                "(%s) — the model will not see them\n",
                mp_messages, mp_text_parts, mp_dropped_parts,
                mp_dropped_types.c_str());
        } else if (auto * fp = easyai::log::file()) {
            std::fprintf(fp,
                "multi-part content in %zu message(s): %zu text part(s) "
                "coalesced\n", mp_messages, mp_text_parts);
            std::fflush(fp);
        }
    }

    auto get_num = [&](const char * k, double dflt) -> double {
        if (body.contains(k) && body[k].is_number()) return body[k].get<double>();
        return dflt;
    };
    out.temp_override  = get_num("temperature", -1.0);
    out.top_p_override = get_num("top_p",       -1.0);
    out.top_k_override = get_num("top_k",       -1.0);
    out.stream         = body.value("stream", false);

    // reasoning_effort (OpenAI-style). When present (any string, incl.
    // "auto"), it overrides the server's ambient default for this request;
    // the Engine normalises "auto"/"none" to "model default". Non-string
    // values are ignored (treated as absent).
    if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string()) {
        out.reasoning_effort_set = true;
        out.reasoning_effort     = body["reasoning_effort"].get<std::string>();
    }
    // chat_template_kwargs.enable_thinking — the llama-server way to switch a
    // reasoning model's thinking off for one request (the voice assistant uses it).
    if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
        const auto & kw = body["chat_template_kwargs"];
        if (kw.contains("enable_thinking") && kw["enable_thinking"].is_boolean()) {
            out.enable_thinking_set = true;
            out.enable_thinking     = kw["enable_thinking"].get<bool>();
        }
    }

    // stream_options.easyai_prompt_progress (easyai extension on top
    // of OpenAI's stream_options). When explicitly false, skip the
    // per-batch easyai.prompt_progress SSE events. Missing key /
    // missing object → default true (every legacy client keeps its
    // live "thinking N%" gauge).
    if (body.contains("stream_options")
            && body["stream_options"].is_object()) {
        const auto & so = body["stream_options"];
        if (so.contains("easyai_prompt_progress")
                && so["easyai_prompt_progress"].is_boolean()
                && so["easyai_prompt_progress"].get<bool>() == false) {
            out.emit_prompt_progress = false;
        }
    }

    // Inline preset prefix in the last user message ("creative 0.9 …").
    out.preset_inline = easyai::parse_preset(out.last_user);
    if (!out.preset_inline.applied.empty()) {
        out.last_user = out.last_user.substr(out.preset_inline.consumed);
        out.hist.back().content = out.last_user;
    }

    // Optional per-request override of the authoritative-datetime
    // injection.  The header lookup uses httplib's case-insensitive
    // Headers comparator, so any casing reaches us.
    auto hi = req.headers.find("X-Easyai-Inject");
    if (hi != req.headers.end()) {
        std::string v = hi->second;
        for (auto & c : v) c = (char) std::tolower((unsigned char) c);
        if (v == "on" || v == "off") out.inject_override = v;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Apply request-level overrides + replace history. Caller already holds
// engine_mu and has called reset_engine_defaults().
// ---------------------------------------------------------------------------
// Build an authoritative preamble that's appended to the SERVER's
// default system prompt on every request.  Per user request: pass the
// model the current date/time + timezone, and tell it about its
// knowledge cutoff so it knows when to defer to tools instead of
// hallucinating post-cutoff facts.
//
// We rebuild this per request so the date is always fresh. Since 2027-01-01
// the block carries the date only by default ([SERVER] datetime_precision =
// day): a time of day here made every request's prompt differ from the one
// the model had just read, so nothing of it could be kept
// (easyai/prompt_reuse.hpp).
static std::string preamble_with_precision(easyai::preamble::Options opt, const std::string & precision) {
    opt.datetime_precision = precision;
    return easyai::preamble::build(opt);
}
static std::string build_authoritative_preamble(const ServerCtx & ctx,
                                                bool inject_datetime,
                                                const std::string & memory_root) {
    // The preamble builder lives in libeasyai now (preamble.hpp) so
    // server, local, and cli all share one implementation. This thin
    // wrapper just maps from ServerCtx into the library's Options
    // struct. The caller decides whether to inject the date/time block
    // and the memory vocabulary (each tied to tool availability).
    return preamble_with_precision({
        /* inject_datetime  = */ inject_datetime,
        /* knowledge_cutoff = */ ctx.knowledge_cutoff,
        /* memory_root      = */ memory_root,
        // Preserve the historical gate: cite-sources rode in only when
        // datetime or memory was active. Now that this preamble is built
        // unconditionally (for the always-on CRITICAL THINKING block), keep
        // cite-sources tied to that same condition so its emission is
        // unchanged.
        /* cite_sources     = */ inject_datetime || !memory_root.empty(),
        /* has_memory       = */ false,            // derived from memory_root
        /* visual_ui        = */ true,             // web UI renders svg/mermaid
    }, ctx.datetime_precision);
}

static void prepare_engine_for_request(ServerCtx & ctx, const ChatRequest & req) {
    if (req.client_tools) {
        ctx.engine.clear_tools();
        for (const auto & t : req.tools_blob) {
            const json & f = t.contains("function") ? t["function"] : t;
            std::string name        = f.value("name", "");
            std::string description = f.value("description", "");
            std::string params_json = f.contains("parameters")
                                          ? f["parameters"].dump()
                                          : std::string("{\"type\":\"object\",\"properties\":{}}");
            if (name.empty()) continue;
            ctx.engine.add_tool(make_stub_tool(name, description, params_json));
        }
    }
    // Sampling precedence.
    //
    //   auto preset (default)  → the CLIENT drives. reset_engine_defaults()
    //       laid down the auto baseline; here we overlay the request body's
    //       temperature/top_p/top_k, then an inline preset ("creative 0.9 …")
    //       on top of that. Standard OpenAI behaviour, unchanged.
    //
    //   concrete preset        → the SERVER decides. When the operator pins a
    //       preset other than `auto` it is authoritative: reset_engine_defaults()
    //       already applied its numbers, so we skip BOTH overlays and the
    //       request's sampling knobs are ignored. (An inline preset is still
    //       peeled from the message text in parse_chat_request — it just has no
    //       sampling effect here.)
    //
    // reasoning_effort is deliberately NOT part of this switch — see below.
    if (!ctx.preset_authoritative()) {
        ctx.engine.set_sampling(
            req.temp_override  >= 0 ? (float) req.temp_override  : -1.0f,
            req.top_p_override >= 0 ? (float) req.top_p_override : -1.0f,
            req.top_k_override >= 0 ? (int)   req.top_k_override : -1,
            -1.0f);
        if (!req.preset_inline.applied.empty()) {
            ctx.engine.set_sampling(req.preset_inline.temperature,
                                     req.preset_inline.top_p,
                                     req.preset_inline.top_k,
                                     req.preset_inline.min_p);
        }
    }

    // Reasoning effort: per-request body field wins; otherwise re-apply the
    // server's ambient default (reset_engine_defaults doesn't touch it, and
    // a prior request may have changed it). The Engine maps "auto"/"" to
    // "model default" (no injection).
    //
    // NON-DESTRUCTIVE BY DESIGN: an authoritative sampling preset must never
    // silently change or suppress a client's reasoning_effort, so this line is
    // intentionally OUTSIDE the preset_authoritative() guard above — the
    // per-request field always wins regardless of which preset is pinned.
    ctx.engine.reasoning_effort(req.reasoning_effort_set ? req.reasoning_effort
                                                         : ctx.default_reasoning_effort);
    ctx.engine.enable_thinking(req.enable_thinking_set ? req.enable_thinking
                                                       : ctx.default_enable_thinking);

    // Build the request's history (everything except the final user
    // message — that one is pushed by the chat loop).  We work on a
    // mutable copy because the no-client-system path appends the
    // authoritative preamble to the server default below.
    //
    // System-prompt ownership (policy since 2026-06-12):
    //
    //   * Client sent a system message → it REPLACES the server's
    //     default and is used VERBATIM. No preamble, no session-info,
    //     no addenda are spliced into it — opencode / Claude-Code
    //     style clients compose their own complete prompt client-side
    //     and double-injection corrupts it. (Engine::replace_history
    //     already prefers a history-supplied system message over the
    //     baseline, so the default never renders in this case.)
    //     Escape hatch: `X-Easyai-Inject: on` opts back into having
    //     the server's preamble (datetime / cutoff / memory vocab /
    //     first-turn tool catalogue) appended to the client's system
    //     message, for thin clients that want both.
    //
    //   * Client sent no system message → server default + preamble,
    //     exactly as before.
    // When last is "tool" (the client is feeding a previous turn's tool
    // result back), keep the WHOLE conversation in history — the model
    // needs to see the tool message to produce its next reply.  When
    // last is "user", peel it off so the chat loop can push it after
    // the chat-params render (see chat_continue's user-message
    // requirement for Qwen3-style templates).
    std::vector<easyai::Engine::HistoryMessage> hist_minus_last;
    if (req.last_is_tool) {
        hist_minus_last = req.hist;          // include the tool message
    } else {
        hist_minus_last.assign(req.hist.begin(), req.hist.end() - 1);
    }

    // Resolve the effective inject toggle: server default + optional
    // X-Easyai-Inject header override.  Default is on; QA / regression
    // suites that want to A/B the preamble pass `X-Easyai-Inject: off`.
    bool inject_now = ctx.inject_datetime;
    if      (req.inject_override == "on")  inject_now = true;
    else if (req.inject_override == "off") inject_now = false;

    // Enforce injection from tool availability: a registered `datetime`
    // tool forces the date/time block on regardless of the toggle; a
    // registered `knowledge_*` tool + a configured store forces the
    // MEMORY VOCABULARY block on, INDEPENDENT of the datetime toggle
    // (so a datetime-off setting no longer also suppresses memory).
    const auto tools_view =
        easyai::preamble::ToolsetView::from_tools(ctx.engine.tools());
    const bool        inject_dt = inject_now || tools_view.datetime_on;
    const std::string mem_root  = tools_view.memory_on ? ctx.memory_root
                                                       : std::string();

    // The AVAILABLE TOOLS + VERIFY-BEFORE-YOU-CALL block, built from the
    // live tool registry, goes into the system message of EVERY turn
    // (2027-01-01). It used to go into the first turn only, on the idea
    // that it "remains in the rolling history" — it does not: the system
    // message is built again for each request, so from the second turn on
    // the model no longer had it. It also made the second turn's prompt
    // differ from the first near its start, so nothing the model had read
    // could be kept (easyai/prompt_reuse.hpp). The same text every turn is
    // read once and reused.

    std::string addendum;
    // ALWAYS build the authoritative preamble — it now carries the
    // unbreakable CRITICAL THINKING block that must ride on top of any
    // role/system message regardless of datetime/memory state. The
    // datetime + memory sub-blocks stay self-gated inside build() (their
    // opt flags here are unchanged), so only the always-on block is new
    // when neither is active.
    addendum += build_authoritative_preamble(ctx, inject_dt, mem_root);
    addendum += easyai::preamble::build_session_info(ctx.engine.tools());

    // Find the LAST system message in the client-supplied history.
    // (Most clients put it at index 0, but we walk backwards to be
    // safe — multi-system histories pick the most recent.)
    auto client_sys = std::find_if(
        hist_minus_last.rbegin(), hist_minus_last.rend(),
        [](const easyai::Engine::HistoryMessage & m) {
            return m.role == "system";
        });
    if (client_sys != hist_minus_last.rend()) {
        // Client owns the prompt — verbatim replace semantics. The
        // baseline below never renders (replace_history skips it when
        // the history carries a system message); set it anyway so a
        // subsequent request WITHOUT a client system message starts
        // from the clean default rather than a stale composition.
        if (req.inject_override == "on" && !addendum.empty()) {
            client_sys->content += addendum;   // explicit opt-in only
        }
        ctx.engine.system(ctx.default_system);
    } else if (!addendum.empty()) {
        ctx.engine.system(ctx.default_system + addendum);
    } else {
        ctx.engine.system(ctx.default_system);
    }

    ctx.engine.replace_history(hist_minus_last);
}

// ---------------------------------------------------------------------------
// Strip <think>…</think> blocks (server-side).  Used for the non-streaming
// reply when --no-think was passed.  The streaming path uses a state-machine
// version inline so it can act per-token.
// ---------------------------------------------------------------------------
static std::string strip_think_blocks(const std::string & content) {
    if (content.empty()) return content;
    std::string out;
    out.reserve(content.size());
    size_t i = 0;
    while (i < content.size()) {
        size_t a = content.find("<think>",    i);
        size_t b = content.find("<thinking>", i);
        size_t open = std::min(a == std::string::npos ? std::string::npos : a,
                               b == std::string::npos ? std::string::npos : b);
        if (open == std::string::npos) { out.append(content, i, std::string::npos); break; }
        out.append(content, i, open - i);
        size_t ca = content.find("</think>",    open);
        size_t cb = content.find("</thinking>", open);
        size_t close = std::min(ca == std::string::npos ? std::string::npos : ca,
                                cb == std::string::npos ? std::string::npos : cb);
        if (close == std::string::npos) break;
        size_t close_end = content.find('>', close) + 1;
        i = close_end;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Non-streaming path — kept exactly as before. Caller guarantees ctx.engine_mu
// is held.
// ---------------------------------------------------------------------------
static void handle_chat_sync(ServerCtx & ctx, ChatRequest & req,
                             httplib::Response & res) {
    std::string content;
    std::vector<std::pair<std::string, std::string>> tool_calls;
    std::vector<std::string> tool_call_ids;
    std::string finish_reason = "stop";

    // Symmetric with the streaming path — drop any cancel flag left
    // over from a prior turn (the streaming path can race a disconnect
    // between turns; the sync path stays consistent for free).
    ctx.engine.clear_cancel();

    // A streamed request leaves its callbacks on the engine, and they point
    // into that request's handler, which has returned. Drop them, so that
    // this request does not call into it.
    ctx.engine.on_token(nullptr);
    ctx.engine.on_parser_chunk(nullptr);
    ctx.engine.on_tool(nullptr);
    ctx.engine.on_hop_reset(nullptr);
    ctx.engine.on_incomplete_retry(nullptr);
    ctx.engine.on_prompt_eval(nullptr);
    ctx.engine.on_prompt_progress(nullptr);

    try {
        if (req.client_tools) {
            // Only push the user message when this is a fresh turn — when
            // last_is_tool, the tool message is already part of history
            // (replace_history above) and the model is expected to consume
            // it directly.
            if (!req.last_is_tool) {
                ctx.engine.push_message("user", req.last_user);
            }
            auto turn = ctx.engine.generate_one();
            content       = std::move(turn.content);
            tool_calls    = std::move(turn.tool_calls);
            tool_call_ids = std::move(turn.tool_call_ids);
            finish_reason = std::move(turn.finish_reason);
        } else {
            content = ctx.engine.chat(req.last_user);
        }
    } catch (const std::exception & e) {
        ctx.n_errors.fetch_add(1, std::memory_order_relaxed);
        res.status = 500;
        res.set_content(error_json(std::string("engine error: ") + e.what(),
                                   "internal_error"),
                        "application/json");
        easyai::log::error(
            "[easyai-server] handle_chat_sync engine threw: %s "
            "(client_tools=%s last_user_bytes=%zu)",
            e.what(), req.client_tools ? "yes" : "no", req.last_user.size());
        return;
    }
    if (!tool_calls.empty()) ctx.n_tool_calls.fetch_add(tool_calls.size(),
                                                        std::memory_order_relaxed);
    if (ctx.no_think) content = strip_think_blocks(content);

    res.status = 200;
    const std::string body = build_chat_response(ctx.model_id, content,
                                                  tool_calls, tool_call_ids,
                                                  finish_reason);
    res.set_content(body, "application/json");
    if (auto * fp = easyai::log::file()) {
        std::fprintf(fp,
            "----- RESPONSE (sync) -----\n"
            "http_status=200 finish_reason=%s content_bytes=%zu tool_calls=%zu\n"
            "----- ASSISTANT CONTENT -----\n%s\n"
            "----- BODY (json) -----\n%s\n"
            "==========\n",
            finish_reason.c_str(), content.size(), tool_calls.size(),
            content.c_str(), body.c_str());
        std::fflush(fp);
    }
}

// ---------------------------------------------------------------------------
// Streaming path (Server-Sent Events).
//
// Standard OpenAI delta envelope is emitted for each generated piece:
//
//   data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}
//
// Plus two custom event types so the embedded webui can render tool activity
// inline:
//
//   event: easyai.tool_call
//   data: {"name":"web","arguments":"{...}","id":"call_1"}
//
//   event: easyai.tool_result
//   data: {"name":"web","content":"...","is_error":false}
//
// Generic OpenAI clients ignore unknown event types, so this is additive.
//
// All engine work happens INSIDE the chunked-content lambda so we can hold
// the engine mutex from there.  shared_ptr<ChatRequest> keeps the parsed
// state alive past `route_chat_completions`'s return.
// ---------------------------------------------------------------------------
static void handle_chat_stream(ServerCtx & ctx,
                               std::shared_ptr<ChatRequest> req_state,
                               httplib::Response & res) {
    res.set_header("Cache-Control",     "no-cache");
    res.set_header("X-Accel-Buffering", "no");

    res.set_chunked_content_provider("text/event-stream",
        [&ctx, req_state](size_t /*offset*/, httplib::DataSink & sink) -> bool {
            std::lock_guard<std::mutex> lock(ctx.engine_mu);

            ctx.reset_engine_defaults();
            prepare_engine_for_request(ctx, *req_state);

            // Drop any cancel flag left over from a prior turn before we
            // start decoding. Without this, a single dropped client would
            // poison the engine for every subsequent request.
            ctx.engine.clear_cancel();

            // Snapshot perf counters BEFORE this request so we can diff
            // them out at the end (llama_perf_context() returns cumulative
            // values across the lifetime of the llama_context).
            const auto perf_before = ctx.engine.perf_data();

            // ---- emit helpers --------------------------------------------
            //
            // Both helpers honour cpp-httplib's DataSink::write contract:
            // it returns false when the underlying socket can no longer
            // accept bytes — i.e. the client dropped. We surface that as
            // engine.request_cancel() so the decode loop bails out at the
            // next token boundary (otherwise the engine happily generates
            // for minutes against a dead socket; that's the bug Gustavo
            // hit, where two turns kept running after Ctrl+C and required
            // a server restart).
            //
            // Once cancelled, subsequent emits short-circuit to no-ops so
            // the unwinding agentic loop doesn't keep retrying the dead
            // sink and doesn't keep flipping the cancel flag back on (the
            // checks above already broke the decode loop).
            auto emit_data = [&sink, &ctx](const std::string & ev) {
                if (ctx.engine.cancel_requested()) return;
                std::string s = "data: " + ev + "\n\n";
                if (!sink.write(s.data(), s.size())) {
                    ctx.engine.request_cancel();
                }
            };
            auto emit_event = [&sink, &ctx](const std::string & evt_type, const std::string & ev) {
                if (ctx.engine.cancel_requested()) return;
                std::string s = "event: " + evt_type + "\ndata: " + ev + "\n\n";
                if (!sink.write(s.data(), s.size())) {
                    ctx.engine.request_cancel();
                }
            };
            // Dump JSON tolerantly: a multi-byte UTF-8 character can split
            // across two model tokens (one piece ends with the lead byte,
            // the next starts with the continuation byte 0x80-0xBF), and
            // strict-mode dump throws on an isolated continuation byte
            // ("invalid UTF-8 byte at index 0: 0x8B"), aborting the
            // service.  ::replace substitutes a U+FFFD glyph for invalid
            // bytes and keeps the stream alive.
            auto safe_dump = [](const ordered_json & j) {
                return j.dump(-1, ' ', false,
                              ordered_json::error_handler_t::replace);
            };

            // ---- streaming pipeline (llama-server-compatible) -----------
            // Mirror llama-server's emit pipeline:
            //   1. accumulate the model's raw text as it streams
            //   2. after each token, common_chat_parse(text, is_partial=true)
            //      with the current chat template's reasoning_format/parser,
            //      which extracts msg.reasoning_content + msg.content
            //   3. compute common_chat_msg_diff vs the previous parse
            //   4. emit standard OpenAI-shape SSE deltas with the new
            //      reasoning_content_delta / content_delta fields
            //
            // This is exactly what tools/server/server-task.cpp does, so the
            // embedded webui's native parsers (.choices[0].delta.content +
            // .choices[0].delta.reasoning_content) light up correctly.
            //
            // IMPORTANT: many chat templates (Qwen3-* in particular) raise
            // a Jinja exception if there's no user message in history, so
            // we must push the last user message BEFORE calling
            // chat_params_for_current_state — otherwise the render throws.
            // Once it's pushed we call chat_continue() (or generate_one
            // for client-tool mode) which doesn't re-push.
            //
            // EXCEPTION: when the request's last message is a tool result
            // (cli-remote / OpenAI-SDK feeding back a previous turn's
            // tool_call output), there's already a tool message in
            // history AND a user message earlier in the same history.
            // We don't push anything extra in that case.
            if (!req_state->last_is_tool) {
                ctx.engine.push_message("user", req_state->last_user);
            }
            const bool user_already_pushed = true;

            common_chat_params chat_p;
            try {
                chat_p = ctx.engine.chat_params_for_current_state(true);
            } catch (const std::exception & e) {
                std::fprintf(stderr,
                    "[easyai-server] chat_params render threw: %s — "
                    "falling back to generic parser\n", e.what());
            }
            // The PEG arena carries the template's reasoning and tool-call
            // rules; an empty arena makes common_chat_parse content-only.
            // The parser matches "</think>" and "<tool_call>" by token id,
            // so the reply is collected with its ids (on_parser_chunk).
            const common_chat_parser_params parser_params =
                ctx.engine.parser_params_for(chat_p);

            common_chat_input accumulated;
            common_chat_msg prev_msg;
            prev_msg.role = "assistant";
            const bool drop_thinking = ctx.no_think;
            // Tracks whether ANY content delta has been emitted during
            // this request.  When the parser blows up on malformed
            // tool_call syntax (Qwen-style doubled-brace JSON, etc.) the
            // partial parses all throw and the engine silently falls
            // back to msg.content=raw.  Without this flag the client
            // would see an empty bubble — see the post-chat_continue
            // last-resort emit below.
            bool        any_content_emitted   = false;
            size_t      content_bytes_emitted = 0;   // raw delta.content cumulative
            std::string content_text_emitted;        // accumulated visible text
                                                      // (for announce-pattern check)
            // Engine-dispatched tool count for THIS request. The local
            // `tool_calls` vector below is only populated in client_tools
            // mode; on the agentic path the engine runs tools internally
            // and that vector stays empty — so we can't use it to gate
            // the "incomplete response" warning. This counter is bumped
            // by the on_tool callback (which the engine fires for every
            // dispatch) and means "we did SOME useful work this request"
            // even if the final visible reply was empty.
            int         engine_tool_dispatches = 0;
            // Per-retry incomplete events the engine fires (announce-
            // only path or thought-only path). Counted so the final
            // incomplete log can say "engine retried N times before
            // giving up" instead of leaving the operator guessing.
            int         engine_incomplete_retries = 0;

            auto emit_diff = [&](const common_chat_msg_diff & d) {
                ordered_json delta = ordered_json::object();
                if (!d.reasoning_content_delta.empty() && !drop_thinking) {
                    delta["reasoning_content"] = d.reasoning_content_delta;
                }
                if (!d.content_delta.empty()) {
                    delta["content"] = d.content_delta;
                    any_content_emitted = true;
                    content_bytes_emitted += d.content_delta.size();
                    content_text_emitted += d.content_delta;
                }
                // tool_call deltas: skipped — we already surface them via
                // the easyai.tool_call / easyai.tool_result custom events.
                if (delta.empty()) return;
                ordered_json env;
                env["choices"] = json::array({{
                    {"index", 0},
                    {"delta", delta},
                    {"finish_reason", nullptr},
                }});
                emit_data(safe_dump(env));
            };

            // Defensive: re-route any <think>...</think> spans the partial
            // parser left inside msg.content into msg.reasoning_content.
            // Triggered when the model emits content BEFORE a reasoning
            // block (recap-thoughts pattern).  The auto-extract logic in
            // common_chat_parse only fires for a leading reasoning block,
            // so secondary <think> blocks leak into the bubble unless we
            // catch them here.  Keeps both content and reasoning monotonic
            // so compute_diffs doesn't throw on \"content shrunk\".
            auto extract_think_into_reasoning = [](common_chat_msg & m) {
                static const std::string kOpen  = "<think>";
                static const std::string kClose = "</think>";
                auto & c = m.content;
                auto & r = m.reasoning_content;
                size_t scan = 0;
                while (scan < c.size()) {
                    size_t open = c.find(kOpen, scan);
                    if (open == std::string::npos) break;
                    size_t close = c.find(kClose, open + kOpen.size());
                    if (close == std::string::npos) {
                        // Open without close yet — move tail to reasoning
                        // so it doesn't appear in content while streaming.
                        // Next pass picks up the close marker normally.
                        r.append(c, open + kOpen.size(), std::string::npos);
                        c.erase(open);
                        break;
                    }
                    r.append(c, open + kOpen.size(),
                             close - open - kOpen.size());
                    c.erase(open, close + kClose.size() - open);
                    scan = open;
                }
            };

            ctx.engine.on_token(nullptr);
            ctx.engine.on_parser_chunk([&](const common_chat_input & chunk) {
                accumulated.append(chunk);
                common_chat_msg new_msg;
                try {
                    new_msg = common_chat_parse(accumulated,
                                                /*is_partial=*/true,
                                                parser_params);
                } catch (const std::exception &) {
                    // Incomplete tag mid-stream — wait for more bytes.
                    return;
                }
                new_msg.role = "assistant";
                extract_think_into_reasoning(new_msg);
                std::vector<common_chat_msg_diff> diffs;
                try {
                    diffs = common_chat_msg_diff::compute_diffs(prev_msg, new_msg);
                } catch (const std::exception &) {
                    // compute_diffs is strict about monotonic tool_calls
                    // growth; incremental parses sometimes assemble a
                    // tool_call and then "unassemble" it as later tokens
                    // arrive (e.g. the parser briefly treats partial
                    // arguments as complete).  Rather than killing the
                    // stream, hold prev_msg on the last good state and
                    // wait for the next token to settle.
                    return;
                }
                prev_msg = new_msg;
                for (const auto & d : diffs) emit_diff(d);
            });

            // ---- on_tool: surface server-side dispatches to the client ----
            // Two channels:
            //   easyai.tool_call / easyai.tool_result custom SSE events for
            //     our own webui (drives the per-message status pill and any
            //     sidecar tool log in the future)
            //   a one-line inline markdown indicator so OpenAI-shape clients
            //     (incl. the bundle's own renderer) at least show that
            //     something happened
            // After firing we reset the incremental-parse state because
            // the next agentic hop is a fresh model turn — its text starts
            // from scratch even though it shares the same on_token callback.
            ctx.engine.on_tool([&](const easyai::ToolCall & c, const easyai::ToolResult & r) {
                ctx.n_tool_calls.fetch_add(1, std::memory_order_relaxed);
                ++engine_tool_dispatches;

                // The embedded webui's stream parser ignores the SSE
                // `event:` field and inspects every `data:` line as if it
                // were an OpenAI chunk — i.e. it does parsed.choices[0]
                // unguarded.  Our custom payloads have no .choices, so the
                // bundle throws "undefined is not an object" on every one.
                // Add an empty choices[] stub so the bundle's destructure
                // is harmless; our own monitorSSE keys off `evtType` and
                // never reads .choices on these payloads.
                ordered_json call_evt;
                call_evt["choices"]   = json::array({{
                    {"index", 0},
                    {"delta", json::object()},
                    {"finish_reason", nullptr},
                }});
                call_evt["name"]      = c.name;
                call_evt["arguments"] = c.arguments_json;
                call_evt["id"]        = c.id;
                emit_event("easyai.tool_call", safe_dump(call_evt));

                ordered_json res_evt;
                res_evt["choices"]  = json::array({{
                    {"index", 0},
                    {"delta", json::object()},
                    {"finish_reason", nullptr},
                }});
                res_evt["name"]        = c.name;
                res_evt["content"]     = r.content;
                res_evt["is_error"]    = r.is_error;
                res_evt["duration_ms"] = r.duration_ms;
                if (!r.display.empty()) res_evt["display"] = r.display;
                emit_event("easyai.tool_result", safe_dump(res_evt));

                // Tool-call status line goes into the reasoning channel
                // (`delta.reasoning_content`) instead of the visible
                // content body, so the bundle paints it inside the
                // collapsible Reasoning panel — same place the model's
                // thoughts live, since a tool dispatch is part of the
                // reasoning flow, not the user-facing answer.  Plain text
                // (no markdown asterisks) because the bundle renders
                // reasoning with whitespace-pre-wrap, not as markdown.
                //
                // Best-effort target hint: the most useful field of the
                // arguments JSON for "what is the model trying to reach".
                // We pick `url` (web action=fetch) first, then `query`
                // (web action=search), then `path` (*_file), then `command`
                // (bash).
                // Falls back to a short prefix of the raw args blob so
                // lesser-known tools still get *something* on the line.
                // Truncated to 80 chars to keep the log a single line.
                std::string target;
                try {
                    auto j = json::parse(c.arguments_json);
                    static constexpr const char * kKeys[] = {
                        "url", "query", "path", "command", "expr", "name",
                    };
                    for (const char * k : kKeys) {
                        if (j.contains(k) && j[k].is_string()) {
                            target = j[k].get<std::string>();
                            break;
                        }
                    }
                } catch (...) { /* leave target empty */ }
                if (target.empty() && !c.arguments_json.empty()
                                   && c.arguments_json != "{}") {
                    target = c.arguments_json;
                }
                if (target.size() > 80) { target.resize(80); target += "…"; }

                std::ostringstream tlog;
                tlog << "\n" << (r.is_error ? "❌ " : "● ") << c.name;
                tlog << " (" << r.duration_ms << "ms)";
                if (!target.empty()) tlog << " " << target;
                if (r.is_error) {
                    std::string reason = r.content;
                    if (reason.size() > 80) { reason.resize(80); reason += "…"; }
                    tlog << " — " << reason;
                }
                tlog << "\n";

                ordered_json delta;
                delta["choices"] = json::array({{
                    {"index", 0},
                    {"delta", {{"reasoning_content", tlog.str()}}},
                    {"finish_reason", nullptr},
                }});
                emit_data(safe_dump(delta));

                // Reset incremental-parse state for the next iteration.
                accumulated = common_chat_input();
                prev_msg = common_chat_msg{};
                prev_msg.role = "assistant";
            });

            // Engine fires this when chat_continue() throws away a turn and
            // restarts (e.g. thought-only retry path for Qwen3 fine-tunes
            // that terminate after </think> without an answer).  We need to
            // drop our incremental-parse state so the next hop's tokens are
            // diff'd from a clean baseline instead of being concatenated to
            // the discarded turn's reasoning.
            ctx.engine.on_hop_reset([&]() {
                accumulated = common_chat_input();
                prev_msg = common_chat_msg{};
                prev_msg.role = "assistant";
            });

            // Engine fires this between every batch of the prompt-eval
            // llama_decode loop (default n_batch=512 → one tick per
            // 512 tokens, plus a final tick at processed==total). We
            // surface it as `event: easyai.prompt_progress` carrying
            // {total, cache, processed, time_ms} — same shape
            // llama-server emits in its own `prompt_progress` field
            // (return_progress=true) so any client that already speaks
            // that contract works without changes. Drives the cli
            // shimmer's real "thinking N%" gauge and the webui chip's
            // "processing N%" label.
            //
            // Throttle: skip ticks that are < 80 ms apart from the
            // previous emit AND < 5 percentage points further along.
            // Keeps the SSE stream cheap on huge prompts (a 32 K-token
            // prompt at n_batch=512 generates 64 ticks; throttling
            // collapses them to ~12 visible updates) without losing
            // the final tick (always emitted).
            auto last_emit_ms  = std::make_shared<double>(-1.0);
            auto last_emit_pct = std::make_shared<int>(-1);

            // Per-request opt-out: when the client sent
            // stream_options.easyai_prompt_progress=false, skip wiring
            // the per-batch callback entirely. Saves the throttled
            // SSE traffic AND the per-batch llama_decode loop's
            // callback overhead. The final easyai.prompt_eval
            // summary (on_prompt_eval) still fires below. Setting
            // the callback to an empty std::function clears whatever
            // the previous request on the same shared engine wired
            // (engine.cpp gates on `if (cb)` before invoking).
            // Wire the per-batch progress callback when EITHER the client
            // wants SSE progress OR the operator runs --verbose (so the
            // server logs the CLI-style [prompt_progress] line regardless
            // of the client's wire preference). When neither is wanted,
            // clear the callback so a previous request's wiring on the
            // shared engine doesn't leak in.
            const bool emit_progress = req_state->emit_prompt_progress;
            const bool log_progress  = ctx.verbose;
            if (!emit_progress && !log_progress) {
                ctx.engine.on_prompt_progress(
                    easyai::PromptProgressCallback{});
            } else {
            ctx.engine.on_prompt_progress(
                [&, last_emit_ms, last_emit_pct, emit_progress, log_progress]
                (const easyai::PromptProgressReport & r) {
                    if (r.total <= 0) return;
                    const int pct = (int)(100.0 * r.processed / r.total);
                    const bool is_final = (r.processed >= r.total);
                    if (!is_final) {
                        if (*last_emit_ms >= 0
                                && r.ms - *last_emit_ms < 80.0
                                && pct - *last_emit_pct < 5) {
                            return;
                        }
                    }
                    *last_emit_ms  = r.ms;
                    *last_emit_pct = pct;

                    // CLI-style per-batch log (mirrors cli_client.cpp),
                    // teed to stderr + the raw transaction log. ctx-% is
                    // the LIVE projection — where the KV cache lands when
                    // this pass finishes: (cached + processed) / n_ctx.
                    if (log_progress) {
                        const int n_ctx    = ctx.engine.n_ctx();
                        const int ctx_used = r.cached + r.processed;
                        if (n_ctx > 0) {
                            int ctx_pct = (int)(100LL * ctx_used / n_ctx);
                            if (ctx_pct > 100) ctx_pct = 100;
                            easyai::log::write(
                                "easyai-server: [prompt_progress] %d/%d "
                                "(%d cached) %.0f ms → thinking %d%% · "
                                "ctx %d%% (%d/%d tok)\n",
                                r.processed, r.total, r.cached, r.ms,
                                pct, ctx_pct, ctx_used, n_ctx);
                        } else {
                            easyai::log::write(
                                "easyai-server: [prompt_progress] %d/%d "
                                "(%d cached) %.0f ms → thinking %d%%\n",
                                r.processed, r.total, r.cached, r.ms, pct);
                        }
                    }

                    if (!emit_progress) return;
                    ordered_json evt;
                    evt["choices"] = json::array({{
                        {"index", 0},
                        {"delta", json::object()},
                        {"finish_reason", nullptr},
                    }});
                    evt["total"]     = r.total;
                    evt["cache"]     = r.cached;
                    evt["processed"] = r.processed;
                    evt["time_ms"]   = r.ms;
                    evt["pct"]       = pct;   // convenience for clients
                    emit_event("easyai.prompt_progress", safe_dump(evt));
                });

            // Multi-part prompt processing is now wired. Push an
            // immediate 0% tick the instant the request lands so the
            // gauge starts at 0 right away — without it the first
            // visible tick is the first n_batch boundary (~512 tokens
            // in), and short prompts would jump straight to the final
            // 100% tick with no honest "just started" frame. Record it
            // in last_emit_pct only; last_emit_ms stays -1 so the first
            // real batch tick (which carries real timing) is never
            // throttled away.
            if (emit_progress) {
                *last_emit_pct = 0;
                ordered_json evt;
                evt["choices"] = json::array({{
                    {"index", 0},
                    {"delta", json::object()},
                    {"finish_reason", nullptr},
                }});
                evt["total"]     = 0;
                evt["cache"]     = 0;
                evt["processed"] = 0;
                evt["time_ms"]   = 0;
                evt["pct"]       = 0;
                emit_event("easyai.prompt_progress", safe_dump(evt));
            }
            }   // end progress-callback wiring

            // Engine fires this once per generate() AFTER the prompt-
            // eval llama_decode loop completes and BEFORE the first
            // token is sampled. We surface it as:
            //   1) A custom SSE event (easyai.prompt_eval) carrying
            //      n_tokens / n_cached / prompt_ms / tokens_per_second
            //      — read by our embedded webui's monitorSSE block to
            //      flip the per-message chip into a 'processing' state
            //      with the live counters, and by libeasyai-cli's
            //      Client to fire its own on_prompt_eval callback so
            //      easyai-cli (non-quiet mode) can print the same
            //      "prompt eval" status line llama-server reports.
            //   2) A reasoning_content delta with the same one-line
            //      summary, so generic OpenAI clients (anything that
            //      ignores custom event types) still see the timing
            //      inside the Thinking panel rather than nothing.
            //   3) A stderr log mirroring llama-server's `prompt eval
            //      time = X ms / N tokens / T t/s` line.
            // Fires once per agentic hop (= once per model turn) so
            // a multi-tool conversation gets one "prompt eval" line
            // per round-trip, matching what llama-server does.
            // What the model kept of its memory for the first prompt of this
            // request — the `cache_n` of the closing timings. (Until
            // 2027-01-01 that field was the size of the memory before the
            // request, which said nothing about what was reused.)
            int first_prompt_kept = -1;
            ctx.engine.on_prompt_eval(
                [&](const easyai::PromptEvalReport & r) {
                    if (first_prompt_kept < 0) first_prompt_kept = r.n_cached;
                    if (r.n_tokens <= 0) return;
                    const double tps = r.prompt_ms > 0.0
                        ? (r.n_tokens * 1000.0 / r.prompt_ms) : 0.0;
                    ordered_json evt;
                    evt["choices"] = json::array({{
                        {"index", 0},
                        {"delta", json::object()},
                        {"finish_reason", nullptr},
                    }});
                    evt["n_tokens"]            = r.n_tokens;
                    evt["n_cached"]            = r.n_cached;
                    evt["prompt_ms"]           = r.prompt_ms;
                    evt["tokens_per_second"]   = tps;
                    emit_event("easyai.prompt_eval", safe_dump(evt));

                    std::ostringstream line;
                    line << "\n          *  " << r.n_tokens << " tok";
                    if (r.n_cached > 0) line << " (" << r.n_cached << " cached)";
                    line << " · " << (long long) r.prompt_ms << " ms · "
                         << std::fixed << std::setprecision(1) << tps
                         << " t/s\n";
                    ordered_json delta;
                    delta["choices"] = json::array({{
                        {"index", 0},
                        {"delta", {{"reasoning_content", line.str()}}},
                        {"finish_reason", nullptr},
                    }});
                    emit_data(safe_dump(delta));

                    std::fprintf(stderr,
                        "[easyai-server] prompt eval: %d tok (%d cached) "
                        "%.0f ms %.1f t/s\n",
                        r.n_tokens, r.n_cached, r.prompt_ms, tps);
                });

            // Engine fires this every time it discards an "announce-only"
            // turn and is about to nudge + retry (and once more with
            // attempt=-1 when the retry budget is exhausted). We push a
            // reasoning_content delta so the webui's Thinking panel shows
            // the retry attempts live — without it, the UI looks frozen
            // for 10 silent retries before a final empty bubble appears.
            ctx.engine.on_incomplete_retry(
                [&](int attempt, int max, const std::string & reason) {
                    if (attempt > 0) ++engine_incomplete_retries;
                    std::ostringstream line;
                    if (attempt < 0) {
                        // Give-up signal — different visual cue.
                        line << "\n⚠ " << reason << "\n";
                    } else {
                        line << "\n↻ Retry " << attempt << "/" << max
                             << ": " << reason << " — nudging.\n";
                    }
                    ordered_json delta;
                    delta["choices"] = json::array({{
                        {"index", 0},
                        {"delta", {{"reasoning_content", line.str()}}},
                        {"finish_reason", nullptr},
                    }});
                    emit_data(safe_dump(delta));
                    // Stderr log so the operator sees retries in
                    // journalctl. The engine itself logs at retry
                    // time too; this line is the server-layer mirror
                    // so journalctl filters on `[easyai-server]` see
                    // the events without combing engine internals.
                    if (attempt < 0) {
                        std::fprintf(stderr,
                            "[easyai-server] retry budget exhausted: %s\n",
                            reason.c_str());
                    } else {
                        std::fprintf(stderr,
                            "[easyai-server] retry %d/%d: %s\n",
                            attempt, max, reason.c_str());
                    }
                });

            // ---- run the engine ----------------------------------------
            std::string finish_reason = "stop";
            std::vector<std::pair<std::string, std::string>> tool_calls;
            std::vector<std::string> tool_call_ids;
            std::string engine_final_content;     // captured from chat_continue
            try {
                // The user message has ALREADY been pushed above (so the
                // chat_params render works for templates that require it).
                // Use generate_one / chat_continue here so we don't push
                // it a second time.
                (void) user_already_pushed;
                if (req_state->client_tools) {
                    // Pure transport: emit one turn faithfully.  Detection
                    // of "model didn't deliver" (no tool_calls + tiny
                    // content) lives in the empty/incomplete-response
                    // signal computed AFTER the engine returns; both the
                    // webui and libeasyai-cli read that single flag from
                    // timings.incomplete and render their own placeholder.
                    // We do NOT retry, do NOT nudge, do NOT promote
                    // reasoning to content here — that's policy and
                    // belongs to the agent / app layer (where the user
                    // can opt in via --retry-on-incomplete or ignore it).
                    auto turn = ctx.engine.generate_one();
                    tool_calls    = std::move(turn.tool_calls);
                    tool_call_ids = std::move(turn.tool_call_ids);
                    finish_reason = tool_calls.empty() ? "stop" : "tool_calls";
                } else {
                    engine_final_content = ctx.engine.chat_continue();
                }
            } catch (const std::exception & e) {
                ctx.n_errors.fetch_add(1, std::memory_order_relaxed);
                ordered_json err;
                err["error"] = { {"message", e.what()}, {"type", "internal_error"} };
                emit_data(safe_dump(err));
                easyai::log::error(
                    "[easyai-server] handle_chat_stream engine threw: %s "
                    "(client_tools=%s last_user_bytes=%zu)",
                    e.what(), req_state->client_tools ? "yes" : "no",
                    req_state->last_user.size());
            }

            // Final non-partial parse to flush any reasoning/content the
            // partial parses may have held back due to incomplete tags.
            try {
                auto final_msg = common_chat_parse(accumulated,
                                                   /*is_partial=*/false,
                                                   parser_params);
                final_msg.role = "assistant";
                extract_think_into_reasoning(final_msg);
                auto diffs = common_chat_msg_diff::compute_diffs(prev_msg, final_msg);
                for (const auto & d : diffs) emit_diff(d);
            } catch (...) { /* best-effort drain */ }

            // Last-resort fallback: when EVERY partial parse threw (which
            // happens when the model emits malformed Qwen-style tool_call
            // syntax), on_token returned silently for every token and the
            // client never got a content delta.  The engine itself fell
            // back to msg.content=raw inside parse_assistant; surface that
            // as one synthesised delta so the bubble isn't empty.
            //
            // DEFENSIVE: strip any reasoning that we ALREADY streamed via
            // reasoning_content_delta — otherwise the user sees the same
            // thinking text twice (in our blue brain panel AND in the
            // message body).  We do this by removing any <think>…</think>
            // span from the synthesised content; if the engine already
            // separated reasoning out (post-2026-04-26 fix in
            // src/engine.cpp) this is a no-op.
            if (!any_content_emitted && !engine_final_content.empty()
                    && !req_state->client_tools) {
                std::string body = engine_final_content;
                // Drop everything between <think> and </think> (inclusive)
                // since reasoning has already been streamed.  Plain string
                // scan — std::regex blew the stack here once already
                // (commit 3dec718) so we keep it iterative.
                {
                    static const std::string open_tag  = "<think>";
                    static const std::string close_tag = "</think>";
                    size_t close_pos = body.find(close_tag);
                    if (close_pos != std::string::npos) {
                        size_t open_pos = body.find(open_tag);
                        size_t span_begin = (open_pos != std::string::npos
                                              && open_pos < close_pos)
                                               ? open_pos : 0;
                        body.erase(span_begin,
                                   close_pos + close_tag.size() - span_begin);
                        size_t lead = 0;
                        while (lead < body.size() &&
                               (body[lead] == '\n' || body[lead] == '\r' ||
                                body[lead] == ' '  || body[lead] == '\t')) ++lead;
                        if (lead) body.erase(0, lead);
                    }
                }
                if (!body.empty()) {
                    ordered_json env;
                    env["choices"] = json::array({{
                        {"index", 0},
                        {"delta", {{"content", body}}},
                        {"finish_reason", nullptr},
                    }});
                    emit_data(safe_dump(env));
                    any_content_emitted = true;
                }
            }

            // For client-tools mode, emit the assembled tool_calls array as
            // a single delta so OpenAI clients (and our webui) see them.
            if (!tool_calls.empty()) {
                ordered_json tc_arr = json::array();
                for (size_t i = 0; i < tool_calls.size(); ++i) {
                    ordered_json tc;
                    tc["index"]    = (int) i;
                    tc["id"]       = i < tool_call_ids.size() && !tool_call_ids[i].empty()
                                         ? tool_call_ids[i]
                                         : ("call_" + std::to_string(i));
                    tc["type"]     = "function";
                    tc["function"] = { {"name", tool_calls[i].first},
                                       {"arguments", tool_calls[i].second} };
                    tc_arr.push_back(tc);
                }
                ordered_json delta;
                delta["choices"] = json::array({{
                    {"index", 0},
                    {"delta", {{"tool_calls", tc_arr}}},
                    {"finish_reason", nullptr},
                }});
                emit_data(safe_dump(delta));
            }

            // Final close-out chunk — empty delta + finish_reason + the
            // llama-server-style `timings` block the embedded webui
            // consumes to show tokens/s, Reading/Generation phases, and
            // context usage.  We also include OpenAI-standard `usage` so
            // generic clients see the prompt/completion counts.
            const auto perf_after = ctx.engine.perf_data();
            const int  prompt_n     = std::max(0, perf_after.n_prompt_tokens    - perf_before.n_prompt_tokens);
            const int  predicted_n  = std::max(0, perf_after.n_predicted_tokens - perf_before.n_predicted_tokens);
            const double prompt_ms    = std::max(0.0, perf_after.prompt_ms    - perf_before.prompt_ms);
            const double predicted_ms = std::max(0.0, perf_after.predicted_ms - perf_before.predicted_ms);

            // INCOMPLETE-RESPONSE SIGNAL — single transport-level fact
            // shared between webui and libeasyai-cli.  Two thresholds,
            // because "tiny" depends on whether we're mid-task or not:
            //
            //   incomplete := tool_calls.empty()
            //              && ( content_bytes < kAnnounceFloor
            //                || (last_is_tool && content_bytes < kPostToolFloor) )
            //
            //  - kAnnounceFloor (80 B) catches the FIRST-turn pattern
            //    "Let me search…" / "I'll write the file now" — tiny
            //    reply, no tool_call, the user got nothing useful.
            //
            //  - kPostToolFloor (350 B) catches the MID-LOOP pattern
            //    where the model has already received tool results
            //    and is expected to either dispatch the next tool or
            //    synthesise a real deliverable, but instead emits a
            //    medium-size narration like "I've gathered substantial
            //    content from AP and BBC.  Let me fetch one more
            //    source before compiling the report." (152 bytes).
            //    The 80-byte floor missed those — this raised floor,
            //    gated on last_is_tool, catches them without ever
            //    flagging a normal short answer (chitchat turn with
            //    no tools registered → last_is_tool=false → 80 B
            //    floor only).
            //
            // Both are pure byte counts — NO natural-language regex,
            // no announcement pattern matching.  When this fires the
            // server just sets timings.incomplete=true; webui and
            // libeasyai-cli decide policy (Client::retry_on_incomplete
            // or render-placeholder).
            constexpr size_t kAnnounceFloor = 80;
            constexpr size_t kPostToolFloor = 350;

            // Announce-pattern detector — same intent as Engine's
            // retry_on_incomplete heuristic.  A *short* reply alone is
            // not enough to call something "incomplete" (a greeting like
            // "Hi! How can I help today?" is a valid 30-byte turn); it
            // only counts when content is empty OR the visible text is
            // a tool-announce narration ("Let me search…", "I'll look
            // that up…").
            auto looks_like_announce = [](const std::string & s) -> bool {
                if (s.empty()) return true;
                std::string lc;
                lc.reserve(s.size());
                for (char c : s) lc.push_back((char) std::tolower((unsigned char) c));
                static const char * patterns[] = {
                    "let me ",        "i'll ",          "i will ",
                    "i'm going to ",  "i am going to ", "let's ",
                    "one moment",     "hold on",        "give me a moment",
                    "give me a sec",  "searching ",     "looking up",
                    "looking that up","checking the",   "fetching ",
                    "i'll check",     "i'll look",      "i'll search",
                };
                for (const char * p : patterns) {
                    if (lc.find(p) != std::string::npos) return true;
                }
                return false;
            };

            // The local `tool_calls` vector is only populated in
            // client_tools mode; on the agentic path the engine
            // dispatches tools internally and that vector stays empty.
            // Use `engine_tool_dispatches` to also exclude requests
            // where the engine DID call tools — even an empty final
            // visible reply is not "incomplete" if the model spent
            // five web fetches getting there. The user typically sees
            // the tool dispatches in the Reasoning panel and the
            // server's last-resort fallback also paints the bubble
            // with the engine's promoted reasoning. Flagging that as
            // "incomplete" with a "no tool_call" warning is just
            // misleading.
            // A zero-work turn (predicted_n == 0 — no tokens generated)
            // is a HARD failure of this request, not an "incomplete"
            // one. The "incomplete" signal means "retry might help" —
            // model announced a tool, finished early, etc. — and the
            // client (libeasyai-cli + webui) will retry up to N times
            // on that signal. If predicted_n == 0 the model didn't run
            // at all (rendered prompt produced nothing decodable, or
            // EOG on the first sample), and a retry will reproduce
            // exactly the same zero work. The retry storm we see in
            // logs as "10 WARN incomplete in 0ms each" is the client
            // doing exactly this against a turn the server should
            // never have flagged as recoverable. Surface a distinct
            // "engine produced no output" WARN instead, and emit a
            // synthetic content delta + finish_reason="error" so the
            // client gets a real signal instead of an empty bubble.
            const bool engine_zero_work = (predicted_n == 0);
            const bool incomplete =
                !engine_zero_work
                && tool_calls.empty()
                && engine_tool_dispatches == 0
                && (content_bytes_emitted < kAnnounceFloor
                    || (req_state->last_is_tool
                        && content_bytes_emitted < kPostToolFloor))
                && looks_like_announce(content_text_emitted);
            if (engine_zero_work && content_bytes_emitted == 0 && tool_calls.empty()) {
                // A real engine failure (decode/compute error, context
                // overflow) leaves last_error set; show that instead of
                // guessing at a malformed history.
                const std::string engine_error = ctx.engine.last_error();
                if (!engine_error.empty()) {
                    easyai::log::error("[easyai-server] engine error: %s\n",
                                       engine_error.c_str());
                    finish_reason = "error";
                    ordered_json synth;
                    synth["choices"] = json::array({{
                        {"index", 0},
                        {"delta", {{"content",
                            "[engine error: " + engine_error + "]"}}},
                        {"finish_reason", nullptr},
                    }});
                    emit_data(safe_dump(synth));
                } else {
                    std::fprintf(stderr,
                        "[easyai-server] WARN zero-work turn (prompt_n=%d, "
                        "predicted_n=%d, finish_reason=%s, last_is_tool=%s).  "
                        "The engine produced nothing — likely the chat template "
                        "rendered an empty prompt (malformed assistant turn in "
                        "history?) or the model emitted EOG on the first sample. "
                        "Marking finish_reason=\"error\" so the client doesn't "
                        "retry against an input that can't recover.\n",
                        prompt_n, predicted_n, finish_reason.c_str(),
                        req_state->last_is_tool ? "yes" : "no");
                    easyai::log::mark_problem(
                        "Server: zero-work turn (prompt_n=%d predicted_n=%d "
                        "last_is_tool=%s) — finish_reason set to \"error\"",
                        prompt_n, predicted_n,
                        req_state->last_is_tool ? "yes" : "no");
                    finish_reason = "error";
                    // Emit a brief synthetic content delta so the client
                    // bubble isn't empty. Distinguishable from a normal
                    // empty reply by finish_reason="error".
                    ordered_json synth;
                    synth["choices"] = json::array({{
                        {"index", 0},
                        {"delta", {{"content",
                            "[engine produced no output — the request likely "
                            "hit a malformed assistant turn in history. Start a "
                            "new chat or rephrase.]"}}},
                        {"finish_reason", nullptr},
                    }});
                    emit_data(safe_dump(synth));
                }
            }
            if (incomplete) {
                std::fprintf(stderr,
                    "[easyai-server] WARN incomplete response (content_bytes=%zu, "
                    "engine_tools=%d, engine_retries=%d, prompt_n=%d, "
                    "predicted_n=%d, finish_reason=%s).  "
                    "Common causes: model announced a tool but didn't emit it, "
                    "tool-error chain (rate-limit), over-prescriptive system "
                    "prompt, model exhausted on a niche question. Bump "
                    "--max-incomplete-retries (default 10) if the model needs "
                    "more chances on every turn.\n",
                    content_bytes_emitted, engine_tool_dispatches,
                    engine_incomplete_retries, prompt_n, predicted_n,
                    finish_reason.c_str());
                std::string content_snippet = content_text_emitted;
                if (content_snippet.size() > 400)
                    content_snippet = content_snippet.substr(0, 400) + "…";
                easyai::log::mark_problem(
                    "Server: stream marked incomplete=true\n"
                    "content_bytes=%zu predicted_n=%d prompt_n=%d "
                    "finish_reason=%s last_is_tool=%s\n"
                    "content text: %s",
                    content_bytes_emitted, predicted_n, prompt_n,
                    finish_reason.c_str(),
                    req_state->last_is_tool ? "yes" : "no",
                    content_snippet.c_str());
            }

            ordered_json done_delta;
            done_delta["choices"] = json::array({{
                {"index", 0},
                {"delta", json::object()},
                {"finish_reason", finish_reason},
            }});
            // NOTE: do NOT set "agentic" as a boolean — the embedded webui
            // expects timings.agentic to be an object of shape
            // {llm:{prompt_n,prompt_ms,predicted_n,predicted_ms},perTurn:[…]}
            // and crashes the stats component when it gets a primitive.
            // Leaving the field out makes the renderer fall back to the
            // top-level timings, which is what we want.
            // Cumulative session usage for the bar's ctx counter.
            // perf_after.n_ctx_used is the live KV-cache fill — exactly
            // how many tokens of n_ctx the chat history is occupying
            // RIGHT NOW, including system prompt + every prior turn.
            // We also send n_ctx so the webui doesn't need /props for
            // the denominator.  cache_n is the number of tokens of the
            // first prompt of this request that were already in the
            // model's memory and were not read again (prompt reuse).
            const int n_ctx_total = ctx.engine.n_ctx();
            const int n_ctx_used  = perf_after.n_ctx_used;
            done_delta["timings"] = {
                {"prompt_n",     prompt_n},
                {"prompt_ms",    prompt_ms},
                {"predicted_n",  predicted_n},
                {"predicted_ms", predicted_ms},
                // speculation (llama-server's names): draft tokens proposed
                // and how many of them the model accepted; 0 without it
                {"draft_n",          std::max(0, perf_after.n_drafted        - perf_before.n_drafted)},
                {"draft_n_accepted", std::max(0, perf_after.n_draft_accepted - perf_before.n_draft_accepted)},
                {"cache_n",      std::max(0, first_prompt_kept)},
                {"ctx_used",     n_ctx_used},
                {"n_ctx",        n_ctx_total},
                // Single transport-level signal (see above).  The webui
                // injection (block 4 SSE handler) and libeasyai-cli's
                // Client both read `timings.incomplete` to decide
                // whether to surface a placeholder / trigger an opt-in
                // retry.  Server stays policy-free.
                {"incomplete",   incomplete},
            };
            done_delta["usage"] = {
                {"prompt_tokens",     prompt_n},
                {"completion_tokens", predicted_n},
                {"total_tokens",      prompt_n + predicted_n},
            };
            emit_data(safe_dump(done_delta));
            emit_data("[DONE]");

            // ALWAYS log the produced assistant turn — exactly the data
            // the operator needs to correlate "model misbehaved" reports
            // against what actually crossed the wire.  Stays off stderr
            // (still gated on --verbose); only the /tmp raw log gets
            // this block.
            if (auto * fp = easyai::log::file()) {
                std::fprintf(fp,
                    "----- RESPONSE (stream) -----\n"
                    "finish_reason=%s incomplete=%s prompt_n=%d predicted_n=%d "
                    "content_bytes=%zu accumulated_bytes=%zu tool_calls=%zu\n"
                    "----- ASSISTANT CONTENT -----\n%s\n"
                    "----- ACCUMULATED RAW (model output incl. tool_call markup) -----\n%s\n",
                    finish_reason.c_str(), incomplete ? "yes" : "no",
                    prompt_n, predicted_n,
                    content_bytes_emitted, accumulated.size(),
                    tool_calls.size(),
                    content_text_emitted.c_str(),
                    accumulated.text.c_str());
                if (!tool_calls.empty()) {
                    std::fputs("----- TOOL CALLS -----\n", fp);
                    for (size_t i = 0; i < tool_calls.size(); ++i) {
                        const std::string & tid = i < tool_call_ids.size()
                                                       ? tool_call_ids[i]
                                                       : std::string();
                        std::fprintf(fp,
                            "tool_call[%zu]: name=%s id=%s args=%s\n",
                            i, tool_calls[i].first.c_str(),
                            tid.empty() ? "(none)" : tid.c_str(),
                            tool_calls[i].second.c_str());
                    }
                }
                std::fputs("==========\n", fp);
                std::fflush(fp);
            }

            // If we got here because the client dropped, leave a clear
            // marker in the raw log — operators looking at "why did the
            // server suddenly stop generating" should not have to guess.
            if (ctx.engine.cancel_requested()) {
                std::fprintf(stderr,
                    "[easyai-server] turn cancelled (client disconnected)\n");
                if (auto * fp = easyai::log::file()) {
                    std::fputs("----- CANCELLED (client dropped) -----\n", fp);
                    std::fflush(fp);
                }
            }

            sink.done();
            return true;
        });
}

// ---------------------------------------------------------------------------
// POST /v1/chat/completions — dispatch to sync or stream path.
// ---------------------------------------------------------------------------
// No model loaded (start-up load failed or no --model): every generation
// route answers 503 with a pointer at the model manager instead of touching
// the engine. The server stays up so /models can download, run or slink one.
static bool require_model(ServerCtx & ctx, httplib::Response & res) {
    if (ctx.engine.is_loaded()) return true;
    res.status = 503;
    ordered_json err;
    err["error"] = {
        {"message", "no model loaded — open /models to download, run or slink one" +
                    (ctx.load_error.empty() ? std::string() : " (" + ctx.load_error + ")")},
        {"type",    "model_not_loaded"},
    };
    res.set_content(err.dump(), "application/json");
    return false;
}

static void route_chat_completions(ServerCtx & ctx, const httplib::Request & req,
                                   httplib::Response & res) {
    if (!require_model(ctx, res)) return;
    // ALWAYS log the full incoming POST body + summary to the raw
    // transaction log (auto-opened by Engine::load).  No verbose flag
    // gate: this is exactly the data the operator needs when a turn
    // misbehaves — we suspect the OpenAI-protocol round-trip is
    // dropping tool_calls / tool_call_id from history (see audit
    // notes in the commit), and capturing the wire-level body lets us
    // confirm what every client actually sent.  Stderr is left alone
    // (still gated on --verbose) so the journal doesn't drown.
    if (auto * fp = easyai::log::file()) {
        char ts[32] = {0};
        const auto t = std::time(nullptr);
        std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
        std::fprintf(fp,
            "\n========== REQUEST %s ==========\n"
            "POST %s  remote=%s  body_bytes=%zu  ct=%s\n"
            "----- HEADERS -----\n",
            ts, req.path.c_str(),
            req.remote_addr.c_str(), req.body.size(),
            req.get_header_value("Content-Type").c_str());
        for (const auto & h : req.headers) {
            // Redact bearer auth so log files are safe to share.
            const std::string & k = h.first;
            std::string v = h.second;
            if (k == "Authorization" || k == "X-Easyai-Api-Key") v = "<redacted>";
            std::fprintf(fp, "%s: %s\n", k.c_str(), v.c_str());
        }
        std::fprintf(fp, "----- BODY -----\n%s\n", req.body.c_str());
        std::fflush(fp);
    }

    auto state = std::make_shared<ChatRequest>();
    if (!parse_chat_request(req, res, *state)) {
        easyai::log::mark_problem(
            "Server: parse_chat_request rejected POST /v1/chat/completions "
            "(http_status=%d body_bytes=%zu)\nbody: %.*s",
            res.status, req.body.size(),
            (int) std::min<size_t>(2048, req.body.size()),
            req.body.c_str());
        return;
    }

    ctx.n_requests.fetch_add(1, std::memory_order_relaxed);

    if (auto * fp = easyai::log::file()) {
        std::fprintf(fp,
            "----- PARSED REQUEST -----\n"
            "client_tools=%s stream=%s tools=%zu hist=%zu "
            "last_user_bytes=%zu last_is_tool=%s inject_override=%s effort=%s\n",
            state->client_tools ? "yes" : "no",
            state->stream       ? "yes" : "no",
            state->client_tools ? state->tools_blob.size() : ctx.default_tools.size(),
            state->hist.size(),
            state->last_user.size(),
            state->last_is_tool ? "yes" : "no",
            state->inject_override.empty() ? "(default)" : state->inject_override.c_str(),
            state->reasoning_effort_set ? state->reasoning_effort.c_str() : "(default)");
        std::fflush(fp);
    }

    if (ctx.verbose) {
        std::fprintf(stderr,
            "[easyai-server] POST /v1/chat/completions  client_tools=%s "
            "stream=%s tools=%zu hist=%zu last_user_bytes=%zu inject_override=%s effort=%s\n",
            state->client_tools ? "yes" : "no",
            state->stream       ? "yes" : "no",
            state->client_tools ? state->tools_blob.size() : ctx.default_tools.size(),
            state->hist.size(),
            state->last_user.size(),
            state->inject_override.empty() ? "(default)" : state->inject_override.c_str(),
            state->reasoning_effort_set ? state->reasoning_effort.c_str() : "(default)");
    }

    if (state->stream) {
        // Streaming path: lock + engine work happen inside the chunked
        // content provider lambda (which runs after this function returns).
        handle_chat_stream(ctx, state, res);
    } else {
        std::lock_guard<std::mutex> lock(ctx.engine_mu);
        ctx.reset_engine_defaults();
        prepare_engine_for_request(ctx, *state);
        handle_chat_sync(ctx, *state, res);
    }
}

// ---------------------------------------------------------------------------
// GET /v1/models
// ---------------------------------------------------------------------------
static void route_models(ServerCtx & ctx, const httplib::Request &,
                         httplib::Response & res) {
    ordered_json env;
    env["object"] = "list";
    env["data"]   = json::array({{
        {"id",      ctx.model_id},
        {"object",  "model"},
        {"created", 0},
        {"owned_by","easyai"},
    }});
    res.set_content(env.dump(), "application/json");
}

// ---------------------------------------------------------------------------
// GET /api/tags  →  Ollama-compat list-models response.
// ---------------------------------------------------------------------------
// Some clients (LobeChat, OpenWebUI in Ollama mode, Continue's
// Ollama provider, custom integrations) discover available models
// by hitting /api/tags. We expose the same single model that
// /v1/models exposes — easyai-server is single-model — but
// rendered in Ollama's shape so those clients work out of the box.
//
// Ollama's response is:
//   { "models": [ { "name", "modified_at", "size", "digest", "details": {...} } ] }
//
// We don't compute a real digest / size from the GGUF (would
// require a stat at startup); placeholders are fine — the field is
// only used by Ollama clients to decide whether to re-pull, which
// doesn't apply to us.
static void route_ollama_tags(ServerCtx & ctx, const httplib::Request &,
                              httplib::Response & res) {
    ordered_json m;
    m["name"]        = ctx.model_id;
    m["model"]       = ctx.model_id;       // newer Ollama clients prefer this
    m["modified_at"] = "1970-01-01T00:00:00Z";
    m["size"]        = 0;
    m["digest"]      = "";
    ordered_json details;
    details["format"]              = "gguf";
    details["family"]              = "easyai";
    details["families"]            = json::array({"easyai"});
    details["parameter_size"]      = "";
    details["quantization_level"]  = "";
    m["details"] = std::move(details);

    ordered_json env;
    env["models"] = json::array({m});
    res.set_content(env.dump(), "application/json");
}

// GET /api/show  →  Ollama-compat single-model detail.
// ---------------------------------------------------------------------------
// Some clients post `{"name": "<id>"}` to /api/show to inspect a
// model's metadata. We return the same details block /api/tags
// emits, plus a `modelfile` placeholder.
static void route_ollama_show(ServerCtx & ctx, const httplib::Request & req,
                              httplib::Response & res) {
    // The body may be {"name": "..."} or {"model": "..."}; we don't
    // care which — we only ever serve the one model loaded.
    (void) req;
    ordered_json env;
    env["modelfile"]   = "# easyai-server (single model loaded)";
    env["parameters"]  = "";
    env["template"]    = "";
    ordered_json details;
    details["format"]              = "gguf";
    details["family"]              = "easyai";
    details["families"]            = json::array({"easyai"});
    details["parameter_size"]      = "";
    details["quantization_level"]  = "";
    env["details"] = std::move(details);
    env["model_info"] = json::object();
    res.set_content(env.dump(), "application/json");
}

// POST /mcp  →  Model Context Protocol (JSON-RPC 2.0).
// ---------------------------------------------------------------------------
// Stateless request/response. Other AI applications (Claude
// Desktop via stdio bridge, Cursor / Continue over HTTP, custom
// JSON-RPC clients) call here to enumerate easyai's tool catalogue
// and dispatch tools by name. The protocol's full surface is
// documented in MCP.md; this handler is just the JSON-RPC pipe.
//
// Auth posture is opt-in via the [MCP_USER] section of
// /etc/easyai/easyai.ini (or whatever --config points at):
//
//   - section absent / empty           → MCP open (no auth)
//   - section has at least one user    → Bearer token required;
//                                         the username on the
//                                         matching entry is logged
//                                         per request for audit
//
// This kept zero-friction local-dev open by default while letting
// production ops drop a key in the INI without a restart cadence
// other than the SAME `systemctl restart easyai-server` that
// applies to every config change.

// check_mcp_auth — returns true if the request is authorised (or if
// MCP auth is OPEN). On 401, fills `res` and returns false. On
// success, sets `user_out` to the username from [MCP_USER] (or
// empty when MCP is open).
//
// Thin wrapper around easyai::mcp::check_bearer (in libeasyai) so
// this binary and easyai-mcp-server share the same auth logic. The
// transport-specific bits (header read, response write) stay here.
static bool check_mcp_auth(ServerCtx &                ctx,
                           const httplib::Request &   req,
                           std::string &              user_out,
                           httplib::Response &        res) {
    auto verdict = easyai::mcp::check_bearer(
        ctx.mcp_keys, req.get_header_value("Authorization"));
    if (verdict.ok) {
        user_out = std::move(verdict.user);
        return true;
    }
    res.status = verdict.status;
    if (!verdict.www_authenticate.empty()) {
        res.set_header("WWW-Authenticate", verdict.www_authenticate);
    }
    res.set_content(verdict.body, "application/json");
    user_out.clear();
    return false;
}

static void route_mcp(ServerCtx & ctx, const httplib::Request & req,
                      httplib::Response & res) {
    std::string mcp_user;
    if (!check_mcp_auth(ctx, req, mcp_user, res)) return;

    if (!mcp_user.empty()) {
        // Audit log — operator can `journalctl -u easyai-server | grep "[mcp]"`
        // to see who hit the endpoint. We log per-request without the
        // method body because tool arguments may carry sensitive
        // values (file contents, secrets the model was told to save).
        std::fprintf(stderr,
            "[mcp] request from user '%s'\n", mcp_user.c_str());
    }

    easyai::mcp::ServerInfo info;
    info.name             = "easyai-server";
    info.version          = "0.1.0";
    info.protocol_version = "2024-11-05";

    // Hold the engine mutex briefly only if a tool dispatch ends up
    // touching engine state — we DON'T need the lock for the
    // dispatcher itself (pure function over `default_tools`). Tool
    // handlers serialise themselves where they need to.
    std::string body = easyai::mcp::handle_request(
        req.body, ctx.default_tools, info);

    if (body.empty()) {
        // Notification (request without `id`) per JSON-RPC 2.0:
        // server MUST NOT respond. Use 204 No Content.
        res.status = 204;
        return;
    }
    res.set_content(body, "application/json");
}

// GET /v1/tools  →  tool catalog so the webui can render a popover with
// {name, description} pairs.  Read-only; no auth needed when the rest of
// /v1/* is open, gated by require_auth otherwise (wired at route mount).
// ---------------------------------------------------------------------------
static void route_tools(ServerCtx & ctx, const httplib::Request &,
                        httplib::Response & res) {
    // Emit both descriptions so consumers can pick: webui shows the
    // full manual in a popover, easyai-cli prefers the short trigger
    // when building its system-prompt tools_block.  Pre-Shape-C
    // callers that only read `description` keep working unchanged.
    ordered_json arr = json::array();
    for (const auto & t : ctx.default_tools) {
        ordered_json e;
        e["name"]              = t.name;
        e["description"]       = t.description;
        e["short_description"] = t.wire_description();
        arr.push_back(std::move(e));
    }
    ordered_json env;
    env["object"] = "list";
    env["data"]   = std::move(arr);
    res.set_content(env.dump(), "application/json");
}

// ---------------------------------------------------------------------------
// POST /v1/preset  body: {"preset": "creative"}  → ambient defaults change.
// ---------------------------------------------------------------------------
static void route_preset(ServerCtx & ctx, const httplib::Request & req,
                         httplib::Response & res) {
    try {
        json b = json::parse(req.body);
        std::string name = b.value("preset", "precise");
        const easyai::Preset * p = easyai::find_preset(name);
        if (!p) {
            res.status = 400;
            res.set_content(error_json("unknown preset: " + name), "application/json");
            return;
        }
        std::lock_guard<std::mutex> lock(ctx.engine_mu);
        ctx.apply_preset(*p);
        res.set_content(json{{"applied", p->name}}.dump(), "application/json");
    } catch (const std::exception & e) {
        res.status = 400;
        res.set_content(error_json(std::string("bad request: ") + e.what()),
                        "application/json");
    }
}

// ---------------------------------------------------------------------------
// Voice transcription — POST /v1/audio/transcriptions (OpenAI audio shape).
// ---------------------------------------------------------------------------
static std::string stt_model_id(const ServerCtx & ctx) {
    if (!ctx.stt.is_loaded()) return "";
    std::string p = ctx.stt.model_path();
    std::error_code ec;
    auto real = std::filesystem::weakly_canonical(p, ec);
    if (!ec && !real.empty()) p = real.string();
    auto slash = p.find_last_of("/\\"); if (slash != std::string::npos) p = p.substr(slash + 1);
    auto dot = p.find_last_of('.');     if (dot != std::string::npos) p = p.substr(0, dot);
    return p;
}

static bool require_stt(ServerCtx & ctx, httplib::Response & res) {
    if (ctx.stt.is_loaded()) return true;
    res.status = 503;
    ordered_json err;
    err["error"] = {
        {"message", "no STT model loaded — open /models → Local models → Voice transcription" +
                    (ctx.stt_error.empty() ? std::string() : " (" + ctx.stt_error + ")")},
        {"type",    "stt_not_loaded"},
    };
    res.set_content(err.dump(), "application/json");
    return false;
}

static bool is_wav_content_type(const std::string & ct) {
    static const char * const kWav[] = { "audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave" };
    for (const char * k : kWav) if (ct.compare(0, std::strlen(k), k) == 0) return true;
    return false;
}

static void route_transcriptions(ServerCtx & ctx, const httplib::Request & req,
                                 httplib::Response & res) {
    if (!require_stt(ctx, res)) return;

    std::string audio, language = ctx.stt_language, format = "json", prompt;
    if (req.is_multipart_form_data()) {
        if (!req.form.has_file("file")) {
            res.status = 400;
            res.set_content(error_json("multipart field 'file' (WAV) is required", "invalid_request_error"),
                            "application/json");
            return;
        }
        audio = req.form.get_file("file").content;
        if (req.form.has_field("language"))        language = req.form.get_field("language");
        if (req.form.has_field("response_format")) format   = req.form.get_field("response_format");
        if (req.form.has_field("prompt"))          prompt   = req.form.get_field("prompt");
    } else if (is_wav_content_type(req.get_header_value("Content-Type"))) {
        audio = req.body;
        if (req.has_param("language"))        language = req.get_param_value("language");
        if (req.has_param("response_format")) format   = req.get_param_value("response_format");
        if (req.has_param("prompt"))          prompt   = req.get_param_value("prompt");
    } else {
        res.status = 415;
        res.set_content(error_json("send multipart/form-data with a 'file' field, or a raw body with "
                                   "Content-Type: audio/wav (PCM16 or float32 WAV; the webui converts "
                                   "the microphone recording itself)", "unsupported_media_type"),
                        "application/json");
        return;
    }

    std::vector<float> pcm; std::string err;
    if (!easyai::decode_wav(audio, pcm, err)) {
        res.status = 400;
        res.set_content(error_json("bad audio: " + err, "invalid_request_error"), "application/json");
        return;
    }

    easyai::Stt::Result r; bool ok;
    {
        std::lock_guard<std::mutex> lk(ctx.stt_mu);
        if (!require_stt(ctx, res)) return;   // unloaded while we waited
        ok = ctx.stt.transcribe(pcm.data(), pcm.size(), language, prompt, r);
        if (!ok) err = ctx.stt.last_error();
    }
    if (!ok) {
        ctx.n_errors++;
        res.status = 500;
        res.set_content(error_json("transcription failed: " + err, "internal_error"), "application/json");
        return;
    }
    ctx.n_transcriptions++;
    std::fprintf(stderr, "[easyai-server] stt: %.1fs audio -> %zu chars in %.0f ms (lang=%s)\n",
                 r.audio_ms / 1000.0, r.text.size(), r.run_ms, r.language.c_str());

    if (format == "text") {
        res.set_content(r.text + "\n", "text/plain; charset=utf-8");
        return;
    }
    ordered_json j;
    if (format == "verbose_json") {
        j["task"]     = "transcribe";
        j["language"] = r.language;
        j["duration"] = r.audio_ms / 1000.0;
        j["text"]     = r.text;
        ordered_json segs = ordered_json::array();
        int id = 0;
        for (const auto & sg : r.segments)
            segs.push_back({ {"id", id++}, {"start", sg.t0_ms / 1000.0}, {"end", sg.t1_ms / 1000.0}, {"text", sg.text} });
        j["segments"] = std::move(segs);
    } else {
        j["text"] = r.text;
    }
    res.set_content(j.dump(), "application/json");
}

// ---------------------------------------------------------------------------
// POST /v1/audio/speech  →  OpenAI-shaped text-to-speech (spec.md
// "easyai-assistant — voice assistant service"). {model, input, voice, response_format, speed} in,
// audio/wav (PCM16 mono) out. voice: "pt" | "en" | engine voice name.
// ---------------------------------------------------------------------------
static constexpr std::size_t kTtsMaxChars = 4000;

static void route_speech(ServerCtx & ctx, const httplib::Request & req, httplib::Response & res) {
    bool tts_ok; std::string tts_err;
    { std::lock_guard<std::mutex> lk(ctx.tts_mu); tts_ok = ctx.tts.available(); tts_err = ctx.tts_error; }
    if (!tts_ok) {
        res.status = 503;
        res.set_content(error_json("no text-to-speech engine: " + (tts_err.empty() ? std::string("configure [TTS]") : tts_err),
                                   "tts_not_available"), "application/json");
        return;
    }
    nlohmann::json body;
    try { body = nlohmann::json::parse(req.body); }
    catch (...) { res.status = 400; res.set_content(error_json("invalid JSON", "invalid_request_error"), "application/json"); return; }
    const std::string input  = body.value("input", "");
    const std::string voice  = body.value("voice", "en");
    const std::string format = body.value("response_format", "wav");
    if (input.empty()) { res.status = 400; res.set_content(error_json("'input' is required", "invalid_request_error"), "application/json"); return; }
    if (input.size() > kTtsMaxChars) {
        res.status = 400;
        res.set_content(error_json("'input' longer than " + std::to_string(kTtsMaxChars) + " bytes", "invalid_request_error"), "application/json");
        return;
    }
    if (format != "wav") {
        res.status = 415;
        res.set_content(error_json("response_format '" + format + "' not supported (wav only)", "unsupported_media_type"), "application/json");
        return;
    }
    std::vector<std::int16_t> pcm; int rate = 0; std::string err;
    bool ok;
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(ctx.tts_mu);
        ok = ctx.tts.synthesize(input, voice, pcm, rate, err);
    }
    if (!ok) {
        ctx.n_errors++;
        res.status = 500;
        res.set_content(error_json("speech synthesis failed: " + err, "internal_error"), "application/json");
        return;
    }
    ctx.n_speech++;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[easyai-server] tts: %zu chars -> %.1fs audio in %.0f ms (%s, voice=%s)\n",
                 input.size(), (double) pcm.size() / rate, ms, ctx.tts.engine().c_str(), voice.c_str());
    res.set_content(easyai::encode_wav_pcm16(pcm.data(), pcm.size(), rate), "audio/wav");
}

// ---------------------------------------------------------------------------
// GET /health   →  small status JSON.
// ---------------------------------------------------------------------------
// "12.3 GiB" — for the banner's memory line.
static std::string fmt_gib(std::uint64_t b) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f GiB", (double) b / 1073741824.0);
    return buf;
}

// Where the weights live and how the paged experts are served — /health
// "memory" (spec.md "Disk-paged MoE experts"). Counters are cumulative since
// the model was loaded; the rates are shares of routed (layer, expert)
// activations: gpu = GPU hot-expert cache, ram = page cache, disk = read
// from the GGUF.
static ordered_json memory_json(const easyai::Engine::MemoryInfo & m) {
    ordered_json j;
    j["mode"]       = m.mode;
    j["requested"]  = m.requested;
    j["reason"]     = m.reason;
    j["weights_bytes"] = m.model_bytes;
    j["experts_bytes"] = m.expert_bytes;
    j["ram_bytes"]     = m.ram_bytes;
    j["gpu_layers"]    = m.gpu_layers;
    if (m.mode == "paged") {
        j["gpu_expert_cache_bytes"] = m.gpu_cache_bytes;
        j["expert_prefetch"]        = m.prefetch;
        const auto & p = m.pager;
        ordered_json e;
        e["layers"]          = p.layers;
        e["gpu_cache_slots"] = p.gpu_cache_slots;
        e["ubatches"]        = p.ubatches;
        e["routed"]          = p.routed;
        e["gpu_hits"]        = p.gpu_hits;
        e["ram_hits"]        = p.ram_hits;
        e["disk_reads"]      = p.disk_reads;
        e["prefetch_bytes"]  = p.prefetch_bytes;
        const double n = p.routed > 0 ? (double) p.routed : 1.0;
        e["gpu_hit_rate"]  = p.routed ? (double) p.gpu_hits   / n : 0.0;
        e["ram_hit_rate"]  = p.routed ? (double) p.ram_hits   / n : 0.0;
        e["disk_rate"]     = p.routed ? (double) p.disk_reads / n : 0.0;
        j["experts"] = std::move(e);
    }
    return j;
}

static void route_health(ServerCtx & ctx, const httplib::Request &,
                         httplib::Response & res) {
    ordered_json j;
    j["status"]  = "ok";
    j["model"]   = ctx.model_id;
    j["model_loaded"] = ctx.engine.is_loaded();
    if (!ctx.load_error.empty()) j["load_error"] = ctx.load_error;
    j["backend"] = ctx.engine.backend_summary();
    j["tools"]   = ctx.default_tools.size();
    j["preset"]  = ctx.default_preset.name;
    // When true, this preset overrides a request's temperature/top_p/top_k
    // and any inline preset; clients can't tune sampling. Always false for
    // the default `auto` preset. Does not affect reasoning_effort.
    j["preset_authoritative"] = ctx.preset_authoritative();
    j["reasoning_effort"] = ctx.default_reasoning_effort.empty()
                                ? "auto" : ctx.default_reasoning_effort;
    j["stt_loaded"] = ctx.stt.is_loaded();
    j["stt_model"]  = stt_model_id(ctx);
    if (!ctx.stt.is_loaded() && !ctx.stt_error.empty()) j["stt_error"] = ctx.stt_error;
    j["tls"] = ctx.tls;
    {
        std::lock_guard<std::mutex> lk(ctx.tts_mu);   // the Assistant tab may re-configure the voices meanwhile
        j["tts_available"] = ctx.tts.available();
        j["tts_engine"]    = ctx.tts.engine();
        if (ctx.tts.engine() == "http" || ctx.tts.engine() == "kokoro") j["tts_fallback"] = ctx.tts.fallback_engine();
    }
    {
        // The built-in voice assistant: enabled = the INI value in effect,
        // running = its thread is up. The live state (listening, speaking…)
        // says what the room is doing and stays behind the dashboard's
        // password (/models/api/status, /models/api/assistant/status).
        std::lock_guard<std::mutex> lk(ctx.assistant_mu);
        j["assistant_enabled"] = ctx.assistant_cfg.enabled;
    }
    j["assistant_running"] = ctx.assistant.running();
    if (ctx.engine.is_loaded()) j["memory"] = memory_json(ctx.engine.memory_info());

    // Compatibility shims this server speaks. Lets clients
    // auto-detect which API they can use without trial requests.
    ordered_json compat;
    compat["openai"]   = "/v1/chat/completions";
    compat["ollama"]   = "/api/tags";
    compat["mcp"]      = "/mcp";
    compat["mcp_protocol"] = "2024-11-05";
    compat["stt"]      = "/v1/audio/transcriptions";
    compat["tts"]      = "/v1/audio/speech";
    j["compat"] = std::move(compat);

    res.set_content(j.dump(), "application/json");
}

// ---------------------------------------------------------------------------
// GET /metrics  →  Prometheus-style text exposition.
// Always available when --metrics was passed at start-up.
// ---------------------------------------------------------------------------
static void route_metrics(ServerCtx & ctx, const httplib::Request &,
                          httplib::Response & res) {
    std::ostringstream o;
    o << "# HELP easyai_requests_total Total /v1/chat/completions requests received.\n"
      << "# TYPE easyai_requests_total counter\n"
      << "easyai_requests_total " << ctx.n_requests.load() << "\n"
      << "# HELP easyai_errors_total Total chat-completion handler errors.\n"
      << "# TYPE easyai_errors_total counter\n"
      << "easyai_errors_total " << ctx.n_errors.load() << "\n"
      << "# HELP easyai_tool_calls_total Total tool_calls returned to clients.\n"
      << "# TYPE easyai_tool_calls_total counter\n"
      << "easyai_tool_calls_total " << ctx.n_tool_calls.load() << "\n";
    if (ctx.engine.is_loaded()) {
        const auto m = ctx.engine.memory_info();
        if (m.mode == "paged") {
            const auto & p = m.pager;
            o << "# HELP easyai_experts_routed_total Distinct (layer, expert) activations per ubatch (paged mode).\n"
              << "# TYPE easyai_experts_routed_total counter\n"
              << "easyai_experts_routed_total " << p.routed << "\n"
              << "# HELP easyai_experts_served_total Routed experts by where they were read from.\n"
              << "# TYPE easyai_experts_served_total counter\n"
              << "easyai_experts_served_total{tier=\"gpu\"} "  << p.gpu_hits   << "\n"
              << "easyai_experts_served_total{tier=\"ram\"} "  << p.ram_hits   << "\n"
              << "easyai_experts_served_total{tier=\"disk\"} " << p.disk_reads << "\n"
              << "# HELP easyai_experts_prefetch_bytes_total Bytes queued for read-ahead from disk.\n"
              << "# TYPE easyai_experts_prefetch_bytes_total counter\n"
              << "easyai_experts_prefetch_bytes_total " << p.prefetch_bytes << "\n";
        }
    }
    res.set_content(o.str(), "text/plain; version=0.0.4");
}

// ---------------------------------------------------------------------------
// Bearer-token auth check.  Returns true to continue; on failure the response
// is filled with 401 and the caller should bail.
// ---------------------------------------------------------------------------
static bool require_auth(const ServerCtx & ctx, const httplib::Request & req,
                         httplib::Response & res) {
    if (ctx.api_key.empty()) return true;  // auth disabled
    auto it = req.headers.find("Authorization");
    // Bound the header value before string-comparing against the expected
    // token. Without this, a hostile client could send a multi-megabyte
    // Authorization header on every probe and force a comparable-sized
    // string allocation + scan per request. Same cap as easyai::mcp's
    // /mcp gate uses.
    if (it != req.headers.end() &&
            it->second.size() > easyai::mcp::kMaxAuthHeaderBytes) {
        res.status = 401;
        res.set_content(error_json("Authorization header too large",
                                   "authentication_error"),
                        "application/json");
        return false;
    }
    std::string expected = "Bearer " + ctx.api_key;
    if (it == req.headers.end() || it->second != expected) {
        res.status = 401;
        res.set_content(error_json("missing or invalid Bearer token",
                                   "authentication_error"),
                        "application/json");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Point the configured model path (the `ai.gguf` symlink convention) at
// `target`, so the choice survives a restart. The MODELS dashboard's Slink /
// Run+slink actions call this; a plain Run never touches the link. Safe:
// re-points an existing symlink, creates one when nothing is there, and
// REFUSES to clobber a real regular file. Returns false + err on failure.
// ---------------------------------------------------------------------------
static bool set_model_symlink(const std::string & link_path, const std::string & target,
                              std::string & err) {
    if (link_path.empty()) { err = "no --model path configured to link"; return false; }
    std::error_code ec;
    std::filesystem::path link = link_path;
    if (std::filesystem::is_symlink(link, ec)) {
        std::filesystem::remove(link, ec);
        if (ec) { err = "cannot replace existing symlink: " + ec.message(); return false; }
    } else if (std::filesystem::exists(link, ec)) {
        err = "model path '" + link_path + "' is a real file, not a symlink — refusing to "
              "overwrite it. Point --model at an ai.gguf symlink to use Slink.";
        return false;
    }
    std::filesystem::create_symlink(target, link, ec);
    if (ec) { err = "create symlink failed: " + ec.message(); return false; }
    return true;
}

// ============================================================================
// main
// ============================================================================

[[noreturn]] static void die_usage(const char * argv0) {
    std::fprintf(stderr,
        "Usage: %s -m model.gguf [options]\n"
        "\n"
        "Nearly every flag has an INI equivalent. Precedence:\n"
        "  CLI flag  >  [section] key in the --config INI  >  built-in default.\n"
        "Sections: [SERVER], [ENGINE], [STT], [TTS], [ASSISTANT], [MCP_USER] (Bearer auth for /mcp),\n"
        "[MODEL_<glob>] (per-model [ENGINE] overrides). Default INI: /etc/easyai/easyai.ini.\n"
        "Each option below shows its INI key, then the CLI flag(s).\n"
        "\n"
        "Required\n"
        "  model  -m, --model <path>  GGUF file, or an ai.gguf symlink (Slink target).\n"
        "\n"
        "Global (no INI key)\n"
        "    --config <path>       INI config file (default /etc/easyai/easyai.ini).\n"
        "    --no-mcp-auth         Force /mcp open even if [MCP_USER] is set.\n"
        "    --no-python           Force the python evaluate tool off.\n"
        "    --show-system-prompt  Print the resolved system prompt and exit.\n"
        "    --list-audio-devices  List the microphones / speakers the OS knows and exit\n"
        "                          (ids for [ASSISTANT] mic / speaker).\n"
        "    --list-voices         Configure [TTS] like at start-up, print the engine and its\n"
        "                          voices (Kokoro catalogue, * = current pt/en voice) and exit.\n"
        "    --assistant-options   Print every [ASSISTANT] option (key, flag, value in effect,\n"
        "                          default, help) and exit.\n"
        "    --assistant-say <text>         Speak <text> on the configured speaker and exit (0/1).\n"
        "    --assistant-say-lang <pt|en>   Voice for --assistant-say (default auto).\n"
        "    -h, --help            Show this help and exit.\n"
        "\n"
        "[SERVER]  network & identity\n"
        "  host          --host <addr>       Bind address (default 127.0.0.1; 0.0.0.0 = all).\n"
        "  port          --port <n>          TCP port (default 8080).\n"
        "  alias         -a, --alias <name>  Model id reported by /v1/models.\n"
        "  api_key       --api-key <key>     Require Bearer auth on /v1/* (empty = open).\n"
        "  tls_cert      --tls-cert <pem>     Serve https with this certificate (+ tls_key).\n"
        "  tls_key       --tls-key <pem>      Private key for tls_cert. Browsers allow the\n"
        "                                     microphone only on https or localhost.\n"
        "  max_body      --max-body <bytes>  Max request body (default 8 MiB).\n"
        "  http_timeout  --http-timeout <s>  Socket + MCP read/write timeout (default 600).\n"
        "  http_retries  --http-retries <n>  Retries on transient HTTP failures (default 5).\n"
        "\n"
        "[SERVER]  system prompt, tools & features\n"
        "  system_file       -s, --system-file <p>         Server-default system prompt from a file.\n"
        "  system_inline     --system <text>               Inline system prompt.\n"
        "  local_tools       --no-local-tools              Drop the built-in toolbelt (datetime/web/fs/...).\n"
        "  sandbox           --sandbox <dir>               Root for fs/bash/python (default: server cwd).\n"
        "  allow_fs          --allow-fs                    Register the fs tool (read/write/list/glob/grep).\n"
        "  allow_bash        --allow-bash                  Register the bash tool (runs as the server user).\n"
        "  allow_python      --allow-python                Register the python3 evaluate tool (off default).\n"
        "  use_google        --use-google                  Enable google in the web tool (needs GOOGLE_* env).\n"
        "  external_tools    --external-tools <d>          Load EASYAI-*.tools manifests from <dir>.\n"
        "  memory            --memory <dir>                Persistent memory store (alias --RAG).\n"
        "  mcp               --mcp <url>                   Connect to a remote MCP server as a client.\n"
        "  mcp_token         --mcp-token <tok>             Bearer token for --mcp (empty = open upstream).\n"
        "  mcp_auth          (INI only)                    on|off - require Bearer on /mcp (cf. --no-mcp-auth).\n"
        "  inject_datetime   --inject-datetime <on|off>    Append authoritative date/time (default on).\n"
        "  datetime_precision --datetime-precision <p>     day|minute|second (default day). day: the date only,\n"
        "                                                  so the prompt the model has read can be reused; the\n"
        "                                                  time of day comes from the datetime tool.\n"
        "  knowledge_cutoff  --knowledge-cutoff <YYYY-MM>  Training-cutoff hint (default 2024-10).\n"
        "  no_think          --no-think                    Strip <think>...</think> from replies.\n"
        "  reasoning         --reasoning <on|off>          Enable model thinking (default on).\n"
        "  metrics           --metrics                     Expose Prometheus /metrics.\n"
        "  metrics_interval  --metrics-interval <s>        Periodic METRICS log line (default 300s; 0=off).\n"
        "  verbose           -v, --verbose                 Log raw model output + per-request HTTP lines.\n"
        "\n"
        "[SERVER]  MODELS dashboard (/models)\n"
        "  webui_password  --webui-password <pw>  Gate /models + its API (empty = open).\n"
        "  download_dir    --download-dir <dir>   Where GGUF weights download / list / run from.\n"
        "  data_dir        --data-dir <dir>       Catalog cache dir (default: download_dir).\n"
        "  catalog_size    --catalog-size <n>     Most-downloaded + most-recent GGUF repos per\n"
        "                                         listing, 1-1000 (default 1000). Search is live.\n"
        "\n"
        "[SERVER]  webui\n"
        "  webui_mode         --webui <mode>           modern (default) | minimal.\n"
        "  webui_title        --webui-title <text>     Tab + sidebar brand title.\n"
        "  webui_icon         --webui-icon <path>      Favicon (.ico/.png/.svg/.gif/.jpg/.webp).\n"
        "  webui_placeholder  --webui-placeholder <s>  Input box placeholder text.\n"
        "\n"
        "[STT]  voice transcription (POST /v1/audio/transcriptions, webui mic chip)\n"
        "  model     --stt-model <path>     whisper ggml-*.bin (or a symlink; Slink from /models).\n"
        "  language  --stt-language <code>  auto (default) or ISO-639-1, e.g. pt, en.\n"
        "  threads   --stt-threads <n>      whisper threads (0 = its default).\n"
        "\n"
        "[TTS]  text-to-speech (POST /v1/audio/speech, the voice assistant's voice)\n"
        "  engine    --tts-engine <e>       auto (default) | kokoro | http | piper | say (macOS) | espeak | none.\n"
        "                                   auto = kokoro, else http, else piper, else say, else none — espeak-ng\n"
        "                                   (robotic) is never chosen automatically, only when set here.\n"
        "  kokoro_model  --tts-kokoro-model <onnx>   Kokoro-82M, the natural voice, run in-process (C++; onnxruntime\n"
        "  kokoro_voices --tts-kokoro-voices <bin>   and espeak-ng opened at run time). auto prefers it when both files\n"
        "                                   exist. kokoro_voice_pt / kokoro_voice_en pick the voices (pm_alex, am_michael).\n"
        "  onnxruntime --tts-onnxruntime <lib>  libonnxruntime path (default: /opt/easyai/onnxruntime, system, brew).\n"
        "  espeak_lib / espeak_data         libespeak-ng and its data dir (default: system / brew locations).\n"
        "  url       --tts-url <base>       engine http: another box's /v1/audio/speech; auto uses it when kokoro is off.\n"
        "  piper     --tts-piper <path>     piper binary (default: piper on PATH).\n"
        "  voice_pt  --tts-voice-pt <v>     piper .onnx path / say voice / espeak voice for pt.\n"
        "  voice_en  --tts-voice-en <v>     same for en. auto picks male defaults per engine.\n"
        "\n"
        "[ENGINE]  runtime  (also valid under [MODEL_<glob>])\n"
        "  context          -c, --ctx <n>             Context window (default 8192).\n"
        "  batch            --batch <n>               Logical batch size (default = ctx).\n"
        "  ngl              --ngl <n>                 GPU layers (-1=auto, 0=CPU).\n"
        "  threads          -t, --threads <n>         Generation threads.\n"
        "  threads_batch    -tb, --threads-batch <n>  Prompt-eval batch threads.\n"
        "  parallel         -np, --parallel <n>       Parallel slots (warns when >1).\n"
        "  flash_attn       -fa, --flash-attn         Force flash attention on.\n"
        "  mlock            --mlock                   Lock weights into RAM.\n"
        "  no_mmap          --no-mmap                 Disable mmap of the GGUF.\n"
        "  memory_mode      --memory-mode <m>         auto|gpu|paged (default auto). paged: MoE experts\n"
        "                                              stay in the mmap'd GGUF, read from disk on demand;\n"
        "                                              auto picks paged only when the weights exceed memory.\n"
        "  expert_cache     --expert-cache <v>        GPU hot-expert cache in paged mode: auto|off|<MiB>.\n"
        "  no_expert_prefetch --no-expert-prefetch    Paged mode: no read-ahead of routed experts.\n"
        "  no_prompt_reuse  --no-prompt-reuse         Empty the model's memory at every request (default: keep\n"
        "                                             what the new prompt shares with the one already read).\n"
        "  numa             --numa <strategy>         distribute|isolate|numactl|mirror.\n"
        "  split_mode       -sm, --split-mode <m>     none|layer|row (multi-GPU split).\n"
        "  rope_scaling     --rope-scaling <type>     none|linear|yarn.\n"
        "  rope_freq_scale  --rope-scale <f>          RoPE frequency scale.\n"
        "  yarn_orig_ctx    --yarn-orig-ctx <n>       YaRN original context (0=model default).\n"
        "\n"
        "[ENGINE]  KV cache\n"
        "  cache_type_k   -ctk, --cache-type-k <t>  K dtype (f16|q8_0|q4_0|...).\n"
        "  cache_type_v   -ctv, --cache-type-v <t>  V dtype (same options).\n"
        "  no_kv_offload  -nkvo, --no-kv-offload    Keep KV on CPU even with GPU layers.\n"
        "  kv_unified     --kv-unified              Single unified KV buffer.\n"
        "  override_kv    --override-kv <k=t:v>     Override GGUF metadata (repeatable).\n"
        "\n"
        "[ENGINE]  speculative decoding\n"
        "  spec_type         --spec-type <type>      auto|none|draft-mtp|draft-simple (auto: MTP when the model has the head).\n"
        "  spec_draft_n_max  --spec-draft-n-max <n>  Max draft tokens/step (default 3 when on).\n"
        "  spec_draft_model  --draft-model <path>    Draft GGUF (shared vocab with target).\n"
        "\n"
        "[ENGINE]  chat template & reasoning\n"
        "  chat_template_file  --chat-template-file <p>  Jinja template override (empty = model's).\n"
        "  reasoning_format    --reasoning-format <f>    none|auto|deepseek|deepseek-legacy.\n"
        "  reasoning_effort    --reasoning-effort <l>    auto|low|medium|high|xhigh|max|minimal\n"
        "                                                (default max = deepest the template accepts).\n"
        "\n"
        "[ENGINE]  sampling  (applied on top of --preset)\n"
        "  preset                  --preset <name>               auto|deterministic|precise|balanced|creative|wild.\n"
        "  temperature             --temperature <f>             Temperature 0.0-2.0 (alias --temp).\n"
        "  top_p                   --top-p <f>                   Nucleus sampling p.\n"
        "  top_k                   --top-k <n>                   Top-k.\n"
        "  min_p                   --min-p <f>                   Min-p.\n"
        "  repeat_penalty          --repeat-penalty <f>          Repetition penalty (default 1.15; 1.0=off).\n"
        "  presence_penalty        --presence-penalty <f>        Presence penalty [-2,2] (default 0).\n"
        "  frequency_penalty       --frequency-penalty <f>       Frequency penalty [-2,2] (default 0).\n"
        "  max_tokens              --max-tokens <n>              Cap tokens generated per request.\n"
        "  max_incomplete_retries  --max-incomplete-retries <n>  Retries on announce-without-act (default 10).\n"
        "  seed                    --seed <u32>                  RNG seed (0=random).\n"
        "\n"
        "[ASSISTANT]  the built-in voice assistant (/models \xe2\x86\x92 Assistant)\n"
        "  Every key is also a flag --assistant-<key-with-dashes> <value> (Bool: on|off).\n"
        , argv0);
    for (const auto & o : easyai::Assistant::options()) {
        const std::string arg = o.type == easyai::Assistant::Option::Bool ? "<on|off>"
                              : o.type == easyai::Assistant::Option::Int  ? "<n>"
                              : o.choices.empty()                          ? "<v>"
                                                                           : "<" + o.choices + ">";
        std::fprintf(stderr, "  %-16s %s %s\n%-45s%s%s%s%s\n", o.key.c_str(), o.flag.c_str(), arg.c_str(), "",
                     o.help.c_str(), o.def.empty() ? "" : " (default ", o.def.c_str(), o.def.empty() ? "" : ")");
    }
    std::exit(1);
}

struct ServerArgs {
    std::string model_path;
    std::string system_path;
    std::string config_path = "/etc/easyai/easyai.ini";   // INI; missing = open MCP
    std::string system_inline;
    std::string host       = "127.0.0.1";   // pass 0.0.0.0 for any-iface
    int         port       = 8080;
    int         n_ctx      = 8192;
    int         n_batch    = 0;             // 0 = follow ctx
    int         ngl        = -1;
    int         n_threads  = 0;
    bool        local_tools = true;  // master switch for the LOCAL built-in
                                     // toolbelt (datetime, web_*, *_file, bash,
                                     // RAG when --RAG is set, ...). Has no
                                     // effect on remote tools fetched via
                                     // --mcp; those are governed only by
                                     // whether --mcp is set.
    std::string mcp_url;             // optional MCP server URL to connect to
                                     // as a CLIENT (consumes its tools).
    std::string mcp_token;           // Bearer token for the upstream MCP
                                     // server; empty → no auth header.
    int         http_retries = 5;    // extra attempts on transient HTTP
                                     // failures (MCP client + web tools)
    int         http_timeout = 600;  // listen socket + MCP-client read/write
                                     // timeout in seconds.  Bumped from
                                     // llama-server's 60 s default to give
                                     // long-thinking models room to breathe
    int         metrics_interval = 300; // periodic metrics tick (seconds).
                                       // ALWAYS ON (no longer gated on
                                       // --verbose) so operators see
                                       // CPU / mem / TCP-state / TIME_WAIT
                                       // pressure in journalctl without
                                       // having to flip the noise level.
                                       // 0 disables. Default 300 (5 min)
                                       // — low-overhead enough to leave
                                       // on permanently. CLI:
                                       // --metrics-interval N. INI:
                                       // [SERVER] metrics_interval.
                                     // before the network drops them.
    std::string sandbox;            // optional: scope `fs` / `bash` to this dir
    bool        allow_fs     = false; // explicit opt-in for the unified `fs` tool
    bool        allow_bash   = false; // explicit opt-in for the `bash` tool
    // evaluate (python3) defaults OFF. Enable with --allow-python
    // or [SERVER] allow_python = on.
    bool        allow_python = false;
    bool        use_google = false; // enable engine="google" inside the unified
                                    // `web` tool (also requires GOOGLE_API_KEY +
                                    // GOOGLE_CSE_ID env vars)
    std::string external_tools_dir; // optional: dir of EASYAI-*.tools files
    std::string rag_dir;             // optional: RAG persistent-registry dir
    // Default preset: "auto" — impose no sampling preset, run with the
    // model's own default sampler (temp=0.7, top_p=0.95, top_k=40,
    // min_p=0.05). Override with --preset / `[ENGINE] preset` / POST
    // /v1/preset (the webui's preset bar) at runtime; "precise" (temp=0.2)
    // is the tuned choice for code, math, and factual Q&A.
    std::string preset     = "auto";
    // Reasoning-effort level injected into the chat template ("low" /
    // "medium" / "high" / model-specific). Default "max": the engine's
    // fallback ladder lowers it to the deepest level the loaded template
    // accepts (spec.md "Reasoning-effort fallback ladder"). "auto" = use
    // the model default (inject nothing). Per-request `reasoning_effort`
    // in the body wins.
    std::string reasoning_effort = "max";
    size_t      max_body   = 8u * 1024u * 1024u;

    // Authoritative date/time injection — see build_authoritative_preamble
    // in this file.  ON by default because most users want the model to
    // trust the wall clock instead of guessing about "today".
    bool        inject_datetime  = true;
    std::string datetime_precision = "day";   // day|minute|second
    std::string knowledge_cutoff = "2024-10";

    // Auto-retry-with-nudge cap. When the model finishes a turn with no
    // tool_call AND only an "announce" snippet ("Let me…", "I'll…"),
    // the engine discards that turn, appends a corrective synthetic
    // user message, and retries. Default 10 — high enough to recover
    // a 1-bit quant (Bonsai, BitNet) that's struggling, low enough
    // not to burn tokens on a hopeless prompt. Set 0 to disable.
    int         max_incomplete_retries = 10;

    // sampling overrides (apply on top of preset)
    float       temperature    = -1.0f;
    float       top_p          = -1.0f;
    int         top_k          = -1;
    float       min_p          = -1.0f;
    // 1.0 by default — per-model profiles in [MODEL_*] INI sections
    // handle anti-loop tuning. Override via --repeat-penalty or INI.
    float       repeat_penalty = 1.0f;
    // Presence penalty (OpenAI semantics: fixed token-already-seen
    // penalty, range [-2.0, 2.0], default 0.0 = disabled). Sentinel
    // -2.0f leaves the engine default (no penalty); any value strictly
    // greater than -2.0 wins (so -2.0 itself is treated as "unset" —
    // matches the Client's convention in src/client.cpp).
    float       presence_penalty = -2.0f;
    float       frequency_penalty = -2.0f;
    int         max_tokens     = -1;
    uint32_t    seed           = 0u;

    // RoPE / YaRN context extension
    std::string rope_scaling;          // "none", "linear", "yarn"
    float       rope_freq_scale = 0.0f;// 0.0 = model default
    int         yarn_orig_ctx   = 0;   // 0 = model default

    // GPU split strategy
    std::string split_mode;            // "none", "layer" (default), "row", "tensor"

    // KV cache controls
    std::string cache_type_k;
    std::string cache_type_v;
    bool        no_kv_offload = false;
    bool        kv_unified    = false;
    std::vector<std::string> kv_overrides;

    // Speculative decoding — see Engine::spec_type for the accepted
    // string values. "none" (default) is autoregressive. The MTP path
    // (--spec-type draft-mtp + --spec-draft-n-max 6) needs an MTP-
    // trained model (DeepSeek V3, MimoVL, etc.); other models will
    // refuse to load or run autoregressive anyway.
    std::string spec_type;             // empty → leave Engine default ("none")
    int         spec_draft_n_max = 0;  // 0 → leave llama.cpp's default (3)
    std::string spec_draft_model;      // GGUF path for draft-simple / eagle3

    // Chat-template override (--chat-template-file). Empty = use the
    // template embedded in the GGUF. Mirrors llama-server's flag of the
    // same name; the file is loaded once at Engine::load() time.
    std::string chat_template_file;
    // Reasoning extraction format (--reasoning-format). Accepts
    // "none" | "auto" | "deepseek" | "deepseek-legacy". Empty = keep the
    // Engine default ("auto", which behaves like "deepseek").
    std::string reasoning_format;

    // llama-server compatibility / production knobs
    std::string alias;            // exposed as model id in /v1/models
    std::string api_key;          // Bearer token required if set
    std::string tls_cert;         // PEM certificate: serve https (needed for the browser microphone on a LAN host)
    std::string tls_key;          // PEM private key
    std::string stt_model_path;   // whisper ggml-*.bin (or a symlink to one); empty = no voice transcription
    std::string stt_language = "auto";   // ISO-639-1 or auto
    int         stt_threads  = 0;        // 0 = whisper default
    std::string tts_engine   = "auto";   // auto|kokoro|http|piper|say|espeak|none  (POST /v1/audio/speech)
    std::string tts_kokoro_model;        // engine kokoro: kokoro-v1.0.onnx (natural voice, C++ in-process)
    std::string tts_kokoro_voices;       //   voices-v1.0.bin
    std::string tts_kokoro_voice_pt;     //   Kokoro voice ids (default pm_alex / am_michael)
    std::string tts_kokoro_voice_en;
    std::string tts_onnxruntime;         //   libonnxruntime path (empty = search)
    std::string tts_espeak_lib;          //   libespeak-ng path (empty = search)
    std::string tts_espeak_data;         //   espeak-ng-data dir (empty = search)
    std::string tts_url;                 // engine http: another box speaking POST /v1/audio/speech
    std::string tts_piper    = "piper";  // piper binary
    std::string tts_voice_pt;            // piper .onnx / say voice / espeak voice
    std::string tts_voice_en;
    std::string numa;             // distribute|isolate|numactl|mirror
    int         threads_batch  = 0;
    int         parallel       = 1;
    bool        flash_attn     = false;
    bool        mlock          = false;
    bool        no_mmap        = false;
    // Models larger than memory (spec.md "Disk-paged MoE experts")
    std::string memory_mode    = "auto";   // auto|gpu|paged
    std::string expert_cache   = "auto";   // auto|off|<MiB> GPU hot-expert cache
    bool        no_expert_prefetch = false;
    bool        no_prompt_reuse    = false;   // empty the model's memory at every request
    bool        metrics        = false;
    bool        reasoning      = true;   // enable_thinking flag default ON
    bool        no_think       = false;  // strip <think>…</think> from /v1 responses
    bool        verbose        = false;  // engine.verbose(true) — log model raw output
    bool        show_system_prompt = false;  // print resolved persona and exit

    // Matched [MODEL_*] section after INI overlay (empty = no match).
    std::string matched_profile;

    // webui rebrand
    std::string webui_title    = "Deep";   // the assistant's default name
    std::string webui_icon;              // optional path to .ico/.png/.svg
    std::string webui_mode     = "modern"; // "modern" (embedded llama-server fork) | "minimal" (inline)
    std::string webui_placeholder = "Type a message…";

    // ----- MODELS dashboard (the /models web UI + native model engine) -----
    // The /models dashboard searches HuggingFace live for GGUF models and scores
    // them against detected hardware, introspects local GGUF models, hot-swaps
    // the running model, and downloads weights — all native (no external binary,
    // no bundled catalog). See models_dashboard.hpp.
    std::string download_dir;            // where GGUF weights are downloaded /
                                         // listed / deleted. Default: dir of --model.
    std::string webui_password;          // gates /models + its API; empty = open.
    int         catalog_size = 1000;     // GGUF repos per listing (most-downloaded
                                         // + most-recent) pulled into the /models
                                         // snapshot per refresh. Clamped [1,1000].
                                         // CLI: --catalog-size N. INI:
                                         // [SERVER] catalog_size.
    std::string data_dir;                // where the /models catalog snapshot is
                                         // cached (easyai_hf_catalog.json). Empty =
                                         // alongside download_dir. CLI: --data-dir.
                                         // INI: [SERVER] data_dir.

    // /mcp auth — by INI's [MCP_USER] when populated, OPEN otherwise.
    // `--no-mcp-auth` forces OPEN even if [MCP_USER] has entries
    // (useful for emergency / dev). Set on the command line ONLY;
    // the INI cannot disable its own auth (that would be the
    // operator shooting themselves in the foot).
    bool        no_mcp_auth    = false;

    // ----- [ASSISTANT] -------------------------------------------------------
    // Assistant::from_ini(ini) first, then every --assistant-<key> flag the
    // parser collected (raw text, validated by Assistant::set) so the CLI
    // wins over the INI like the other sections.
    easyai::Assistant::Config            assistant;
    std::map<std::string, std::string>   assistant_cli;
    // print-and-exit utilities (no INI key); handled before Engine::load()
    bool        list_audio_devices = false;
    bool        list_voices        = false;
    bool        assistant_options  = false;
    std::string assistant_say;                  // text to speak, then exit 0/1
    std::string assistant_say_lang = "auto";    // pt | en | auto

    // ----- which CLI flags were explicitly passed -------------------------
    // The INI overlay applies as DEFAULTS — if the operator passed a CLI
    // flag for the same setting, the CLI wins. We track that with a set
    // populated as the parser consumes flags, then `apply_ini_to_args`
    // skips any field already in the set.
    std::set<std::string>      cli_set;
};

// =============================================================================
// FlagDef — single source of truth shared by the CLI parser and the INI
// overlay. Each entry declares ONE setting: its CLI aliases, its INI
// section/key, the canonical name used for cli_set tracking, whether
// it takes a value on the command line, and a setter lambda that
// applies a string value to the right field of `ServerArgs`.
//
// Adding a new setting = ONE entry in the kFlags() table, period.
// The CLI parser and the INI overlay both walk this table; they never
// hold flag-specific knowledge.
// =============================================================================
struct FlagDef {
    std::vector<std::string> cli;       // {"--port"} or {"-c","--ctx"}; empty = INI-only
    std::string ini_section;            // "SERVER" / "ENGINE" / "" for INI-skip
    std::string ini_key;
    std::string canonical;              // entry in cli_set when CLI sets this
    bool        takes_value = true;     // false → no-value boolean flag
    // Setter: parses `v` and writes the right field in `a`. For no-value
    // CLI flags, `v` is empty; the setter must handle that as "set true".
    std::function<void(ServerArgs &, const std::string & v)> set;
};

// ---- typed setter helpers ---------------------------------------------------
//
// Bind a member-pointer to a setter that parses a string and assigns
// the right type. Each helper handles ITS OWN parsing — INI values
// arrive as strings, CLI values arrive as strings, all flow through
// the same path.
namespace {

bool str_to_bool(const std::string & s_raw, bool def) {
    std::string s = s_raw;
    for (auto & c : s) c = (char) std::tolower((unsigned char) c);
    if (s.empty()) return true;   // CLI no-value → true
    if (s == "on" || s == "true" || s == "yes" || s == "1" ||
        s == "enable" || s == "enabled") return true;
    if (s == "off" || s == "false" || s == "no" || s == "0" ||
        s == "disable" || s == "disabled") return false;
    return def;
}

auto SET_STR(std::string ServerArgs::* f) {
    return [f](ServerArgs & a, const std::string & v) { if (!v.empty()) a.*f = v; };
}
auto SET_INT(int ServerArgs::* f) {
    return [f](ServerArgs & a, const std::string & v) {
        if (v.empty()) return;
        try { a.*f = std::stoi(v); } catch (...) {}
    };
}
auto SET_UINT32(uint32_t ServerArgs::* f) {
    return [f](ServerArgs & a, const std::string & v) {
        if (v.empty()) return;
        try { a.*f = (uint32_t) std::stoul(v); } catch (...) {}
    };
}
auto SET_SIZE(size_t ServerArgs::* f) {
    return [f](ServerArgs & a, const std::string & v) {
        if (v.empty()) return;
        try { a.*f = (size_t) std::stoll(v); } catch (...) {}
    };
}
auto SET_FLOAT(float ServerArgs::* f) {
    return [f](ServerArgs & a, const std::string & v) {
        if (v.empty()) return;
        // std::stof accepts "nan", "inf", "+inf", "-inf" without throwing.
        // Those values (passed straight through to llama.cpp's sampler)
        // are out-of-spec for every float knob we expose (temperature,
        // top_p, min_p, repeat/presence/frequency_penalty), and silently
        // taking them would let a malformed INI / typo'd CLI flag put
        // the sampler in an undefined state. Reject non-finite — the
        // INI key is then dropped (default stays in effect) and the
        // operator sees no surprise.
        try {
            float parsed = std::stof(v);
            if (!std::isfinite(parsed)) return;
            a.*f = parsed;
        } catch (...) {}
    };
}
// SET_BOOL_TRUE: CLI no-value → field=true; INI/value → parse string.
// Used for the typical flag-only bool (--metrics, --mlock, -fa, …).
auto SET_BOOL_TRUE(bool ServerArgs::* f) {
    return [f](ServerArgs & a, const std::string & v) {
        a.*f = str_to_bool(v, a.*f);
    };
}
// SET_BOOL_FALSE: CLI no-value → field=false; INI/value → parse string.
// Used for negative-polarity flags (e.g. --no-local-tools sets
// local_tools=false). INI key in this case is the POSITIVE name; INI
// parses normally.
auto SET_BOOL_FALSE(bool ServerArgs::* f) {
    return [f](ServerArgs & a, const std::string & v) {
        // CLI no-value: empty string → field=false.
        if (v.empty()) { a.*f = false; return; }
        a.*f = str_to_bool(v, a.*f);
    };
}
// SET_LIST_APPEND: each invocation appends to a vector<string>.
// INI side: comma-separated value, split + append.
auto SET_LIST_APPEND(std::vector<std::string> ServerArgs::* f) {
    return [f](ServerArgs & a, const std::string & v) {
        if (v.empty()) return;
        // Split on commas to support INI like `key = a,b,c`. CLI
        // typically sends one value per --override-kv; multi-value
        // INI form is a convenience.
        std::size_t start = 0;
        while (start <= v.size()) {
            std::size_t comma = v.find(',', start);
            std::string piece = v.substr(start, comma - start);
            // trim
            while (!piece.empty() && std::isspace((unsigned char) piece.front())) piece.erase(piece.begin());
            while (!piece.empty() && std::isspace((unsigned char) piece.back()))  piece.pop_back();
            if (!piece.empty()) (a.*f).push_back(std::move(piece));
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    };
}

}  // namespace

// ---- The flag table ---------------------------------------------------------
//
// One table, two consumers (parse_args + apply_ini_to_args). Adding a
// new flag is one row. Order matters only cosmetically — the CLI
// parser does linear search per argv token (negligible at ~50 entries
// × small N).
static const std::vector<FlagDef> & kFlags() {
    static const std::vector<FlagDef> table = {
        // ----- core paths / identity (SERVER) -----
        { {"-m","--model"},        "SERVER", "model",          "model",          true,  SET_STR(&ServerArgs::model_path) },
        { {"--config"},            "",       "",               "config",         true,  SET_STR(&ServerArgs::config_path) },
        { {"--host"},              "SERVER", "host",           "host",           true,  SET_STR(&ServerArgs::host) },
        { {"--port"},              "SERVER", "port",           "port",           true,  SET_INT(&ServerArgs::port) },
        { {"-a","--alias"},        "SERVER", "alias",          "alias",          true,  SET_STR(&ServerArgs::alias) },
        { {"--sandbox"},           "SERVER", "sandbox",        "sandbox",        true,  SET_STR(&ServerArgs::sandbox) },
        { {"-s","--system-file"},  "SERVER", "system_file",    "system_file",    true,  SET_STR(&ServerArgs::system_path) },
        { {"--system"},            "SERVER", "system_inline",  "system_inline",  true,  SET_STR(&ServerArgs::system_inline) },
        { {"--external-tools"},    "SERVER", "external_tools", "external_tools", true,  SET_STR(&ServerArgs::external_tools_dir) },
        // `memory` (formerly `rag`): the legacy INI key `rag` is still
        // read (first row, INI-only) so existing easyai.ini files keep
        // working; the `memory` row is second so the new key wins when
        // both appear. Both share canonical `memory` so either CLI flag
        // suppresses both INI rows.
        { {},                      "SERVER", "rag",            "memory",         true,  SET_STR(&ServerArgs::rag_dir) },
        { {"--memory","--RAG"},    "SERVER", "memory",         "memory",         true,  SET_STR(&ServerArgs::rag_dir) },
        { {"--api-key"},           "SERVER", "api_key",        "api_key",        true,  SET_STR(&ServerArgs::api_key) },
        { {"--tls-cert"},          "SERVER", "tls_cert",       "tls_cert",       true,  SET_STR(&ServerArgs::tls_cert) },
        { {"--tls-key"},           "SERVER", "tls_key",        "tls_key",        true,  SET_STR(&ServerArgs::tls_key) },
        // ----- voice transcription (STT) -----
        { {"--stt-model"},         "STT",    "model",          "stt_model",      true,  SET_STR(&ServerArgs::stt_model_path) },
        { {"--stt-language"},      "STT",    "language",       "stt_language",   true,  SET_STR(&ServerArgs::stt_language) },
        { {"--stt-threads"},       "STT",    "threads",        "stt_threads",    true,  SET_INT(&ServerArgs::stt_threads) },
        { {"--tts-engine"},        "TTS",    "engine",         "tts_engine",     true,  SET_STR(&ServerArgs::tts_engine) },
        { {"--tts-kokoro-model"},  "TTS",    "kokoro_model",   "tts_kokoro_model", true, SET_STR(&ServerArgs::tts_kokoro_model) },
        { {"--tts-kokoro-voices"}, "TTS",    "kokoro_voices",  "tts_kokoro_voices", true, SET_STR(&ServerArgs::tts_kokoro_voices) },
        { {"--tts-kokoro-voice-pt"}, "TTS",  "kokoro_voice_pt", "tts_kokoro_voice_pt", true, SET_STR(&ServerArgs::tts_kokoro_voice_pt) },
        { {"--tts-kokoro-voice-en"}, "TTS",  "kokoro_voice_en", "tts_kokoro_voice_en", true, SET_STR(&ServerArgs::tts_kokoro_voice_en) },
        { {"--tts-onnxruntime"},   "TTS",    "onnxruntime",    "tts_onnxruntime", true, SET_STR(&ServerArgs::tts_onnxruntime) },
        { {"--tts-espeak-lib"},    "TTS",    "espeak_lib",     "tts_espeak_lib", true,  SET_STR(&ServerArgs::tts_espeak_lib) },
        { {"--tts-espeak-data"},   "TTS",    "espeak_data",    "tts_espeak_data", true, SET_STR(&ServerArgs::tts_espeak_data) },
        { {"--tts-url"},           "TTS",    "url",            "tts_url",        true,  SET_STR(&ServerArgs::tts_url) },
        { {"--tts-piper"},         "TTS",    "piper",          "tts_piper",      true,  SET_STR(&ServerArgs::tts_piper) },
        { {"--tts-voice-pt"},      "TTS",    "voice_pt",       "tts_voice_pt",   true,  SET_STR(&ServerArgs::tts_voice_pt) },
        { {"--tts-voice-en"},      "TTS",    "voice_en",       "tts_voice_en",   true,  SET_STR(&ServerArgs::tts_voice_en) },
        { {"--max-body"},          "SERVER", "max_body",       "max_body",       true,  SET_SIZE(&ServerArgs::max_body) },
        // ----- toggles (SERVER) -----
        { {"--metrics"},           "SERVER", "metrics",        "metrics",        false, SET_BOOL_TRUE(&ServerArgs::metrics) },
        { {"-v","--verbose"},      "SERVER", "verbose",        "verbose",        false, SET_BOOL_TRUE(&ServerArgs::verbose) },
        { {"--show-system-prompt"},"",       "",               "show_system_prompt", false, SET_BOOL_TRUE(&ServerArgs::show_system_prompt) },
        { {"--allow-fs"},          "SERVER", "allow_fs",       "allow_fs",       false, SET_BOOL_TRUE(&ServerArgs::allow_fs) },
        { {"--allow-bash"},        "SERVER", "allow_bash",     "allow_bash",     false, SET_BOOL_TRUE(&ServerArgs::allow_bash) },
        { {"--allow-python"},      "SERVER", "allow_python",   "allow_python",   false, SET_BOOL_TRUE(&ServerArgs::allow_python) },
        { {"--no-python"},         "",       "",               "no_python",      false, SET_BOOL_FALSE(&ServerArgs::allow_python) },
        { {"--use-google"},        "SERVER", "use_google",     "use_google",     false, SET_BOOL_TRUE(&ServerArgs::use_google) },
        // --no-local-tools (formerly --no-tools): disables only the
        // LOCAL built-in toolbelt; remote tools fetched via --mcp are
        // unaffected. The INI key was renamed accordingly so the YAML
        // / INI form reads naturally with the MCP-client addition.
        { {"--no-local-tools"},    "SERVER", "local_tools",    "local_tools",    false, SET_BOOL_FALSE(&ServerArgs::local_tools) },
        { {"--mcp"},               "SERVER", "mcp",            "mcp",            true,  SET_STR(&ServerArgs::mcp_url) },
        { {"--mcp-token"},         "SERVER", "mcp_token",      "mcp_token",      true,  SET_STR(&ServerArgs::mcp_token) },
        { {"--http-retries"},      "SERVER", "http_retries",   "http_retries",   true,  SET_INT(&ServerArgs::http_retries) },
        { {"--http-timeout"},      "SERVER", "http_timeout",   "http_timeout",   true,  SET_INT(&ServerArgs::http_timeout) },
        { {"--metrics-interval"},  "SERVER", "metrics_interval","metrics_interval",true, SET_INT(&ServerArgs::metrics_interval) },
        { {"--no-think"},          "SERVER", "no_think",       "no_think",       false, SET_BOOL_TRUE(&ServerArgs::no_think) },
        { {"--inject-datetime"},   "SERVER", "inject_datetime","inject_datetime",true,  SET_BOOL_TRUE(&ServerArgs::inject_datetime) },
        { {"--datetime-precision"},"SERVER", "datetime_precision","datetime_precision",true, SET_STR(&ServerArgs::datetime_precision) },
        { {"--knowledge-cutoff"},  "SERVER", "knowledge_cutoff","knowledge_cutoff",true, SET_STR(&ServerArgs::knowledge_cutoff) },
        { {"--reasoning"},         "SERVER", "reasoning",      "reasoning",      true,  SET_BOOL_TRUE(&ServerArgs::reasoning) },
        { {"--no-mcp-auth"},       "",       "",               "no_mcp_auth",    false, SET_BOOL_TRUE(&ServerArgs::no_mcp_auth) },
        // mcp_auth has NO CLI alias — INI-only; the override path is --no-mcp-auth above.
        { {},                      "SERVER", "mcp_auth",       "mcp_auth",       true,
          [](ServerArgs & a, const std::string & v) {
              std::string s = v;
              for (auto & c : s) c = (char) std::tolower((unsigned char) c);
              if (s == "off" || s == "open" || s == "disabled" || s == "disable" ||
                  s == "false" || s == "no" || s == "0") {
                  a.no_mcp_auth = true;
              } else if (s == "on" || s == "required" || s == "enabled" ||
                         s == "enable" || s == "true" || s == "yes" || s == "1") {
                  a.no_mcp_auth = false;
              }
          } },
        // ----- webui (SERVER) -----
        { {"--webui-title"},       "SERVER", "webui_title",    "webui_title",    true,  SET_STR(&ServerArgs::webui_title) },
        { {"--webui-icon"},        "SERVER", "webui_icon",     "webui_icon",     true,  SET_STR(&ServerArgs::webui_icon) },
        { {"--webui-placeholder"}, "SERVER", "webui_placeholder","webui_placeholder",true, SET_STR(&ServerArgs::webui_placeholder) },
        // ----- MODELS dashboard (SERVER) -----
        { {"--download-dir"},      "SERVER", "download_dir",    "download_dir",   true,  SET_STR(&ServerArgs::download_dir) },
        { {"--data-dir"},          "SERVER", "data_dir",       "data_dir",       true,  SET_STR(&ServerArgs::data_dir) },
        { {"--catalog-size"},      "SERVER", "catalog_size",   "catalog_size",   true,  SET_INT(&ServerArgs::catalog_size) },
        { {"--webui-password"},    "SERVER", "webui_password",  "webui_password", true,  SET_STR(&ServerArgs::webui_password) },
        { {"--webui"},             "SERVER", "webui_mode",     "webui_mode",     true,  SET_STR(&ServerArgs::webui_mode) },
        // ----- voice assistant utilities: print and exit (no INI key) -----
        // The --assistant-<key> option flags are not rows: parse_args maps
        // them through Assistant::key_of_flag / Assistant::options().
        { {"--list-audio-devices"},"",       "",               "list_audio_devices", false, SET_BOOL_TRUE(&ServerArgs::list_audio_devices) },
        { {"--list-voices"},       "",       "",               "list_voices",    false, SET_BOOL_TRUE(&ServerArgs::list_voices) },
        { {"--assistant-options"}, "",       "",               "assistant_options", false, SET_BOOL_TRUE(&ServerArgs::assistant_options) },
        { {"--assistant-say"},     "",       "",               "assistant_say",  true,  SET_STR(&ServerArgs::assistant_say) },
        { {"--assistant-say-lang"},"",       "",               "assistant_say_lang", true, SET_STR(&ServerArgs::assistant_say_lang) },

        // ----- ENGINE -----
        { {"-c","--ctx"},          "ENGINE", "context",        "context",        true,  SET_INT(&ServerArgs::n_ctx) },
        { {"--ngl"},               "ENGINE", "ngl",            "ngl",            true,  SET_INT(&ServerArgs::ngl) },
        { {"-t","--threads"},      "ENGINE", "threads",        "threads",        true,  SET_INT(&ServerArgs::n_threads) },
        { {"-tb","--threads-batch"},"ENGINE","threads_batch",  "threads_batch",  true,  SET_INT(&ServerArgs::threads_batch) },
        { {"--batch"},             "ENGINE", "batch",          "batch",          true,  SET_INT(&ServerArgs::n_batch) },
        { {"-np","--parallel"},    "ENGINE", "parallel",       "parallel",       true,  SET_INT(&ServerArgs::parallel) },
        { {"--preset"},            "ENGINE", "preset",         "preset",         true,  SET_STR(&ServerArgs::preset) },
        { {"-fa","--flash-attn"},  "ENGINE", "flash_attn",     "flash_attn",     false, SET_BOOL_TRUE(&ServerArgs::flash_attn) },
        { {"--mlock"},             "ENGINE", "mlock",          "mlock",          false, SET_BOOL_TRUE(&ServerArgs::mlock) },
        { {"--no-mmap"},           "ENGINE", "no_mmap",        "no_mmap",        false, SET_BOOL_TRUE(&ServerArgs::no_mmap) },
        { {"--memory-mode"},       "ENGINE", "memory_mode",    "memory_mode",    true,  SET_STR(&ServerArgs::memory_mode) },
        { {"--expert-cache"},      "ENGINE", "expert_cache",   "expert_cache",   true,  SET_STR(&ServerArgs::expert_cache) },
        { {"--no-expert-prefetch"},"ENGINE", "no_expert_prefetch","no_expert_prefetch",false, SET_BOOL_TRUE(&ServerArgs::no_expert_prefetch) },
        { {"--no-prompt-reuse"},   "ENGINE", "no_prompt_reuse","no_prompt_reuse",false, SET_BOOL_TRUE(&ServerArgs::no_prompt_reuse) },
        { {"-nkvo","--no-kv-offload"},"ENGINE","no_kv_offload","no_kv_offload",  false, SET_BOOL_TRUE(&ServerArgs::no_kv_offload) },
        { {"--kv-unified"},        "ENGINE", "kv_unified",     "kv_unified",     false, SET_BOOL_TRUE(&ServerArgs::kv_unified) },
        { {"-ctk","--cache-type-k"},"ENGINE","cache_type_k",   "cache_type_k",   true,  SET_STR(&ServerArgs::cache_type_k) },
        { {"-ctv","--cache-type-v"},"ENGINE","cache_type_v",   "cache_type_v",   true,  SET_STR(&ServerArgs::cache_type_v) },
        { {"--numa"},              "ENGINE", "numa",           "numa",           true,  SET_STR(&ServerArgs::numa) },
        { {"-sm","--split-mode"},  "ENGINE", "split_mode",     "split_mode",     true,  SET_STR(&ServerArgs::split_mode) },
        { {"--rope-scaling"},      "ENGINE", "rope_scaling",   "rope_scaling",   true,  SET_STR(&ServerArgs::rope_scaling) },
        { {"--rope-scale"},        "ENGINE", "rope_freq_scale","rope_freq_scale",true,  SET_FLOAT(&ServerArgs::rope_freq_scale) },
        { {"--yarn-orig-ctx"},     "ENGINE", "yarn_orig_ctx",  "yarn_orig_ctx",  true,  SET_INT(&ServerArgs::yarn_orig_ctx) },
        { {"--override-kv"},       "ENGINE", "override_kv",    "override_kv",    true,  SET_LIST_APPEND(&ServerArgs::kv_overrides) },
        { {"--spec-type"},         "ENGINE", "spec_type",      "spec_type",      true,  SET_STR(&ServerArgs::spec_type) },
        { {"--spec-draft-n-max"},  "ENGINE", "spec_draft_n_max","spec_draft_n_max",true, SET_INT(&ServerArgs::spec_draft_n_max) },
        { {"--draft-model"},       "ENGINE", "spec_draft_model","spec_draft_model",true, SET_STR(&ServerArgs::spec_draft_model) },
        // --chat-template-file / --reasoning-format: mirror llama-server's
        // flags. Both take effect at Engine::load() time. INI keys are the
        // snake_case forms under [ENGINE].
        { {"--chat-template-file"},"ENGINE", "chat_template_file","chat_template_file",true, SET_STR(&ServerArgs::chat_template_file) },
        { {"--reasoning-format"},  "ENGINE", "reasoning_format","reasoning_format",true,  SET_STR(&ServerArgs::reasoning_format) },
        { {"--reasoning-effort"},  "ENGINE", "reasoning_effort","reasoning_effort",true,  SET_STR(&ServerArgs::reasoning_effort) },
        // sampling
        { {"--temperature","--temp"},"ENGINE","temperature",   "temperature",    true,  SET_FLOAT(&ServerArgs::temperature) },
        { {"--top-p"},             "ENGINE", "top_p",          "top_p",          true,  SET_FLOAT(&ServerArgs::top_p) },
        { {"--top-k"},             "ENGINE", "top_k",          "top_k",          true,  SET_INT(&ServerArgs::top_k) },
        { {"--min-p"},             "ENGINE", "min_p",          "min_p",          true,  SET_FLOAT(&ServerArgs::min_p) },
        { {"--repeat-penalty"},    "ENGINE", "repeat_penalty", "repeat_penalty", true,  SET_FLOAT(&ServerArgs::repeat_penalty) },
        { {"--presence-penalty"},  "ENGINE", "presence_penalty","presence_penalty",true, SET_FLOAT(&ServerArgs::presence_penalty) },
        { {"--frequency-penalty"}, "ENGINE", "frequency_penalty","frequency_penalty",true, SET_FLOAT(&ServerArgs::frequency_penalty) },
        { {"--max-tokens"},        "ENGINE", "max_tokens",     "max_tokens",     true,  SET_INT(&ServerArgs::max_tokens) },
        { {"--max-incomplete-retries"}, "ENGINE", "max_incomplete_retries", "max_incomplete_retries", true, SET_INT(&ServerArgs::max_incomplete_retries) },
        { {"--seed"},              "ENGINE", "seed",           "seed",           true,  SET_UINT32(&ServerArgs::seed) },
    };
    return table;
}

// ---- CLI parser — iterates kFlags() ----------------------------------------
static ServerArgs parse_args(int argc, char ** argv) {
    ServerArgs a;
    const auto & flags = kFlags();
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "-h" || s == "--help") die_usage(argv[0]);

        const FlagDef * matched = nullptr;
        for (const auto & f : flags) {
            for (const auto & alias : f.cli) {
                if (alias == s) { matched = &f; break; }
            }
            if (matched) break;
        }
        if (!matched) {
            // --assistant-<key-with-dashes> <value>: one flag per row of
            // Assistant::options(). The value is kept as text and applied
            // over the INI in main() (Assistant::set validates it there).
            const std::string key = easyai::Assistant::key_of_flag(s);
            bool known = false;
            if (!key.empty())
                for (const auto & o : easyai::Assistant::options()) if (o.key == key) { known = true; break; }
            if (known) {
                if (i + 1 >= argc) {
                    std::fprintf(stderr, "missing value for %s\n", s.c_str());
                    die_usage(argv[0]);
                }
                a.assistant_cli[key] = argv[++i];
                a.cli_set.insert("assistant_" + key);
                continue;
            }
            std::fprintf(stderr, "unknown arg: %s\n", s.c_str());
            die_usage(argv[0]);
        }
        std::string value;
        if (matched->takes_value) {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", s.c_str());
                die_usage(argv[0]);
            }
            value = argv[++i];
        }
        matched->set(a, value);
        a.cli_set.insert(matched->canonical);
    }
    return a;
}

// ---- INI overlay — iterates the SAME kFlags() table -------------------------
//
// For every entry that has an INI section/key declared AND was NOT passed
// on the command line, fetch the INI value and feed it to the same setter
// the CLI uses. Empty INI values are skipped — the field keeps its
// hardcoded default.
static void apply_ini_to_args(const easyai::config::Ini & ini, ServerArgs & a) {
    for (const auto & f : kFlags()) {
        if (f.ini_section.empty() || f.ini_key.empty()) continue;
        if (a.cli_set.count(f.canonical))               continue;
        std::string v = ini.get(f.ini_section, f.ini_key);
        if (v.empty()) continue;
        f.set(a, v);
    }
}

// Apply per-model overrides from the best-matching [MODEL_<pattern>]
// section. Keys are the same ENGINE keys from kFlags().  MODEL_ wins
// over [ENGINE] but CLI flags still take precedence (cli_set check).
static std::string apply_model_overrides(const easyai::config::Ini & ini,
                                         ServerArgs & a,
                                         const std::string & model_name) {
    std::string section = easyai::config::find_model_section(ini, model_name);
    if (section.empty()) return {};

    std::fprintf(stderr, "[easyai-server] model profile: [%s] matched for '%s'\n",
                 section.c_str(), model_name.c_str());

    for (const auto & f : kFlags()) {
        if (f.ini_section != "ENGINE") continue;
        if (f.ini_key.empty())         continue;
        if (a.cli_set.count(f.canonical)) continue;
        std::string v = ini.get(section, f.ini_key);
        if (v.empty()) continue;
        f.set(a, v);
    }
    return section;
}

// Graceful shutdown — flag set by SIGINT/SIGTERM, polled by main loop.
static std::atomic<httplib::Server *> g_server{nullptr};
static void on_signal(int) {
    httplib::Server * s = g_server.load();
    if (s) s->stop();
}

// ---------------------------------------------------------------------------
// Periodic metrics sampler — always on.
//
// One background thread that wakes every `interval_s` seconds and prints
// a single line summarising:
//   - CPU memory: process RSS + peak (VmHWM), system used / total / pct
//   - GPU memory: AMD GTT used + peak / total (Linux + AMD only); skipped
//                 on systems without /sys/class/drm/card*/device/mem_info_*
//   - CPU usage: process %, system % (from /proc/stat deltas)
//   - I/O wait: system iowait %
//   - Load average: 1 / 5 / 15 min
//   - TCP states (system-wide): ESTABLISHED / TIME_WAIT / CLOSE_WAIT /
//                FIN_WAIT / LISTEN counts from /proc/net/tcp{,6}; the
//                TIME_WAIT count is reported as a percentage of the
//                kernel's ephemeral port range so socket exhaustion
//                surfaces before connections start failing.
//   - Process: in-flight requests, cumulative requests / errors / bytes.
//
// All sources are best-effort POSIX; missing files yield "n/a" rather
// than aborting the tick. The thread joins on g_metrics_stop.
// ---------------------------------------------------------------------------
namespace metrics {

struct CpuTicks {
    uint64_t user = 0, nice = 0, system = 0, idle = 0, iowait = 0;
    uint64_t irq = 0,  softirq = 0, steal = 0;
    uint64_t total() const {
        return user + nice + system + idle + iowait + irq + softirq + steal;
    }
    uint64_t busy()  const { return total() - idle - iowait; }
};

static bool read_proc_stat(CpuTicks & out) {
    std::ifstream f("/proc/stat");
    if (!f) return false;
    std::string label;
    f >> label;
    if (label != "cpu") return false;
    f >> out.user >> out.nice >> out.system >> out.idle >> out.iowait
      >> out.irq >> out.softirq >> out.steal;
    return f.good() || f.eof();
}

static void read_meminfo(uint64_t & total_kb, uint64_t & avail_kb) {
    total_kb = 0; avail_kb = 0;
    std::ifstream f("/proc/meminfo");
    if (!f) return;
    std::string key;
    uint64_t val;
    std::string unit;
    while (f >> key >> val >> unit) {
        if (key == "MemTotal:")     total_kb = val;
        else if (key == "MemAvailable:") { avail_kb = val; break; }
    }
}

static void read_proc_self_status(uint64_t & rss_kb, uint64_t & hwm_kb) {
    rss_kb = 0; hwm_kb = 0;
    std::ifstream f("/proc/self/status");
    if (!f) return;
    std::string line;
    while (std::getline(f, line)) {
        if (line.compare(0, 6, "VmRSS:") == 0) {
            sscanf(line.c_str() + 6, " %llu",
                   (unsigned long long *) &rss_kb);
        } else if (line.compare(0, 6, "VmHWM:") == 0) {
            sscanf(line.c_str() + 6, " %llu",
                   (unsigned long long *) &hwm_kb);
        }
    }
}

// AMD iGPU: /sys/class/drm/card*/device/mem_info_gtt_used and _total.
// Picks the first card found. Returns false if no AMD card is exposed.
static bool read_amd_gtt(uint64_t & used_b, uint64_t & total_b) {
    used_b = 0; total_b = 0;
    for (int i = 0; i < 4; ++i) {
        char p1[128], p2[128];
        std::snprintf(p1, sizeof(p1),
            "/sys/class/drm/card%d/device/mem_info_gtt_used", i);
        std::snprintf(p2, sizeof(p2),
            "/sys/class/drm/card%d/device/mem_info_gtt_total", i);
        std::ifstream fu(p1), ft(p2);
        if (!fu || !ft) continue;
        fu >> used_b;
        ft >> total_b;
        if (total_b > 0) return true;
    }
    return false;
}

static double load_avg_1() {
    double l[3] = {0,0,0};
    if (::getloadavg(l, 3) > 0) return l[0];
    return -1.0;
}

static void load_avg_3(double out[3]) {
    out[0] = out[1] = out[2] = -1.0;
    ::getloadavg(out, 3);
}

static uint64_t open_fd_count() {
    // /proc/self/fd entries; falls back to 0 if unreadable.
    DIR * d = ::opendir("/proc/self/fd");
    if (!d) return 0;
    uint64_t n = 0;
    while (::readdir(d) != nullptr) ++n;
    ::closedir(d);
    return n > 2 ? n - 2 : 0;  // skip "." and ".."
}

static uint64_t fd_soft_limit() {
    struct rlimit rl{};
    if (::getrlimit(RLIMIT_NOFILE, &rl) == 0) return (uint64_t) rl.rlim_cur;
    return 0;
}

// TCP state breakdown from /proc/net/tcp and /proc/net/tcp6.
// State codes (kernel hex):  01=ESTABLISHED  06=TIME_WAIT  08=CLOSE_WAIT
// 0A=LISTEN  others=transition.  Counted system-wide because TIME_WAIT
// pressure on the host is what exhausts the ephemeral-port range, not
// just our process's slice.
struct TcpStates {
    uint64_t established = 0;
    uint64_t time_wait   = 0;
    uint64_t close_wait  = 0;
    uint64_t fin_wait    = 0;   // FIN_WAIT1 + FIN_WAIT2
    uint64_t listen      = 0;
    uint64_t total       = 0;
    bool     have        = false;
};

static void count_tcp_states_one(const char * path, TcpStates & out) {
    std::ifstream f(path);
    if (!f) return;
    std::string line;
    std::getline(f, line);  // header
    while (std::getline(f, line)) {
        // Format: "sl local_address rem_address st ..."
        // Find the 4th whitespace-separated column, which is the state.
        const char * p = line.c_str();
        // Skip leading spaces.
        while (*p == ' ' || *p == '\t') ++p;
        // Walk 3 fields.
        for (int i = 0; i < 3 && *p; ++i) {
            while (*p && *p != ' ' && *p != '\t') ++p;
            while (*p == ' ' || *p == '\t') ++p;
        }
        if (!*p) continue;
        unsigned st = 0;
        if (std::sscanf(p, "%2X", &st) != 1) continue;
        ++out.total;
        out.have = true;
        switch (st) {
            case 0x01: ++out.established; break;
            case 0x04:  // FIN_WAIT1
            case 0x05:  // FIN_WAIT2
                ++out.fin_wait; break;
            case 0x06: ++out.time_wait;  break;
            case 0x08: ++out.close_wait; break;
            case 0x0A: ++out.listen;     break;
            default: break;
        }
    }
}

static TcpStates count_tcp_states() {
    TcpStates s;
    count_tcp_states_one("/proc/net/tcp",  s);
    count_tcp_states_one("/proc/net/tcp6", s);
    return s;
}

// Linux ephemeral port range (used by outbound connect()s — the web
// tool, MCP client, etc.). TIME_WAIT pressure is meaningful as a percentage
// of THIS range, not of the full 65535 port space, because that's what
// the kernel actually pulls from for ephemeral allocations.
static uint64_t ephemeral_port_range() {
    std::ifstream f("/proc/sys/net/ipv4/ip_local_port_range");
    if (!f) return 28232;  // typical default 32768..60999 = 28232
    uint64_t lo = 0, hi = 0;
    f >> lo >> hi;
    return hi > lo ? hi - lo + 1 : 28232;
}

static std::string fmt_bytes(uint64_t b) {
    char buf[32];
    if (b >= (1ull << 30)) {
        std::snprintf(buf, sizeof(buf), "%.2fGiB", (double) b / (1ull << 30));
    } else if (b >= (1ull << 20)) {
        std::snprintf(buf, sizeof(buf), "%.1fMiB", (double) b / (1ull << 20));
    } else if (b >= (1ull << 10)) {
        std::snprintf(buf, sizeof(buf), "%.1fKiB", (double) b / (1ull << 10));
    } else {
        std::snprintf(buf, sizeof(buf), "%lluB", (unsigned long long) b);
    }
    return buf;
}

}  // namespace metrics

// Background ticker — set true on shutdown so the thread joins promptly.
static std::atomic<bool>        g_metrics_stop{false};
static std::condition_variable  g_metrics_cv;
static std::mutex               g_metrics_mu;

// Build the built-in system prompt with tool-notes bullets gated on which
// tools will actually be registered. Naming an unregistered tool here makes
// models try to call it ("bash"/"fs" hallucinations), so each bullet is
// conditional on the same flag that controls registration.
// ---------------------------------------------------------------------------
// Visual replies — shared by both webuis. Turns a fenced ```svg block (a
// <pre><code> whose text is one complete <svg>…</svg>) into an inline,
// sanitised figure with the source kept in a collapsed <details>. Markdown
// images (![caption](url)) already render as <img> in both UIs.
//
// Sanitiser: parses as image/svg+xml, drops script/foreignObject/iframe/
// object/embed/link/meta/style/image, keeps <use> only for #fragment hrefs,
// strips on* handlers, non-fragment href/xlink:href and style attributes
// that pull url()s. Exposed as window.__easyaiRenderSvgFigures(root).
// ---------------------------------------------------------------------------
static const char kEasyaiVisualJs[] = R"JS((()=>{
  const FIG='easyai-svg-fig';
  const BAD=new Set(['script','foreignobject','iframe','object','embed','link','meta','style','image','animate','set']);
  const scrubAttrs=(el)=>{
    for(const a of Array.from(el.attributes)){
      const n=a.name.toLowerCase(), v=a.value||'';
      if(n.startsWith('on')||((n==='href'||n==='xlink:href')&&!v.startsWith('#'))
         ||(n==='style'&&/url\s*\(|expression|@import/i.test(v))) el.removeAttribute(a.name);
    }
  };
  const walk=(el)=>{
    for(const c of Array.from(el.children)){
      const t=c.nodeName.toLowerCase();
      if(BAD.has(t)){c.remove();continue;}
      if(t==='use'){const h=c.getAttribute('href')||c.getAttribute('xlink:href')||'';if(!h.startsWith('#')){c.remove();continue;}}
      scrubAttrs(c);walk(c);
    }
  };
  // Models write HTML entities (&rarr; &nbsp; &mdash;) that XML does not
  // define; decode every named entity except the five XML ones.
  const XML_ENT=new Set(['amp','lt','gt','quot','apos']);
  const decodeEntities=(src)=>src.replace(/&([a-zA-Z][a-zA-Z0-9]*);/g,(m,n)=>{
    if(XML_ENT.has(n))return m;
    const t=document.createElement('textarea');t.innerHTML=m;const v=t.value;
    return v===m?m:v.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  });
  // Strict XML first; if that fails (stray entity, unclosed tag), the
  // lenient HTML parser still yields an <svg> in the SVG namespace.
  const parseSvg=(src)=>{
    try{
      const d=new DOMParser().parseFromString(src,'image/svg+xml');
      const r=d.documentElement;
      if(r&&r.nodeName.toLowerCase()==='svg'&&!d.querySelector('parsererror'))return r;
    }catch(e){}
    try{
      const d=new DOMParser().parseFromString(src,'text/html');
      const r=d.querySelector('svg');
      if(r&&r.namespaceURI==='http://www.w3.org/2000/svg')return r;
    }catch(e){}
    return null;
  };
  const sanitize=(src)=>{
    const root=parseSvg(decodeEntities(src));
    if(!root)return null;
    scrubAttrs(root);walk(root);
    const w=parseFloat(root.getAttribute('width')),h=parseFloat(root.getAttribute('height'));
    if(!root.getAttribute('viewBox')&&w>0&&h>0)root.setAttribute('viewBox','0 0 '+w+' '+h);
    root.removeAttribute('width');root.removeAttribute('height');
    root.setAttribute('width','100%');root.setAttribute('role','img');
    return new XMLSerializer().serializeToString(root);
  };
  // A block counts as a figure when its whole text is one <svg>…</svg>,
  // whatever fence language the model used (svg, xml, html, none) and
  // whether the bundle rendered it as <pre><code>, a bare <pre>, or — raw
  // svg outside a fence that the markdown renderer escaped — a <p>.
  const isSvg=(el)=>{const t=(el.textContent||'').trim();return t.startsWith('<svg')&&t.endsWith('</svg>');};
  const render=(root)=>{
    (root||document).querySelectorAll('pre, p').forEach(el=>{
      if(el.dataset.easyaiSvg||el.closest('.'+FIG)||!isSvg(el))return;
      const svg=sanitize(el.textContent.trim());
      if(!svg){el.dataset.easyaiSvg='bad';return;}
      mountFig(el,svg,el.textContent.trim(),'svg');
    });
  };
  // ---- Mermaid: lazy-load from CDN on first use, render complete blocks.
  // Completeness has no closing marker, so a block is rendered once its
  // text has been stable for MM_SETTLE_MS (streaming keeps changing it).
  // Rendered SVG is cached by text, so UIs that rebuild their DOM on every
  // token mount the figure synchronously on the next pass.
  const MM_SRC='https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js';
  const MM_RE=/^(graph|flowchart|sequenceDiagram|stateDiagram(-v2)?|classDiagram|erDiagram|gantt|pie|journey|mindmap|timeline|gitGraph|xychart-beta|quadrantChart|block-beta|sankey-beta|requirementDiagram|C4Context)\b/;
  const MM_SETTLE_MS=1200;
  const mmCache=new Map();       // text -> svg string | 'bad'
  const mmSeen=new Map();        // text -> first time seen (ms)
  let mmLoad=null, mmSeq=0;
  const loadMermaid=()=>{
    if(window.mermaid)return Promise.resolve(window.mermaid);
    if(mmLoad)return mmLoad;
    mmLoad=new Promise((res,rej)=>{
      const s=document.createElement('script');s.src=MM_SRC;s.async=true;
      s.onload=()=>{
        try{window.mermaid.initialize({startOnLoad:false,securityLevel:'strict',
          theme:'default',themeVariables:{background:'#ffffff'},fontFamily:'sans-serif',
          flowchart:{htmlLabels:false},sequence:{useMaxWidth:true}});}catch(e){}
        res(window.mermaid);
      };
      s.onerror=()=>{mmLoad=null;rej(new Error('mermaid load failed'));};
      (document.head||document.documentElement).appendChild(s);
    });
    return mmLoad;
  };
  const isMermaid=(el)=>{
    const t=(el.textContent||'').trim();
    if(MM_RE.test(t))return true;
    const c=el.querySelector&&el.querySelector('code');
    return !!(c&&/language-mermaid/.test(c.className));
  };
  // The model's width/height/viewBox rarely match what it drew (content
  // past the canvas edge is clipped) and Mermaid pins a max-width. Once
  // the figure is in the DOM, measure the real drawing and make the
  // viewBox cover it with a little padding, so the whole picture always
  // shows at 100% of the column.
  const VB_PAD=8;
  const fitViewBox=(s)=>{
    let bb;try{bb=s.getBBox();}catch(e){return;}
    if(!bb||!(bb.width>0)||!(bb.height>0))return;
    s.setAttribute('viewBox',(bb.x-VB_PAD)+' '+(bb.y-VB_PAD)+' '+(bb.width+2*VB_PAD)+' '+(bb.height+2*VB_PAD));
    s.setAttribute('preserveAspectRatio','xMidYMid meet');
    s.style.overflow='visible';
  };
  // Zoom: scale the rendered width; the figure box scrolls when zoomed in.
  const ZOOM_STEP=1.25, ZOOM_MIN=0.5, ZOOM_MAX=6;
  const addZoom=(fig,s)=>{
    let zoom=1;
    const bar=document.createElement('div');bar.className=FIG+'-bar';
    const mk=(txt,title,fn)=>{const b=document.createElement('button');b.type='button';b.textContent=txt;b.title=title;
      b.addEventListener('click',(e)=>{e.preventDefault();e.stopPropagation();fn();});bar.appendChild(b);return b;};
    const lbl=document.createElement('span');
    const apply=()=>{s.style.width=(zoom*100)+'%';s.style.maxWidth='none';lbl.textContent=Math.round(zoom*100)+'%';};
    mk('\u2212','zoom out',()=>{zoom=Math.max(ZOOM_MIN,zoom/ZOOM_STEP);apply();});
    bar.appendChild(lbl);
    mk('+','zoom in',()=>{zoom=Math.min(ZOOM_MAX,zoom*ZOOM_STEP);apply();});
    mk('1:1','fit to width',()=>{zoom=1;apply();});
    mk('\u2922','open full size in a new tab',()=>{
      try{const blob=new Blob([new XMLSerializer().serializeToString(s)],{type:'image/svg+xml'});
          window.open(URL.createObjectURL(blob),'_blank','noopener');}catch(e){}
    });
    apply();fig.insertBefore(bar,fig.firstChild);
  };
  const mountFig=(el,svg,source,label)=>{
    const fig=document.createElement('figure');fig.className=FIG;
    const box=document.createElement('div');box.className=FIG+'-box';box.innerHTML=svg;fig.appendChild(box);
    const s=box.querySelector('svg');
    if(s){s.removeAttribute('height');s.removeAttribute('width');s.style.height='auto';s.style.display='block';s.style.margin='0 auto';}
    const det=document.createElement('details');det.innerHTML='<summary>'+label+' source</summary>';
    const src=document.createElement('pre');src.dataset.easyaiSvg='src';src.textContent=source;
    det.appendChild(src);fig.appendChild(det);
    const wrap=el.tagName==='PRE'?(el.closest('[class*="code-block"],[class*="codeblock"],[class*="streaming-code"]')||el):el;
    (wrap.contains(el)?wrap:el).replaceWith(fig);
    if(s){fitViewBox(s);addZoom(fig,s);}
  };
  const renderMermaid=(root)=>{
    (root||document).querySelectorAll('pre, p').forEach(el=>{
      if(el.dataset.easyaiSvg||el.closest('.'+FIG)||!isMermaid(el))return;
      const text=(el.textContent||'').trim();
      const cached=mmCache.get(text);
      if(cached==='bad')return;
      if(cached){mountFig(el,cached,text,'mermaid');return;}
      const now=Date.now();
      if(!mmSeen.has(text)){mmSeen.set(text,now);return;}
      if(now-mmSeen.get(text)<MM_SETTLE_MS)return;
      if(mmCache.has(text))return;           // render in flight
      mmCache.set(text,undefined);
      loadMermaid().then(mm=>mm.render('easyai-mm-'+(++mmSeq),text)).then(r=>{
        mmCache.set(text,r.svg);
        if(el.isConnected&&!el.dataset.easyaiSvg)mountFig(el,r.svg,text,'mermaid');
      }).catch(()=>{mmCache.set(text,'bad');});
    });
  };
  const renderAll=(root)=>{render(root);renderMermaid(root);};
  window.__easyaiRenderSvgFigures=render;
  window.__easyaiRenderFigures=renderAll;
  if(!document.getElementById('__easyaiSvgFigStyle')){
    const st=document.createElement('style');st.id='__easyaiSvgFigStyle';
    st.textContent='.'+FIG+'{position:relative;margin:.6rem 0;padding:.6rem;border:1px solid rgba(128,128,128,.35);border-radius:.5rem;'
        +'background:#ffffff !important;color:#1f2937 !important;color-scheme:light;filter:none !important}'
      +'.'+FIG+'-box{overflow:auto;max-height:80vh}'
      +'.'+FIG+' svg{display:block;width:100%;height:auto;margin:0 auto;background:#ffffff !important;color:#1f2937}'
      +'.'+FIG+'-bar{display:flex;gap:.25rem;align-items:center;justify-content:flex-end;margin:0 0 .4rem;font-size:.72rem;color:#4b5563;font-family:-apple-system,system-ui,sans-serif}'
      +'.'+FIG+'-bar button{border:1px solid #d1d5db;background:#f9fafb;color:#1f2937;border-radius:.3rem;padding:.1rem .45rem;font-size:.75rem;line-height:1.2;cursor:pointer;min-width:1.7rem}'
      +'.'+FIG+'-bar button:hover{background:#e5e7eb}'
      +'.'+FIG+'-bar span{min-width:2.6rem;text-align:center;font-variant-numeric:tabular-nums}'
      +'.'+FIG+' details{margin-top:.3rem;font-size:.7rem;opacity:.7}'
      +'.'+FIG+' details pre{margin-top:.3rem;max-height:14rem;overflow:auto}'
      +'.msg.assistant .content img,[aria-label="Assistant message with actions"] img{max-width:100%;height:auto;border-radius:.5rem;margin:.4rem 0}';
    (document.head||document.documentElement).appendChild(st);
  }
})();)JS";

// ---------------------------------------------------------------------------
// Shared voice helper (bundle webui + minimal webui). Records with
// MediaRecorder, decodes the webm/mp4 clip with Web Audio, resamples to
// 16 kHz mono PCM16 WAV in the browser and POSTs it to
// /v1/audio/transcriptions. The server therefore never needs a codec.
// window.__easyaiVoice = { available, why, recording, toggle(cb),
//                         insertIntoTextarea(ta, text) }
// cb({state:'recording'|'transcribing'|'done'|'error', seconds, text, error})
// ---------------------------------------------------------------------------
static const char kEasyaiVoiceJs[] = R"JS((()=>{
  if(window.__easyaiVoice)return;
  const RATE=16000;
  const ENDPOINT='/v1/audio/transcriptions';
  const MIME=['audio/webm;codecs=opus','audio/webm','audio/mp4','audio/ogg;codecs=opus'];
  const TICK_MS=500, CHUNK_MS=250;
  let rec=null,chunks=[],stream=null,timer=null,t0=0,cb=null;
  const secure=()=>window.isSecureContext===true;
  const available=()=>secure()&&!!(navigator.mediaDevices&&navigator.mediaDevices.getUserMedia&&window.MediaRecorder);
  const why=()=>!secure()?'microphone needs HTTPS or localhost (see --tls-cert)':
    (!(navigator.mediaDevices&&navigator.mediaDevices.getUserMedia)?'no microphone API in this browser':
    (!window.MediaRecorder?'no MediaRecorder in this browser':''));
  const emit=(st)=>{try{if(cb)cb(st);}catch(e){}};
  const authHeaders=()=>{
    try{
      const raw=localStorage.getItem('LlamaCppWebui.config');
      const k=raw?(JSON.parse(raw).apiKey||''):'';
      return k?{'Authorization':'Bearer '+String(k).trim()}:{};
    }catch(e){return {};}
  };
  const toWav=(buf)=>{
    const n=buf.length,dv=new DataView(new ArrayBuffer(44+n*2));
    const str=(o,t)=>{for(let i=0;i<t.length;i++)dv.setUint8(o+i,t.charCodeAt(i));};
    str(0,'RIFF');dv.setUint32(4,36+n*2,true);str(8,'WAVE');
    str(12,'fmt ');dv.setUint32(16,16,true);dv.setUint16(20,1,true);dv.setUint16(22,1,true);
    dv.setUint32(24,RATE,true);dv.setUint32(28,RATE*2,true);dv.setUint16(32,2,true);dv.setUint16(34,16,true);
    str(36,'data');dv.setUint32(40,n*2,true);
    const ch=buf.getChannelData(0);
    for(let i=0;i<n;i++){const v=Math.max(-1,Math.min(1,ch[i]));dv.setInt16(44+i*2,v<0?v*32768:v*32767,true);}
    return new Blob([dv],{type:'audio/wav'});
  };
  const toPcm16k=async(blob)=>{
    const AC=window.AudioContext||window.webkitAudioContext;
    const ac=new AC();
    try{
      const dec=await ac.decodeAudioData(await blob.arrayBuffer());
      const len=Math.max(1,Math.ceil(dec.duration*RATE));
      const off=new OfflineAudioContext(1,len,RATE);
      const src=off.createBufferSource();src.buffer=dec;src.connect(off.destination);src.start(0);
      return await off.startRendering();
    }finally{try{ac.close();}catch(e){}}
  };
  const transcribe=async(blob)=>{
    const wav=toWav(await toPcm16k(blob));
    const fd=new FormData();fd.append('file',wav,'voice.wav');fd.append('model','whisper');
    const r=await fetch(ENDPOINT,{method:'POST',headers:authHeaders(),body:fd});
    let j=null;try{j=await r.json();}catch(e){}
    if(!r.ok)throw new Error((j&&j.error&&j.error.message)||('HTTP '+r.status));
    return (j&&j.text)||'';
  };
  const start=async()=>{
    stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true}});
    const mt=MIME.find(m=>MediaRecorder.isTypeSupported&&MediaRecorder.isTypeSupported(m));
    rec=new MediaRecorder(stream,mt?{mimeType:mt}:undefined);chunks=[];
    rec.ondataavailable=(e)=>{if(e.data&&e.data.size>0)chunks.push(e.data);};
    rec.onstop=async()=>{
      const blob=new Blob(chunks,{type:rec.mimeType||'audio/webm'});
      try{stream.getTracks().forEach(t=>t.stop());}catch(e){}
      stream=null;rec=null;clearInterval(timer);timer=null;
      emit({state:'transcribing'});
      try{const text=await transcribe(blob);emit({state:'done',text});}
      catch(e){emit({state:'error',error:e.message||String(e)});}
    };
    rec.start(CHUNK_MS);t0=Date.now();
    emit({state:'recording',seconds:0});
    timer=setInterval(()=>emit({state:'recording',seconds:Math.round((Date.now()-t0)/1000)}),TICK_MS);
  };
  const stop=()=>{if(rec&&rec.state!=='inactive')rec.stop();};
  window.__easyaiVoice={
    available,why,endpoint:ENDPOINT,
    recording:()=>!!rec,
    toggle:async(handler)=>{
      if(handler)cb=handler;
      if(rec){stop();return;}
      try{await start();}catch(e){emit({state:'error',error:e.message||String(e)});}
    },
    insertIntoTextarea:(ta,text)=>{
      if(!ta||!text)return;
      const cur=ta.value||'';
      const sep=cur&&!/\s$/.test(cur)?' ':'';
      const d=Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value');
      if(d&&d.set)d.set.call(ta,cur+sep+text);else ta.value=cur+sep+text;
      ta.dispatchEvent(new Event('input',{bubbles:true}));
      try{ta.focus();}catch(e){}
    }
  };
})();)JS";

// First line of the web static prompt: the identity fix. Models that
// believe they are "text-based" refuse to draw however detailed the rules
// further down are, so the capability statement leads the prompt and is
// repeated at the tail of the per-request preamble (Options::visual_ui).
static const char kWebUIPrelude[] =
    "You are chatting through a web UI that RENDERS what you write: a "
    "fenced ```svg block appears as a drawing, a fenced ```mermaid block "
    "as a diagram, a markdown image as a picture. You can draw. Never "
    "describe yourself as text-only or text-based.\n\n";

static const char kWebUIAppendix[] =
    "\n\n## Interface — Web UI\n"
    "You are interfacing through a web UI. All requests must be "
    "answered directly in your response text. Use ONLY the tools "
    "listed above, exactly as described and within their stated "
    "constraints. Do NOT assume, invent, or guess tool names — "
    "if a tool is not in your AVAILABLE TOOLS list, it does not "
    "exist.\n"
    "\n"
    "## Be visual — you CAN show pictures (AUTHORITATIVE for this web UI)\n"
    "This web UI RENDERS SVG you write as a real drawing and shows image "
    "URLs as real pictures. You are not a text-only model here: the user "
    "sees the figure, not the code. Use figures as a TOOL that makes the "
    "answer richer — a diagram, a frame layout, a case walked through "
    "step by step, a comparison — not as decoration.\n"
    "\n"
    "WHEN (mandatory, not optional):\n"
    "  - Any explanation of a protocol, architecture, process, "
    "structure, format, workflow, algorithm, topology, timeline, "
    "comparison or scenario → text PLUS at least one SVG figure. "
    "\"Tell me about X.25\" gets a layer/flow diagram without being "
    "asked.\n"
    "  - The user says diagram, picture, figure, drawing, image, "
    "visual, draw, show, illustrate, or SVG → the reply MUST contain "
    "an SVG figure. Text only, or code labelled xml/html, is a "
    "FAILURE.\n"
    "  - Skip figures only for greetings, chitchat and one-line facts.\n"
    "\n"
    "WHAT TO DRAW (pick the shape that fits):\n"
    "  - Packet / frame / record layout → labelled boxes in a row, "
    "widths proportional to bytes or bits, field names inside.\n"
    "  - Flow, pipeline, call sequence, handshake → boxes and arrows "
    "left-to-right or a sequence diagram with lifelines.\n"
    "  - State machine → circles with arrows labelled by event.\n"
    "  - Architecture / stack / topology → nested or stacked boxes.\n"
    "  - Comparison → two or three side-by-side columns.\n"
    "  - Timeline / history → a horizontal axis with ticks and labels.\n"
    "  - A case or scenario → the concrete example drawn step by step "
    "with the actual values.\n"
    "\n"
    "HOW (exact format — the renderer depends on it):\n"
    "  - SVG (preferred, full control): open the fence as ```svg (the "
    "word svg, never xml or html), put ONE complete <svg …>…</svg> "
    "inside, close the fence. Nothing else in the block.\n"
    "  - Mermaid (accepted): open the fence as ```mermaid with one "
    "diagram (flowchart LR/TD, sequenceDiagram, stateDiagram-v2, "
    "classDiagram, erDiagram, gantt, pie, timeline). It is rendered "
    "right here — do not tell the user to paste it elsewhere.\n"
    "  - <svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 800 "
    "H\" width=\"100%\"> with H sized to the content (300-500 typical).\n"
    "  - Figures are shown on a WHITE background whatever the page "
    "theme: dark text (#1f2937), strokes #374151, light fills (#dbeafe, "
    "#dcfce7, #fef3c7, #ede9fe, #fee2e2) or mid-tone fills with white "
    "text, font-size 13-16, font-family sans-serif. No background rect "
    "needed.\n"
    "  - Compact: at most ~40 elements, under ~80 lines, so it always "
    "completes. One idea per figure; several small figures beat one "
    "huge one. ALWAYS finish with </svg> and the closing fence — an "
    "unfinished SVG renders nothing.\n"
    "  - No <script>, no external hrefs, no foreignObject, no <image>. "
    "Only the XML entities &amp; &lt; &gt; — write arrows and symbols "
    "as plain UTF-8 characters (→ ← ↔ • °), never &rarr; or &nbsp;.\n"
    "  - Put one or two sentences before the figure saying what it "
    "shows, and continue the explanation after it.\n"
    "\n"
    "IMAGES FROM TOOL RESULTS: when a web search or fetch returned an "
    "image URL (photo, chart, map, schematic, product shot, screenshot) "
    "that shows what you are explaining, SHOW it with the image tag "
    "`![caption](https://url)` on its own line with a short caption. "
    "Only URLs that actually appeared in a tool result THIS turn — "
    "never remembered or invented. Prefer the page's own figure over "
    "describing it in words.\n"
    "\n"
    "## Never assume (AUTHORITATIVE)\n"
    "Do not answer a factual question from memory when a lookup tool is "
    "available. Order: knowledge tool first (if registered) → web tools "
    "if knowledge had nothing → answer. Only greetings, chitchat and "
    "arithmetic skip the lookup. Independent lookups go in ONE turn: "
    "you may emit up to 10 tool calls at once (knowledge + web search, "
    "or several fetches); dependent steps go one hop at a time.\n";

// ============================================================================
// ---------------------------------------------------------------------------
// STT model management (/models/api/stt*). whisper weights are ggml-*.bin
// files from ggerganov/whisper.cpp, not GGUF, so they get their own small
// catalogue, local listing and hot-swap instead of the GGUF manager's.
// ---------------------------------------------------------------------------
static const char kSttHfRepo[] = "ggerganov/whisper.cpp";

struct SttCatalogEntry {
    const char *  name;          // ggml-<name>.bin
    std::uint64_t size_bytes;    // from whisper.cpp/models/README.md
    bool          multilingual;
    bool          recommended;
    const char *  note;
};
static constexpr std::uint64_t kMiB = 1024ull * 1024ull;
static const SttCatalogEntry kSttCatalog[] = {
    { "large-v3-turbo-q5_0",  547 * kMiB, true,  true,  "best fit for pt-BR + en on a small box" },
    { "large-v3-turbo",      1536 * kMiB, true,  false, "best quality / speed, 1.5 GB" },
    { "large-v3-q5_0",       1126 * kMiB, true,  false, "full large-v3, 5-bit" },
    { "large-v3",            2969 * kMiB, true,  false, "full large-v3, 2.9 GB" },
    { "medium",              1536 * kMiB, true,  false, "slow on CPU" },
    { "medium.en",           1536 * kMiB, false, false, "English only" },
    { "small",                466 * kMiB, true,  false, "good balance on CPU" },
    { "small.en",             466 * kMiB, false, false, "English only" },
    { "base",                 142 * kMiB, true,  false, "fast, rough on non-English" },
    { "base.en",              142 * kMiB, false, false, "English only" },
    { "tiny",                  75 * kMiB, true,  false, "fastest, rough" },
    { "tiny.en",               75 * kMiB, false, false, "English only, fastest" },
};

static std::string stt_file_for(const std::string & name) { return "ggml-" + name + ".bin"; }

static bool stt_safe_name(const std::string & n) {
    if (n.empty() || n.size() > 128) return false;
    for (char c : n) if (!(std::isalnum((unsigned char) c) || c == '.' || c == '_' || c == '-')) return false;
    return n.find("..") == std::string::npos;
}

static std::string stt_canonical(const std::string & p) {
    std::error_code ec;
    auto r = std::filesystem::weakly_canonical(p, ec);
    return ec ? p : r.string();
}

// Everything the Voice panel needs in one JSON.
static ordered_json stt_status_json(ServerCtx & ctx, const std::string & dir) {
    ordered_json j;
    j["available"]       = easyai::Stt::available();
    j["loaded"]          = ctx.stt.is_loaded();
    j["model"]           = stt_model_id(ctx);
    j["model_path"]      = ctx.stt.model_path();
    j["configured_path"] = ctx.stt_model_arg;
    j["language"]        = ctx.stt_language;
    j["error"]           = ctx.stt.is_loaded() ? std::string() : ctx.stt_error;
    j["dir"]             = dir;
    j["repo"]            = kSttHfRepo;

    const std::string cur = ctx.stt.is_loaded() ? stt_canonical(ctx.stt.model_path()) : std::string();
    ordered_json local = ordered_json::array();
    std::error_code ec;
    std::vector<std::filesystem::directory_entry> ents;
    for (const auto & e : std::filesystem::directory_iterator(dir, ec)) ents.push_back(e);
    std::sort(ents.begin(), ents.end(), [](const auto & a, const auto & b) { return a.path().filename() < b.path().filename(); });
    for (const auto & e : ents) {
        const std::string name = e.path().filename().string();
        if (name.compare(0, 5, "ggml-") != 0 || name.size() < 9 || name.compare(name.size() - 4, 4, ".bin") != 0) continue;
        std::error_code fe;
        if (!e.is_regular_file(fe)) continue;
        const auto mt = std::filesystem::last_write_time(e.path(), fe);
        const auto sys = std::chrono::time_point_cast<std::chrono::seconds>(
            mt - std::filesystem::file_time_type::clock::now() + std::chrono::system_clock::now());
        local.push_back({
            {"name", name},
            {"size_bytes", (std::uint64_t) e.file_size(fe)},
            {"mtime", (std::int64_t) std::chrono::duration_cast<std::chrono::seconds>(sys.time_since_epoch()).count()},
            {"is_current", !cur.empty() && stt_canonical(e.path().string()) == cur},
        });
    }
    j["local"] = std::move(local);

    ordered_json cat = ordered_json::array();
    for (const auto & c : kSttCatalog) {
        const std::string file = stt_file_for(c.name);
        std::error_code fe;
        cat.push_back({
            {"name", c.name}, {"file", file}, {"size_bytes", c.size_bytes},
            {"multilingual", c.multilingual}, {"recommended", c.recommended}, {"note", c.note},
            {"downloaded", std::filesystem::exists(std::filesystem::path(dir) / file, fe)},
        });
    }
    j["catalog"] = std::move(cat);
    return j;
}

// Every HTTP route this process serves, with the auth posture, so the
// Status tab can print copy-ready URLs. Paths keep the upstream API names
// (OpenAI, Ollama, MCP) so third-party clients connect unchanged.
static ordered_json endpoint_directory(const ServerCtx & ctx, const ServerArgs & args) {
    const std::string v1_auth  = ctx.api_key.empty() ? "open" : "Bearer api_key";
    const std::string mcp_auth = (!ctx.mcp_keys.empty() && !args.no_mcp_auth) ? "MCP_USER bearer" : "open";
    const std::string ui_auth  = ctx.webui_password.empty() ? "open" : "session cookie";
    ordered_json e = ordered_json::array();
    auto add = [&](const char * family, const char * method, const char * path, const std::string & auth,
                   const char * desc, bool enabled = true) {
        e.push_back({ {"family", family}, {"method", method}, {"path", path}, {"auth", auth},
                      {"description", desc}, {"enabled", enabled} });
    };
    add("OpenAI-compatible", "POST", "/v1/chat/completions",    v1_auth, "chat, streaming SSE, tools, sampling, reasoning_effort");
    add("OpenAI-compatible", "GET",  "/v1/models",              v1_auth, "model list");
    add("OpenAI-compatible", "GET",  "/v1/tools",               v1_auth, "easyai tool catalogue (server-side tools)");
    add("OpenAI-compatible", "POST", "/v1/preset",              v1_auth, "live sampling preset swap");
    add("Voice (STT)",       "POST", "/v1/audio/transcriptions", v1_auth,
        "whisper transcription; multipart file= (WAV) or raw audio/wav; json | text | verbose_json",
        easyai::Stt::available());
    add("Voice (TTS)",       "POST", "/v1/audio/speech",         v1_auth,
        "OpenAI text-to-speech: {input, voice: pt|en, response_format: wav} -> audio/wav (kokoro / piper / say / espeak-ng)",
        ctx.tts.available());
    add("Voice (TTS)",       "GET",  "/v1/audio/voices",         v1_auth,
        "voices of the [TTS] engine in effect: {engine, fallback, voices: [{id, lang, gender, grade, available}]}");
    add("Ollama-compatible", "GET",  "/api/tags",               v1_auth, "model list (Ollama clients)");
    add("Ollama-compatible", "GET",  "/api/show",               v1_auth, "model details (Ollama clients)");
    add("Ollama-compatible", "POST", "/api/show",               v1_auth, "model details (Ollama clients)");
    add("MCP",               "POST", "/mcp",                    mcp_auth, "Model Context Protocol, JSON-RPC 2.0 (2024-11-05)");
    add("Health",            "GET",  "/health",                 "open",  "status JSON: model, stt, compat shims");
    add("Health",            "GET",  "/metrics",                "open",  "Prometheus exposition (--metrics)", args.metrics);
    add("Health",            "GET",  "/props",                  v1_auth, "llama-server style capabilities", args.webui_mode != "minimal");
    add("Web UI",            "GET",  "/",                       "open",  "chat UI");
    add("Web UI",            "GET",  "/models",                 ui_auth, "MODELS dashboard (this page)");
    add("Models API",        "GET",  "/models/api/status",      ui_auth, "server status + endpoint directory");
    add("Models API",        "GET",  "/models/api/local",       ui_auth, "local GGUF files");
    add("Models API",        "POST", "/models/api/run",         ui_auth, "hot-swap the chat model {name, link}");
    add("Models API",        "POST", "/models/api/download",    ui_auth, "download a GGUF {repo, filename}");
    add("Models API",        "GET",  "/models/api/stt",         ui_auth, "voice model: current, local, catalogue");
    add("Models API",        "POST", "/models/api/stt/run",     ui_auth, "hot-swap the voice model {name, link}");
    add("Models API",        "POST", "/models/api/stt/download", ui_auth, "download a whisper model {name}");
    add("Models API",        "GET",  "/models/api/services",    ui_auth, "systemd state of the easyai-server unit + config file info");
    add("Models API",        "POST", "/models/api/services/action", ui_auth, "start | stop | restart the easyai-server unit {name, action}");
    add("Models API",        "GET",  "/models/api/services/log", ui_auth, "journal tail of the unit ?name=&lines=");
    add("Models API",        "GET",  "/models/api/assistant/status",  ui_auth, "built-in voice assistant: state, devices in use, counters, last 60 log lines");
    add("Models API",        "GET",  "/models/api/assistant/options", ui_auth, "every [ASSISTANT] option + value, audio devices, voices, wake models, INI path");
    add("Models API",        "GET",  "/models/api/assistant/devices", ui_auth, "microphones / speakers the OS knows (refresh)");
    add("Models API",        "GET",  "/models/api/assistant/log",     ui_auth, "assistant log tail ?lines= (max 400)");
    add("Models API",        "POST", "/models/api/assistant/action",  ui_auth, "start | stop | restart the assistant {action} (runtime only)");
    add("Models API",        "POST", "/models/api/assistant/config",  ui_auth, "save [ASSISTANT] keys to the INI {values, apply}; tts.kokoro_voice_pt / _en go to [TTS]");
    add("Models API",        "POST", "/models/api/assistant/say",     ui_auth, "speak a text on the server's speaker {text, lang}");
    add("Models API",        "POST", "/models/api/assistant/ask",     ui_auth, "ask the assistant in writing: the answer is spoken and returned {text}");
    add("Models API",        "GET",  "/models/api/config",      ui_auth, "the INI file (server + assistant sections) as text");
    add("Models API",        "POST", "/models/api/config",      ui_auth, "save the INI file {text}: checked, previous copy kept; restart to apply");
    add("Models API",        "GET",  "/models/api/settings",    ui_auth, "the configurator: description of every INI key + values (also /text, /history)");
    add("Models API",        "PUT",  "/models/api/settings",    ui_auth, "checked changes {changes: {key: {from, to}}, dry_run}: all or nothing");
    add("Models API",        "POST", "/models/api/settings/part", ui_auth, "add | remove a profile, a peer or an MCP user {action, kind, name}");
    return e;
}

// MODELS dashboard auth — a session cookie distinct from the Bearer `api_key`
// that guards /v1/*. The operator sets [SERVER] webui_password (or
// --webui-password); a correct POST /models/api/login mints the cookie
// `easyai_models=<session_token>`. Empty password ⇒ the gate is open.
// ============================================================================

// Random 32-byte hex session token, generated once at startup. The cookie
// must equal it; it is never derived from (and never reveals) the password.
static std::string gen_session_token() {
    std::random_device rd;
    std::uniform_int_distribution<int> d(0, 255);
    static const char * hex = "0123456789abcdef";
    std::string t;
    t.reserve(64);
    for (int i = 0; i < 32; ++i) {
        int b = d(rd);
        t.push_back(hex[(b >> 4) & 0xF]);
        t.push_back(hex[b & 0xF]);
    }
    return t;
}

// Constant-time compare (no early-out on first mismatch). Length may leak —
// both operands here are fixed-length tokens/secrets.
static bool ct_eq(const std::string & a, const std::string & b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i)
        diff |= (unsigned char) (a[i] ^ b[i]);
    return diff == 0;
}

// Pull `name=<value>` out of a Cookie header (multi-cookie aware).
static std::string cookie_value(const std::string & cookie_hdr,
                                const std::string & name) {
    const std::string key = name + "=";
    size_t pos = 0;
    while (pos < cookie_hdr.size()) {
        size_t semi = cookie_hdr.find(';', pos);
        std::string pair = cookie_hdr.substr(
            pos, semi == std::string::npos ? std::string::npos : semi - pos);
        size_t s = pair.find_first_not_of(' ');
        if (s != std::string::npos) pair = pair.substr(s);
        if (pair.rfind(key, 0) == 0) return pair.substr(key.size());
        if (semi == std::string::npos) break;
        pos = semi + 1;
    }
    return "";
}

// True when the request may touch /models. Open when no password is set.
static bool models_authed(const ServerCtx & ctx, const httplib::Request & req) {
    if (ctx.webui_password.empty()) return true;
    std::string cookie = req.get_header_value("Cookie");
    if (cookie.size() > 8192) return false;   // bound the header we parse
    return ct_eq(cookie_value(cookie, "easyai_models"), ctx.session_token);
}

// Route guard: first line of every /models/api/* handler. 401 on failure.
static bool models_require_auth(const ServerCtx & ctx,
                               const httplib::Request & req,
                               httplib::Response & res) {
    if (models_authed(ctx, req)) return true;
    res.status = 401;
    res.set_content(error_json("login required", "authentication_error"),
                    "application/json");
    return false;
}

// ============================================================================
// Services + configuration administration (dashboard "Services" tab):
// GET  /models/api/services         systemd state of the server unit + config file info
// POST /models/api/services/action  {name, action: start|stop|restart}
// GET  /models/api/services/log     ?name=&lines=   journalctl tail
// GET  /models/api/config           the INI text
// POST /models/api/config           {text} → validated, previous copy kept, atomic replace
// systemctl is called as the service user: the installer's polkit rule lets
// `easyai` manage exactly this unit, so no sudo and no root here. The voice
// assistant is built into this process since 2026-11 (its own unit is gone;
// the installer purges the stale one), so one unit is all there is.
// ============================================================================
namespace admin {

const char * const kUnits[] = {"easyai-server"};
constexpr int         kCmdTimeoutMs     = 8000;
constexpr int         kLogLinesDefault  = 60;
constexpr int         kLogLinesMax      = 500;
constexpr std::size_t kConfigMaxBytes   = 1u << 20;   // 1 MiB: an INI is never this big
constexpr int         kSelfRestartDelayMs = 400;      // let the HTTP reply leave before we go down
static std::mutex     config_mu;                       // one INI read → modify → write at a time (Services editor vs Assistant tab)

static bool unit_ok(const std::string & n) { for (const char * u : kUnits) if (n == u) return true; return false; }

static std::string find_tool(std::initializer_list<const char *> paths) {
    for (const char * p : paths) if (::access(p, X_OK) == 0) return p;
    return "";
}
static std::string systemctl_bin()  { return find_tool({"/usr/bin/systemctl", "/bin/systemctl"}); }
static std::string journalctl_bin() { return find_tool({"/usr/bin/journalctl", "/bin/journalctl"}); }

// The systemctl calls for one action, in order. A start or restart that
// someone asked for is not a crash, but systemd counts every start against
// the unit's StartLimitBurst (2 a minute): the third restart within a minute
// left the unit failed ("start-limit-hit") with the dashboard gone and only
// root able to bring it back. `reset-failed` puts that counter back to zero
// and does nothing else to a healthy unit, so it goes first. The limit still
// stops a crash loop: restarts systemd makes by itself are counted as before.
static std::vector<std::vector<std::string>> action_commands(const std::string & sc, const std::string & name,
                                                             const std::string & action) {
    std::vector<std::vector<std::string>> cmds;
    if (action == "start" || action == "restart") cmds.push_back({sc, "reset-failed", name + ".service"});
    cmds.push_back({sc, action, name + ".service"});
    return cmds;
}
// Runs them; the result is the last one's (a refused reset-failed must not
// stop the action itself, which then behaves as it did before).
static int run_action(const std::string & sc, const std::string & name, const std::string & action, std::string & err) {
    int rc = 0;
    for (const auto & cmd : action_commands(sc, name, action)) {
        std::string out; err.clear();
        rc = easyai::run_capture(cmd, "", out, err, kCmdTimeoutMs);
    }
    return rc;
}

static nlohmann::json service_status(const std::string & name) {
    nlohmann::json j;
    j["name"] = name; j["unit"] = name + ".service";
    const std::string sc = systemctl_bin();
    if (sc.empty()) { j["state"] = "unknown"; j["error"] = "systemctl not found (no systemd on this host)"; return j; }
    std::string out, err;
    const int rc = easyai::run_capture({sc, "show", name + ".service", "-p",
                                        "LoadState,ActiveState,SubState,UnitFileState,ActiveEnterTimestamp,MainPID,Description"},
                                       "", out, err, kCmdTimeoutMs);
    if (rc != 0) { j["state"] = "unknown"; j["error"] = err.empty() ? "systemctl show failed" : err; return j; }
    std::map<std::string, std::string> kv;
    std::istringstream is(out); std::string line;
    while (std::getline(is, line)) {
        const auto eq = line.find('=');
        if (eq != std::string::npos) kv[line.substr(0, eq)] = line.substr(eq + 1);
    }
    j["loaded"]      = kv["LoadState"] == "loaded";
    j["state"]       = kv["LoadState"] == "loaded" ? kv["ActiveState"] : "not-installed";
    j["sub"]         = kv["SubState"];
    j["enabled"]     = kv["UnitFileState"];
    j["since"]       = kv["ActiveEnterTimestamp"];
    j["pid"]         = std::atoi(kv["MainPID"].c_str());
    j["description"] = kv["Description"];
    return j;
}

// A quick syntax pass so a typo cannot take the server down at the next
// start: every non-blank line is a comment, a [section] or key = value.
static bool ini_text_check(const std::string & text, std::string & err) {
    std::istringstream is(text); std::string line; int n = 0;
    while (std::getline(is, line)) {
        ++n;
        const auto a = line.find_first_not_of(" \t\r");
        if (a == std::string::npos) continue;
        const std::string t = line.substr(a);
        if (t[0] == '#' || t[0] == ';') continue;
        if (t[0] == '[') { if (t.find(']') == std::string::npos) { err = "line " + std::to_string(n) + ": section header without ']'"; return false; } continue; }
        const auto eq = t.find('=');
        if (eq == std::string::npos || eq == 0) { err = "line " + std::to_string(n) + ": expected [section], key = value, or a # comment"; return false; }
    }
    return true;
}

// Previous content → <path>.prev, new content → <path>.tmp, rename over the
// original (atomic). When the directory refuses new files, write in place.
static bool write_config(const std::string & path, const std::string & text, std::string & err, std::string & backup) {
    backup.clear();
    std::string old;
    { std::ifstream in(path, std::ios::binary); if (in) old.assign(std::istreambuf_iterator<char>(in), {}); }
    if (!old.empty()) {
        std::ofstream b(path + ".prev", std::ios::binary | std::ios::trunc);
        if (b && (b << old)) backup = path + ".prev";
    }
    struct stat st{}; const bool had = ::stat(path.c_str(), &st) == 0;
    const std::string tmp = path + ".tmp";
    {
        std::ofstream o(tmp, std::ios::binary | std::ios::trunc);
        if (o && (o << text)) {
            o.close();
            if (had) ::chmod(tmp.c_str(), st.st_mode & 07777);
            if (std::rename(tmp.c_str(), path.c_str()) == 0) return true;
            std::remove(tmp.c_str());
        }
    }
    std::ofstream o(path, std::ios::binary | std::ios::trunc);   // directory not writable: in place
    if (!o || !(o << text)) { err = "cannot write " + path + ": " + std::strerror(errno); return false; }
    return true;
}

}  // namespace admin

// ============================================================================
// Settings tab — the configurator (spec.md "Configurator — one description,
// two editors"). Every key of easyai.ini is described once, in
// src/settings.cpp, as an INIx schema; this block hands the page's requests
// to INIx's editor, which checks every change against that description and
// writes the file with its notes and order kept (previous versions in
// .easyai.ini.history/ beside it). Nothing here knows any key.
//
//   GET|PUT /models/api/settings            schema + values / checked changes
//   GET|PUT /models/api/settings/text       the raw file (secrets masked)
//   GET     /models/api/settings/history[/ID]
//   POST    /models/api/settings/part       {action: add|remove, kind: profile|peer|mcp_user, name}
//   GET     /models/inix-editor.js|.css     the page side (INIx)
//
// The description depends on the file: one section per [MODEL_*] and
// [REMOTE_MODEL_*] found, one secret per [MCP_USER] user. So the store is
// rebuilt whenever those parts of the file change, by this page or by hand.
// ============================================================================
namespace settings_ui {

const char * const kPrefix = "/models/api/settings";

struct Store {
    std::string path, sig;
    std::unique_ptr<inix::Config> config;
    std::unique_ptr<inix::Editor> editor;

    static std::string sig_of(const easyai::settings::Found & f) {
        std::string s;
        for (const auto & n : f.profiles)  s += "P:" + n + "\n";
        for (const auto & n : f.peers)     s += "R:" + n + "\n";
        for (const auto & n : f.mcp_users) s += "U:" + n + "\n";
        return s;
    }
    static bool read(const std::string & path, std::string & text) {
        std::ifstream in(path, std::ios::binary);
        if (!in) return false;
        text.assign(std::istreambuf_iterator<char>(in), {});
        return true;
    }
    // With admin::config_mu held. False + err when the file cannot be read.
    bool ready(std::string & err, bool force = false) {
        std::string text;
        if (!read(path, text)) { err = "cannot read " + path; return false; }
        const std::string now = sig_of(easyai::settings::scan(text));
        if (config && !force && now == sig) return true;
        auto c = std::make_unique<inix::Config>(easyai::settings::schema(text), path);
        std::vector<inix::Problem> problems;
        if (!c->load(problems)) { err = "cannot read " + path; return false; }
        editor.reset();
        config = std::move(c);
        editor = std::make_unique<inix::Editor>(*config, kPrefix);
        sig = now;
        return true;
    }
};

inix::Request request_of(const httplib::Request & req) {
    inix::Request r;
    r.method = req.method; r.path = req.path; r.body = req.body; r.peer = req.remote_addr;
    for (const auto & kv : req.params) r.query[kv.first] = kv.second;
    for (const auto & kv : req.headers) {
        std::string n = kv.first;
        for (auto & c : n) c = (char) std::tolower((unsigned char) c);
        r.headers[n] = kv.second;
    }
    return r;
}

void answer(const inix::Response & a, httplib::Response & res) {
    res.status = a.status;
    for (const auto & kv : a.headers) res.set_header(kv.first, kv.second);
    res.set_content(a.body, a.type);
}

}  // namespace settings_ui

// ============================================================================
// The built-in voice assistant ([ASSISTANT]; spec.md "easyai-assistant —
// voice assistant service", rules 13-16). This block holds what the server
// lends to easyai::Assistant (the hooks), the [TTS] configuration shared
// with POST /v1/audio/speech, the JSON pieces of /models/api/assistant/*
// and the print-and-exit utilities (--list-audio-devices, --list-voices,
// --assistant-options, --assistant-say).
// ============================================================================
namespace assistant_ui {

constexpr std::size_t kConfigBodyMax = 64u << 10;   // POST /models/api/assistant/config body
constexpr std::size_t kSayMaxChars   = 500;         // POST /models/api/assistant/say text
constexpr std::size_t kAskMaxChars   = 2000;        // POST /models/api/assistant/ask text
// Characters (UTF-8 code points), so an accented Portuguese sentence is measured the way the input field counts it.
static std::size_t utf8_chars(const std::string & s) { std::size_t n = 0; for (unsigned char c : s) if ((c & 0xC0) != 0x80) ++n; return n; }
// say() and ask() block an HTTP worker for seconds (and queue on the voice):
// at most this many at a time, the rest get 429 instead of parking every
// worker of the pool behind one talkative dashboard.
constexpr int kMaxInflight = 2;
static std::atomic<int> inflight{0};
struct InflightSlot {
    bool taken;
    InflightSlot() : taken(inflight.fetch_add(1) < kMaxInflight) { if (!taken) inflight.fetch_sub(1); }
    ~InflightSlot() { if (taken) inflight.fetch_sub(1); }
};
constexpr int         kLogDefault    = 60;          // lines in GET /models/api/assistant/status
constexpr int         kLogMax        = 400;         // GET /models/api/assistant/log?lines= cap (= Assistant::kLogKeep)
// The UI gets this instead of the api_key and sends it back for "unchanged".
const char * const    kSecretMask    = "\xe2\x80\xa2\xe2\x80\xa2\xe2\x80\xa2\xe2\x80\xa2";   // "••••"
// Tts's own Kokoro defaults (src/tts.cpp) when [TTS] kokoro_voice_* is empty.
const char * const    kKokoroDefaultPt = "pm_alex";
const char * const    kKokoroDefaultEn = "am_michael";

}  // namespace assistant_ui

// [TTS] → ctx.tts. One code path for start-up, --list-voices and
// --assistant-say; the Config is kept in ctx.tts_cfg so the Assistant tab
// can change the two Kokoro voices and re-configure with everything else
// unchanged. Returns the engine chosen ("none" when nothing is usable).
static std::string configure_tts(ServerCtx & ctx, const ServerArgs & args, bool log) {
    easyai::Tts::Config tc;
    tc.engine = args.tts_engine; tc.url = args.tts_url; tc.piper = args.tts_piper;
    tc.kokoro_model = args.tts_kokoro_model; tc.kokoro_voices = args.tts_kokoro_voices;
    tc.kokoro_voice_pt = args.tts_kokoro_voice_pt; tc.kokoro_voice_en = args.tts_kokoro_voice_en;
    tc.onnxruntime = args.tts_onnxruntime; tc.espeak_lib = args.tts_espeak_lib; tc.espeak_data = args.tts_espeak_data;
    tc.voice_pt = args.tts_voice_pt; tc.voice_en = args.tts_voice_en;
    ctx.tts_cfg = tc;
    const std::string eng = ctx.tts.configure(tc, ctx.tts_error);
    if (log) {
        if (ctx.tts.available())
            std::fprintf(stderr, "[easyai-server] tts: %s%s (POST /v1/audio/speech + the assistant's voice, voices pt/en)%s\n", eng.c_str(),
                         eng == "http" ? (" " + args.tts_url).c_str() : eng == "kokoro" ? (" " + args.tts_kokoro_model).c_str() : "",
                         (eng == "http" || eng == "kokoro") ? (", fallback " + ctx.tts.fallback_engine()).c_str() : "");
        else
            std::fprintf(stderr, "[easyai-server] tts: none%s (POST /v1/audio/speech answers 503; set [TTS] engine / piper / voices)\n",
                         ctx.tts_error.empty() ? "" : (" — " + ctx.tts_error).c_str());
    }
    return eng;
}

// The loopback URL the assistant uses when [ASSISTANT] endpoint is empty:
// args.host when it is a concrete address, else 127.0.0.1.
static std::string assistant_self_endpoint(const ServerArgs & args, bool tls) {
    std::string host = args.host;
    if (host.empty() || host == "0.0.0.0" || host == "::" || host == "[::]" || host == "*") host = "127.0.0.1";
    if (host.find(':') != std::string::npos && host.front() != '[') host = "[" + host + "]";
    return std::string(tls ? "https" : "http") + "://" + host + ":" + std::to_string(args.port);
}

// What the server lends to the assistant (spec.md rule 13): in-process
// transcription under stt_mu, speech under tts_mu, the log line prefix and
// the loopback endpoint. ctx outlives the assistant (same struct), so the
// lambdas capture it by reference.
static void build_assistant_hooks(ServerCtx & ctx, const ServerArgs & args) {
    easyai::Assistant::Hooks h;
    h.stt = [&ctx](const std::vector<std::int16_t> & pcm, const std::string & language, const std::string & prompt,
                   std::string & text, std::string & lang, std::string & err) -> bool {
        std::vector<float> f(pcm.size());
        for (std::size_t i = 0; i < pcm.size(); ++i) f[i] = pcm[i] / 32768.0f;
        std::lock_guard<std::mutex> lk(ctx.stt_mu);
        if (!ctx.stt.is_loaded()) {
            err = ctx.stt_error.empty() ? std::string("no STT model loaded (set [STT] model or load one from /models)") : ctx.stt_error;
            return false;
        }
        easyai::Stt::Result r;
        if (!ctx.stt.transcribe(f.data(), f.size(), language, prompt, r)) { err = ctx.stt.last_error(); return false; }
        text = r.text; lang = r.language;
        ctx.n_transcriptions++;
        return true;
    };
    h.tts = [&ctx](const std::string & text, const std::string & voice,
                   std::vector<std::int16_t> & pcm, int & rate_hz, std::string & err) -> bool {
        std::lock_guard<std::mutex> lk(ctx.tts_mu);
        if (!ctx.tts.available()) {
            err = ctx.tts_error.empty() ? std::string("no text-to-speech engine (configure [TTS])") : ctx.tts_error;
            return false;
        }
        if (!ctx.tts.synthesize(text, voice, pcm, rate_hz, err)) return false;
        ctx.n_speech++;
        return true;
    };
    h.log = [](const std::string & line) { std::fprintf(stderr, "[assistant] %s\n", line.c_str()); };
    h.self_endpoint     = assistant_self_endpoint(args, ctx.tls);
    h.self_api_key      = ctx.api_key;
    h.self_tls_insecure = ctx.tls;   // our own certificate is self-signed on most boxes
    std::lock_guard<std::mutex> lk(ctx.assistant_mu);
    ctx.assistant_hooks = std::move(h);
}

// say() / ask() while the assistant is stopped use the config and hooks the
// server handed it with configure() (at start-up and after every saved
// change), so a "Test voice" on a disabled assistant never opens the
// microphone. The Assistant serialises playback itself, so a running one is
// called without assistant_mu (a say() takes seconds; status polls must not
// wait).
static bool assistant_say_now(ServerCtx & ctx, const std::string & text, const std::string & lang, std::string & err) {
    { std::lock_guard<std::mutex> lk(ctx.assistant_mu); if (!ctx.assistant.running()) ctx.assistant.configure(ctx.assistant_cfg, ctx.assistant_hooks); }
    return ctx.assistant.say(text, lang, err);
}
static bool assistant_ask_now(ServerCtx & ctx, const std::string & question, std::string & answer, std::string & lang, std::string & err) {
    { std::lock_guard<std::mutex> lk(ctx.assistant_mu); if (!ctx.assistant.running()) ctx.assistant.configure(ctx.assistant_cfg, ctx.assistant_hooks); }
    return ctx.assistant.ask(question, answer, lang, err);
}

// {engine, fallback, kokoro, list: [{id, lang, gender, grade, available}],
// current_pt, current_en} — the voices block of GET /models/api/assistant/options,
// GET /v1/audio/voices and --list-voices.
static ordered_json voices_json(ServerCtx & ctx) {
    std::string engine, fallback; easyai::Tts::Config tc; std::set<std::string> have;
    {
        std::lock_guard<std::mutex> lk(ctx.tts_mu);
        engine = ctx.tts.engine(); fallback = ctx.tts.fallback_engine(); tc = ctx.tts_cfg;
        for (const auto & n : ctx.tts.kokoro_voice_names()) have.insert(n);   // what the loaded voices file really holds
    }
    const bool kokoro = engine == "kokoro";
    const bool know = !have.empty();
    ordered_json list = ordered_json::array();
    for (const auto & v : easyai::kokoro_voice_catalog())
        list.push_back({ {"id", v.id}, {"lang", v.lang}, {"gender", v.gender}, {"grade", v.grade},
                         {"available", kokoro && (!know || have.count(v.id) > 0)} });
    std::string cur_pt, cur_en;
    if (kokoro) {
        cur_pt = tc.kokoro_voice_pt.empty() ? assistant_ui::kKokoroDefaultPt : tc.kokoro_voice_pt;
        cur_en = tc.kokoro_voice_en.empty() ? assistant_ui::kKokoroDefaultEn : tc.kokoro_voice_en;
    } else {
        cur_pt = tc.voice_pt; cur_en = tc.voice_en;
    }
    return { {"engine", engine}, {"fallback", fallback}, {"kokoro", kokoro}, {"list", list},
             {"current_pt", cur_pt}, {"current_en", cur_en} };
}

// [{id, name, card, capture, playback, is_default}] from audio::list_devices.
static ordered_json devices_json(std::string & err) {
    ordered_json a = ordered_json::array();
    for (const auto & d : easyai::audio::list_devices(err))
        a.push_back({ {"id", d.id}, {"name", d.name}, {"card", d.card}, {"capture", d.capture},
                      {"playback", d.playback}, {"is_default", d.is_default} });
    return a;
}

// Every ggml-*.bin in the directory of the [STT] model (symlink resolved)
// and in the download dir (deduplicated by real path), plus the current
// wake_model when it is a file elsewhere. "server" is the UI's own choice.
// Caller holds assistant_mu (reads assistant_cfg).
static ordered_json wake_models_json(ServerCtx & ctx) {
    namespace fs = std::filesystem;
    std::vector<fs::path> dirs;
    auto add_dir = [&](const std::string & p) {
        if (p.empty()) return;
        std::error_code ec; fs::path d = fs::weakly_canonical(fs::path(p), ec);
        if (ec) d = p;
        for (const auto & x : dirs) if (x == d) return;
        dirs.push_back(d);
    };
    {
        std::string m;
        { std::lock_guard<std::mutex> lk(ctx.stt_mu); m = ctx.stt.is_loaded() ? ctx.stt.model_path() : ctx.stt_model_arg; }
        if (!m.empty()) {
            std::error_code ec; fs::path r = fs::weakly_canonical(fs::path(m), ec);
            add_dir((ec ? fs::path(m) : r).parent_path().string());
        }
    }
    if (ctx.models) add_dir(ctx.models->download_dir());

    std::set<std::string> seen;
    ordered_json out = ordered_json::array();
    auto add_file = [&](const fs::path & f) {
        std::error_code ec; fs::path r = fs::weakly_canonical(f, ec);
        if (!seen.insert(ec ? f.string() : r.string()).second) return;
        std::uintmax_t sz = fs::file_size(f, ec); if (ec) sz = 0;
        out.push_back({ {"name", f.filename().string()}, {"path", f.string()}, {"size_bytes", (std::uint64_t) sz} });
    };
    for (const auto & d : dirs) {
        std::error_code ec;
        std::vector<fs::path> files;
        fs::directory_iterator it(d, ec);
        for (; !ec && it != fs::directory_iterator(); it.increment(ec)) {
            const std::string n = it->path().filename().string();
            if (n.rfind("ggml-", 0) != 0 || n.size() <= 4 || n.compare(n.size() - 4, 4, ".bin") != 0) continue;
            std::error_code ec2;
            if (it->is_regular_file(ec2)) files.push_back(it->path());
        }
        std::sort(files.begin(), files.end());
        for (const auto & f : files) add_file(f);
    }
    const std::string cur = ctx.assistant_cfg.wake_model;
    if (!cur.empty() && cur != "server" && cur != "none") {
        std::error_code ec;
        if (fs::is_regular_file(fs::path(cur), ec)) add_file(fs::path(cur));
    }
    return out;
}

// {enabled, state, mic, voice} for /models/api/status services.assistant.
static ordered_json assistant_brief_json(ServerCtx & ctx) {
    bool enabled;
    { std::lock_guard<std::mutex> lk(ctx.assistant_mu); enabled = ctx.assistant_cfg.enabled; }
    const easyai::Assistant::Status st = ctx.assistant.status();
    return { {"enabled", enabled}, {"state", st.state}, {"mic", st.mic}, {"voice", st.voice} };
}

static ordered_json assistant_status_obj(ServerCtx & ctx) {
    try { return ordered_json::parse(ctx.assistant.status_json()); }
    catch (...) { return ordered_json{ {"state", ctx.assistant.status().state} }; }
}

// --list-audio-devices / --list-voices / --assistant-options / --assistant-say:
// print to stdout and return the exit status (true = 0). No model is
// loaded; --list-voices and --assistant-say configure [TTS] exactly like
// the start-up path (so the installer's check sees the engine in use).
static bool run_assistant_utility(const ServerArgs & args) {
    bool ok = true;
    if (args.list_audio_devices) {
        std::string err;
        const auto devs = easyai::audio::list_devices(err);
        std::printf("audio backend: %s\n", easyai::audio::backend_name().c_str());
        if (!err.empty()) { std::printf("error: %s\n", err.c_str()); ok = false; }
        std::printf("%-30s %-7s %-8s %-24s %s\n", "id", "capture", "playback", "card", "name");
        for (const auto & d : devs)
            std::printf("%-30s %-7s %-8s %-24s %s%s\n", d.id.c_str(), d.capture ? "yes" : "-", d.playback ? "yes" : "-",
                        d.card.c_str(), d.name.c_str(), d.is_default ? "  (default)" : "");
        if (devs.empty() && err.empty()) std::printf("(no audio devices)\n");
        std::printf("\n[ASSISTANT] mic / speaker take an id from this list (default: \"default\").\n");
    }
    if (args.assistant_options) {
        std::printf("%-16s %-32s %-5s %-28s %-24s %s\n", "key", "flag", "type", "value", "default", "help");
        for (const auto & o : easyai::Assistant::options()) {
            std::string v = easyai::Assistant::get(args.assistant, o.key);
            if (o.key == "api_key" && !v.empty()) v = assistant_ui::kSecretMask;
            if (v.size() > 28) v = v.substr(0, 25) + "...";
            std::string d = o.def; if (d.size() > 24) d = d.substr(0, 21) + "...";
            const char * t = o.type == easyai::Assistant::Option::Bool ? "bool" : o.type == easyai::Assistant::Option::Int ? "int" : "str";
            std::printf("%-16s %-32s %-5s %-28s %-24s %s%s%s\n", o.key.c_str(), o.flag.c_str(), t, v.c_str(), d.c_str(), o.help.c_str(),
                        o.choices.empty() ? "" : " [", o.choices.empty() ? "" : (o.choices + "]").c_str());
        }
    }
    if (args.list_voices || !args.assistant_say.empty()) {
        auto ctx = std::make_unique<ServerCtx>();   // only its Tts / assistant are used; no model is loaded
        ctx->api_key = args.api_key;
        ctx->tls     = !args.tls_cert.empty();
        const std::string eng = configure_tts(*ctx, args, /*log=*/ false);
        if (args.list_voices) {
            ordered_json v = voices_json(*ctx);
            std::printf("engine   = %s\n", eng.c_str());
            std::printf("fallback = %s\n", ctx->tts.fallback_engine().c_str());
            if (!ctx->tts.available()) {
                std::printf("error    = %s\n", ctx->tts_error.empty() ? "no usable engine (set [TTS] engine / kokoro_model / piper / voices)" : ctx->tts_error.c_str());
                ok = false;
            } else if (eng == "kokoro") {
                std::printf("model    = %s\n", args.tts_kokoro_model.c_str());
                std::printf("voices   = %s\n", args.tts_kokoro_voices.c_str());
                std::printf("\n%-2s %-14s %-6s %-7s %-6s %s\n", "", "id", "lang", "gender", "grade", "available");
                const std::string cur_pt = v["current_pt"].get<std::string>(), cur_en = v["current_en"].get<std::string>();
                for (const auto & e : v["list"]) {
                    const std::string id = e["id"].get<std::string>();
                    std::printf("%-2s %-14s %-6s %-7s %-6s %s\n", (id == cur_pt || id == cur_en) ? "*" : "", id.c_str(),
                                e["lang"].get<std::string>().c_str(), e["gender"].get<std::string>().c_str(),
                                e["grade"].get<std::string>().c_str(), e["available"].get<bool>() ? "yes" : "-");
                }
                std::printf("\n* = current voice: pt %s, en %s ([TTS] kokoro_voice_pt / kokoro_voice_en)\n", cur_pt.c_str(), cur_en.c_str());
            } else {
                std::printf("voice_pt = %s\n", v["current_pt"].get<std::string>().empty() ? "(engine default)" : v["current_pt"].get<std::string>().c_str());
                std::printf("voice_en = %s\n", v["current_en"].get<std::string>().empty() ? "(engine default)" : v["current_en"].get<std::string>().c_str());
                std::printf("(the Kokoro catalogue applies when [TTS] engine is kokoro)\n");
            }
        }
        if (!args.assistant_say.empty()) {
            build_assistant_hooks(*ctx, args);
            { std::lock_guard<std::mutex> lk(ctx->assistant_mu); ctx->assistant_cfg = args.assistant; }
            std::string err;
            const auto t0 = std::chrono::steady_clock::now();
            if (!assistant_say_now(*ctx, args.assistant_say, args.assistant_say_lang, err)) {
                std::fprintf(stderr, "easyai-server: --assistant-say failed: %s\n", err.empty() ? "unknown error" : err.c_str());
                ok = false;
            } else {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("spoke %zu chars in %.0f ms (tts %s via %s, lang %s, speaker %s)\n", args.assistant_say.size(), ms,
                            eng.c_str(), args.assistant.tts.c_str(), args.assistant_say_lang.c_str(), args.assistant.speaker.c_str());
            }
        }
    }
    return ok;
}

int main(int argc, char ** argv) {
    ServerArgs args = parse_args(argc, argv);

    // -------- INI overlay (CLI > INI > hardcoded) ------------------------
    // Load early so EVERY downstream `args.*` read already has the merged
    // value. The INI section/key declared in `kFlags()` is the contract:
    // any flag present there picks up its INI default unless the operator
    // also passed it on the command line. The merged `Ini` is preserved
    // for use below (MCP auth user table) and for any future code that
    // needs to introspect a non-flag-mapped section.
    easyai::config::Ini ini_config;
    {
        std::string ini_err;
        ini_config = easyai::config::load_ini_file(args.config_path, ini_err);
        if (!ini_err.empty()) {
            std::fprintf(stderr,
                "easyai-server: %s warnings:\n%s\n",
                args.config_path.c_str(), ini_err.c_str());
        }
        apply_ini_to_args(ini_config, args);

        // Per-model overrides: find the best-matching [MODEL_<pattern>]
        // section for the resolved model name and overlay its ENGINE keys.
        // Resolve symlinks first so ai.gguf → Qwen3-Coder-Next-Q6_K_M.gguf
        // matches [MODEL_Qwen3-Coder-Next] instead of [MODEL_ai].
        // Precedence: CLI > MODEL_ > ENGINE > hardcoded.
        {
            std::string mn = args.model_path;
            char resolved[PATH_MAX];
            if (realpath(mn.c_str(), resolved)) mn = resolved;
            auto slash = mn.find_last_of("/\\");
            if (slash != std::string::npos) mn = mn.substr(slash + 1);
            auto dot = mn.find_last_of('.');
            if (dot != std::string::npos) mn = mn.substr(0, dot);
            args.matched_profile = apply_model_overrides(ini_config, args, mn);

            // A matched [MODEL_*] profile may carry `alias = <name>` — the
            // public model-id this model advertises via /v1/models, the
            // webui badge, and chat responses. It OVERRIDES the [SERVER]
            // alias so swapping the loaded model swaps the session name
            // automatically. An explicit CLI --alias still wins (it is the
            // operator's per-run override; INI is config).
            if (!args.matched_profile.empty() && !args.cli_set.count("alias")) {
                std::string ma = ini_config.get(args.matched_profile, "alias");
                std::size_t comma = ma.find(',');           // single name; tolerate a list
                if (comma != std::string::npos) ma = ma.substr(0, comma);
                std::size_t b = ma.find_first_not_of(" \t");
                std::size_t e = ma.find_last_not_of(" \t");
                if (b != std::string::npos) ma = ma.substr(b, e - b + 1);
                else                        ma.clear();
                if (!ma.empty()) args.alias = ma;
            }
        }
    }

    // -------- [ASSISTANT]: the INI section, then the --assistant-<key> flags --
    // (CLI > INI > the defaults of Assistant::Config; a bad value is fatal
    // with the validator's message, like a typo'd flag.)
    args.assistant = easyai::Assistant::from_ini(ini_config);
    for (const auto & kv : args.assistant_cli) {
        std::string err;
        if (!easyai::Assistant::set(args.assistant, kv.first, kv.second, err)) {
            std::string flag = "--assistant-" + kv.first;
            for (const auto & o : easyai::Assistant::options()) if (o.key == kv.first) flag = o.flag;
            std::fprintf(stderr, "easyai-server: %s %s: %s\n", flag.c_str(), kv.second.c_str(), err.c_str());
            return 2;
        }
    }

    // -------- print-and-exit utilities (before any model is loaded) --------
    // --list-audio-devices, --list-voices, --assistant-options, --assistant-say
    if (args.list_audio_devices || args.list_voices || args.assistant_options || !args.assistant_say.empty()) {
        if (args.assistant_say_lang != "auto" && args.assistant_say_lang != "pt" && args.assistant_say_lang != "en") {
            std::fprintf(stderr, "easyai-server: --assistant-say-lang must be pt, en or auto (got '%s')\n", args.assistant_say_lang.c_str());
            return 2;
        }
        return run_assistant_utility(args) ? 0 : 1;
    }

    // -------- resolve system prompt --------------------------------------
    // Precedence: --system inline > -s file > built-in default. The default
    // exists because a *small* model with NO system prompt and a tool list
    // is very likely to over-eagerly call tools on simple greetings ("hi"
    // → web action=search). Operators can fully replace it via -s.
    //
    // The built-in prompt only mentions tools that are actually registered
    // for THIS server invocation. Listing names of unregistered tools (e.g.
    // bash with allow_bash=off) makes models hallucinate calls to them, so
    // each "Tool notes:" bullet is gated on the corresponding flag.
    std::string default_system = args.system_inline;
    if (default_system.empty() && !args.system_path.empty()) {
        default_system = read_text_file(args.system_path);
        if (default_system.empty()) {
            std::fprintf(stderr, "[easyai-server] WARN: failed to read system file '%s'\n",
                         args.system_path.c_str());
        }
    }
    // default_system is resolved after tool registration (below) so
    // the built-in prompt can auto-derive tool guidance from the
    // actual registered tools via ToolsetView::from_tools().

    // (--show-system-prompt is handled below, AFTER tool registration —
    // we want each registered tool's `system_addendum` (or its
    // description, via Tool::effective_system_addendum's fallback) to
    // appear in the printed prompt, so the operator sees what the model
    // will actually receive. Model load still never happens; the
    // early-return sits just before engine.load().)

    // Anchor process cwd to --sandbox before loading the external-tools
    // manifest: $SANDBOX placeholders in the manifest are resolved
    // against getcwd at load time, so chdir-ing here makes those
    // placeholders mean "the dir the operator handed me", not
    // "wherever systemd happened to start me from". Also lets
    // fs(action="cwd") surface the sandbox path to the model.
    if (!args.sandbox.empty()) {
        if (::chdir(args.sandbox.c_str()) != 0) {
            std::fprintf(stderr,
                "easyai-server: chdir(%s): %s\n",
                args.sandbox.c_str(), std::strerror(errno));
            return 2;
        }
    }

    // -------- build the context (heap-allocated so HTTP lambdas can capture
    // a stable reference; lifetime tied to main()'s scope via unique_ptr).
    auto ctx = std::make_unique<ServerCtx>();
    ctx->default_system   = default_system;
    ctx->inject_datetime  = args.inject_datetime;
    if (args.datetime_precision != "day" && args.datetime_precision != "minute" &&
        args.datetime_precision != "second") {
        std::fprintf(stderr, "easyai-server: datetime_precision must be day, minute or second (got '%s')\n",
                     args.datetime_precision.c_str());
        return 2;
    }
    ctx->datetime_precision = args.datetime_precision;
    ctx->knowledge_cutoff = args.knowledge_cutoff;
    ctx->verbose          = args.verbose;
    {
        // Compute model_id = basename(path) without extension.
        std::string p = args.model_path;
        auto slash = p.find_last_of("/\\");
        if (slash != std::string::npos) p = p.substr(slash + 1);
        auto dot = p.find_last_of('.');
        if (dot != std::string::npos) p = p.substr(0, dot);
        ctx->model_id = p;
    }

    // Start with ambient preset, then overlay any explicit numeric overrides.
    {
        // Fallback baseline matches args.preset's default ("auto") so an
        // unknown preset name still lands somewhere sensible without
        // diverging from the documented default.
        easyai::Preset base = *easyai::find_preset("auto");
        if (const easyai::Preset * pp = easyai::find_preset(args.preset)) base = *pp;
        if (args.temperature >= 0) base.temperature = args.temperature;
        if (args.top_p       >= 0) base.top_p       = args.top_p;
        if (args.top_k       >= 0) base.top_k       = args.top_k;
        if (args.min_p       >= 0) base.min_p       = args.min_p;
        ctx->apply_preset(base);
    }

    // Default toolbelt — opt-out via --no-local-tools.
    //
    // The unified `fs` tool and `bash` are SHIPPED OFF by default. The
    // server requires explicit opt-in: --allow-fs registers `fs`,
    // --allow-bash adds `bash` on top. --sandbox alone DOES NOT imply
    // `fs` — the sandbox is also the cwd / external-tools root /
    // fs(action="sandbox") target, so operators legitimately set it
    // while keeping fs / bash off.
    if (args.local_tools) {
        // Determine the working root: --sandbox if given, else cwd
        // when ANY filesystem-flavoured tool is on. We only pass a
        // root through to Toolbelt when SOMETHING is about to use it,
        // so the engine doesn't spuriously hold onto a sandbox dir the
        // operator never intended to use. python3 alone does NOT
        // trigger the cwd fallback — its registration gates on
        // sandbox-or-bash anyway, and falling back here would expose
        // ambient cwd to the python3 interpreter when the operator
        // never set --sandbox.
        std::string sb = args.sandbox;
        const bool any_fs_like = args.allow_fs || args.allow_bash;
        if (sb.empty() && any_fs_like) sb = ".";
        auto tb = easyai::cli::Toolbelt()
                      .sandbox     (sb)
                      .allow_fs    (args.allow_fs)
                      .allow_bash  (args.allow_bash)
                      .allow_python(args.allow_python)
                      .use_google  (args.use_google);
        for (auto & t : tb.tools()) ctx->default_tools.push_back(std::move(t));
    }

    // RAG — the agent's persistent knowledge store.
    // Seven single-responsibility memory tools (learning_knowledge,
    // learning_more_knowledge, search_knowledge, recall_knowledge,
    // browse_knowledge, forget_knowledge, keywords_knowledge) registered
    // when --RAG <dir> is given. The dir does NOT have to exist yet;
    // learning_knowledge creates it on first call. The systemd-installed
    // server passes --RAG by default (see
    // scripts/install_easyai_server.sh). See RAG.md.
    if (!args.rag_dir.empty()) {
        for (auto & t : easyai::tools::knowledge_split_tools(args.rag_dir)) {
            ctx->default_tools.push_back(std::move(t));
        }
        ctx->memory_root = args.rag_dir;
        std::fprintf(stderr,
            "easyai-server: knowledge enabled (learning_knowledge, "
            "learning_more_knowledge, search_knowledge, recall_knowledge, "
            "browse_knowledge, forget_knowledge, keywords_knowledge), "
            "root = %s\n",
            args.rag_dir.c_str());
    }

    // MCP client — connect to a remote MCP server and merge its tool
    // catalogue into ours. Runs AFTER the local toolbelt + RAG so we
    // can reject any remote tool whose name collides with one we've
    // already registered. The collision rule is "first wins": local
    // tools are authoritative, remote dups are skipped with a
    // warning. Operators who want the remote tool to take precedence
    // can pass --no-local-tools.
    //
    // Failure modes (network down, auth rejected, server returns a
    // bad response) log a warning and continue with whatever local
    // / RAG tools we have. We deliberately don't refuse to start —
    // a transient outage at the upstream shouldn't take down a chat
    // server, especially when the local tools alone are useful.
    if (!args.mcp_url.empty()) {
        // Pre-validate the scheme.  libcurl's CURLOPT_PROTOCOLS_STR also
        // pins http(s) inside fetch_remote_tools(), but rejecting the
        // bad URL here lets us emit a clear operator-level error
        // ("--mcp requires http:// or https://") instead of a curl
        // diagnostic, AND closes a hypothetical defence-in-depth gap
        // if the curl filter ever regresses on an exotic build.
        const auto is_http_scheme = [](const std::string & u) {
            return u.compare(0, 7,  "http://")  == 0
                || u.compare(0, 8,  "https://") == 0;
        };
        if (!is_http_scheme(args.mcp_url)) {
            std::fprintf(stderr,
                "easyai-server: --mcp <url> must start with http:// or "
                "https:// (got: %s)\n", args.mcp_url.c_str());
            return 1;
        }
        easyai::mcp::ClientOptions opts;
        opts.url             = args.mcp_url;
        opts.bearer_token    = args.mcp_token;
        // Honour the operator's --http-timeout and --http-retries for
        // the MCP client too, so a flaky upstream MCP server doesn't
        // wedge the chat path.  The retry budget logs each attempt to
        // stderr unconditionally — operators see drops in journalctl
        // even without --verbose.
        opts.timeout_seconds = args.http_timeout > 0 ? args.http_timeout : 20;
        opts.retries         = args.http_retries < 0 ? 0 : args.http_retries;

        std::string err;
        auto remote = easyai::mcp::fetch_remote_tools(opts, err);
        if (!err.empty()) {
            std::fprintf(stderr,
                "easyai-server: MCP client failed against %s: %s\n",
                args.mcp_url.c_str(), err.c_str());
        } else {
            std::size_t added = 0, skipped = 0;
            for (auto & t : remote) {
                bool collides = false;
                for (const auto & local : ctx->default_tools) {
                    if (local.name == t.name) { collides = true; break; }
                }
                if (collides) {
                    std::fprintf(stderr,
                        "easyai-server: MCP client: skipping remote "
                        "tool \"%s\" (collides with local tool of "
                        "the same name)\n", t.name.c_str());
                    ++skipped;
                    continue;
                }
                ctx->default_tools.push_back(std::move(t));
                ++added;
            }
            std::fprintf(stderr,
                "easyai-server: MCP client connected to %s "
                "(%zu tool%s registered%s%s)\n",
                args.mcp_url.c_str(),
                added, added == 1 ? "" : "s",
                skipped > 0 ? ", " : "",
                skipped > 0
                    ? (std::to_string(skipped) + " skipped").c_str()
                    : "");
        }
    }

    // External tools directory. Loaded AFTER the built-in toolbelt so
    // the loader can reject any manifest entry that collides with a
    // name we already registered. Per-file fault isolation: a bad
    // file is logged and skipped, the server still starts.
    //
    // The server is a daemon — we always log warnings AND errors to
    // stderr (which lands in journalctl). Operators read those when
    // the model misbehaves or when a sysadmin asks "what's that
    // tool?". No quiet mode here.
    if (!args.external_tools_dir.empty()) {
        std::vector<std::string> reserved;
        reserved.reserve(ctx->default_tools.size());
        for (const auto & t : ctx->default_tools) reserved.push_back(t.name);
        auto loaded = easyai::load_external_tools_from_dir(
            args.external_tools_dir, reserved);

        for (const auto & e_msg : loaded.errors) {
            std::fprintf(stderr,
                "easyai-server: [external-tools] error: %s\n",
                e_msg.c_str());
        }
        for (const auto & w : loaded.warnings) {
            std::fprintf(stderr,
                "easyai-server: [external-tools] warn: %s\n",
                w.c_str());
        }
        for (auto & t : loaded.tools) ctx->default_tools.push_back(std::move(t));
        std::fprintf(stderr,
            "easyai-server: loaded %zu external tool(s) from %zu file(s) in %s\n",
            loaded.tools.size(), loaded.loaded_files.size(),
            args.external_tools_dir.c_str());
    }

    // Remote-model peers — ai-<name> tools from [REMOTE_MODEL_*] in the
    // server's INI. The two presets (ai-local / ai-pro) are pre-filled
    // but, like every connection, OFF until a section sets `enabled =
    // true`. Registered into the server-side toolset so the webui AND
    // any /v1/chat/completions consumer can use them: the tool executes
    // HERE (the server is the agent) — it calls the peer endpoint and
    // feeds the reply back into the turn — so each peer URL must be
    // reachable from the server, and nothing dials out until the
    // operator opts in. Gated by --no-local-tools like the rest of the
    // built-in toolbelt.
    if (args.local_tools) {
        std::size_t added = 0;
        for (const auto & spec : easyai::tools::resolve_remote_models(ini_config)) {
            if (!spec.enabled) continue;   // opt-in: enabled=true in the INI
            const std::string tname = "ai-" + spec.name;
            if (spec.url.empty()) {
                std::fprintf(stderr,
                    "easyai-server: [REMOTE_MODEL_%s] enabled but has no "
                    "url — skipping\n", spec.name.c_str());
                continue;
            }
            bool collides = false;
            for (const auto & local : ctx->default_tools)
                if (local.name == tname) { collides = true; break; }
            if (collides) {
                std::fprintf(stderr,
                    "easyai-server: remote-model peer %s skipped "
                    "(name already registered)\n", tname.c_str());
                continue;
            }
            ctx->default_tools.push_back(easyai::tools::remote_model(spec));
            ++added;
            std::fprintf(stderr,
                "easyai-server: remote-model peer ai-%s enabled -> %s "
                "(model=%s)\n",
                spec.name.c_str(), spec.url.c_str(),
                spec.model.empty() ? "easyai" : spec.model.c_str());
        }
        if (added) {
            std::fprintf(stderr,
                "easyai-server: remote-model peers: %zu enabled\n", added);
        }
    }

    // tool_lookup MUST be added last so its snapshot covers every other
    // tool registered above (built-ins, RAG, MCP-fetched, external).
    // The getter captures a pointer to ctx->default_tools, which is the
    // authoritative server-side registry — copied into per-request
    // engine state in handle_chat. Tools dynamically added by a client
    // (`tools` field on the request body) are NOT seen by tool_lookup;
    // that's deliberate — the model gets a stable view of what THIS
    // server's deployment actually offers, not a per-request whim.
    {
        auto * tools_ptr = &ctx->default_tools;
        ctx->default_tools.push_back(easyai::tools::tool_lookup(
            [tools_ptr]() {
                easyai::tools::ToolCatalog v;
                v.reserve(tools_ptr->size());
                for (const auto & t : *tools_ptr) {
                    v.push_back({ t.name, t.wire_description(), t.description });
                }
                return v;
            }));
    }

    // --show-system-prompt: dump the resolved persona + per-tool
    // addenda and exit before any model loads or any port binds.
    // Resolve default_system now that tools are registered. When the
    // operator didn't supply a custom prompt, build the built-in one
    // with tool guidance auto-derived from ctx->default_tools.
    if (default_system.empty()) {
        auto view = easyai::preamble::ToolsetView::from_tools(ctx->default_tools);
        default_system = kWebUIPrelude;
        default_system += easyai::preamble::build_builtin_system_prompt(view);
        default_system += kWebUIAppendix;
    }

    if (args.show_system_prompt) {
        std::string sys = easyai::preamble::compose_full_system(
            default_system, ctx->default_tools);
        if (!args.rag_dir.empty()) {
            std::string vocab = easyai::preamble::build({
                /* inject_datetime  = */ false,
                /* knowledge_cutoff = */ std::string(),
                /* memory_root      = */ args.rag_dir,
            });
            if (!vocab.empty()) sys += vocab;
        }
        std::fputs(sys.c_str(), stdout);
        std::fputc('\n', stdout);
        return 0;
    }

    // The webui drives long agentic flows (search → fetch → search → fetch
    // → write_file → bash → …) and should never bump the per-turn safety
    // cap.  Lift the engine's hop limit unconditionally; we still get
    // bounded behaviour from the model itself ending its turn and from
    // the per-hop retry budgets inside chat_continue.
    ctx->engine.max_tool_hops(99999);
    // Independent lookups in ONE turn: the engine runs every tool call the
    // model emits (capped at 10, see Engine::parallel_tool_calls) and the
    // chat template is told the model may batch them.
    ctx->engine.parallel_tool_calls(true);
    // retry-on-incomplete defaults ON in libeasyai but be explicit here:
    // the webui relies on chat_continue's announce-pattern retry to
    // recover from "Let me search…" / "I'll look that up…" turns the
    // model never finishes.  Setting it here makes the contract visible
    // in the server's startup config (see banner below).
    ctx->engine.retry_on_incomplete(true);
    // Operator-tunable retry budget — see ServerArgs::max_incomplete_retries.
    // Default 10 is a sane floor for weak / 1-bit quants; bump higher
    // (--max-incomplete-retries 20) if your model frequently announces
    // without acting, drop to 0 to disable the retry loop entirely.
    ctx->engine.max_incomplete_retries(args.max_incomplete_retries);

    // -------- production knobs / auth --------------------------------------
    ctx->api_key  = args.api_key;
    ctx->no_think = args.no_think;
    if (!args.alias.empty()) ctx->model_id = args.alias;

    // -------- MCP auth user table from already-loaded INI -----------------
    // The INI itself was loaded at the top of main() (so apply_ini_to_args
    // can overlay defaults BEFORE every `args.*` read). Here we only need
    // to pull the [MCP_USER] section into a fast token→username map and
    // log the resulting auth posture for the operator.
    //
    // Three-way precedence on the gate:
    //   * `--no-mcp-auth` on the CLI (or `[SERVER] mcp_auth = off`) →
    //     force open; clear the table even if [MCP_USER] had entries.
    //     The operator explicitly asked.
    //   * [MCP_USER] populated → Bearer required.
    //   * [MCP_USER] empty/missing → open by data (zero-friction
    //     local-dev default).
    {
        ctx->ini_config = ini_config;
        ctx->mcp_keys = easyai::mcp::load_mcp_users(
            ctx->ini_config.section_or_empty("MCP_USER"));
        if (args.no_mcp_auth && !ctx->mcp_keys.empty()) {
            std::fprintf(stderr,
                "easyai-server: MCP auth OVERRIDDEN OPEN — `--no-mcp-auth` "
                "(or [SERVER] mcp_auth=off) discards %zu [MCP_USER] entry(ies)\n",
                ctx->mcp_keys.size());
            ctx->mcp_keys.clear();
        }
        if (!ctx->mcp_keys.empty()) {
            std::fprintf(stderr,
                "easyai-server: MCP auth ENABLED — %zu user(s) loaded from %s\n",
                ctx->mcp_keys.size(), args.config_path.c_str());
        } else if (!ctx->ini_config.sections.empty()) {
            std::fprintf(stderr,
                "easyai-server: MCP auth OPEN — [MCP_USER] section in %s "
                "is empty (or absent)\n", args.config_path.c_str());
        } else {
            std::fprintf(stderr,
                "easyai-server: MCP auth OPEN — no INI config at %s\n",
                args.config_path.c_str());
        }
    }

    {
        // Reasoning effort. Validate the startup flag for a friendly typo
        // message (a model-specific level can still come per-request via the
        // body). "auto"/"none"/"default"/"model"/"" all mean model default.
        // Resolved BEFORE the webui HTML is built below: the effort chip
        // bakes ctx->default_reasoning_effort into its injected script.
        std::string re = args.reasoning_effort;
        for (auto & c : re) c = (char) std::tolower((unsigned char) c);
        const bool is_default = re.empty() || re == "auto" || re == "none" ||
                                re == "default" || re == "model";
        const bool is_level   = re == "low" || re == "medium" || re == "high" ||
                                re == "xhigh" || re == "max" || re == "minimal";
        if (!is_default && !is_level) {
            std::fprintf(stderr,
                "[easyai-server] unknown reasoning effort: %s\n"
                "                accepted values: auto, low, medium, high, xhigh, max, minimal\n",
                args.reasoning_effort.c_str());
            return 1;
        }
        ctx->default_reasoning_effort = is_default ? std::string() : re;
        ctx->engine.reasoning_effort(ctx->default_reasoning_effort);
    }

    // ----- webui rebrand: build the served HTML once and load any custom
    //       favicon into memory.
    {
        std::string title = args.webui_title.empty() ? std::string("easyai")
                                                     : args.webui_title;

#if defined(EASYAI_BUILD_WEBUI)
        if (args.webui_mode != "minimal") {
            // Start from the llama-server-derived index.html and inject:
            //   - a <script> that pins document.title to our --webui-title
            //     even if the Svelte app tries to set it later (MutationObserver)
            //   - a <link rel="icon"> that points to our /favicon route when a
            //     --webui-icon was given
            //   - a <style> that hides MCP-related UI sections
            std::string html(reinterpret_cast<const char *>(index_html),
                              index_html_len);

            // Strip the bundle's hard-coded inline favicon: the embedded
            // index.html ships a giant <link rel="icon" href="data:...">
            // base64 data URL with the orange llama-cpp logo.  We want
            // /favicon (which serves either --webui-icon or our embedded
            // brain SVG) to win, so erase the bundle's link tag entirely.
            // We then unconditionally inject our own link below — this
            // also covers the case where the operator did NOT pass
            // --webui-icon (default brain SVG).
            {
                const std::string needle = "<link rel=\"icon\"";
                size_t p = html.find(needle);
                if (p != std::string::npos) {
                    size_t end = html.find('>', p);
                    if (end != std::string::npos) {
                        html.erase(p, end + 1 - p);
                    }
                }
            }

            std::ostringstream inj;

            // ----- title pin (HARD) -----------------------------------------
            // The bundle has `document.title="llama.cpp - AI Chat Interface"`
            // hard-coded in several places.  A MutationObserver isn't enough
            // because the property is also re-assigned imperatively.  We
            // intercept *every* write to document.title via Object.defineProperty
            // and force our own value back.  Also pre-populates the localStorage
            // flag the bundle uses for "is MCP enabled".
            inj << "<script>(()=>{"
                // Diagnostic marker — if you see all five [easyai-inject]
                // logs in DevTools Console, every <script> block parsed.
                // Missing logs indicate a SyntaxError that killed that block.
                << "console.log('[easyai-inject] block1 title-pin');"
                << "const T=" << json(title).dump() << ";"
                << "try{Object.defineProperty(document,'title',{"
                <<   "configurable:true,"
                <<   "get(){return T;},"
                <<   "set(_){const e=document.querySelector('title');"
                <<        "if(e)e.textContent=T;}});}catch(e){}"
                << "try{localStorage.setItem('LlamaCppWebui.mcpDefaultEnabled','false');}"
                <<   "catch(e){}"
                // Force the bundle's keepStatsVisible flag to true so its
                // native per-message stats line stops flickering off after
                // generation completes.  We still inject our own chip
                // because we want the stats to live alongside copy/edit/...
                << "try{"
                <<   "const c=JSON.parse(localStorage.getItem('LlamaCppWebui.config')||'{}');"
                <<   "c.keepStatsVisible=true;c.showMessageStats=true;"
                <<   "localStorage.setItem('LlamaCppWebui.config',JSON.stringify(c));"
                << "}catch(e){}"
                << "const apply=()=>{const e=document.querySelector('title');"
                <<   "if(e&&e.textContent!==T)e.textContent=T;};"
                << "apply();"
                << "document.addEventListener('DOMContentLoaded',()=>{apply();"
                <<   "new MutationObserver(apply).observe(document.head,"
                <<     "{subtree:true,characterData:true,childList:true});"
                << "});"
                << "})();</script>";

            // ----- runtime DOM scrubber for MCP and other unsupported UI ----
            // The Svelte build produces hashed class names, so [class*=mcp]
            // selectors don't match anything.  Instead, identify offending
            // elements by their visible text (the UI strings are stable) and
            // hide their containing card / list-item / dialog / menu-item.
            inj <<
              "<script>(()=>{"
                "console.log('[easyai-inject] block2 mcp-scrubber');"
                "const NEEDLES=["
                  // We do NOT use end-anchored MCP regexes
                  // (e.g. `MCP Servers?$/i`) — those match the bundle's
                  // "+" button whose accessible-name / sr-only span ends
                  // with "...or MCP Servers", and hiding its closest
                  // ancestor takes the whole popup with it. Use
                  // start-anchored regexes against the actual MCP menu
                  // ITEMS instead.
                  "/^MCP\\b/i,"
                  "/^MCP Server/i,"
                  "/^MCP Prompt/i,"
                  "/^MCP Resource/i,"
                  "/^Configure MCP/i,"
                  "/No MCP /i,"
                  "/All MCP server connections/i,"
                  "/^Sign in/i,/^Log in$/i,/^Login$/i,"
                  "/^Authorize/i,"
                  "/^Load model/i,/^Unload model/i,/^Manage models/i,"
                  "/^Use Pyodide/i,/^Python interpreter/i"
                "];"
                "const isMatch=(el)=>{"
                  "const t=(el.innerText||el.textContent||'').trim();"
                  "if(!t||t.length>200)return false;"
                  "for(const re of NEEDLES)if(re.test(t))return true;"
                  "return false;"
                "};"
                "const ANCESTORS=["
                  "'[role=\"dialog\"]',"
                  "'[role=\"menuitem\"]',"
                  "'[role=\"tab\"]',"
                  "'[role=\"tabpanel\"]',"
                  "'fieldset',"
                  "'.menu li','.menu-item',"
                  "'li','.collapse','.card','.tab','.tab-content'"
                "];"
                "const hide=(el)=>{"
                  "for(const sel of ANCESTORS){"
                    "const a=el.closest(sel);"
                    "if(a){a.style.setProperty('display','none','important');return;}"
                  "}"
                  "el.style.setProperty('display','none','important');"
                "};"
                "const scrub=()=>{"
                  "document.querySelectorAll("
                    "'h1,h2,h3,h4,label,a,button,summary,[role=\"menuitem\"],[role=\"tab\"]'"
                  ").forEach(e=>{if(isMatch(e))hide(e);});"
                "};"
                "let tries=0;"
                "const tick=()=>{"
                  "scrub();"
                  "if(++tries<60)setTimeout(tick,300);"
                "};"
                "document.addEventListener('DOMContentLoaded',()=>{"
                  "tick();"
                  // keep an observer running for late-mounted dialogs
                  "new MutationObserver(scrub).observe(document.body,"
                    "{childList:true,subtree:true});"
                "});"
              "})();</script>";

            // ----- hide the bundle's native Reasoning panel -----------------
            // We render our own blue brain-iconed custom panel above the
            // message body during streaming, so the bundle's copy would be
            // a duplicate — hide it.  BUT: our panel is ephemeral DOM that
            // gets wiped when the bundle re-mounts the message (e.g. on
            // page reload from history).  In that case the bundle's panel
            // is the ONLY remaining copy of the reasoning text, so hiding
            // it would erase the user's reasoning history entirely.
            //
            // Strategy: only hide when our `__easyai-thinking` panel is
            // present in the same assistant message.  Otherwise leave the
            // bundle's panel visible so past messages still show their
            // reasoning.
            inj <<
              "<script>(()=>{"
                "console.log('[easyai-inject] block3 hide-bundle-reasoning (custom-only)');"
                "const isReasoning=(t)=>{"
                  "if(!t)return false;t=t.trim();"
                  "if(t.length>500)return false;"
                  "return /^Reasoning(?:\\.\\.\\.|\\u2026|\\b)/i.test(t);"
                "};"
                "const hasOurPanel=(el)=>{"
                  "const msg=el.closest"
                    "?el.closest('[aria-label=\"Assistant message with actions\"]')"
                    ":null;"
                  "return !!(msg&&msg.querySelector('.__easyai-thinking'));"
                "};"
                "const hide=()=>{"
                  // First sweep: anything with my-2 (the wrapper class
                  // CollapsibleContentBlock receives).
                  "document.querySelectorAll('[class*=\"my-2\"]').forEach(el=>{"
                    "if(el.dataset.easyaiHidden)return;"
                    "const txt=(el.innerText||el.textContent||'').trim();"
                    "if(!isReasoning(txt))return;"
                    "if(!hasOurPanel(el))return;"
                    "el.dataset.easyaiHidden='1';"
                    "el.style.setProperty('display','none','important');"
                  "});"
                  // Fallback sweep: any leaf element whose trimmed text
                  // is exactly the Reasoning label.  Walks up to find the
                  // nearest plausible card wrapper and hides that.
                  "document.querySelectorAll('span,div,h1,h2,h3,h4,p').forEach(el=>{"
                    "if(el.children.length)return;"
                    "const t=(el.innerText||el.textContent||'').trim();"
                    "if(!t||!/^Reasoning(\\.\\.\\.|\\u2026)?$/i.test(t))return;"
                    "if(!hasOurPanel(el))return;"
                    "let p=el;"
                    "for(let i=0;i<8&&p;i++){"
                      "if(p.dataset&&p.dataset.easyaiHidden)return;"
                      "if(p.className&&/\\bmy-2\\b|\\bcollapse\\b|\\bcard\\b/i.test(p.className+'')){"
                        "p.dataset.easyaiHidden='1';"
                        "p.style.setProperty('display','none','important');"
                        "return;"
                      "}"
                      "p=p.parentElement;"
                    "}"
                    // Last-resort: hide just the label so the empty
                    // shell doesn't take vertical space.
                    "if(!el.dataset.easyaiHidden){"
                      "el.dataset.easyaiHidden='1';"
                      "el.style.setProperty('display','none','important');"
                    "}"
                  "});"
                "};"
                // Kept as a no-op so existing call sites in monitorSSE
                // (window.__easyaiCollapseReasoning) keep linking; our
                // custom panel handles its own collapse via closeThinking.
                "window.__easyaiCollapseReasoning=()=>{};"
                "let n=0;"
                "const tick=()=>{hide();if(++n<120)setTimeout(tick,300);};"
                "document.addEventListener('DOMContentLoaded',()=>{"
                  "tick();"
                  "new MutationObserver(hide).observe(document.body,"
                    "{childList:true,subtree:true,characterData:true});"
                "});"
              "})();</script>";

            // ----- visual replies: ```svg → inline figure (shared helper) --
            inj << "<script>" << kEasyaiVisualJs << "</script>";
            inj << "<script>" << kEasyaiVoiceJs << "</script>";

            // ----- fetch interceptor: stub unsupported endpoints AND inject
            //       sampling overrides from the tone dropdown ----------------
            inj <<
              "<script>(()=>{"
                "console.log('[easyai-inject] block4 fetch-interceptor + monitorSSE + thinking-panel');"
                "const orig=window.fetch.bind(window);"
                "const stub=(b,s=200)=>new Response(JSON.stringify(b),{"
                  "status:s,headers:{'Content-Type':'application/json'}"
                "});"
                "const reject=stub({error:{message:'not supported on easyai-server'}},501);"
                "const TONES={"
                  // "default" resolves to whichever preset the server
                  // was launched with (--preset CLI / [ENGINE] preset
                  // INI). Values baked at template-render time below
                  // so the fetch-interceptor doesn't need a round-trip
                  // to find them.
                  "default:{t:"
                  << ctx->default_preset.temperature
                  << ",top_p:" << ctx->default_preset.top_p
                  << ",top_k:" << ctx->default_preset.top_k
                  << "},"
                  "deterministic:{t:0.0,top_p:1.0,top_k:1},"
                  "precise:{t:0.2,top_p:0.95,top_k:40},"
                  "balanced:{t:0.7,top_p:0.95,top_k:40},"
                  "creative:{t:1.0,top_p:0.95,top_k:40},"
                  "wild:{t:1.4,top_p:0.98,top_k:60}"
                "};"
                // Load the previous tone from localStorage; fall back to
                // 'default' (= the server's configured preset) for fresh
                // sessions / cleared storage. Existing choices persist
                // across reloads — no force-overwrite.
                "try{window.__easyaiTone=localStorage.getItem('easyai-tone')||'default';}"
                  "catch(e){window.__easyaiTone='default';}"
                // Reasoning effort chosen in the effort chip (block5).
                // 'auto' = omit the field so the server default applies.
                "try{window.__easyaiEffort=localStorage.getItem('easyai-effort')||'auto';}"
                  "catch(e){window.__easyaiEffort='auto';}"
                "window.fetch=async(input,init)=>{"
                  "let url=typeof input==='string'?input:(input&&input.url)||'';"
                  "try{const u=new URL(url,location.origin);url=u.pathname;}catch(e){}"
                  "if(url==='/authorize'||url==='/token'||url==='/register'"
                    "||url.startsWith('/.well-known/')) return reject;"
                  "if(url==='/models/load'||url==='/models/unload') return reject;"
                  "if(url==='/cors-proxy'||url.startsWith('/home/web_user/')"
                    "||url==='/dev/poll') return reject;"
                  "if(url==='/properties') return stub({});"
                  // Inject tone-based sampling when the request body doesn't
                  // already pin those fields, and tee the response so we
                  // can drive the live activity pill from the SSE stream.
                  "if(url.endsWith('/v1/chat/completions')&&init&&init.body){"
                    "try{"
                      "const body=JSON.parse(init.body);"
                      "const t=TONES[window.__easyaiTone];"
                      "if(t){"
                        "if(body.temperature===undefined)body.temperature=t.t;"
                        "if(body.top_p===undefined)body.top_p=t.top_p;"
                        "if(body.top_k===undefined)body.top_k=t.top_k;"
                      "}"
                      "const ef=window.__easyaiEffort;"
                      "if(ef&&ef!=='auto'&&body.reasoning_effort===undefined)"
                        "body.reasoning_effort=ef;"
                      "init={...init,body:JSON.stringify(body)};"
                    "}catch(e){}"
                    "const r=await orig(input,init);"
                    "if(r.body&&typeof r.body.tee==='function'){"
                      "const [a,b]=r.body.tee();"
                      "monitorSSE(b);"   // a goes to caller, b to pill
                      "return new Response(a,{headers:r.headers,status:r.status,statusText:r.statusText});"
                    "}"
                    "return r;"
                  "}"
                  "return orig(input,init);"
                "};"

                // SSE → activity pill state machine.
                // ---- per-message thinking panel (DISABLED) -----------------
                // We used to render our own collapsible reasoning panel; now
                // we drive the bundle's native one (data-slot="collapsible-
                // trigger" / "text-xs leading-relaxed ...") via DOM clicks.
                // Open on the first reasoning_content delta of a phase,
                // collapse on the first content delta after reasoning.  If
                // the model alternates think → speak → think the controller
                // re-opens / re-collapses around each transition.  Block 3
                // (hide-bundle-reasoning) is gated on `hasOurPanel` so it
                // becomes a no-op once the custom panel is gone.
                "window.__easyaiCustomThink=false;"
                "const THINK=new WeakMap();"      // msg → currently-open panel
                "const findLastAssistantMsg=()=>{"
                  "const all=document.querySelectorAll("
                    "'[aria-label=\"Assistant message with actions\"]');"
                  "return all.length?all[all.length-1]:null;"
                "};"
                "const ensureThinkPanel=(msg)=>{"
                  "let p=THINK.get(msg);"
                  "if(p&&document.contains(p)&&(p.parentNode===msg||msg.contains(p))){"
                    // Re-opening case: a previous thinking phase ran,
                    // closeThinking() collapsed the panel, then a new
                    // <think>...</think> arrived (e.g. agentic multi-hop
                    // turn).  Re-open the same panel and reset its
                    // summary label so the user sees the new thinking.
                    "if(!p.open){"
                      "p.open=true;"
                      "const lab=p.querySelector('.sumlabel');"
                      "if(lab)lab.textContent='reasoning…';"
                    "}"
                    "return p;"
                  "}"
                  // Svelte sometimes re-mounts the assistant bubble during a
                  // generation (state-store flush), giving us a brand-new
                  // `msg` node.  When that happens our WeakMap entry is
                  // stale, but the previous panel may already have been
                  // re-parented into the new msg.  Dedupe by DOM query: if
                  // ANY __easyai-thinking already lives inside the current
                  // msg, reuse it; if MORE than one exist, keep the first
                  // and remove duplicates so the user never sees stacked
                  // empty panels.
                  "const existing=msg.querySelectorAll(':scope .__easyai-thinking');"
                  "if(existing.length>0){"
                    "for(let i=1;i<existing.length;i++)existing[i].remove();"
                    "const e0=existing[0];"
                    // Same re-opening logic as above.
                    "if(!e0.open){"
                      "e0.open=true;"
                      "const lab=e0.querySelector('.sumlabel');"
                      "if(lab)lab.textContent='reasoning…';"
                    "}"
                    "THINK.set(msg,e0);"
                    "return e0;"
                  "}"
                  "p=document.createElement('details');"
                  "p.className='__easyai-thinking';"
                  "p.open=true;"
                  // Outer panel: only the visual wrapper (border, background,
                  // text color).  Padding lives on <summary> via p-3 (per the
                  // bundle's reasoning-header structure) and on the body div.
                  "p.style.cssText="
                    "'margin:.5rem 0;"
                    " border-left:2px solid #5b8dee;"
                    " background:rgba(91,141,238,.06);"
                    " border-radius:4px;"
                    " font-size:.7rem;color:#8b949e;"
                    " font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
                    " line-height:1.5;';"
                  // Summary mirrors the bundle's CollapsibleContentBlock
                  // header layout: flex, full width, cursor-pointer, items-
                  // centered, justify-between, p-3.  Order on the left:
                  // lucide brain icon → "Thinking" → live state label
                  // ("reasoning…" while streaming, "reasoning" when closed).
                  "p.innerHTML="
                    "'<summary class=\"flex w-full cursor-pointer "
                      "items-center justify-between p-3\" "
                      "style=\"list-style:none;outline:none;user-select:none;"
                      "color:#5b8dee\">"
                      "<span style=\"display:inline-flex;align-items:center;"
                        "gap:.5rem\">"
                        "<svg xmlns=\"http://www.w3.org/2000/svg\" "
                          "width=\"16\" height=\"16\" viewBox=\"0 0 24 24\" "
                          "fill=\"none\" stroke=\"currentColor\" "
                          "stroke-width=\"2\" stroke-linecap=\"round\" "
                          "stroke-linejoin=\"round\" "
                          "class=\"lucide-icon lucide lucide-brain h-4 w-4\">"
                          "<path d=\"M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z\"></path>"
                          "<path d=\"M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z\"></path>"
                          "<path d=\"M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4\"></path>"
                          "<path d=\"M17.599 6.5a3 3 0 0 0 .399-1.375\"></path>"
                          "<path d=\"M6.003 5.125A3 3 0 0 0 6.401 6.5\"></path>"
                          "<path d=\"M3.477 10.896a4 4 0 0 1 .585-.396\"></path>"
                          "<path d=\"M19.938 10.5a4 4 0 0 1 .585.396\"></path>"
                          "<path d=\"M6 18a4 4 0 0 1-1.967-.516\"></path>"
                          "<path d=\"M19.967 17.484A4 4 0 0 1 18 18\"></path>"
                        "</svg>"
                        "<span style=\"font-weight:600;font-size:.72rem;"
                          "letter-spacing:.02em\">Thinking</span>"
                        "<span class=\"sumlabel\" style=\"font-weight:600;"
                          "font-size:.72rem;opacity:.75\">reasoning…</span>"
                      "</span>"
                    "</summary>'"
                    "+'<div class=\"t\" style=\"margin:0;"
                      "padding:0 .75rem .6rem .75rem;"
                      "white-space:pre-wrap;max-height:18em;"
                      "overflow-y:auto\"></div>';"
                  "msg.insertBefore(p,msg.firstChild);"
                  "THINK.set(msg,p);"
                  "return p;"
                "};"
                // Find the bundle's native reasoning collapsible inside an
                // assistant message.  Bundle uses Radix-style triggers with
                // data-slot="collapsible-trigger"; multiple may exist if the
                // model alternates phases — pick the LAST one (most recent).
                "const findReasoningTrigger=(msg)=>{"
                  "if(!msg)return null;"
                  "const all=msg.querySelectorAll("
                    "'[data-slot=\"collapsible-trigger\"]');"
                  "return all.length?all[all.length-1]:null;"
                "};"
                "const isTriggerOpen=(tr)=>{"
                  "if(!tr)return false;"
                  "return tr.getAttribute('data-state')==='open'"
                    "||tr.getAttribute('aria-expanded')==='true';"
                "};"
                "const setReasoningOpen=(want)=>{"
                  "const msg=findLastAssistantMsg();"
                  "if(!msg)return false;"
                  "const tr=findReasoningTrigger(msg);"
                  "if(!tr)return false;"
                  "if(isTriggerOpen(tr)!==want){"
                    // Click toggles — the bundle collapsible exposes no
                    // imperative open() so this is the only handle.
                    "tr.click();"
                  "}"
                  "return true;"
                "};"
                // appendThinking is fired per reasoning_content delta.  The
                // bundle paints the text itself; our job is just to keep
                // the panel open while the model is mid-think.  Retry until
                // the bundle has rendered the trigger (first delta may
                // arrive before mount).
                "function appendThinking(text){"
                  "if(window.__easyaiCustomThink)return;"
                  "if(!setReasoningOpen(true)){"
                    "let tries=0;"
                    "const id=setInterval(()=>{"
                      "if(setReasoningOpen(true)||++tries>20)clearInterval(id);"
                    "},50);"
                  "}"
                "};"
                // closeThinking is fired on first content delta after a
                // reasoning phase AND on stream finish.  Collapse the
                // bundle panel; if the model resumes thinking later, the
                // next appendThinking re-opens it.
                "function closeThinking(){"
                  "if(window.__easyaiCustomThink)return;"
                  "setReasoningOpen(false);"
                "};"
                "async function monitorSSE(stream){"
                  "const set=window.__easyaiSetStatus||(()=>{});"
                  // Chip shows "processing" the instant the request is sent
                  // (the bundle's "Processing…" shimmer is hidden via CSS);
                  // prompt_progress upgrades it to "thinking N%", the first
                  // token switches it to "answering".
                  "set('processing');"
                  // Make the processing-info bar visible + working the
                  // instant the request is sent — don't wait for the first
                  // answer. Repaint via the global push hook (a few
                  // animation frames cover the panel mounting just after).
                  "if(window.__easyaiPushTimings){"
                    "window.__easyaiPushTimings(null);"
                    "requestAnimationFrame(()=>window.__easyaiPushTimings(null));"
                    "setTimeout(()=>window.__easyaiPushTimings(null),60);"
                    "setTimeout(()=>window.__easyaiPushTimings(null),250);"
                  "}"
                  "const reader=stream.getReader();"
                  "const dec=new TextDecoder();"
                  "let buf='',inThink=false,inToolCallTag=false,startMs=performance.now();"
                  "let lastTimings=null;"
                  // Live metrics: count emitted chunks (close enough to
                  // tokens for UX) and clock the elapsed time so the chip
                  // and the bar can show "234 tok · 4.2s · 55 t/s" while
                  // generation is still in flight.  Updated on every
                  // delta below; rendered through liveTick().
                  "let liveTok=0,liveStart=0;"
                  // INSTANT generation speed (not the cumulative average):
                  // tokens emitted in the last sampling window / that
                  // window's duration.  Recomputed on the 200ms tick;
                  // liveExtra() returns the latest sample so the frequent
                  // per-delta status updates reuse it instead of each
                  // recomputing a lagging running average.
                  "let prevTok=0,prevMs=0,instTps=0;"
                  "const liveExtra=()=>{"
                    "const elapsed=Math.max(1,performance.now()-liveStart);"
                    "return{"
                      "tokens:liveTok,"
                      "elapsedMs:elapsed,"
                      "tps:instTps,"
                      "live:true,"
                    "};"
                  "};"
                  "let lastState='processing';"
                  "const liveTick=setInterval(()=>{"
                    "const now=performance.now();"
                    "const dt=now-prevMs;"
                    "if(prevMs>0&&dt>0)instTps=(liveTok-prevTok)/(dt/1000);"
                    "prevMs=now;prevTok=liveTok;"
                    "if(liveTok>0&&lastState!=='complete'&&lastState!=='error')"
                      "set(lastState,liveExtra());"
                  "},200);"
                  "const setLive=(s,e)=>{lastState=s;set(s,e);};"
                  "try{while(true){"
                    "const{value,done}=await reader.read();"
                    "if(done)break;"
                    "buf+=dec.decode(value,{stream:true});"
                    "while(true){"
                      "const idx=buf.indexOf('\\n\\n');"
                      "if(idx<0)break;"
                      "const ev=buf.slice(0,idx);buf=buf.slice(idx+2);"
                      "let evtType='message';const dataLines=[];"
                      "for(let line of ev.split('\\n')){"
                        "if(line.endsWith('\\r'))line=line.slice(0,-1);"
                        "if(line.startsWith('event:'))evtType=line.slice(6).trim();"
                        "else if(line.startsWith('data:'))dataLines.push(line.slice(5).replace(/^ /,''));"
                      "}"
                      "const data=dataLines.join('\\n');"
                      "if(!data||data==='[DONE]')continue;"
                      "if(evtType==='easyai.tool_call'){"
                        "try{const j=JSON.parse(data);setLive('fetching',j.name||'tool');}"
                        "catch(e){setLive('fetching');}"
                        "continue;"
                      "}"
                      "if(evtType==='easyai.tool_result'){"
                        "setLive(inThink?'thinking':'answering',liveExtra());"
                        "try{"
                          "const j=JSON.parse(data);"
                          "if(j.display&&window.__easyaiToolDisplay){"
                            "window.__easyaiToolDisplay(j.display,j.name,j.is_error);"
                          "}"
                        "}catch(e){}"
                        "continue;"
                      "}"
                      // easyai.prompt_progress — per-batch prompt-ingestion
                      // progress (server emits pct = processed/total).  Show
                      // it as "thinking N%" on the chip during prompt eval,
                      // before the first token is sampled.
                      "if(evtType==='easyai.prompt_progress'){"
                        "try{const j=JSON.parse(data);"
                          "const pct=(typeof j.pct==='number')?j.pct:"
                            "(j.total?Math.round(100*j.processed/j.total):0);"
                          "setLive('processing',{thinkPct:pct});"
                        "}catch(e){setLive('processing');}"
                        "continue;"
                      "}"
                      // easyai.prompt_eval — server-side llama-server-style
                      // 'prompt eval time' report fired right after the
                      // prompt-eval llama_decode loop completes and BEFORE
                      // the first token is sampled.  Drives the chip into
                      // a distinct 'processing' state so the user sees the
                      // moment ingestion finished, with live n_tokens /
                      // prompt_ms / t/s metrics.  The matching dim line
                      // also arrives via a reasoning_content delta so it
                      // shows in the Thinking panel for posterity.
                      "if(evtType==='easyai.prompt_eval'){"
                        "try{"
                          "const j=JSON.parse(data);"
                          "const tps=(j.tokens_per_second||0).toFixed(1);"
                          "const ms=Math.round(j.prompt_ms||0);"
                          "setLive('processing',j.n_tokens+'tok·'+ms+'ms·'+tps+'t/s');"
                        "}catch(e){setLive('processing');}"
                        "continue;"
                      "}"
                      "try{"
                        "const j=JSON.parse(data);"
                        "if(j.timings){lastTimings=j.timings;"
                        "if(window.__easyaiPushTimings)window.__easyaiPushTimings(j.timings);}"
                        "const ch=j.choices&&j.choices[0];"
                        "if(ch&&ch.delta){"
                          // Any reasoning or content delta = a new chunk.
                          // Counting CHUNKS (not characters) is closer to
                          // token count for UX purposes — the model emits
                          // ~one chunk per token in the streaming path.
                          "if(liveStart===0)liveStart=performance.now();"
                          // -- THINKING PANEL --------------------------------
                          "if(typeof ch.delta.reasoning_content==='string'){"
                            "liveTok++;"
                            "appendThinking(ch.delta.reasoning_content);"
                            "setLive('thinking',liveExtra());"
                          "}"
                          // -- VISIBLE CONTENT -------------------------------
                          "if(typeof ch.delta.content==='string'){"
                            "const c=ch.delta.content;"
                            "liveTok++;"
                            "if(c.length>0)closeThinking();"
                            "if(!inThink&&/<think(?:ing)?>/i.test(c)){inThink=true;setLive('thinking',liveExtra());}"
                            "else if(inThink&&/<\\/think(?:ing)?>/i.test(c)){inThink=false;setLive('answering',liveExtra());}"
                            "else if(!inThink)setLive('answering',liveExtra());"
                          "}"
                          // Push our own synthetic timings so the bar's
                          // 'last' field tracks live tok/s mid-stream.
                          "if(window.__easyaiPushTimings){"
                            "const now=performance.now();"
                            "if(liveStart>0)window.__easyaiPushTimings({"
                              "predicted_n:liveTok,"
                              "predicted_ms:now-liveStart,"
                              "inst_tps:instTps,"
                              "live:true,"
                            "});"
                          "}"
                        "}"
                        "if(ch&&ch.finish_reason){"
                          "clearInterval(liveTick);"
                          "closeThinking();"
                          "if(window.__easyaiCollapseReasoning)window.__easyaiCollapseReasoning();"
                          "const t=lastTimings;"
                          "let msg='';"
                          "if(t&&t.predicted_n&&t.predicted_ms){"
                            "const tps=(t.predicted_n/(t.predicted_ms/1000)).toFixed(1);"
                            "msg=(t.predicted_ms/1000).toFixed(1)+'s·'+t.predicted_n+'tok·'+tps+'t/s';"
                          "}"
                          "setLive('complete',msg);"
                          // Server-side incomplete-turn signal — single
                          // boolean coming through on `timings.incomplete`
                          // when the model produced no tool_call AND only
                          // a tiny amount of visible content (typically
                          // an announcement).  Append an amber notice
                          // into the assistant message body so the user
                          // sees what happened instead of a silent stall.
                          // Both this webui and libeasyai-cli read the
                          // SAME flag, so behaviour is consistent across
                          // surfaces.
                          "if(t&&t.incomplete){"
                            "const all=document.querySelectorAll("
                              "'[aria-label=\"Assistant message with actions\"]');"
                            "const last=all.length?all[all.length-1]:null;"
                            "if(last&&!last.querySelector('.__easyai-empty')){"
                              "const ph=document.createElement('div');"
                              "ph.className='__easyai-empty';"
                              "ph.style.cssText="
                                "'margin:.5rem 0;padding:.45rem .65rem;"
                                "border-left:2px solid #d29922;"
                                "background:rgba(210,153,34,.08);"
                                "border-radius:4px;"
                                "font-size:.78rem;color:#d29922;"
                                "font-family:ui-monospace,SFMono-Regular,Menlo,monospace;';"
                              "ph.textContent='(incomplete response \\u2014 "
                                "the model produced no tool_call and only "
                                "a tiny visible reply.  Common causes: it "
                                "announced a tool but never emitted it, "
                                "tool-error chain (rate-limit), over-"
                                "prescriptive system prompt, model gave up.  "
                                "Try rephrasing more specifically, or check "
                                "journalctl -u easyai-server for the matching "
                                "[easyai-server] WARN incomplete response line.)';"
                              "last.appendChild(ph);"
                            "}"
                          "}"
                        "}"
                      "}catch(e){}"
                    "}"
                  "}}catch(e){clearInterval(liveTick);setLive('error');}"
                "}"
              "})();</script>";

            // ----- live metrics + tone chip + per-message status ------------
            //   Metrics    — painted directly inside the bundle's existing
            //                `.chat-processing-info-detail` element via
            //                renderOverview() — no custom host of our own.
            //                Live-updates ctx / token count / elapsed / t/s
            //                while the model is streaming, then freezes on
            //                finish_reason.  A MutationObserver re-injects
            //                whenever Svelte re-renders the anchor.
            //   Tone chip  — separate Shadow DOM host, mounted as a sibling
            //                of the bundle's model-name badge inside the
            //                prompt form, so layout follows hydration.
            //   Per-msg    — for each assistant message, we append a small
            //   status       live status indicator inline next to the
            //                copy/edit/fork/delete actions; chip text is
            //                updated by window.__easyaiSetStatus.
            inj <<
              "<script>(()=>{"
                "console.log('[easyai-inject] block5 metrics + tone-badge + chip');"

                // Theme-aware SVG icons.  The bundle ships some icons with
                // a hardcoded dark fill/stroke (e.g. fill=\"#0d1117\") that
                // only reads on light backgrounds — invisible in dark mode.
                // We inject a CSS rule that forces SVGs inside buttons,
                // headings, and any element whose fill/stroke is a known
                // dark hex value to use `currentColor` instead.  This makes
                // the icon track the active foreground (text-foreground via
                // CSS variable) so it flips automatically with the theme.
                //
                // Applied EAGERLY at script start (before DOMContentLoaded)
                // so the empty-state landing page (just the form, no chat
                // yet) also benefits.
                "if(!document.getElementById('__easyaiSvgThemeStyle')){"
                  "const st=document.createElement('style');"
                  "st.id='__easyaiSvgThemeStyle';"
                  "st.textContent="
                    // Narrow rule: only icons that hardcode a near-black
                    // fill / stroke get re-pointed at currentColor.  The
                    // broader rules we tried earlier (anything with an
                    // explicit non-none fill, plus paths with neither fill
                    // nor stroke) flattened sidebar icons that have
                    // intentional multi-color fills (e.g. the New Chat
                    // bubble with a light interior).  Targeting the
                    // specific dark hex values that read invisibly on the
                    // dark theme avoids the collateral damage while still
                    // rescuing legacy icons with hardcoded #000.  The
                    // favicon ships its own brand colors via media query,
                    // so it doesn't need this rule.
                    "'[fill=\"#0d1117\"],[fill=\"#000\"],[fill=\"black\"],"
                    "[fill=\"#000000\"],[fill=\"#15191f\"],[fill=\"#1a1f29\"]"
                    "{fill:currentColor!important}"
                    "[stroke=\"#0d1117\"],[stroke=\"#000\"],[stroke=\"black\"],"
                    "[stroke=\"#000000\"],[stroke=\"#15191f\"],[stroke=\"#1a1f29\"]"
                    "{stroke:currentColor!important}';"
                  "(document.head||document.documentElement).appendChild(st);"
                "}"

                // Hide the floating top-right Settings gear button.  The
                // bundle's ChatScreenHeader is a `position:fixed` header
                // whose sole content is a round Settings-icon button
                // wired to chatSettingsDialog.open().  Server operators
                // who want the model to be the only surface (no in-page
                // sampling tweaks, no theme switching from the chat tab)
                // need it gone — this hides the whole header so the
                // gear doesn't even register a click target.  Settings
                // are still reachable from the bundle's sidebar menu if
                // an operator un-hides this rule.
                "if(!document.getElementById('__easyaiHideSettingsStyle')){"
                  "const st=document.createElement('style');"
                  "st.id='__easyaiHideSettingsStyle';"
                  "st.textContent="
                    "'header.fixed.top-0.right-0.left-0.z-50.justify-end"
                      "{display:none!important}';"
                  "(document.head||document.documentElement).appendChild(st);"
                "}"

                // Lock the bundle's reasoning / collapsible panel to ~15
                // lines when open.  The bundle's CollapsibleContentBlock
                // body uses --max-message-height (24rem to 80dvh), which
                // means a long chain-of-thought scrolls the whole chat
                // out of view.  We cap the inner scroll at ~15 lines and
                // let the panel scroll internally — the message body stays
                // anchored and the user can scrub through reasoning
                // without losing the answer below.
                //
                // 18em ≈ 15 lines for the bundle's font-mono.text-xs.
                // leading-relaxed (text-xs=.75rem * 1.625 = 1.22rem/line,
                // 15 * 1.22 ≈ 18.3rem; 18em is plenty close and matches
                // the panel's existing font-size scale).  Scoped to
                // assistant messages so we don't accidentally clamp other
                // collapsibles (e.g. the system-message preview).
                "if(!document.getElementById('__easyaiThinkLockStyle')){"
                  "const st=document.createElement('style');"
                  "st.id='__easyaiThinkLockStyle';"
                  "st.textContent="
                    "'[aria-label=\"Assistant message with actions\"] "
                      "[data-slot=\"collapsible-content\"]{"
                      "max-height:18em!important;"
                      "overflow-y:auto!important}'"
                    // Same lock for our own custom thinking panel body
                    // (still present as a fallback when the bundle's
                    // collapsible isn't mounted yet) — ~15 lines.
                    "+'.__easyai-thinking>div.t{"
                      "max-height:18em!important;"
                      "overflow-y:auto!important}';"
                  "(document.head||document.documentElement).appendChild(st);"
                "}"

                // Metrics moved out of a custom pill — we now paint them
                // directly into the bundle's own `.chat-processing-info-detail`
                // element (see renderOverview() below).  That element is
                // already correctly anchored by the SvelteKit layout, so the
                // pill / its Shadow DOM host / SHARED_STYLE were removed.

                // === TONE + TOOLS — cloned from the bundle's pill button =
                //
                // Instead of building bespoke shadow-DOM badges with copied
                // palettes, we clone the bundle's existing pill button
                // (cloneNode(false) — shallow, attrs+classes only) and inject
                // our own innerHTML + click handler.  Result: pixel-identical
                // to the bundle's pill, with zero PILL_CLASS strings to
                // maintain, zero theme-mode palette copying, and zero shadow
                // DOM.  If the bundle ever rethemes the pill, our clones
                // follow automatically because Tailwind class semantics
                // come straight from :root CSS variables.
                //
                // Caveats:
                //   * the clones are detached from Svelte (no reactivity) —
                //     fine, we attach our own click handlers;
                //   * the bundle's reconciler may rip the clones out of its
                //     managed row on re-renders — handled by the idempotent
                //     reposition() below + a MutationObserver on body
                //     childList (no subtree, to avoid feedback loops).
                "const PILL_SEL="
                  "'button[class*=\"bg-muted-foreground\"]"
                  "[class*=\"rounded-sm\"][class*=\"px-1.5\"]';"
                "const TONE_ID='__easyaiToneHost';"
                "const TOOLS_ID='__easyaiToolsHost';"
                "const EFFORT_ID='__easyaiEffortHost';"
                "const MIC_ID='__easyaiMicHost';"
                // Server-side default effort, baked at render time so the
                // chip can say what 'auto' resolves to without a round-trip.
                "const EFFORT_DEFAULT='" << (ctx->default_reasoning_effort.empty()
                                              ? std::string("auto")
                                              : ctx->default_reasoning_effort) << "';"
                "const EFFORT_LEVELS="
                  "['auto','minimal','low','medium','high','xhigh','max'];"
                // 'default' first (cycle starts on the operator's preset);
                // 'wild' last (exploratory escape hatch — keep it out of
                // the way during normal cycling).
                "const TONE_ORDER="
                  "['default','deterministic','precise','balanced','creative','wild'];"
                "let toneBtn=null,toolsBtn=null,toolsPop=null,effortBtn=null,micBtn=null;"
                // findPill MUST skip our own clones — `cloneNode(false)`
                // copies the pill's class string, so toneBtn and toolsBtn
                // also match PILL_SEL.  Without this guard, querySelector
                // would return whichever clone happens to be first in DOM
                // order, and reposition() would treat it as the anchor on
                // the next tick — causing tone+tools to swap positions on
                // every reposition (visible as a continuous flicker).
                "const findPill=()=>{"
                  "const all=document.querySelectorAll(PILL_SEL);"
                  "for(const p of all){"
                    "if(p.id===TONE_ID||p.id===TOOLS_ID||p.id===EFFORT_ID||p.id===MIC_ID)continue;"
                    "return p;"
                  "}"
                  "return null;"
                "};"
                "const setToneLabel=(b)=>{"
                  "const lbl=b.querySelector('[data-tone-current]');"
                  "if(lbl)lbl.textContent=window.__easyaiTone||'default';"
                "};"

                "const buildToneFromPill=(pill)=>{"
                  "if(toneBtn)return toneBtn;"
                  // Shallow clone — outer <button> with the pill's exact
                  // classes / attrs, but no children.  We provide our own.
                  "const b=pill.cloneNode(false);"
                  "b.id=TONE_ID;"
                  "b.type='button';"
                  "b.removeAttribute('disabled');"
                  "b.removeAttribute('aria-disabled');"
                  "b.removeAttribute('data-svelte-h');"
                  "b.setAttribute('aria-label','tone');"
                  "b.innerHTML="
                    "'<svg width=\"14\" height=\"14\" viewBox=\"0 0 24 24\" "
                      "fill=\"none\" stroke=\"currentColor\" stroke-width=\"2\" "
                      "stroke-linecap=\"round\" stroke-linejoin=\"round\" "
                      "style=\"opacity:.75;flex-shrink:0\">"
                      "<line x1=\"4\" y1=\"7\" x2=\"20\" y2=\"7\"/>"
                      "<line x1=\"4\" y1=\"17\" x2=\"20\" y2=\"17\"/>"
                      "<circle cx=\"10\" cy=\"7\" r=\"2.4\" fill=\"currentColor\"/>"
                      "<circle cx=\"15\" cy=\"17\" r=\"2.4\" fill=\"currentColor\"/>"
                    "</svg>"
                    "<span data-tone-current "
                      "style=\"font-variant-numeric:tabular-nums\">balanced</span>';"
                  "setToneLabel(b);"
                  "b.addEventListener('click',(e)=>{"
                    "e.preventDefault();e.stopPropagation();"
                    "const cur=window.__easyaiTone||'default';"
                    "const i=TONE_ORDER.indexOf(cur);"
                    "const next=TONE_ORDER[(i+1)%TONE_ORDER.length];"
                    "window.__easyaiTone=next;"
                    "try{localStorage.setItem('easyai-tone',next);}catch(_){}"
                    "setToneLabel(b);"
                  "});"
                  "toneBtn=b;"
                  "return b;"
                "};"

                "const buildToolsFromPill=(pill)=>{"
                  "if(toolsBtn)return toolsBtn;"
                  "const b=pill.cloneNode(false);"
                  "b.id=TOOLS_ID;"
                  "b.type='button';"
                  "b.removeAttribute('disabled');"
                  "b.removeAttribute('aria-disabled');"
                  "b.removeAttribute('data-svelte-h');"
                  "b.setAttribute('aria-label','available tools');"
                  "b.setAttribute('aria-haspopup','dialog');"
                  "b.innerHTML="
                    "'<svg width=\"14\" height=\"14\" viewBox=\"0 0 24 24\" "
                      "fill=\"none\" stroke=\"currentColor\" stroke-width=\"2\" "
                      "stroke-linecap=\"round\" stroke-linejoin=\"round\" "
                      "style=\"opacity:.75;flex-shrink:0\">"
                      "<path d=\"M14.7 6.3a3.5 3.5 0 0 1 4.6 4.6l-2.8-2.8-1.8 1.8 2.8 2.8a3.5 3.5 0 0 1-4.6-4.6\"/>"
                      "<path d=\"M5 19l8.5-8.5\"/>"
                    "</svg>"
                    "<span>tools</span>"
                    "<span data-count "
                      "style=\"opacity:.7;font-variant-numeric:tabular-nums\"></span>';"

                  // Popover at document.body — escapes ancestor backdrop-
                  // filter containing block, same as before.
                  "let pop=document.getElementById('__easyaiToolsPop');"
                  "if(pop)pop.remove();"
                  "pop=document.createElement('div');"
                  "pop.id='__easyaiToolsPop';"
                  "pop.setAttribute('role','dialog');"
                  "pop.setAttribute('aria-label','available tools');"
                  "pop.style.cssText="
                    "'position:fixed;display:none;pointer-events:auto;"
                    "min-width:14rem;max-width:22rem;"
                    "background:#0f1318;border:1px solid #2a313b;"
                    "border-radius:.5rem;padding:.45rem .5rem;"
                    "box-shadow:0 6px 24px rgba(0,0,0,.5);"
                    "color:#c9d1d9;font-size:.72rem;"
                    "font-family:-apple-system,system-ui,sans-serif;"
                    "max-height:60vh;overflow-y:auto;"
                    "z-index:2147483646;';"

                  "if(!document.getElementById('__easyaiToolsPopStyle')){"
                    "const ps=document.createElement('style');"
                    "ps.id='__easyaiToolsPopStyle';"
                    "ps.textContent="
                      "'#__easyaiToolsPop .row{padding:.32rem .35rem;"
                        "border-radius:.3rem;cursor:default;display:flex;"
                        "flex-direction:column;gap:.15rem;line-height:1.35}"
                      "#__easyaiToolsPop .row+.row{border-top:1px solid #1f242b}"
                      "#__easyaiToolsPop .row:hover{background:rgba(91,141,238,.08)}"
                      "#__easyaiToolsPop .name{font-family:ui-monospace,"
                        "SFMono-Regular,Menlo,monospace;font-size:.72rem;"
                        "color:#5b8dee;font-weight:600}"
                      "#__easyaiToolsPop .desc{color:#8b949e;font-size:.68rem;"
                        "white-space:pre-wrap;line-height:1.4}"
                      "#__easyaiToolsPop .empty{color:#8b949e;padding:.4rem .35rem}';"
                    "(document.head||document.documentElement).appendChild(ps);"
                  "}"

                  "const ensurePopAttached=()=>{"
                    "if(!pop.isConnected&&document.body)"
                      "document.body.appendChild(pop);"
                  "};"
                  "ensurePopAttached();"
                  "if(!pop.isConnected){"
                    "document.addEventListener('DOMContentLoaded',"
                      "ensurePopAttached,{once:true});"
                  "}"

                  "const cnt=b.querySelector('[data-count]');"
                  "const renderList=(tools)=>{"
                    "if(!tools||!tools.length){"
                      "pop.innerHTML='<div class=\"empty\">no tools registered</div>';"
                      "cnt.textContent='0';return;"
                    "}"
                    "cnt.textContent=String(tools.length);"
                    "let html='';"
                    "for(const t of tools){"
                      "const name=(t.name||'').replace(/[<>&]/g,c=>"
                        "c==='<'?'&lt;':c==='>'?'&gt;':'&amp;');"
                      "const desc=(t.description||'').replace(/[<>&]/g,c=>"
                        "c==='<'?'&lt;':c==='>'?'&gt;':'&amp;');"
                      "html+='<div class=\"row\" title=\"'+desc+'\">'+"
                        "'<span class=\"name\">'+name+'</span>'+"
                        "'<span class=\"desc\">'+desc+'</span></div>';"
                    "}"
                    "pop.innerHTML=html;"
                  "};"
                  "renderList([]);"
                  "fetch('/v1/tools').then(r=>r.json()).then(j=>{"
                    "renderList((j&&j.data)||[]);"
                  "}).catch(()=>{renderList([]);});"

                  "const placePop=()=>{"
                    "const r=b.getBoundingClientRect();"
                    "const vw=window.innerWidth;"
                    "pop.style.left=Math.min(vw-16,Math.max(8,r.left))+'px';"
                    "pop.style.bottom=(window.innerHeight-r.top+6)+'px';"
                  "};"

                  "b.addEventListener('click',(e)=>{"
                    "e.preventDefault();e.stopPropagation();"
                    "ensurePopAttached();"
                    "const willOpen=pop.style.display!=='block';"
                    "if(willOpen){placePop();pop.style.display='block';}"
                    "else{pop.style.display='none';}"
                  "});"

                  "window.addEventListener('resize',()=>{"
                    "if(pop.style.display==='block')placePop();"
                  "});"
                  "window.addEventListener('scroll',()=>{"
                    "if(pop.style.display==='block')placePop();"
                  "},true);"
                  "document.addEventListener('click',(e)=>{"
                    "if(!toolsBtn)return;"
                    "if(toolsBtn.contains(e.target))return;"
                    "if(pop.contains(e.target))return;"
                    "pop.style.display='none';"
                  "});"

                  "toolsBtn=b;toolsPop=pop;"
                  "return b;"
                "};"

                // Effort chip: sits right AFTER the model-name pill. Click
                // opens a popover listing the reasoning-effort levels; the
                // choice persists in localStorage ('easyai-effort') and
                // block4 injects it as `reasoning_effort` on every request.
                // 'auto' omits the field (server default, shown in the
                // popover so the user knows what they get).
                "const effortLabel=()=>{"
                  "const v=window.__easyaiEffort||'auto';"
                  "return v==='auto'?'effort '+EFFORT_DEFAULT:'effort '+v;"
                "};"
                "const buildEffortFromPill=(pill)=>{"
                  "if(effortBtn)return effortBtn;"
                  "const b=pill.cloneNode(false);"
                  "b.id=EFFORT_ID;"
                  "b.type='button';"
                  "b.removeAttribute('disabled');"
                  "b.removeAttribute('aria-disabled');"
                  "b.removeAttribute('data-svelte-h');"
                  "b.setAttribute('aria-label','reasoning effort');"
                  "b.setAttribute('aria-haspopup','listbox');"
                  "b.innerHTML="
                    "'<svg width=\"14\" height=\"14\" viewBox=\"0 0 24 24\" "
                      "fill=\"none\" stroke=\"currentColor\" stroke-width=\"2\" "
                      "stroke-linecap=\"round\" stroke-linejoin=\"round\" "
                      "style=\"opacity:.75;flex-shrink:0\">"
                      "<path d=\"M12 3a6 6 0 0 0-4 10.5V17h8v-3.5A6 6 0 0 0 12 3z\"/>"
                      "<path d=\"M9 21h6\"/>"
                    "</svg>"
                    "<span data-effort-current "
                      "style=\"font-variant-numeric:tabular-nums\"></span>';"
                  "const lbl=b.querySelector('[data-effort-current]');"
                  "const setLbl=()=>{lbl.textContent=effortLabel();};"
                  "setLbl();"

                  "let pop=document.getElementById('__easyaiEffortPop');"
                  "if(pop)pop.remove();"
                  "pop=document.createElement('div');"
                  "pop.id='__easyaiEffortPop';"
                  "pop.setAttribute('role','listbox');"
                  "pop.setAttribute('aria-label','reasoning effort');"
                  "pop.style.cssText="
                    "'position:fixed;display:none;pointer-events:auto;"
                    "min-width:11rem;"
                    "background:#0f1318;border:1px solid #2a313b;"
                    "border-radius:.5rem;padding:.3rem;"
                    "box-shadow:0 6px 24px rgba(0,0,0,.5);"
                    "color:#c9d1d9;font-size:.72rem;"
                    "font-family:-apple-system,system-ui,sans-serif;"
                    "z-index:2147483646;';"
                  "if(!document.getElementById('__easyaiEffortPopStyle')){"
                    "const ps=document.createElement('style');"
                    "ps.id='__easyaiEffortPopStyle';"
                    "ps.textContent="
                      "'#__easyaiEffortPop .opt{display:flex;align-items:center;"
                        "justify-content:space-between;gap:.8rem;"
                        "padding:.32rem .5rem;border-radius:.3rem;cursor:pointer}"
                      "#__easyaiEffortPop .opt:hover{background:rgba(91,141,238,.12)}"
                      "#__easyaiEffortPop .opt.on{background:rgba(91,141,238,.22);"
                        "color:#fff}"
                      "#__easyaiEffortPop .hint{color:#8b949e;font-size:.65rem}"
                      "#__easyaiEffortPop .head{color:#8b949e;font-size:.62rem;"
                        "padding:.15rem .5rem .3rem;text-transform:uppercase;"
                        "letter-spacing:.04em}';"
                    "(document.head||document.documentElement).appendChild(ps);"
                  "}"
                  "const renderOpts=()=>{"
                    "const cur=window.__easyaiEffort||'auto';"
                    "let html='<div class=\"head\">reasoning effort</div>';"
                    "for(const l of EFFORT_LEVELS){"
                      "const hint=l==='auto'?'server: '+EFFORT_DEFAULT:"
                        "l==='max'?'deepest the model accepts':'';"
                      "html+='<div class=\"opt'+(l===cur?' on':'')+'\" data-l=\"'+l+'\">'+"
                        "'<span>'+l+'</span><span class=\"hint\">'+hint+'</span></div>';"
                    "}"
                    "pop.innerHTML=html;"
                  "};"
                  "renderOpts();"
                  "pop.addEventListener('click',(e)=>{"
                    "const o=e.target.closest('.opt');"
                    "if(!o)return;"
                    "e.preventDefault();e.stopPropagation();"
                    "window.__easyaiEffort=o.dataset.l;"
                    "try{localStorage.setItem('easyai-effort',o.dataset.l);}catch(_){}"
                    "setLbl();renderOpts();"
                    "pop.style.display='none';"
                  "});"

                  "const ensurePopAttached=()=>{"
                    "if(!pop.isConnected&&document.body)"
                      "document.body.appendChild(pop);"
                  "};"
                  "ensurePopAttached();"
                  "if(!pop.isConnected){"
                    "document.addEventListener('DOMContentLoaded',"
                      "ensurePopAttached,{once:true});"
                  "}"
                  "const placePop=()=>{"
                    "const r=b.getBoundingClientRect();"
                    "const vw=window.innerWidth;"
                    "pop.style.left=Math.min(vw-16,Math.max(8,r.left))+'px';"
                    "pop.style.bottom=(window.innerHeight-r.top+6)+'px';"
                  "};"
                  "b.addEventListener('click',(e)=>{"
                    "e.preventDefault();e.stopPropagation();"
                    "ensurePopAttached();"
                    "const willOpen=pop.style.display!=='block';"
                    "if(willOpen){renderOpts();placePop();pop.style.display='block';}"
                    "else{pop.style.display='none';}"
                  "});"
                  "window.addEventListener('resize',()=>{"
                    "if(pop.style.display==='block')placePop();"
                  "});"
                  "window.addEventListener('scroll',()=>{"
                    "if(pop.style.display==='block')placePop();"
                  "},true);"
                  "document.addEventListener('click',(e)=>{"
                    "if(b.contains(e.target))return;"
                    "if(pop.contains(e.target))return;"
                    "pop.style.display='none';"
                  "});"
                  "effortBtn=b;"
                  "return b;"
                "};"

                // Mic chip: right AFTER the effort chip. Click = record,
                // click = stop → kEasyaiVoiceJs converts and POSTs → text
                // lands in the textarea (never auto-sent). Greyed while
                // /health.stt_loaded is false (pollModel sets the flag) or
                // the page is not a secure context (http:// on a LAN host).
                "const MIC_SVG="
                  "'<svg width=\"14\" height=\"14\" viewBox=\"0 0 24 24\" "
                    "fill=\"none\" stroke=\"currentColor\" stroke-width=\"2\" "
                    "stroke-linecap=\"round\" stroke-linejoin=\"round\" "
                    "style=\"opacity:.75;flex-shrink:0\">"
                    "<rect x=\"9\" y=\"3\" width=\"6\" height=\"11\" rx=\"3\"/>"
                    "<path d=\"M5 11a7 7 0 0 0 14 0\"/><path d=\"M12 18v3\"/>"
                  "</svg>';"
                "const buildMicFromPill=(pill)=>{"
                  "if(micBtn)return micBtn;"
                  "const b=pill.cloneNode(false);"
                  "b.id=MIC_ID;"
                  "b.type='button';"
                  "b.removeAttribute('disabled');"
                  "b.removeAttribute('aria-disabled');"
                  "b.removeAttribute('data-svelte-h');"
                  "b.setAttribute('aria-label','voice input');"
                  "b.innerHTML=MIC_SVG+'<span data-mic-current>voice</span>';"
                  "const lbl=b.querySelector('[data-mic-current]');"
                  "const V=window.__easyaiVoice;"
                  "const refresh=()=>{"
                    "if(V&&V.recording())return;"
                    "const ok=!!window.__easyaiSttLoaded&&V&&V.available();"
                    "b.style.opacity=ok?'':'.45';"
                    "b.style.cursor=ok?'pointer':'not-allowed';"
                    "b.title=!window.__easyaiSttLoaded?'No voice model \u2014 open /models \u2192 Local models \u2192 Voice transcription':"
                      "(V&&!V.available()?V.why():'Voice input: click to record, click again to stop');"
                  "};"
                  "refresh();"
                  "setInterval(refresh,1000);"
                  "b.addEventListener('click',(e)=>{"
                    "e.preventDefault();e.stopPropagation();"
                    "if(!V)return;"
                    "if(!V.available()){alert(V.why()||'microphone unavailable');return;}"
                    "if(!window.__easyaiSttLoaded&&!V.recording()){alert('No voice model loaded \u2014 open /models \u2192 Local models \u2192 Voice transcription');return;}"
                    "V.toggle((s)=>{"
                      "if(s.state==='recording'){b.style.color='#f87171';lbl.textContent='\u25cf '+(s.seconds||0)+'s';return;}"
                      "if(s.state==='transcribing'){b.style.color='';lbl.textContent='\u2026';return;}"
                      "b.style.color='';lbl.textContent='voice';"
                      "if(s.state==='done'){"
                        "const ta=document.querySelector('textarea');"
                        "V.insertIntoTextarea(ta,s.text);"
                      "}"
                      "if(s.state==='error')alert('voice: '+s.error);"
                    "});"
                  "});"
                  "micBtn=b;"
                  "return b;"
                "};"

                // Reposition: walk UP from the pill until we hit a
                // horizontal flex container (display:flex, flex-direction
                // anything but column).  The pill itself often lives in
                // a vertical-flex column on the right side of the prompt
                // form — its immediate parent stacks children top-down,
                // which is exactly what just put tone+tools above the pill
                // last time.  By walking up to the enclosing horizontal
                // row and inserting tone+tools as siblings of the column
                // (the "pillBranch"), we get true left-to-right placement:
                //
                //     [ ...left content ][ tone ][ tools ][ pill-col ][ effort ][ send ]
                //
                // Fast-path early-return keeps the MutationObserver from
                // feeding itself.
                "const findHorizontalRow=(pill)=>{"
                  "let p=pill.parentElement;"
                  "while(p&&p!==document.body){"
                    "const cs=getComputedStyle(p);"
                    "if(cs.display==='flex'"
                       "&&cs.flexDirection!=='column'"
                       "&&cs.flexDirection!=='column-reverse'){"
                      "return p;"
                    "}"
                    "p=p.parentElement;"
                  "}"
                  "return null;"
                "};"
                "const reposition=()=>{"
                  "const pill=findPill();"
                  "if(!pill)return;"
                  "if(!toneBtn)buildToneFromPill(pill);"
                  "if(!toolsBtn)buildToolsFromPill(pill);"
                  "if(!effortBtn)buildEffortFromPill(pill);"
                  "if(!micBtn)buildMicFromPill(pill);"
                  "if(!toneBtn||!toolsBtn||!effortBtn||!micBtn)return;"
                  "const row=findHorizontalRow(pill);"
                  "if(!row)return;"
                  // The pill may be nested several levels deep inside a
                  // flex-column.  Find the direct child of `row` that
                  // contains the pill — that's where tone+tools must land
                  // as siblings, ahead of it.
                  "let pillBranch=pill;"
                  "while(pillBranch&&pillBranch.parentElement!==row){"
                    "pillBranch=pillBranch.parentElement;"
                  "}"
                  "if(!pillBranch)return;"
                  "if(toneBtn.parentElement===row&&"
                     "toolsBtn.parentElement===row&&"
                     "effortBtn.parentElement===row&&"
                     "micBtn.parentElement===row&&"
                     "toneBtn.nextSibling===toolsBtn&&"
                     "toolsBtn.nextSibling===pillBranch&&"
                     "pillBranch.nextSibling===effortBtn&&"
                     "effortBtn.nextSibling===micBtn){"
                    "return;"
                  "}"
                  "row.insertBefore(toneBtn,pillBranch);"
                  "row.insertBefore(toolsBtn,pillBranch);"
                  "row.insertBefore(effortBtn,pillBranch.nextSibling);"
                  "row.insertBefore(micBtn,effortBtn.nextSibling);"
                "};"

                "if(document.documentElement){reposition();}"
                "document.addEventListener('DOMContentLoaded',()=>{"
                  "reposition();"
                  // Lightweight observer — body's direct children only,
                  // no subtree, so streaming-text mutations don't trigger
                  // us.  Combined with the fast-path return above, CPU is
                  // negligible.
                  "if(window.MutationObserver){"
                    "const mo=new MutationObserver(reposition);"
                    "mo.observe(document.body,{childList:true});"
                  "}"
                "});"
                "window.addEventListener('resize',reposition);"
                // Safety-net interval: covers cases the observer misses
                // (e.g. attribute-only changes that swap row identity).
                "setInterval(()=>{"
                  "reposition();"
                  // Re-paint metrics: the bundle re-mounts
                  // .chat-processing-info-detail on stream lifecycle.
                  "renderOverview();"
                  // Complete ```svg blocks become inline figures
                  // (kEasyaiVisualJs); processed blocks are skipped.
                  "if(window.__easyaiRenderFigures){"
                    "try{window.__easyaiRenderFigures(document);}catch(e){}"
                  "}"
                "},250);"

                // --- per-message inline status chip -----------------------
                // For every <... aria-label='Assistant message with actions'>
                // we attach a small status indicator inside the action row
                // (next to copy/edit/fork/delete).  The chip is updated by
                // window.__easyaiSetStatus(state, extra) called from the
                // SSE monitor below.  Bundle re-renders are handled by the
                // MutationObserver re-attaching when the chip is missing.
                "const CHIP_MARK='__eaiChip';"
                "const STATE_DOT={"
                  "thinking:'#b97df3',answering:'#1f6feb',"
                  "fetching:'#4fb0ff',error:'#f85149',"
                  "complete:'#3fb950',idle:'#5b626a',"
                  // 'processing' = prompt-eval phase (llama-server's
                  // "prompt eval time").  Amber so it visually stands
                  // apart from blue answering / purple thinking.
                  "processing:'#d29922',"
                  // 'answered' = past assistant message, no live SSE; the
                  // chip renders an EMPTY circle (transparent fill +
                  // subtle border) so it visually distinguishes "this is
                  // history" from "this is the current turn".
                  "answered:'transparent'"
                "};"
                "const findActionRow=(msg)=>{"
                  // The action toolbar is the parent whose DIRECT children
                  // are buttons (>=2). Walk depth-first and pick the
                  // deepest match so we don't accidentally land on the
                  // whole message wrapper (which has lots of descendant
                  // buttons via code-block 'copy code' etc.).
                  "let best=null,bestDepth=-1;"
                  "const walk=(el,d)=>{"
                    "let direct=0;"
                    "for(const c of el.children){"
                      "if(c.tagName==='BUTTON'||c.getAttribute&&c.getAttribute('role')==='button')direct++;"
                    "}"
                    "if(direct>=2&&d>bestDepth){best=el;bestDepth=d;}"
                    "for(const c of el.children)walk(c,d+1);"
                  "};"
                  "walk(msg,0);"
                  "return best;"
                "};"
                // Inject a stylesheet ONCE for the pulsing dot keyframes.
                // Using a single global rule beats inlining @keyframes per
                // chip and lets us toggle the animation just by adding /
                // removing the .pulse class on the dot.
                "if(!document.getElementById('__easyaiChipStyles')){"
                  "const st=document.createElement('style');"
                  "st.id='__easyaiChipStyles';"
                  "st.textContent="
                    "'@keyframes __easyaiPulse{"
                      "0%,100%{opacity:1}"
                      "50%{opacity:.25}"
                    "}"
                    ".__easyaiDot.pulse{"
                      "animation:__easyaiPulse 1.05s ease-in-out infinite}"
                    // Shimmer: a bright highlight sweeping LEFT→RIGHT across
                    // the label text.  Applied to the per-message chip in
                    // every ACTIVE response state (processing / thinking /
                    // answering / fetching) so the status word visibly
                    // shimmers from gray to bright while the model is busy.
                    // The base stays the chip's muted gray (currentColor) and
                    // a white band sweeps over it — we paint the moving
                    // gradient onto the text via background-clip:text so the
                    // dot color and surrounding chrome stay intact.  No
                    // color:transparent here: currentColor must resolve to the
                    // muted-foreground gray so the text reads gray↔bright
                    // rather than vanishing between sweeps.
                    "@keyframes __easyaiShimmer{"
                      "0%{background-position:-150% 0}"
                      "100%{background-position:250% 0}"
                    "}"
                    ".__easyaiShim{"
                      "background:linear-gradient(90deg,"
                        "currentColor 0%,currentColor 35%,"
                        "#ffffff 50%,"
                        "currentColor 65%,currentColor 100%);"
                      "background-size:200% 100%;"
                      "-webkit-background-clip:text;background-clip:text;"
                      "-webkit-text-fill-color:transparent;"
                      "animation:__easyaiShimmer 1.6s linear infinite}';"
                  "document.head&&document.head.appendChild(st);"
                "}"
                // Build a chip element matching the response-metrics text
                // style (Output / t/s).  No background, no border, no pill
                // wrapper — just inline text with a small status dot, using
                // the bundle's Tailwind utilities so it tracks the active
                // light/dark theme automatically:
                //
                //   * `text-xs`              — same size as ctx/last/Output
                //   * `text-muted-foreground` — labels (matches Output's tone)
                //   * `inline-flex items-center gap-1.5` — layout
                //
                // The dot color is state-specific (set inline by setStatus);
                // base text color comes from text-muted-foreground so the
                // label dims naturally on both themes.  No applyBarPalette
                // anymore — CSS variables do the theme work for us.
                "const buildChip=(initialState)=>{"
                  "const chip=document.createElement('span');"
                  "chip.className="
                    "'text-xs inline-flex items-center gap-1.5 text-muted-foreground';"
                  "chip.style.marginLeft='.5rem';"
                  "chip.style.flexShrink='0';"
                  "chip.style.whiteSpace='nowrap';"
                  "const isAnswered=initialState==='answered';"
                  // Past assistant messages render as an empty circle (1px
                  // currentColor ring, transparent fill).  Active turns
                  // render as a solid dot in the appropriate state color.
                  "const dotStyle=isAnswered"
                    "?'width:.5rem;height:.5rem;border-radius:50%;'+"
                      "'background:transparent;border:1px solid currentColor;'+"
                      "'flex-shrink:0;box-sizing:border-box;opacity:.6'"
                    ":'width:.48rem;height:.48rem;border-radius:50%;'+"
                      "'background:#5b8dee;flex-shrink:0';"
                  "const initialLabel=isAnswered?'answered':'starting…';"
                  "chip.innerHTML="
                    "'<span class=\"d __easyaiDot\" style=\"'+dotStyle+'\"></span>"
                    "<span class=\"l\">'+initialLabel+'</span>';"
                  "return chip;"
                "};"
                // No-op kept as a stub for backwards-compatibility with the
                // attach/update sites — the chip's palette is now handled
                // by Tailwind's text-muted-foreground / text-foreground
                // utilities, which read CSS variables that switch with
                // the active theme.  Removing the calls entirely would
                // also work; keeping the stub lets the surrounding code
                // stay structurally identical.
                "const applyBarPalette=(_chip)=>{};"
                // attachChip(msg): place the chip in the best available
                // anchor.  During streaming the bundle has NOT yet rendered
                // the copy/edit/fork/delete row, so findActionRow returns
                // null — in that case overlay the chip on the assistant
                // bubble using position:absolute (top-right, anchored to
                // msg whose position becomes relative).  That guarantees
                // visibility regardless of the bubble's internal layout.
                // Once a real action row appears, we migrate the chip
                // into it inline and drop the absolute positioning.
                "const attachChip=(msg)=>{"
                  "let chip=msg[CHIP_MARK];"
                  "const row=findActionRow(msg);"
                  "if(chip&&document.contains(chip)){"
                    "if(row&&chip.dataset.fallback==='1'&&!row.contains(chip)){"
                      "chip.style.position='static';"
                      "chip.style.top='';chip.style.right='';"
                      "chip.style.margin='0 0 0 .5rem';"
                      "row.appendChild(chip);"
                      "delete chip.dataset.fallback;"
                    "}"
                    "applyBarPalette(chip);"
                    "return;"
                  "}"
                  // The bundle renders the action toolbar (copy/edit/etc)
                  // ONLY after a message finishes streaming.  When we see
                  // a row at chip-creation time the message is already
                  // past — render the chip in the passive 'answered'
                  // state (empty circle + 'answered' label) so it doesn't
                  // misleadingly say 'starting…'.  Active streams keep
                  // the original 'starting…' default until the SSE handler
                  // updates it.
                  "chip=buildChip(row?'answered':null);"
                  "if(row){"
                    "chip.style.margin='0 0 0 .5rem';"
                    "row.appendChild(chip);"
                  "}else{"
                    "chip.dataset.fallback='1';"
                    // Anchor the bubble for absolute positioning if it
                    // doesn't already have a positioning context.
                    "const cs=getComputedStyle(msg);"
                    "if(cs.position==='static')msg.style.position='relative';"
                    "chip.style.position='absolute';"
                    "chip.style.top='.4rem';"
                    "chip.style.right='.6rem';"
                    "chip.style.margin='0';"
                    "chip.style.zIndex='10';"
                    "msg.appendChild(chip);"
                  "}"
                  "msg[CHIP_MARK]=chip;"
                  "applyBarPalette(chip);"
                "};"
                // Inline tool-log entries are emitted by the server as
                // markdown italics ("\n*🔧 web*\n") so they end up
                // as <em> nodes inside the assistant's content body.  We
                // render them at the same size as the per-message chip
                // (.5rem mono, dim) — they're status traces, not prose.
                "if(!document.getElementById('__easyaiToolLogStyle')){"
                  "const ts=document.createElement('style');"
                  "ts.id='__easyaiToolLogStyle';"
                  "ts.textContent="
                    "'.__ea-tlog{font-size:.5rem;opacity:.65;"
                      "font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
                      "font-style:normal;font-weight:400;letter-spacing:0}"
                    ".__ea-tlog-p{margin:.15rem 0;line-height:1.2;"
                      "font-size:.5rem;opacity:.7}';"
                  "(document.head||document.documentElement).appendChild(ts);"
                "}"
                "const TLOG_RE=/^\\s*[\\u{1F527}\\u{274C}]\\s/u;"
                "const shrinkToolLogs=(root)=>{"
                  "if(!root||!root.querySelectorAll)return;"
                  "const ems=root.querySelectorAll('em:not(.__ea-tlog),"
                    "strong:not(.__ea-tlog)');"
                  "ems.forEach(el=>{"
                    "const t=el.textContent||'';"
                    "if(TLOG_RE.test(t)){"
                      "el.classList.add('__ea-tlog');"
                      "const p=el.closest('p,li,div');"
                      "if(p)p.classList.add('__ea-tlog-p');"
                    "}"
                  "});"
                "};"
                "const scanMessages=()=>{"
                  "const msgs=document.querySelectorAll("
                    "'[aria-label=\"Assistant message with actions\"]'"
                  ");"
                  "msgs.forEach(m=>{attachChip(m);shrinkToolLogs(m);});"
                  // Paint the processing-info bar the moment its panel
                  // mounts (request start) or whenever svelte wipes our
                  // span — only when our `.__easyai-ovr` is missing, so we
                  // don't rebuild it on every streamed-token DOM mutation.
                  "if(!document.querySelector('.chat-processing-info-content .__easyai-ovr'))"
                    "renderOverview();"
                "};"
                "const mo=new MutationObserver(scanMessages);"
                "if(document.body)mo.observe(document.body,{childList:true,subtree:true});"
                "document.addEventListener('DOMContentLoaded',()=>{"
                  "scanMessages();"
                  "mo.observe(document.body,{childList:true,subtree:true});"
                "});"

                // Public helper: drives the inline chip on the LATEST
                // assistant message (the one currently streaming or just
                // finished).  After completion the chip stays visible with
                // the stats text, so the user always sees per-response
                // performance numbers next to copy/edit/fork/delete.
                "window.__easyaiSetStatus=(state,extra)=>{"
                  "scanMessages();"
                  "const all=document.querySelectorAll("
                    "'[aria-label=\"Assistant message with actions\"]'"
                  ");"
                  "if(!all.length)return;"
                  "const last=all[all.length-1];"
                  "const chip=last[CHIP_MARK];"
                  "if(!chip)return;"
                  "if(state==='idle'){"
                    "chip.style.display='none';"
                    "return;"
                  "}"
                  "chip.style.display='inline-flex';"
                  "applyBarPalette(chip);"
                  "const dot=chip.querySelector('.d');"
                  "const lab=chip.querySelector('.l');"
                  // 'active' = a response is being produced (as opposed to a
                  // terminal complete/error or the answered/idle history
                  // states).  Drives BOTH the dot pulse and the label shimmer.
                  "const active=(state==='thinking'||state==='answering'||state==='fetching'||state==='processing');"
                  "if(dot){"
                    "dot.style.background=STATE_DOT[state]||STATE_DOT.idle;"
                    // Pulse while we're actively working; stop on
                    // terminal states so the user sees the difference at
                    // a glance.
                    "if(active)dot.classList.add('pulse');"
                    "else dot.classList.remove('pulse');"
                  "}"
                  "if(lab){"
                    // Status ONLY — the metrics (tokens · time · speed)
                    // now live in the always-visible processing-info bar,
                    // not the per-message chip.  The chip is just the
                    // waving dot + a status word, with a gray→bright
                    // reflection-sweep shimmer over the label for the whole
                    // time the response is being produced so the user sees
                    // the model is busy (mirrors what the bundle's original
                    // \"Processing…\" placeholder used to do).
                    "let txt=state;"
                    "if(state==='processing'){"
                      "if(extra&&typeof extra==='object'&&"
                               "typeof extra.thinkPct==='number'){"
                        // prompt-ingestion progress → "processing 37%"
                        "txt='processing '+extra.thinkPct+'%';"
                      "}else{txt='processing';}"
                    "}else if(state==='fetching'&&typeof extra==='string'&&extra){"
                      "txt='fetching·'+extra;"
                    "}"
                    "lab.textContent=txt;"
                    // Shimmer the status word for EVERY active response state
                    // (not just 'processing') — gray↔bright while busy.
                    "if(active)lab.classList.add('__easyaiShim');"
                    "else lab.classList.remove('__easyaiShim');"
                  "}"
                "};"

                // --- overview values painted inside the bundle's
                //     .chat-processing-info-detail element -------------------
                // Fetch n_ctx once at boot so we can render Context: X/Y%
                // even before the first reply.  Then monitorSSE feeds us
                // timings via __easyaiPushTimings, and we paint into the
                // .__easyai-ovr span we inject (and re-inject) inside the
                // bundle's processing-info element.  That element is already
                // anchored correctly by the SvelteKit layout, so we don't
                // own a custom pill anymore.
                "let lastTimings=null;"
                "let lastSessionUsed=0;"   // sticky cumulative ctx used
                "window.__easyaiNCtx=0;"
                "fetch('/props').then(r=>r.json()).then(j=>{"
                  "window.__easyaiNCtx="
                    "(j.default_generation_settings&&j.default_generation_settings.n_ctx)||0;"
                  "renderOverview();"
                "}).catch(()=>{});"
                // Soft + hard thresholds for the context-window guard.
                // Soft (>=85%): bar turns amber as a warning.
                // Hard (>=98%): bar turns red AND we disable the textarea
                //               + Send button so the user can't fire a
                //               request that would overflow.  The user
                //               clears the conversation (or shrinks ctx)
                //               via the bundle's own UI to reset.
                "const CTX_SOFT=0.85,CTX_HARD=0.98;"
                "const setInputLocked=(locked,reason)=>{"
                  "const ta=document.querySelector('textarea');"
                  "if(!ta)return;"
                  // While no model is loaded the lock belongs to the model
                  // poller below; the ctx-full logic's unlock ticks must not
                  // release it. Only an unlock with reason 'model' may.
                  "if(!locked&&window.__easyaiNoModel&&reason!=='model')return;"
                  "if(locked){"
                    "window.__easyaiCtxFull=true;"
                    "if(ta.dataset.easyaiLockedReason===reason)return;"
                    "ta.dataset.easyaiLockedReason=reason;"
                    "ta.dataset.easyaiPrevPlaceholder=ta.placeholder||'';"
                    "ta.dataset.easyaiPrevBorder=ta.style.border||'';"
                    "ta.dataset.easyaiPrevOpacity=ta.style.opacity||'';"
                    "ta.placeholder=reason;"
                    "ta.disabled=true;"
                    "ta.style.border='1px solid #f85149';"
                    "ta.style.opacity='.55';"
                    "const form=ta.closest('form');"
                    "if(form){"
                      "form.querySelectorAll('button').forEach(b=>{"
                        "if(b.type==='submit'||/send|enviar/i.test(b.getAttribute('aria-label')||''))"
                          "b.disabled=true;"
                      "});"
                    "}"
                  "}else if(ta.dataset.easyaiLockedReason){"
                    "window.__easyaiCtxFull=false;"
                    "ta.placeholder=ta.dataset.easyaiPrevPlaceholder||'';"
                    "ta.style.border=ta.dataset.easyaiPrevBorder||'';"
                    "ta.style.opacity=ta.dataset.easyaiPrevOpacity||'';"
                    "delete ta.dataset.easyaiLockedReason;"
                    "delete ta.dataset.easyaiPrevPlaceholder;"
                    "delete ta.dataset.easyaiPrevBorder;"
                    "delete ta.dataset.easyaiPrevOpacity;"
                    "ta.disabled=false;"
                    "const form=ta.closest('form');"
                    "if(form)form.querySelectorAll('button[disabled]').forEach(b=>{b.disabled=false;});"
                  "}"
                "};"
                // ---- no-model gate ----------------------------------------
                // /health.model_loaded is false while the server runs without
                // a model (start-up load failed, or no --model). Lock the
                // prompt with a pointer at /models and show a banner with a
                // link above the form; release both once a hot-swap lands.
                "const NO_MODEL_MSG='No model loaded \u2014 open /models to download, run or slink one';"
                "const BANNER_ID='__easyaiNoModelBanner';"
                "const showBanner=(on,detail)=>{"
                  "let b=document.getElementById(BANNER_ID);"
                  "if(!on){if(b)b.remove();return;}"
                  "const ta=document.querySelector('textarea');"
                  "const form=ta&&ta.closest('form');"
                  "if(!form||!form.parentElement)return;"
                  "if(!b){"
                    "b=document.createElement('div');"
                    "b.id=BANNER_ID;"
                    "b.style.cssText='margin:0 auto .5rem;max-width:48rem;padding:.5rem .75rem;"
                      "border:1px solid #f85149;border-radius:.5rem;background:rgba(248,81,73,.08);"
                      "color:#f85149;font-size:.8rem;line-height:1.4;';"
                  "}"
                  "b.innerHTML='<b>No model loaded.</b> <a href=\"/models\" style=\"color:#5b8dee;text-decoration:underline\">Open the model manager</a> to download, run or slink one.'"
                    "+(detail?'<div style=\"opacity:.8;margin-top:.2rem\">'+detail.replace(/[<>&]/g,c=>c==='<'?'&lt;':c==='>'?'&gt;':'&amp;')+'</div>':'');"
                  "if(b.nextSibling!==form)form.parentElement.insertBefore(b,form);"
                "};"
                "const pollModel=async()=>{"
                  "let j=null;"
                  "try{const r=await fetch('/health');j=await r.json();}catch(e){return;}"
                  "window.__easyaiSttLoaded=!!(j&&j.stt_loaded);"
                  "if(!j||j.model_loaded!==false){"
                    "if(window.__easyaiNoModel){"
                      "window.__easyaiNoModel=false;"
                      "setInputLocked(false,'model');"
                      "showBanner(false);"
                    "}"
                    "return;"
                  "}"
                  "window.__easyaiNoModel=true;"
                  "setInputLocked(true,NO_MODEL_MSG);"
                  "showBanner(true,j.load_error||'');"
                "};"
                "pollModel();"
                "setInterval(pollModel,3000);"
                // Observer tracks the bundle's `.chat-processing-info-detail`:
                // when Svelte re-renders or replaces it, our content gets
                // overwritten — the observer fires renderOverview again so we
                // re-inject.  An equality check prevents an infinite ping-pong
                // because re-setting the same innerHTML triggers the observer,
                // which then no-ops on the next call.
                "let __eaiOvrTarget=null,__eaiOvrObs=null;"
                "function __eaiBindOvr(t){"
                  "if(t===__eaiOvrTarget)return;"
                  "if(__eaiOvrObs){__eaiOvrObs.disconnect();__eaiOvrObs=null;}"
                  "__eaiOvrTarget=t;"
                  "if(!t)return;"
                  "__eaiOvrObs=new MutationObserver(()=>{renderOverview();});"
                  "__eaiOvrObs.observe(t,{childList:true,characterData:true,subtree:true});"
                "}"
                "function renderOverview(){"
                  "const t=lastTimings;"
                  // Cumulative session usage:
                  //   Prefer ctx_used (post-turn KV fill from the engine).
                  //   Fall back to cache_n + prompt_n + predicted_n only
                  //   if the server didn't send ctx_used (older build).
                  //   During live streaming, show lastSessionUsed PLUS
                  //   the live token count so the user sees the bar move
                  //   while generation runs — snaps to the real value
                  //   when the final timings arrive at finish_reason.
                  "let used=lastSessionUsed;"
                  "if(t&&typeof t.ctx_used==='number'&&t.ctx_used>0){"
                    "used=t.ctx_used;lastSessionUsed=used;"
                  "}else if(t&&!t.live){"
                    "const u=(t.cache_n||0)+(t.prompt_n||0)+(t.predicted_n||0);"
                    "if(u>used){used=u;lastSessionUsed=used;}"
                  "}else if(t&&t.live&&typeof t.predicted_n==='number'){"
                    // Live overlay: previous-session base + this turn's
                    // running token count.  Doesn't account for the new
                    // turn's prompt_n (we won't know that until finish),
                    // so we visually under-report by prompt_n during
                    // streaming.  Acceptable trade-off for live motion.
                    "used=lastSessionUsed+t.predicted_n;"
                  "}"
                  "const total=(t&&t.n_ctx)||window.__easyaiNCtx||0;"
                  "if(total&&!window.__easyaiNCtx)window.__easyaiNCtx=total;"
                  "const pct=total?used/total:0;"
                  "const ctxText=total?"
                    "(used.toLocaleString()+' / '+total.toLocaleString()+"
                      "' ('+Math.round(pct*100)+'%)'):"
                    "used.toLocaleString();"
                  // ctx threshold colors are inline-only when crossed —
                  // otherwise we leave the value uncolored so the bundle's
                  // text-foreground class (set on the wrapping span below)
                  // drives the color, which switches automatically with
                  // the light/dark theme.
                  "const ctxColor=pct>=CTX_HARD?'#f85149':"
                    "pct>=CTX_SOFT?'#d29922':'';"
                  // Lock input if we've crossed the hard threshold.
                  "if(total){"
                    "if(pct>=CTX_HARD){"
                      "setInputLocked(true,'context full ('+Math.round(pct*100)+"
                        "'%) — clear the chat to continue');"
                    "}else{"
                      "setInputLocked(false);"
                    "}"
                  "}"
                  "let lastText='—';"
                  "if(t&&t.predicted_n&&t.predicted_ms){"
                    // Live: INSTANT t/s (monitorSSE's 200ms sampler);
                    // final: overall predicted_n/predicted_ms throughput.
                    "const tps=(t.live&&typeof t.inst_tps==='number')"
                      "?t.inst_tps:(t.predicted_n/(t.predicted_ms/1000));"
                    "lastText=t.predicted_n+' tok · '+(t.predicted_ms/1000).toFixed(1)+"
                      "'s · '+tps.toFixed(1)+' t/s';"
                  "}"
                  // Inject directly inside the bundle's processing-info
                  // detail.  We render with Tailwind utility classes the
                  // bundle already ships:
                  //   * `text-xs`            — same size as Output / t/s
                  //   * `text-muted-foreground` — labels + separator
                  //                              (dimmed in both themes)
                  //   * `text-foreground`    — values (theme-aware fg)
                  // No font-family override: the bundle's sans stack
                  // inherits, matching the Output text exactly.
                  // Threshold colors (ctxColor) are applied inline only
                  // when crossed; otherwise the value uses text-foreground
                  // and tracks the active light/dark theme automatically.
                  // Paint into a persistent `.__easyai-ovr` span we own,
                  // inside the bundle's `.chat-processing-info-content`.
                  // `-content` exists as soon as the container mounts (when
                  // the request starts), unlike the bundle's `-detail`,
                  // which it only fills at finish — so the bar is populated
                  // from send, not just after the first answer completes.
                  "const content=document.querySelector('.chat-processing-info-content');"
                  "if(content!==__eaiOvrTarget)__eaiBindOvr(content);"
                  "if(!content)return;"
                  "let ovr=content.querySelector('.__easyai-ovr');"
                  "if(!ovr){"
                    "ovr=document.createElement('span');"
                    "ovr.className='__easyai-ovr';"
                    "content.appendChild(ovr);"
                  "}"
                  "const ctxValStyle=ctxColor?"
                    "' style=\"color:'+ctxColor+'\"':'';"
                  "const html="
                    "'<span class=\"text-xs inline-flex items-center gap-1.5\">'+"
                      "'<span class=\"text-muted-foreground\">ctx</span>'+"
                      "'<span class=\"text-foreground\"'+ctxValStyle+'>'+ctxText+'</span>'+"
                      "'<span class=\"text-muted-foreground opacity-60\">·</span>'+"
                      "'<span class=\"text-muted-foreground\">last</span>'+"
                      "'<span class=\"text-foreground\">'+lastText+'</span>'+"
                    "'</span>';"
                  "if(ovr.innerHTML!==html)ovr.innerHTML=html;"
                "};"
                "window.__easyaiPushTimings=(t)=>{"
                  "if(t)lastTimings=t;"
                  "renderOverview();"
                "};"

                // Reached the end of block5 — if you see this in the
                // console you know the metrics/tone/chip IIFE parsed and
                // executed completely.  No log == SyntaxError further up.
                "console.log('[easyai-inject] block5 OK — metrics/tone/chip live');"
              "})();</script>";

            // ----- CSS hiding for features we don't support ------------------
            // The Svelte build minifies class names but keeps human-readable
            // ARIA labels, data-testids, and a few stable kebab-case classnames
            // (e.g. "mcp-*", "model-card-*").  We hide aggressively by name
            // patterns; if upstream renames things we'll need to revisit.
            inj <<
              "<style>"
                // Processing-info bar: ALWAYS visible.  The bundle fades
                // it out (opacity:0 + translateY) unless its svelte
                // `.visible` class is present during processing; we host
                // the live generation metrics (tokens · time · instant
                // t/s) there now, so it must persist.  Target the stable
                // kebab class (no svelte hash) so a rebuilt bundle keeps
                // working.
                ".chat-processing-info-container{"
                "  opacity:1 !important;transform:none !important;}"
                // We paint our metrics into a `.__easyai-ovr` span we
                // inject into `-content`; hide the bundle's native detail
                // span so it doesn't show empty / duplicate beside ours.
                ".chat-processing-info-detail{display:none !important;}"
                // Kill the bundle's "Processing…/Initializing…" shimmer
                // placeholder (the .processing-container/.processing-text
                // pair that renders getProcessingMessage()).  Its job —
                // telling the user the model is working — now lives in the
                // per-message status chip ("processing" → "thinking N%" →
                // "answering").  Stable kebab class, no svelte hash.
                ".processing-container{display:none !important;}"
                // MCP — explicit user request.
                "[class*=\"mcp\" i],[class*=\"Mcp\"],"
                "[data-testid*=\"mcp\" i],"
                "a[href*=\"mcp\" i],button[aria-label*=\"mcp\" i],"
                // Model load/unload (we serve a single fixed model).
                "[data-testid*=\"model-load\" i],[data-testid*=\"model-unload\" i],"
                "[aria-label*=\"load model\" i],[aria-label*=\"unload model\" i],"
                "[aria-label*=\"manage models\" i],"
                // OAuth / login (we use --api-key Bearer auth).
                "[data-testid*=\"oauth\" i],[data-testid*=\"login\" i],"
                "[data-testid*=\"authorize\" i],[aria-label*=\"sign in\" i],"
                // Pyodide / Python interpreter.
                "[class*=\"pyodide\" i],[data-testid*=\"pyodide\" i],"
                "[class*=\"python\" i][role],[aria-label*=\"python\" i],"
                // Slot usage display (we have one slot).
                "[data-testid*=\"slot\" i]:not([data-testid*=\"slot-machine\"]),"
                "[aria-label*=\"slot usage\" i],"
                // Audio recording / microphone / camera.
                "[aria-label*=\"microphone\" i],[aria-label*=\"record audio\" i],"
                "[aria-label*=\"camera\" i],[data-testid*=\"audio-record\" i]"
                "{display:none !important;visibility:hidden !important;"
                " width:0 !important;height:0 !important;overflow:hidden !important;}"

                // Style thinking blocks: smaller, dimmer, monospace.  Catch
                // both the bundle's own thinking renderer (whichever class
                // it ends up minified to) and a literal &lt;think&gt; tag if
                // it ever survives sanitisation.
                " details[data-thinking],details.thinking,"
                " [data-testid*=\"thinking\" i],[class*=\"reasoning\" i],"
                " [class*=\"think-block\" i]{"
                "  font-size:.78rem !important;color:#8b949e !important;"
                "  font-family:ui-monospace,SFMono-Regular,Menlo,monospace !important;"
                "  border-left:2px solid #b97df3 !important;"
                "  padding-left:.6rem !important;margin:.4rem 0 !important;"
                "  opacity:.85;"
                " }"

                // Shrink the assistant message body to a comfortable read
                // size, closer to our chip / tone-badge font.  We target
                // the prose-style markdown wrapper inside the assistant
                // bubble while leaving the user message and code blocks
                // alone (code blocks have their own monospace size that
                // we don't want to mess with).
                " [aria-label=\"Assistant message with actions\"]{"
                "  font-size:.85rem !important;"
                "  line-height:1.55 !important;"
                " }"
                " [aria-label=\"Assistant message with actions\"] p,"
                " [aria-label=\"Assistant message with actions\"] li,"
                " [aria-label=\"Assistant message with actions\"] blockquote{"
                "  font-size:.85rem !important;line-height:1.55 !important;"
                " }"
                " [aria-label=\"Assistant message with actions\"] h1{"
                "  font-size:1.05rem !important;"
                " }"
                " [aria-label=\"Assistant message with actions\"] h2{"
                "  font-size:.98rem !important;"
                " }"
                " [aria-label=\"Assistant message with actions\"] h3,"
                " [aria-label=\"Assistant message with actions\"] h4{"
                "  font-size:.92rem !important;"
                " }"
                // Don't shrink code/pre — they have their own visual rules.
                " [aria-label=\"Assistant message with actions\"] code,"
                " [aria-label=\"Assistant message with actions\"] pre{"
                "  font-size:.78rem !important;"
                " }"
              "</style>";

            // Always point the browser at our /favicon route — that
            // route serves either --webui-icon (when the operator gave
            // one) or the embedded AI-brain.svg as the default.  We also
            // keep an observer running that re-asserts our link if the
            // Svelte app later mounts its own (Svelte often replaces
            // <head> children on hydration).
            inj << "<link id=\"__easyaiFavicon\" rel=\"icon\" href=\"/favicon\">";
            inj << "<script>(()=>{"
                << "console.log('[easyai-inject] block6 favicon-keeper');"
                << "const want='/favicon';"
                << "const ours=()=>document.getElementById('__easyaiFavicon');"
                << "const nuke=()=>{"
                  << "document.querySelectorAll('link[rel~=\"icon\"]').forEach(l=>{"
                    << "if(l.id!=='__easyaiFavicon')l.remove();"
                  << "});"
                  << "let our=ours();"
                  << "if(!our){"
                    << "our=document.createElement('link');"
                    << "our.id='__easyaiFavicon';"
                    << "our.rel='icon';"
                    << "our.href=want;"
                    << "document.head&&document.head.appendChild(our);"
                  << "}else if(our.getAttribute('href')!==want){"
                    << "our.setAttribute('href',want);"
                  << "}"
                << "};"
                << "nuke();"
                << "if(document.head){"
                  << "new MutationObserver(nuke).observe("
                    << "document.head,{childList:true,subtree:false,attributes:true,"
                    << "attributeFilter:['href','rel']});"
                << "}"
                << "document.addEventListener('DOMContentLoaded',()=>{"
                  << "nuke();"
                  << "if(document.head){"
                    << "new MutationObserver(nuke).observe("
                      << "document.head,{childList:true,subtree:false,attributes:true,"
                      << "attributeFilter:['href','rel']});"
                  << "}"
                << "});"
                << "})();</script>";

            // ----- block7: reasoning panel — flatten all internal
            //               scrolling so it grows with content -------
            // Previous attempt pinned the inner scroll to the bottom on
            // every mutation, but lost the race to the bundle's Svelte
            // reactive update — each reasoning_content delta replaces
            // the inner element, so a captured `scrollEl` reference is
            // stale by the time the pin fires.  User saw the inner
            // scrollbar parked partway up while content streamed below.
            //
            // New strategy: walk the entire reasoning-panel subtree and
            // force `overflow:visible` + `max-height:none` on every
            // descendant.  The panel grows to fit; the chat conversation
            // list (which already auto-scrolls to bottom on new content)
            // becomes the single scrollbar that always shows the latest
            // streamed line.  No inner pin, no race, one scrollbar.
            //
            // We re-flatten on every subtree mutation (childList +
            // attributes on style/class) so the bundle can't sneak the
            // overflow back in via a Svelte rerender that resets our
            // inline styles.  Scoped to reasoning panels only — by the
            // trigger sibling's text matching `^Reasoning` — so other
            // collapsibles (tools, citations, future panels) keep
            // their default behaviour.
            inj <<
              "<script>(()=>{"
                "console.log('[easyai-inject] block7 reasoning-flatten');"
                "const isReasoningPanel=(panel)=>{"
                  // Match by the trigger sibling/ancestor's text. Walk
                  // up a few levels because the trigger may live in a
                  // grand-parent wrapper depending on bundle layout.
                  "let p=panel;"
                  "for(let i=0;i<5&&p;i++){"
                    "const tr=p.querySelector"
                      "?p.querySelector('[data-slot=\"collapsible-trigger\"]')"
                      ":null;"
                    "const t=tr?(tr.innerText||tr.textContent||'').trim():'';"
                    "if(/^Reasoning/i.test(t))return true;"
                    "p=p.parentElement;"
                  "}"
                  "return false;"
                "};"
                "const flatten=(panel)=>{"
                  // Apply to the panel itself + every descendant.
                  // overflow visible: no internal scrollbars.
                  // max-height none: no height clamp; panel grows
                  // naturally with content.
                  "const all=[panel,...panel.querySelectorAll('*')];"
                  "for(const el of all){"
                    "const cs=getComputedStyle(el);"
                    "if(cs.overflowY==='auto'||cs.overflowY==='scroll'){"
                      "el.style.setProperty('overflow-y','visible','important');"
                    "}"
                    "if(cs.overflowX==='auto'||cs.overflowX==='scroll'){"
                      "el.style.setProperty('overflow-x','visible','important');"
                    "}"
                    "const mh=cs.maxHeight;"
                    "if(mh&&mh!=='none'&&mh!=='0px'){"
                      "el.style.setProperty('max-height','none','important');"
                    "}"
                  "}"
                "};"
                "const seen=new WeakSet();"
                "const handle=(panel)=>{"
                  "if(seen.has(panel))return;"
                  "if(!isReasoningPanel(panel))return;"
                  "seen.add(panel);"
                  "flatten(panel);"
                  // Re-flatten on every reactive update — the bundle
                  // may rerender inner blocks (per-token reasoning
                  // delta) and reset our inline styles to its hashed
                  // class CSS.  Watching style/class attributes too
                  // catches rerenders that just reattach classes.
                  "new MutationObserver(()=>flatten(panel)).observe(panel,{"
                    "childList:true,subtree:true,attributes:true,"
                    "attributeFilter:['style','class']"
                  "});"
                "};"
                "const sweep=()=>{"
                  "document.querySelectorAll("
                    "'[data-slot=\"collapsible-content\"]'"
                  ").forEach(handle);"
                "};"
                "document.addEventListener('DOMContentLoaded',()=>{"
                  "sweep();"
                  "new MutationObserver(sweep).observe(document.body,"
                    "{childList:true,subtree:true});"
                "});"
                "sweep();"
              "})();</script>"

            // ----- block8: tool display (diff + metrics) -----------------
            // Renders ToolResult.display (ANSI-formatted diff / metrics)
            // as styled HTML inside the reasoning panel. Converts ANSI
            // bg colors to CSS classes, appends to the last assistant
            // message's reasoning panel.
            "<script>(()=>{"
                "console.log('[easyai-inject] block8 tool-display');"
                "if(!document.getElementById('__easyaiToolDisplayCSS')){"
                  "const s=document.createElement('style');"
                  "s.id='__easyaiToolDisplayCSS';"
                  "s.textContent='"
                    ".__ea-td{font-family:ui-monospace,SFMono-Regular,"
                      "Menlo,monospace;font-size:.7rem;line-height:1.4;"
                      "margin:.2rem 0 .4rem 0;white-space:pre-wrap;"
                      "border-radius:4px;padding:.3rem .5rem}"
                    ".__ea-td-del{background:#3b1419;color:#fca5a5}"
                    ".__ea-td-add{background:#14302a;color:#86efac}"
                    ".__ea-td-ctx{opacity:.5}"
                    ".__ea-td-met{opacity:.55;font-size:.65rem}"
                  "';"
                  "(document.head||document.documentElement).appendChild(s);"
                "}"
                "window.__easyaiToolDisplay=(ansi,name,isErr)=>{"
                  "if(!ansi)return;"
                  "const lines=ansi.split('\\n');"
                  "let html='';"
                  "for(const raw of lines){"
                    "if(!raw&&!html)continue;"
                    "const clean=raw.replace(/\\x1b\\[[0-9;]*m/g,'');"
                    "if(!clean)continue;"
                    "const esc=(s)=>s.replace(/&/g,'&amp;')"
                      ".replace(/</g,'&lt;').replace(/>/g,'&gt;');"
                    "if(raw.indexOf('\\x1b[48;5;52m')>=0){"
                      "html+='<div class=__ea-td-del>'+esc(clean)+'</div>';"
                    "}else if(raw.indexOf('\\x1b[48;5;22m')>=0){"
                      "html+='<div class=__ea-td-add>'+esc(clean)+'</div>';"
                    "}else if(raw.indexOf('\\x1b[2m')>=0){"
                      "if(clean.indexOf('bytes')>=0||"
                          "clean.indexOf('lines')>=0||"
                          "clean.indexOf('showing')>=0){"
                        "html+='<div class=__ea-td-met>'+esc(clean)+'</div>';"
                      "}else{"
                        "html+='<div class=__ea-td-ctx>'+esc(clean)+'</div>';"
                      "}"
                    "}else{"
                      "html+='<div>'+esc(clean)+'</div>';"
                    "}"
                  "}"
                  "if(!html)return;"
                  "const el=document.createElement('div');"
                  "el.className='__ea-td';"
                  "el.innerHTML=html;"
                  // Append to the last reasoning panel's inner content.
                  "const panels=document.querySelectorAll("
                    "'[data-slot=\"collapsible-content\"]');"
                  "if(panels.length){"
                    "const last=panels[panels.length-1];"
                    "last.appendChild(el);"
                  "}"
                "};"
              "})();</script>";

            // ----- MODELS nav entry -----------------------------------
            // A discreet, brand-matched link to the /models dashboard,
            // appended to <body> and kept alive across Svelte re-renders by
            // a MutationObserver (the same idiom the blocks above use).
            inj <<
              "<style>"
                "#easyai-models-nav{position:fixed;top:10px;right:14px;z-index:9999;"
                  "display:inline-flex;align-items:center;gap:7px;padding:6px 12px;"
                  "font:500 13px/1 system-ui,-apple-system,'Segoe UI',sans-serif;"
                  "color:#e8e6e3;text-decoration:none;background:rgba(40,44,46,.86);"
                  "border:1px solid rgba(255,255,255,.10);border-radius:8px;"
                  "-webkit-backdrop-filter:blur(6px);backdrop-filter:blur(6px);"
                  "transition:background .15s,border-color .15s,color .15s}"
                "#easyai-models-nav:hover{background:rgba(255,130,54,.16);"
                  "border-color:rgba(255,130,54,.55);color:#fff}"
                "#easyai-models-nav .d{width:7px;height:7px;border-radius:50%;"
                  "background:#ff8236;flex:0 0 auto}"
              "</style>"
              "<script>(()=>{"
                "function add(){"
                  "if(document.getElementById('easyai-models-nav')||!document.body)return;"
                  "const a=document.createElement('a');a.id='easyai-models-nav';"
                  "a.href='/models';"
                  "a.title='MODELS \\u2014 fit, run & download models for your hardware';"
                  "a.innerHTML='<span class=\"d\"></span>MODELS';"
                  "document.body.appendChild(a);"
                "}"
                "if(document.body)add();"
                "document.addEventListener('DOMContentLoaded',add);"
                "new MutationObserver(add).observe(document.documentElement,"
                  "{childList:true,subtree:true});"
              "})();</script>";

            // Splice immediately after <head>.
            const std::string head_open = "<head>";
            size_t pos = html.find(head_open);
            if (pos != std::string::npos) {
                html.insert(pos + head_open.size(), inj.str());
            }
            ctx->webui_html = std::move(html);

            // ----- bundle.js text-substitute (real, not just CSS) ------
            // The Svelte bundle has hard-coded brand strings inside string
            // literals — DOM scrubbers can't catch the welcome <h1> or the
            // input placeholder.  Patch them now, once, into a buffer
            // we'll serve from /bundle.js.
            std::string js(reinterpret_cast<const char *>(bundle_js),
                            bundle_js_len);

            // Page-title surface (already pinned by document.title interceptor,
            // but we also clean these up so view-source / window.title is correct).
            js = str_replace_all(js, "llama.cpp - AI Chat Interface", title);
            js = str_replace_all(js,
                "Initializing connection to llama.cpp server...",
                "Initializing connection to " + title + " server…");
            js = str_replace_all(js, "} - llama.cpp", "} - " + title);

            // Sidebar / topbar brand markup.  We prepend an <img> pointing
            // at /favicon (which serves either the operator's --webui-icon
            // or the bundled AI-brain.svg) so the brand reads as
            // "<icon> EasyAi" instead of just text.  The styling keeps the
            // icon vertically aligned with the title text and sized to the
            // h1's line-height; brand h1 in the bundle is small (about 1rem),
            // so 1.575em (≈50% larger than the text) gives the logo clear
            // visual prominence.  No external image lookup, no CDN.
            const std::string brand_html =
                "><img src=\"/favicon\" alt=\"\" style=\"height:1.575em;"
                "width:1.575em;vertical-align:-.18em;margin-right:.35em;"
                "border-radius:4px;background:transparent;display:inline-block\">"
                + title + "</h1>";
            js = str_replace_all(js, ">llama.cpp</h1>", brand_html);

            // Input placeholder.
            if (!args.webui_placeholder.empty()) {
                js = str_replace_all(js, "Type a message...", args.webui_placeholder);
                js = str_replace_all(js, "Type a message",    args.webui_placeholder);
            }

            ctx->webui_bundle_js = std::move(js);
        } else
#endif
        {
            // Minimal inline webui — substitute the title placeholder we
            // baked into the kWebUI string.
            ctx->webui_html = str_replace_all(
                str_replace_all(
                    str_replace_all(kWebUI, "__EASYAI_TITLE__", html_escape(title)),
                    "__EASYAI_VISUAL_JS__", kEasyaiVisualJs),
                "__EASYAI_VOICE_JS__", kEasyaiVoiceJs);
        }

        if (!args.webui_icon.empty()) {
            ctx->webui_icon = read_binary_file(args.webui_icon);
            if (ctx->webui_icon.empty()) {
                std::fprintf(stderr,
                    "[easyai-server] WARN: failed to read --webui-icon '%s'\n",
                    args.webui_icon.c_str());
            } else {
                ctx->webui_icon_mime = mime_for_icon(args.webui_icon);
                std::fprintf(stderr,
                    "[easyai-server] webui icon loaded: %s (%zu bytes, %s)\n",
                    args.webui_icon.c_str(), ctx->webui_icon.size(),
                    ctx->webui_icon_mime.c_str());
            }
        }
    }

    if (args.parallel > 1) {
        std::fprintf(stderr,
            "[easyai-server] note: --parallel %d requested but the engine is "
            "single-context; requests are still serialised.\n", args.parallel);
    }

    // -------- configure & load engine ------------------------------------
    ctx->engine.model      (args.model_path)
               .context    (args.n_ctx)
               .gpu_layers (args.ngl)
               .system     (default_system)
               .verbose    (args.verbose);
    if (args.n_threads > 0)     ctx->engine.threads(args.n_threads);
    if (args.threads_batch > 0) ctx->engine.threads_batch(args.threads_batch);
    if (args.n_batch   > 0)  ctx->engine.batch  (args.n_batch);
    if (args.seed      > 0)  ctx->engine.seed   (args.seed);
    if (args.max_tokens >= 0) ctx->engine.max_tokens(args.max_tokens);
    if (args.repeat_penalty > 0) ctx->engine.repeat_penalty(args.repeat_penalty);
    if (args.presence_penalty > -2.0f) ctx->engine.presence_penalty(args.presence_penalty);
    if (args.frequency_penalty > -2.0f) ctx->engine.frequency_penalty(args.frequency_penalty);
    if (!args.cache_type_k.empty()) ctx->engine.cache_type_k(args.cache_type_k);
    if (!args.cache_type_v.empty()) ctx->engine.cache_type_v(args.cache_type_v);
    if (args.no_kv_offload)  ctx->engine.no_kv_offload(true);
    if (args.kv_unified)     ctx->engine.kv_unified(true);
    if (!args.spec_type.empty())         ctx->engine.spec_type(args.spec_type);
    if (args.spec_draft_n_max > 0)     ctx->engine.spec_draft_n_max(args.spec_draft_n_max);
    if (!args.spec_draft_model.empty()) ctx->engine.spec_draft_model(args.spec_draft_model);
    if (!args.chat_template_file.empty()) ctx->engine.chat_template_file(args.chat_template_file);
    if (!args.reasoning_format.empty()) {
        ctx->engine.reasoning_format(args.reasoning_format);
        // The setter catches the unknown-name throw from common_reasoning_
        // format_from_name and records last_error. Surface it here so a typo
        // like --reasoning-format deepseak aborts startup instead of
        // silently falling back to the default.
        if (!ctx->engine.last_error().empty()) {
            std::fprintf(stderr, "[easyai-server] %s\n"
                                 "                accepted values: none, auto, deepseek, deepseek-legacy\n",
                         ctx->engine.last_error().c_str());
            return 1;
        }
    }
    if (args.flash_attn)     ctx->engine.flash_attn(true);
    if (args.mlock)          ctx->engine.use_mlock(true);
    if (args.no_mmap)        ctx->engine.use_mmap(false);
    {
        // models larger than memory: auto|gpu|paged + GPU hot-expert cache
        const std::string before = ctx->engine.last_error();
        ctx->engine.memory_mode(args.memory_mode);
        if (ctx->engine.last_error() != before) {
            std::fprintf(stderr, "[easyai-server] %s\n", ctx->engine.last_error().c_str());
            return 1;
        }
        long long mb = -1;
        std::string ec = args.expert_cache;
        for (auto & ch : ec) ch = (char) std::tolower((unsigned char) ch);
        if (ec.empty() || ec == "auto") mb = -1;
        else if (ec == "off" || ec == "0" || ec == "none" || ec == "false") mb = 0;
        else {
            char * end = nullptr;
            mb = std::strtoll(ec.c_str(), &end, 10);
            if (!end || *end != '\0' || mb <= 0) {
                std::fprintf(stderr, "[easyai-server] expert_cache: '%s' is not auto, off or a size in MiB\n",
                             args.expert_cache.c_str());
                return 1;
            }
        }
        ctx->engine.expert_cache_mb(mb);
        ctx->engine.expert_prefetch(!args.no_expert_prefetch);
    }
    ctx->engine.prompt_reuse(!args.no_prompt_reuse);
    if (!args.numa.empty())       ctx->engine.numa(args.numa);
    if (!args.split_mode.empty()) ctx->engine.split_mode(args.split_mode);
    if (!args.rope_scaling.empty()) ctx->engine.rope_scaling(args.rope_scaling);
    if (args.rope_freq_scale != 0.0f) ctx->engine.rope_freq_scale(args.rope_freq_scale);
    if (args.yarn_orig_ctx > 0)   ctx->engine.yarn_orig_ctx(args.yarn_orig_ctx);
    if (!args.reasoning)     ctx->engine.enable_thinking(false);
    for (const auto & ov : args.kv_overrides) ctx->engine.add_kv_override(ov);
    for (const auto & t : ctx->default_tools) ctx->engine.add_tool(t);
    ctx->engine.set_sampling(ctx->def_temperature, ctx->def_top_p,
                             ctx->def_top_k, ctx->def_min_p);

    // A failed load is NOT fatal: the server comes up without a model so the
    // operator can open /models and download, run or slink one. Every
    // generation route answers 503 (require_model) until a hot-swap succeeds.
    const bool model_loaded = ctx->engine.load();
    if (!model_loaded) {
        ctx->load_error = ctx->engine.last_error();
        ctx->model_id   = "(no model)";
        std::fprintf(stderr,
            "[easyai-server] NO MODEL LOADED: %s\n"
            "                path: %s\n"
            "                chat is unavailable (503 model_not_loaded) until a model is loaded.\n"
            "                open %s://%s:%d/models to download, run or slink one.\n",
            ctx->load_error.c_str(),
            args.model_path.empty() ? "(none — pass --model or [SERVER] model)" : args.model_path.c_str(),
            args.tls_cert.empty() ? "http" : "https", args.host.c_str(), args.port);
    }

    // Voice transcription: same non-fatal posture as the chat model.
    ctx->tls           = !args.tls_cert.empty();
    ctx->stt_language  = args.stt_language.empty() ? std::string("auto") : args.stt_language;
    ctx->stt_model_arg = args.stt_model_path;
    if (args.stt_threads > 0) ctx->stt.threads(args.stt_threads);
    if (!args.stt_model_path.empty()) {
        if (!ctx->stt.load(args.stt_model_path)) {
            ctx->stt_error = ctx->stt.last_error();
            std::fprintf(stderr,
                "[easyai-server] NO STT MODEL: %s\n"
                "                path: %s\n"
                "                POST /v1/audio/transcriptions answers 503 (stt_not_loaded) until one is loaded from /models.\n",
                ctx->stt_error.c_str(), args.stt_model_path.c_str());
        } else {
            std::fprintf(stderr, "[easyai-server] stt: %s loaded (language=%s, threads=%s)\n",
                         stt_model_id(*ctx).c_str(), ctx->stt_language.c_str(),
                         args.stt_threads > 0 ? std::to_string(args.stt_threads).c_str() : "auto");
        }
    } else {
        std::fprintf(stderr, "[easyai-server] stt: no model (pass --stt-model or [STT] model; download one from /models)\n");
    }
    ctx->default_enable_thinking = args.reasoning;
    configure_tts(*ctx, args, /*log=*/ true);   // [TTS]: shared by POST /v1/audio/speech and the assistant

    // Engine::load() resolves symlinks on the model path (so the AI box's
    // /var/lib/easyai/models/ai.gguf → real-weight-file pattern surfaces
    // the actual filename downstream).  Re-derive ctx->model_id from the
    // post-resolution path so /v1/models, the webui badge, and the chat-
    // completion response all advertise the real model name instead of
    // the symlink stub.  Operator-provided --alias still wins.
    if (model_loaded && args.alias.empty()) {
        std::string p = ctx->engine.model_path();
        auto slash = p.find_last_of("/\\");
        if (slash != std::string::npos) p = p.substr(slash + 1);
        auto dot = p.find_last_of('.');
        if (dot != std::string::npos) p = p.substr(0, dot);
        if (!p.empty()) ctx->model_id = p;
    }

    const easyai::Engine::MemoryInfo banner_mem = ctx->engine.memory_info();
    if (model_loaded) std::fprintf(stderr,
        "[easyai-server] %s loaded\n"
        "                backend=%s  ctx=%d  tools=%zu  preset=%s%s\n"
        "                profile=%s\n"
        "                sampling: temp=%.2f  top_p=%.2f  top_k=%d  min_p=%.2f\n"
        "                penalties: repeat=%.2f  presence=%.2f  frequency=%.2f\n"
        "                rope: scaling=%s  freq_scale=%.2f  yarn_orig_ctx=%d\n"
        "                compute: ngl=%d  flash_attn=%s  mlock=%s  no_mmap=%s  split_mode=%s\n"
        "                memory: mode=%s  gpu_expert_cache=%s  expert_prefetch=%s\n"
        "                        %s\n"
        "                cache: type_k=%s  type_v=%s  no_kv_offload=%s\n"
        "                generation: max_tokens=%d  seed=%u\n"
        "                listening on %s://%s:%d  (webui at /)\n"
        "                inject_datetime=%s  cutoff=%s  verbose=%s\n"
        "                max_tool_hops=99999  retry_on_incomplete=ON\n"
        "                http_timeout=%ds (read/write)  http_retries=%d\n",
        ctx->model_id.c_str(), ctx->engine.backend_summary().c_str(),
        ctx->engine.n_ctx(), ctx->default_tools.size(),
        ctx->default_preset.name.c_str(),
        ctx->preset_authoritative() ? " (authoritative — overrides request sampling)" : "",
        args.matched_profile.empty() ? "(none)" : args.matched_profile.c_str(),
        ctx->def_temperature, ctx->def_top_p, ctx->def_top_k, ctx->def_min_p,
        args.repeat_penalty,
        args.presence_penalty > -2.0f ? args.presence_penalty : 0.0f,
        args.frequency_penalty > -2.0f ? args.frequency_penalty : 0.0f,
        args.rope_scaling.empty() ? "default" : args.rope_scaling.c_str(),
        args.rope_freq_scale, args.yarn_orig_ctx,
        args.ngl, args.flash_attn ? "ON" : "OFF",
        args.mlock ? "ON" : "OFF", args.no_mmap ? "ON" : "OFF",
        args.split_mode.empty() ? "default" : args.split_mode.c_str(),
        banner_mem.mode.c_str(),
        banner_mem.mode == "paged" ? fmt_gib(banner_mem.gpu_cache_bytes).c_str() : "-",
        banner_mem.prefetch ? "on" : "off",
        banner_mem.reason.c_str(),
        args.cache_type_k.empty() ? "default" : args.cache_type_k.c_str(),
        args.cache_type_v.empty() ? "default" : args.cache_type_v.c_str(),
        args.no_kv_offload ? "ON" : "OFF",
        args.max_tokens, args.seed,
        ctx->tls ? "https" : "http", args.host.c_str(), args.port,
        ctx->inject_datetime ? "ON" : "OFF",
        ctx->knowledge_cutoff.c_str(),
        args.verbose ? "ON" : "OFF",
        args.http_timeout > 0 ? args.http_timeout : 600,
        args.http_retries < 0 ? 0 : args.http_retries);
    if (args.verbose) {
        std::fprintf(stderr,
            "[easyai-server] VERBOSE: per-request POST line + per-hop "
            "generate_one/chat_continue dumps + thought-only retry trace + "
            "HTTP \xe2\x86\x92 arrival / \xe2\x86\x90 completion lines per "
            "request will appear in this stream. (The periodic METRICS line "
            "ships unconditionally — see --metrics-interval.)\n");
    }

    // -------- MODELS dashboard engine ------------------------------------
    // Native: searches HuggingFace live for GGUF models + scores them against
    // detected hardware, introspects local GGUF files, downloads weights, and
    // backs the in-process model hot-swap. The download dir defaults to the
    // directory the loaded model lives in (weights land beside the model in
    // use) unless --download-dir overrides.
    {
        std::string dl_dir = args.download_dir;
        if (dl_dir.empty()) {
            std::string mp = ctx->engine.model_path();
            if (mp.empty()) mp = args.model_path;
            auto slash = mp.find_last_of("/\\");
            dl_dir = (slash == std::string::npos) ? std::string(".")
                                                  : mp.substr(0, slash);
        }
        ctx->webui_password = args.webui_password;
        ctx->session_token  = gen_session_token();
        ctx->config_path    = args.config_path;
        ServerCtx * ctxp = ctx.get();
        ctx->models = std::make_unique<easyai::ModelsEngine>(
            dl_dir, &ini_config,
            [ctxp]() -> std::string { return ctxp->engine.model_path(); },
            args.catalog_size, args.data_dir,
            [&args]() -> std::string { return args.model_path; });
        std::fprintf(stderr,
            "[easyai-server] models: %s\n"
            "                download dir: %s\n"
            "                catalog: %d most-downloaded + %d most-recent GGUF repos, cached at %s/easyai_hf_catalog.json\n"
            "                         (refreshed from HuggingFace on request, once >1h old; search is live)\n"
            "                /models auth: %s\n",
            ctx->models->status_message().c_str(),
            dl_dir.c_str(),
            args.catalog_size, args.catalog_size, ctx->models->data_dir().c_str(),
            ctx->webui_password.empty() ? "OPEN (set webui_password to require login)"
                                        : "password required");
        // Serve the on-disk catalog cache (loaded in the ctor); only fetch from
        // HuggingFace if it is missing or already >1h stale.
        ctx->models->start_refresh(false);
    }

    // -------- http server -------------------------------------------------
    // Plain http by default; --tls-cert/--tls-key switch to httplib's
    // SSLServer (same routes). TLS exists for one reason: browsers expose
    // the microphone only on https or localhost, and the AI box is reached
    // as http://ai-pro.local on the LAN.
    std::unique_ptr<httplib::Server> svr_holder;
    if (!args.tls_cert.empty() || !args.tls_key.empty()) {
#if defined(CPPHTTPLIB_OPENSSL_SUPPORT)
        if (args.tls_cert.empty() || args.tls_key.empty()) {
            std::fprintf(stderr, "[easyai-server] --tls-cert and --tls-key must be given together\n");
            return 1;
        }
        auto ssl = std::make_unique<httplib::SSLServer>(args.tls_cert.c_str(), args.tls_key.c_str());
        if (!ssl->is_valid()) {
            std::fprintf(stderr, "[easyai-server] TLS: cannot load %s / %s (PEM certificate + private key)\n",
                         args.tls_cert.c_str(), args.tls_key.c_str());
            return 1;
        }
        svr_holder = std::move(ssl);
#else
        std::fprintf(stderr, "[easyai-server] TLS requested but this build has no OpenSSL\n");
        return 1;
#endif
    } else {
        svr_holder = std::make_unique<httplib::Server>();
    }
    httplib::Server & svr = *svr_holder;
    svr.set_payload_max_length(args.max_body);
    // Apply the configured HTTP timeout to BOTH directions.  Default is
    // 600 s (10 min) so long thinking turns don't trip a mid-stream cut
    // when the model goes quiet for minutes between visible tokens —
    // see ServerArgs::http_timeout.  Logged below in the startup
    // banner so an operator reading journalctl knows the value in
    // effect without grepping --verbose output.
    //
    // Idle-keep-alive timeout: pinned to AT LEAST 1 hour so the
    // TCP socket survives between agentic-session hops.  cpp-httplib's
    // 5 s default would kill the connection between any two POSTs
    // separated by a tool dispatch (web fetch, bash compile, fs grep)
    // — server-side TIME_WAIT pile-up that undoes the client-side
    // persistent-Client win from commit 841dd47.  Floor of 3600 s
    // applies even if http_timeout is set lower (e.g. an operator who
    // wants aggressive slow-loris hardening on the request payload
    // still gets generous idle re-use between requests).  When
    // http_timeout > 1 h (the installer default is 86400 s = 24 h),
    // the idle timeout follows it.
    {
        const int t = args.http_timeout > 0 ? args.http_timeout : 600;
        svr.set_read_timeout (t);
        svr.set_write_timeout(t);
        constexpr int kMinKeepAliveSec = 3600;   // 1 hour minimum
        const int ka = t > kMinKeepAliveSec ? t : kMinKeepAliveSec;
        svr.set_keep_alive_timeout(ka);
    }

    // CORS — permissive to be friendly with browser-based clients. Tighten if
    // exposing on a public network.
    svr.set_default_headers({
        {"Access-Control-Allow-Origin",  "*"},
        {"Access-Control-Allow-Headers", "Content-Type, Authorization"},
        {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
    });
    svr.Options(R"(.*)", [](const httplib::Request &, httplib::Response & res) {
        res.status = 204;
    });

    // Routes — every handler captures `ctx_ref` by reference.  Lifetime is
    // safe because main() does not return until svr.listen() exits.
    auto & ctx_ref = *ctx;

    // ---- verbose connection log -------------------------------------------
    // In --verbose mode, log a `→` line on request arrival and a `←` line on
    // completion.  The `←` line carries per-request stats (status, duration,
    // bytes) plus running totals so an operator tailing journalctl can see
    // load + per-request behaviour without enabling /metrics.  Streaming
    // responses (chat completions) write bytes through chunked transfer and
    // bypass res.body — those show `out=streamed` instead of a byte count.
    //
    // Per-request start time lives in a thread_local; each cpp-httplib
    // worker thread serves one request at a time, so this correlates the
    // pre-routing arrival with the post-response logger callback without
    // a per-socket map.
    if (args.verbose) {
        struct ReqTiming {
            std::chrono::steady_clock::time_point start;
        };
        static thread_local ReqTiming t_req{};

        svr.set_pre_routing_handler(
            [&ctx_ref](const httplib::Request & req, httplib::Response &) {
                t_req.start = std::chrono::steady_clock::now();
                ctx_ref.n_in_flight.fetch_add(1, std::memory_order_relaxed);
                ctx_ref.n_bytes_in.fetch_add(req.body.size(),
                                             std::memory_order_relaxed);
                std::fprintf(stderr,
                    "[easyai-server] → %s %s  from=%s:%d  body=%zuB  in_flight=%llu\n",
                    req.method.c_str(),
                    req.path.c_str(),
                    req.remote_addr.c_str(),
                    req.remote_port,
                    req.body.size(),
                    (unsigned long long) ctx_ref.n_in_flight.load(
                        std::memory_order_relaxed));
                std::fflush(stderr);
                return httplib::Server::HandlerResponse::Unhandled;
            });

        svr.set_logger(
            [&ctx_ref](const httplib::Request & req, const httplib::Response & res) {
                const auto dur_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t_req.start).count();
                const std::size_t out_bytes = res.body.size();
                ctx_ref.n_bytes_out.fetch_add(out_bytes, std::memory_order_relaxed);
                const auto in_flight_after = ctx_ref.n_in_flight.fetch_sub(
                    1, std::memory_order_relaxed) - 1;
                char out_buf[32];
                if (out_bytes == 0) {
                    std::snprintf(out_buf, sizeof(out_buf), "streamed");
                } else {
                    std::snprintf(out_buf, sizeof(out_buf), "%zuB", out_bytes);
                }
                std::fprintf(stderr,
                    "[easyai-server] ← %s %s  status=%d  dur=%lldms  out=%s  "
                    "totals: req=%llu err=%llu tools=%llu in_flight=%llu  "
                    "bytes: in=%lluB out=%lluB\n",
                    req.method.c_str(),
                    req.path.c_str(),
                    res.status,
                    (long long) dur_ms,
                    out_buf,
                    (unsigned long long) ctx_ref.n_requests.load(std::memory_order_relaxed),
                    (unsigned long long) ctx_ref.n_errors.load(std::memory_order_relaxed),
                    (unsigned long long) ctx_ref.n_tool_calls.load(std::memory_order_relaxed),
                    (unsigned long long) in_flight_after,
                    (unsigned long long) ctx_ref.n_bytes_in.load(std::memory_order_relaxed),
                    (unsigned long long) ctx_ref.n_bytes_out.load(std::memory_order_relaxed));
                std::fflush(stderr);
            });
    }

    // ---- periodic metrics ticker (always on) ----------------------------
    // Wakes every args.metrics_interval seconds and emits one METRICS line
    // covering CPU/GPU/mem/load/iowait/net.  Joined cleanly via
    // g_metrics_stop + g_metrics_cv so SIGINT/SIGTERM doesn't leave a
    // dangling worker.
    //
    // Runs unconditionally (not just under --verbose) — operations folks
    // need this telemetry in journalctl regardless of log noise level.
    // metrics_interval=0 disables; default is 300s (5 minutes), low-
    // overhead enough to leave on permanently in production.
    std::thread metrics_thread;
    if (args.metrics_interval > 0) {
        const int interval_s = args.metrics_interval;
        metrics_thread = std::thread([&ctx_ref, interval_s]() {
            using namespace metrics;
            const auto t_start = std::chrono::steady_clock::now();
            CpuTicks prev{};
            bool have_prev = read_proc_stat(prev);
            while (!g_metrics_stop.load(std::memory_order_relaxed)) {
                std::unique_lock<std::mutex> lk(g_metrics_mu);
                if (g_metrics_cv.wait_for(
                        lk, std::chrono::seconds(interval_s),
                        []{ return g_metrics_stop.load(std::memory_order_relaxed); })) {
                    break;
                }
                lk.unlock();

                // CPU + iowait deltas
                double cpu_pct = -1.0, iowait_pct = -1.0;
                CpuTicks cur{};
                if (read_proc_stat(cur) && have_prev) {
                    const auto dt = cur.total() > prev.total() ? cur.total() - prev.total() : 0;
                    if (dt > 0) {
                        const auto db = cur.busy() > prev.busy() ? cur.busy() - prev.busy() : 0;
                        const auto dw = cur.iowait > prev.iowait ? cur.iowait - prev.iowait : 0;
                        cpu_pct    = 100.0 * (double) db / (double) dt;
                        iowait_pct = 100.0 * (double) dw / (double) dt;
                    }
                    prev = cur;
                }
                // Mem
                uint64_t total_kb = 0, avail_kb = 0;
                read_meminfo(total_kb, avail_kb);
                double sys_mem_pct = -1.0;
                uint64_t used_kb = 0;
                if (total_kb > 0) {
                    used_kb = total_kb > avail_kb ? total_kb - avail_kb : 0;
                    sys_mem_pct = 100.0 * (double) used_kb / (double) total_kb;
                }
                uint64_t rss_kb = 0, hwm_kb = 0;
                read_proc_self_status(rss_kb, hwm_kb);
                // GPU (AMD GTT)
                uint64_t gpu_used = 0, gpu_total = 0;
                const bool have_gpu = read_amd_gtt(gpu_used, gpu_total);
                // Load
                double load[3] = {-1, -1, -1};
                load_avg_3(load);
                // FD / TCP
                const uint64_t fd_open = open_fd_count();
                const uint64_t fd_lim  = fd_soft_limit();
                const TcpStates tcp    = count_tcp_states();
                const uint64_t eph_range = ephemeral_port_range();
                const auto in_flight   = ctx_ref.n_in_flight.load(std::memory_order_relaxed);
                const auto reqs        = ctx_ref.n_requests.load(std::memory_order_relaxed);
                const auto errs        = ctx_ref.n_errors.load(std::memory_order_relaxed);
                const auto bytes_in    = ctx_ref.n_bytes_in.load(std::memory_order_relaxed);
                const auto bytes_out   = ctx_ref.n_bytes_out.load(std::memory_order_relaxed);
                const auto uptime_s    = std::chrono::duration_cast<std::chrono::seconds>(
                                             std::chrono::steady_clock::now() - t_start).count();

                std::fprintf(stderr,
                    "[easyai-server] METRICS uptime=%llds  "
                    "cpu: usage=%.1f%% iowait=%.1f%% load=%.2f %.2f %.2f  "
                    "mem: rss=%s peak=%s sys=%.1f%% (%s/%s)  ",
                    (long long) uptime_s,
                    cpu_pct, iowait_pct, load[0], load[1], load[2],
                    fmt_bytes(rss_kb << 10).c_str(),
                    fmt_bytes(hwm_kb << 10).c_str(),
                    sys_mem_pct,
                    fmt_bytes(used_kb << 10).c_str(),
                    fmt_bytes(total_kb << 10).c_str());
                if (have_gpu) {
                    const double gpu_pct = gpu_total > 0
                        ? 100.0 * (double) gpu_used / (double) gpu_total : 0;
                    std::fprintf(stderr, "gpu: gtt=%s/%s (%.1f%%)  ",
                        fmt_bytes(gpu_used).c_str(),
                        fmt_bytes(gpu_total).c_str(),
                        gpu_pct);
                } else {
                    std::fprintf(stderr, "gpu: n/a  ");
                }
                std::fprintf(stderr,
                    "http: in_flight=%llu reqs=%llu err=%llu in=%lluB out=%lluB  "
                    "fd: %llu/%llu (%.1f%%)",
                    (unsigned long long) in_flight,
                    (unsigned long long) reqs,
                    (unsigned long long) errs,
                    (unsigned long long) bytes_in,
                    (unsigned long long) bytes_out,
                    (unsigned long long) fd_open,
                    (unsigned long long) fd_lim,
                    fd_lim > 0 ? 100.0 * (double) fd_open / (double) fd_lim : 0.0);
                if (tcp.have) {
                    // System-wide TCP state breakdown.  TIME_WAIT counted
                    // against the ephemeral port range — that's what the
                    // kernel allocates from for outbound connect()s, so
                    // it's the actual choke-point. >50% sustained means
                    // SO_REUSEADDR / shorter tcp_fin_timeout / connection
                    // pooling on the calling side is overdue.
                    const double tw_pct = eph_range > 0
                        ? 100.0 * (double) tcp.time_wait / (double) eph_range : 0.0;
                    const char * pressure =
                        tw_pct >= 80.0 ? " CRITICAL" :
                        tw_pct >= 50.0 ? " HIGH"     :
                        tw_pct >= 20.0 ? " elevated" : "";
                    std::fprintf(stderr,
                        "  tcp: estab=%llu time_wait=%llu close_wait=%llu fin_wait=%llu "
                        "listen=%llu  TIME_WAIT %llu/%llu ephemeral ports (%.1f%%%s)",
                        (unsigned long long) tcp.established,
                        (unsigned long long) tcp.time_wait,
                        (unsigned long long) tcp.close_wait,
                        (unsigned long long) tcp.fin_wait,
                        (unsigned long long) tcp.listen,
                        (unsigned long long) tcp.time_wait,
                        (unsigned long long) eph_range,
                        tw_pct,
                        pressure);
                } else {
                    std::fprintf(stderr, "  tcp: n/a");
                }
                if (ctx_ref.engine.is_loaded()) {
                    const auto m = ctx_ref.engine.memory_info();
                    if (m.mode == "paged" && m.pager.routed > 0) {
                        const double n = (double) m.pager.routed;
                        std::fprintf(stderr, "  experts: gpu=%.1f%% ram=%.1f%% disk=%.1f%% read_ahead=%s",
                            100.0 * (double) m.pager.gpu_hits / n,
                            100.0 * (double) m.pager.ram_hits / n,
                            100.0 * (double) m.pager.disk_reads / n,
                            fmt_bytes(m.pager.prefetch_bytes).c_str());
                    }
                }
                std::fputc('\n', stderr);
                std::fflush(stderr);
            }
        });
        std::fprintf(stderr,
            "[easyai-server] metrics ticker every %ds (set --metrics-interval N or [SERVER] metrics_interval, 0 disables)\n",
            interval_s);
    }

    // ---- webui routes ---------------------------------------------------
    // We serve the embedded llama-server-derived bundle by default. The
    // operator can fall back to the small inline kWebUI by passing
    // --webui minimal at startup.  When EASYAI_BUILD_WEBUI was OFF at
    // configure time, the modern path simply isn't available and we
    // always serve the minimal one.
    const bool serve_modern = (args.webui_mode != "minimal");
#if defined(EASYAI_BUILD_WEBUI)
    if (serve_modern) {
        svr.Get("/", [&](const httplib::Request &, httplib::Response & res) {
            // Required by some embedded resources (matches llama-server defaults).
            res.set_header("Cross-Origin-Embedder-Policy", "require-corp");
            res.set_header("Cross-Origin-Opener-Policy",   "same-origin");
            res.set_content(ctx_ref.webui_html, "text/html; charset=utf-8");
        });
        svr.Get("/bundle.js", [&](const httplib::Request &, httplib::Response & res) {
            // Serve the customised bundle (brand / placeholder / icon
            // substitutions baked in at startup) when available; fall back
            // to the raw embedded bytes otherwise.
            if (!ctx_ref.webui_bundle_js.empty()) {
                res.set_content(ctx_ref.webui_bundle_js,
                                "application/javascript; charset=utf-8");
            } else {
                res.set_content(reinterpret_cast<const char*>(bundle_js),
                                bundle_js_len,
                                "application/javascript; charset=utf-8");
            }
        });
        svr.Get("/bundle.css", [](const httplib::Request &, httplib::Response & res) {
            res.set_content(reinterpret_cast<const char*>(bundle_css), bundle_css_len,
                            "text/css; charset=utf-8");
        });
        svr.Get("/loading.html", [](const httplib::Request &, httplib::Response & res) {
            res.set_content(reinterpret_cast<const char*>(loading_html), loading_html_len,
                            "text/html; charset=utf-8");
        });
        // Minimal /props stub — tells the webui what the server can do.
        // We advertise thinking + tool calls so the webui's <think>...</think>
        // and tool-call renderers light up.  No image / audio modalities, no
        // model swapping, no slots.
        //
        // Gated behind require_auth: the response includes model_path and
        // a few internal capability hints that an unauthenticated client
        // shouldn't enumerate when --api-key is set.
        svr.Get("/props", [&](const httplib::Request & q, httplib::Response & res) {
            if (!require_auth(ctx_ref, q, res)) return;
            ordered_json p;
            p["model_alias"]   = ctx_ref.model_id;
            p["model_path"]    = ctx_ref.engine.model_path();
            p["model_loaded"]  = ctx_ref.engine.is_loaded();
            p["total_slots"]   = 1;
            p["modalities"]    = { {"vision", false}, {"audio", false} };
            p["chat_template"] = "";
            p["chat_template_caps"] = {
                {"supports_tools",                true},
                {"supports_tool_calls",           true},
                {"supports_system_role",          true},
                {"supports_parallel_tool_calls",  true},    // up to 10 per turn
                {"supports_preserve_reasoning",   true},   // pass <think>...</think> through
            };
            p["bos_token"]     = "";
            p["eos_token"]     = "";
            p["build_info"]    = "easyai-server";
            p["webui"]         = "easyai";
            p["webui_settings"] = json::object();
            p["default_generation_settings"] = {
                {"params", {
                    {"temperature", ctx_ref.def_temperature},
                    {"top_p",       ctx_ref.def_top_p},
                    {"top_k",       ctx_ref.def_top_k},
                    {"min_p",       ctx_ref.def_min_p},
                    {"reasoning_effort", ctx_ref.default_reasoning_effort.empty()
                                             ? "auto" : ctx_ref.default_reasoning_effort},
                }},
                {"n_ctx", ctx_ref.engine.n_ctx()},
            };
            p["preset"] = ctx_ref.default_preset.name;
            // True → the preset above overrides per-request sampling knobs
            // (temperature/top_p/top_k) and inline presets. reasoning_effort
            // is unaffected and stays client-overridable.
            p["preset_authoritative"] = ctx_ref.preset_authoritative();
            p["endpoint_props"]   = false;
            p["endpoint_slots"]   = false;
            p["endpoint_metrics"] = ctx_ref.api_key.empty();   // hint
            p["is_sleeping"]      = false;
            res.set_content(p.dump(), "application/json");
        });
    } else
#endif
    {
        // Minimal inline webui (legacy / fallback / when EASYAI_BUILD_WEBUI=OFF)
        svr.Get("/", [&](const httplib::Request &, httplib::Response & res) {
            res.set_content(ctx_ref.webui_html, "text/html; charset=utf-8");
        });
    }

    // Favicon: serve the operator-supplied icon when --webui-icon was
    // given; otherwise serve the embedded brain SVG that ships with the
    // binary so the page is never branded as a generic globe.
    auto serve_favicon = [&](const httplib::Request &, httplib::Response & res){
        if (!ctx_ref.webui_icon.empty()) {
            res.set_content(ctx_ref.webui_icon, ctx_ref.webui_icon_mime.c_str());
            return;
        }
        // Embedded default — the AI Box favicon, inlined as kBrandSvg
        // at the top of this file (canonical copy at webui/AI-brain.svg).
        res.set_content(kBrandSvg.data(), kBrandSvg.size(), "image/svg+xml");
    };
    svr.Get("/favicon",     serve_favicon);
    svr.Get("/favicon.ico", serve_favicon);
    svr.Get("/favicon.svg", serve_favicon);
    svr.Get ("/health",               [&](const auto & q, auto & r){ route_health  (ctx_ref, q, r); });
    if (args.metrics) {
        svr.Get ("/metrics",          [&](const auto & q, auto & r){ route_metrics (ctx_ref, q, r); });
    }
    svr.Get ("/v1/models",            [&](const auto & q, auto & r){
        if (!require_auth(ctx_ref, q, r)) return;
        route_models(ctx_ref, q, r);
    });
    svr.Get ("/v1/tools",             [&](const auto & q, auto & r){
        if (!require_auth(ctx_ref, q, r)) return;
        route_tools(ctx_ref, q, r);
    });
    svr.Post("/v1/chat/completions",  [&](const auto & q, auto & r){
        if (!require_auth(ctx_ref, q, r)) return;
        route_chat_completions(ctx_ref, q, r);
    });
    svr.Post("/v1/preset",            [&](const auto & q, auto & r){
        if (!require_auth(ctx_ref, q, r)) return;
        route_preset(ctx_ref, q, r);
    });
    svr.Post("/v1/audio/transcriptions", [&](const auto & q, auto & r){
        if (!require_auth(ctx_ref, q, r)) return;
        route_transcriptions(ctx_ref, q, r);
    });
    svr.Post("/v1/audio/speech", [&](const auto & q, auto & r){
        if (!require_auth(ctx_ref, q, r)) return;
        route_speech(ctx_ref, q, r);
    });
    // GET /v1/audio/voices — the voices of the [TTS] engine in effect (Kokoro
    // catalogue with availability; piper/say/espeak report their pt/en voice).
    svr.Get("/v1/audio/voices", [&](const httplib::Request & q, httplib::Response & r) {
        if (!require_auth(ctx_ref, q, r)) return;
        ordered_json v = voices_json(ctx_ref);
        ordered_json j = { {"engine", v["engine"]}, {"fallback", v["fallback"]}, {"voices", v["list"]} };
        if (!v["kokoro"].get<bool>()) {
            ordered_json own = ordered_json::array();
            if (!v["current_pt"].get<std::string>().empty()) own.push_back({ {"id", v["current_pt"]}, {"lang", "pt-br"}, {"gender", ""}, {"grade", ""}, {"available", true} });
            if (!v["current_en"].get<std::string>().empty()) own.push_back({ {"id", v["current_en"]}, {"lang", "en-us"}, {"gender", ""}, {"grade", ""}, {"available", true} });
            j["voices"] = own;
        }
        r.set_content(j.dump(), "application/json");
    });

    // Ollama-compat list-models. Same auth posture as /v1/models.
    svr.Get ("/api/tags",             [&](const auto & q, auto & r){
        if (!require_auth(ctx_ref, q, r)) return;
        route_ollama_tags(ctx_ref, q, r);
    });
    svr.Get ("/api/show",             [&](const auto & q, auto & r){
        if (!require_auth(ctx_ref, q, r)) return;
        route_ollama_show(ctx_ref, q, r);
    });
    svr.Post("/api/show",             [&](const auto & q, auto & r){
        if (!require_auth(ctx_ref, q, r)) return;
        route_ollama_show(ctx_ref, q, r);
    });

    // Model Context Protocol. AUTH OPEN by V1 design — see route_mcp
    // comment. Both POST (request/response) and GET (placeholder for
    // future SSE notification stream) are wired; GET currently
    // returns 405 to be explicit.
    svr.Post("/mcp",                  [&](const auto & q, auto & r){
        route_mcp(ctx_ref, q, r);
    });
    svr.Get ("/mcp",                  [](const auto &, auto & r){
        r.status = 405;
        r.set_header("Allow", "POST");
        r.set_content(
            "{\"error\":\"GET /mcp is not yet implemented; "
            "use POST with a JSON-RPC 2.0 request body. "
            "Server-pushed notifications via SSE will land in a "
            "future version.\"}",
            "application/json");
    });

    // ==================================================================
    // MODELS dashboard — the /models page + native model engine API
    // (hardware-aware catalog scoring, local GGUF introspection, the model
    // hot-swap, and the GGUF download manager). The page is unguarded (its
    // JS shows a login overlay when the gate reports unauthenticated); every
    // data route is guarded by the session cookie via models_require_auth().
    // ==================================================================
#if defined(EASYAI_BUILD_WEBUI)
    svr.Get("/models", [&](const httplib::Request &, httplib::Response & res) {
        res.set_header("Cross-Origin-Opener-Policy", "same-origin");
        res.set_content(reinterpret_cast<const char*>(models_html),
                        models_html_len, "text/html; charset=utf-8");
    });
#endif

    // Auth-state probe (unguarded): the page asks this on load.
    svr.Get("/models/api/auth", [&](const httplib::Request & req, httplib::Response & res) {
        bool have = ctx_ref.models != nullptr;
        nlohmann::ordered_json j{
            {"authed",       models_authed(ctx_ref, req)},
            {"required",     !ctx_ref.webui_password.empty()},
            {"title",        args.webui_title},   // system name, shown in the page header
            {"source",       "huggingface"},
            {"status",       have ? ctx_ref.models->status_message()
                                  : std::string("engine not initialised")},
            {"download_dir", have ? ctx_ref.models->download_dir() : std::string()},
        };
        res.set_content(j.dump(), "application/json");
    });

    // Login: constant-time check vs webui_password; mint the session cookie.
    svr.Post("/models/api/login", [&](const httplib::Request & req, httplib::Response & res) {
        std::string pw;
        try { pw = nlohmann::json::parse(req.body).value("password", ""); }
        catch (...) { res.status = 400; res.set_content(error_json("invalid JSON"), "application/json"); return; }
        if (ctx_ref.webui_password.empty() || !ct_eq(pw, ctx_ref.webui_password)) {
            res.status = 401;
            res.set_content(error_json("invalid password", "authentication_error"), "application/json");
            return;
        }
        res.set_header("Set-Cookie",
            "easyai_models=" + ctx_ref.session_token +
            "; HttpOnly; SameSite=Strict; Path=/; Max-Age=2592000");
        res.set_content("{\"ok\":true}", "application/json");
    });
    svr.Post("/models/api/logout", [&](const httplib::Request &, httplib::Response & res) {
        res.set_header("Set-Cookie", "easyai_models=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0");
        res.set_content("{\"ok\":true}", "application/json");
    });

    // 503 when the engine isn't constructed. Returns true if usable.
    auto models_ready = [&](httplib::Response & res) -> bool {
        if (ctx_ref.models) return true;
        res.status = 503;
        res.set_content(error_json("models engine unavailable", "unavailable"), "application/json");
        return false;
    };

    // ---- recommendations: native hardware detection + catalog scoring ----
    svr.Get("/models/api/system", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        res.set_content(ctx_ref.models->system_json(httplib::detail::params_to_query_str(req.params)),
                        "application/json");
    });
    // ---- Services tab: systemd state, start/stop/restart, journal, INI editor ----
    svr.Get("/models/api/services", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        nlohmann::json j;
        const bool systemd = !admin::systemctl_bin().empty();
        j["manager"]   = systemd ? "systemd" : "none";
        j["available"] = systemd;
        j["self"]      = "easyai-server";
        j["services"]  = nlohmann::json::array();
        for (const char * u : admin::kUnits) j["services"].push_back(admin::service_status(u));
        struct stat st{};
        const bool exists = ::stat(ctx_ref.config_path.c_str(), &st) == 0;
        j["config"] = {{"path", ctx_ref.config_path}, {"exists", exists},
                       {"writable", ::access(ctx_ref.config_path.c_str(), W_OK) == 0}};
        res.set_content(j.dump(), "application/json");
    });
    svr.Get("/models/api/services/log", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        const std::string name = req.get_param_value("name");
        int lines = req.has_param("lines") ? std::atoi(req.get_param_value("lines").c_str()) : admin::kLogLinesDefault;
        lines = std::max(1, std::min(admin::kLogLinesMax, lines));
        if (!admin::unit_ok(name)) { res.status = 400; res.set_content(error_json("unknown service"), "application/json"); return; }
        nlohmann::json j; j["name"] = name; j["lines"] = nlohmann::json::array();
        const std::string jc = admin::journalctl_bin();
        std::string out, err;
        if (jc.empty()) j["error"] = "journalctl not found";
        else if (easyai::run_capture({jc, "-u", name + ".service", "-n", std::to_string(lines), "--no-pager", "-o", "short-iso"},
                                     "", out, err, admin::kCmdTimeoutMs) != 0)
            j["error"] = err.empty() ? "journalctl failed (is the service user in the systemd-journal group?)" : err;
        std::istringstream is(out); std::string line;
        while (std::getline(is, line)) j["lines"].push_back(line);
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/models/api/services/action", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        std::string name, action;
        try { auto j = nlohmann::json::parse(req.body); name = j.value("name", ""); action = j.value("action", ""); }
        catch (...) { res.status = 400; res.set_content(error_json("invalid JSON"), "application/json"); return; }
        if (!admin::unit_ok(name) || (action != "start" && action != "stop" && action != "restart")) {
            res.status = 400; res.set_content(error_json("name must be easyai-server (the assistant is built into it: /models/api/assistant/action), action start|stop|restart"), "application/json"); return;
        }
        const std::string sc = admin::systemctl_bin();
        if (sc.empty()) { res.status = 501; res.set_content(error_json("no systemd on this host", "not_implemented"), "application/json"); return; }
        if (name == "easyai-server" && action != "start") {
            // ourselves: answer first, then let systemd take us down and bring us back
            std::thread([sc, name, action] {
                std::this_thread::sleep_for(std::chrono::milliseconds(admin::kSelfRestartDelayMs));
                std::string err;
                admin::run_action(sc, name, action, err);
            }).detach();
            nlohmann::json j; j["ok"] = true; j["note"] = "easyai-server: " + action + " requested — this page reconnects when it is back";
            res.set_content(j.dump(), "application/json");
            return;
        }
        std::string err;
        const int rc = admin::run_action(sc, name, action, err);
        if (rc != 0) {
            res.status = 500;
            res.set_content(error_json("systemctl " + action + " " + name + " failed: " + (err.empty() ? "exit " + std::to_string(rc) : err)
                                       + " — the installer's polkit rule /etc/polkit-1/rules.d/50-easyai-services.rules lets the service user manage this unit",
                                       "server_error"), "application/json");
            return;
        }
        nlohmann::json j; j["ok"] = true; j["service"] = admin::service_status(name);
        res.set_content(j.dump(), "application/json");
    });
    svr.Get("/models/api/config", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        nlohmann::json j; j["path"] = ctx_ref.config_path;
        std::string text;
        struct stat st{};
        const bool exists = ::stat(ctx_ref.config_path.c_str(), &st) == 0;
        if (exists) { std::ifstream in(ctx_ref.config_path, std::ios::binary); if (in) text.assign(std::istreambuf_iterator<char>(in), {}); }
        j["exists"]   = exists;
        j["writable"] = exists ? ::access(ctx_ref.config_path.c_str(), W_OK) == 0
                               : ::access(ctx_ref.config_path.substr(0, ctx_ref.config_path.find_last_of('/')).c_str(), W_OK) == 0;
        j["text"]     = text;
        j["bytes"]    = text.size();
        j["mtime"]    = exists ? (long long) st.st_mtime : 0;
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/models/api/config", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        std::string text;
        try { auto j = nlohmann::json::parse(req.body); if (!j.contains("text") || !j["text"].is_string()) throw 0; text = j["text"].get<std::string>(); }
        catch (...) { res.status = 400; res.set_content(error_json("body must be {\"text\": \"...\"}"), "application/json"); return; }
        if (text.size() > admin::kConfigMaxBytes) { res.status = 413; res.set_content(error_json("config larger than 1 MiB"), "application/json"); return; }
        std::string err, backup;
        if (!admin::ini_text_check(text, err)) { res.status = 400; res.set_content(error_json("not saved — " + err), "application/json"); return; }
        std::lock_guard<std::mutex> cfg_lk(admin::config_mu);
        if (!admin::write_config(ctx_ref.config_path, text, err, backup)) { res.status = 500; res.set_content(error_json(err, "server_error"), "application/json"); return; }
        std::fprintf(stderr, "[easyai-server] config: %s saved from the dashboard (%zu bytes%s)\n", ctx_ref.config_path.c_str(), text.size(),
                     backup.empty() ? "" : (", previous copy " + backup).c_str());
        nlohmann::json j; j["ok"] = true; j["bytes"] = text.size(); j["backup"] = backup; j["path"] = ctx_ref.config_path;
        res.set_content(j.dump(), "application/json");
    });

    // ---- Settings tab: the configurator (settings_ui above) ----
    static settings_ui::Store settings_store;
    settings_store.path = ctx_ref.config_path;
    auto settings_any = [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        std::lock_guard<std::mutex> cfg_lk(admin::config_mu);
        std::string err;
        if (!settings_store.ready(err)) { res.status = 500; res.set_content(error_json(err, "server_error"), "application/json"); return; }
        // INIx replaces the file by a new one of mode 0600. Keep the mode the
        // installer gave it (root and the service group can both write it).
        struct stat before {};
        const bool had = ::stat(ctx_ref.config_path.c_str(), &before) == 0;
        settings_ui::answer(settings_store.editor->answer(settings_ui::request_of(req)), res);
        struct stat after {};
        if (had && req.method != "GET" && ::stat(ctx_ref.config_path.c_str(), &after) == 0 &&
            (after.st_mode & 0777) != (before.st_mode & 0777))
            ::chmod(ctx_ref.config_path.c_str(), before.st_mode & 0777);
        if (req.method == "PUT" && res.status == 200)
            std::fprintf(stderr, "[easyai-server] config: %s changed from the Settings page (%s)\n",
                         ctx_ref.config_path.c_str(), req.path.c_str());
    };
    svr.Get(R"(/models/api/settings(/.*)?)", settings_any);
    svr.Put(R"(/models/api/settings(/.*)?)", settings_any);
    svr.Post("/models/api/settings/part", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        std::string action, kind, name;
        try {
            auto j = nlohmann::json::parse(req.body);
            action = j.value("action", ""); kind = j.value("kind", ""); name = j.value("name", "");
        } catch (...) { res.status = 400; res.set_content(error_json("body must be {action, kind, name}"), "application/json"); return; }
        if (action != "add" && action != "remove") { res.status = 400; res.set_content(error_json("action must be add or remove"), "application/json"); return; }
        std::lock_guard<std::mutex> cfg_lk(admin::config_mu);
        std::string text, err, backup;
        if (!settings_ui::Store::read(ctx_ref.config_path, text)) { res.status = 500; res.set_content(error_json("cannot read " + ctx_ref.config_path, "server_error"), "application/json"); return; }
        const bool ok = action == "add" ? easyai::settings::add(text, kind, name, err) : easyai::settings::remove(text, kind, name, err);
        if (!ok) { res.status = 422; res.set_content(error_json(err), "application/json"); return; }
        if (!admin::write_config(ctx_ref.config_path, text, err, backup)) { res.status = 500; res.set_content(error_json(err, "server_error"), "application/json"); return; }
        std::fprintf(stderr, "[easyai-server] config: %s %s %s from the Settings page\n", action.c_str(), kind.c_str(), name.c_str());
        settings_store.ready(err, /*force=*/true);
        nlohmann::json j; j["ok"] = true; j["section"] = easyai::settings::section_of(kind, name);
        // a new MCP user's token is shown this once; afterwards it is a secret like the others
        if (action == "add" && kind == "mcp_user") j["token"] = inix::Document::parse(text).get("MCP_USER." + name);
        res.set_content(j.dump(), "application/json");
    });
    svr.Get("/models/inix-editor.js",  [](const httplib::Request &, httplib::Response & res) { settings_ui::answer(inix::Editor::script(), res); });
    svr.Get("/models/inix-editor.css", [](const httplib::Request &, httplib::Response & res) { settings_ui::answer(inix::Editor::style(), res); });

    // ---- Assistant tab: the built-in voice assistant (spec.md rule 14) ----
    // Same auth as the other /models/api/* routes. Runtime actions never
    // touch the INI; POST config writes the INI (and applies on request).
    svr.Get("/models/api/assistant/status", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        bool enabled;
        { std::lock_guard<std::mutex> lk(ctx_ref.assistant_mu); enabled = ctx_ref.assistant_cfg.enabled; }
        ordered_json j;
        j["status"]  = assistant_status_obj(ctx_ref);
        j["enabled"] = enabled;
        j["log"]     = ctx_ref.assistant.recent_log(assistant_ui::kLogDefault);
        res.set_content(j.dump(), "application/json");
    });
    svr.Get("/models/api/assistant/options", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        ordered_json j;
        {
            std::lock_guard<std::mutex> lk(ctx_ref.assistant_mu);
            ordered_json cfg;
            for (const auto & kv : easyai::Assistant::to_map(ctx_ref.assistant_cfg))
                cfg[kv.first] = kv.first == "api_key" ? (kv.second.empty() ? std::string() : std::string(assistant_ui::kSecretMask)) : kv.second;
            j["config"] = cfg;
            j["wake_models"] = wake_models_json(ctx_ref);
            j["self_endpoint"] = ctx_ref.assistant_hooks.self_endpoint;
        }
        ordered_json opts = ordered_json::array();
        for (const auto & o : easyai::Assistant::options()) {
            ordered_json choices = ordered_json::array();
            if (!o.choices.empty()) {
                std::size_t b = 0;
                while (b <= o.choices.size()) {
                    const std::size_t bar = o.choices.find('|', b);
                    const std::string c = o.choices.substr(b, bar == std::string::npos ? std::string::npos : bar - b);
                    if (!c.empty()) choices.push_back(c);
                    if (bar == std::string::npos) break;
                    b = bar + 1;
                }
            }
            opts.push_back({ {"key", o.key}, {"flag", o.flag},
                             {"type", o.type == easyai::Assistant::Option::Bool ? "bool" : o.type == easyai::Assistant::Option::Int ? "int" : "str"},
                             {"default", o.def}, {"choices", choices}, {"min", o.min}, {"max", o.max},
                             {"group", o.group}, {"help", o.help} });
        }
        j["options"] = opts;
        std::string derr;
        j["devices"] = devices_json(derr);
        if (!derr.empty()) j["devices_error"] = derr;
        j["voices"]  = voices_json(ctx_ref);
        struct stat st{};
        const bool exists = ::stat(ctx_ref.config_path.c_str(), &st) == 0;
        const std::string dir = ctx_ref.config_path.find('/') == std::string::npos ? std::string(".")
                              : ctx_ref.config_path.substr(0, ctx_ref.config_path.find_last_of('/'));
        j["ini"] = { {"path", ctx_ref.config_path}, {"exists", exists},
                     {"writable", exists ? ::access(ctx_ref.config_path.c_str(), W_OK) == 0
                                         : ::access(dir.empty() ? "/" : dir.c_str(), W_OK) == 0} };
        res.set_content(j.dump(), "application/json");
    });
    svr.Get("/models/api/assistant/devices", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        std::string err;
        ordered_json j; j["devices"] = devices_json(err);
        if (!err.empty()) j["error"] = err;
        res.set_content(j.dump(), "application/json");
    });
    svr.Get("/models/api/assistant/log", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        int lines = req.has_param("lines") ? std::atoi(req.get_param_value("lines").c_str()) : assistant_ui::kLogDefault;
        lines = std::max(1, std::min(assistant_ui::kLogMax, lines));
        ordered_json j; j["lines"] = ctx_ref.assistant.recent_log((std::size_t) lines);
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/models/api/assistant/action", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        std::string action;
        try { auto j = nlohmann::json::parse(req.body); action = j.value("action", ""); }
        catch (...) { res.status = 400; res.set_content(error_json("invalid JSON"), "application/json"); return; }
        if (action != "start" && action != "stop" && action != "restart") {
            res.status = 400; res.set_content(error_json("action must be start, stop or restart"), "application/json"); return;
        }
        std::string err;
        {
            std::lock_guard<std::mutex> lk(ctx_ref.assistant_mu);
            if (action == "stop") {
                ctx_ref.assistant.stop();
            } else if (!ctx_ref.assistant.start(ctx_ref.assistant_cfg, ctx_ref.assistant_hooks, err)) {   // start() while running = restart
                res.status = 500;
                res.set_content(error_json("assistant " + action + " failed: " + err, "server_error"), "application/json");
                return;
            }
        }
        std::fprintf(stderr, "[easyai-server] assistant: %s requested from the dashboard\n", action.c_str());
        ordered_json j; j["ok"] = true; j["status"] = assistant_status_obj(ctx_ref);
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/models/api/assistant/config", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (req.body.size() > assistant_ui::kConfigBodyMax) {
            res.status = 413; res.set_content(error_json("body larger than 64 KiB"), "application/json"); return;
        }
        nlohmann::json body;
        try { body = nlohmann::json::parse(req.body); } catch (...) { body = nlohmann::json(); }
        if (!body.is_object() || !body.contains("values") || !body["values"].is_object()) {
            res.status = 400; res.set_content(error_json("body must be {\"values\": {key: value, ...}, \"apply\": bool}"), "application/json"); return;
        }
        const bool apply = body.value("apply", false);
        auto bad = [&](const std::string & key, const std::string & msg) {
            res.status = 400;
            ordered_json j; j["error"] = { {"message", msg}, {"type", "invalid_request_error"} }; j["key"] = key;
            res.set_content(j.dump(), "application/json");
        };

        // Validate on a copy of the config in effect; collect what goes to
        // [ASSISTANT] and what goes to [TTS] (the two Kokoro voices).
        easyai::Assistant::Config cfg;
        { std::lock_guard<std::mutex> lk(ctx_ref.assistant_mu); cfg = ctx_ref.assistant_cfg; }
        std::map<std::string, std::string> a_vals, t_vals;
        for (auto it = body["values"].begin(); it != body["values"].end(); ++it) {
            const std::string key = it.key();
            std::string val;
            if      (it.value().is_string())  val = it.value().get<std::string>();
            else if (it.value().is_boolean()) val = it.value().get<bool>() ? "on" : "off";
            else if (it.value().is_number())  val = it.value().dump();
            else { bad(key, key + ": the value must be a string, number or boolean"); return; }
            if (key == "tts.kokoro_voice_pt" || key == "tts.kokoro_voice_en") {
                bool known = false;
                for (const auto & v : easyai::kokoro_voice_catalog()) if (v.id == val) { known = true; break; }
                if (!known) { bad(key, key + ": '" + val + "' is not a Kokoro voice id (see GET /v1/audio/voices)"); return; }
                {   // and the loaded voices file must hold it, or Tts would silently fall back to pm_alex / am_michael
                    std::lock_guard<std::mutex> lk(ctx_ref.tts_mu);
                    const auto have = ctx_ref.tts.kokoro_voice_names();
                    if (!have.empty() && std::find(have.begin(), have.end(), val) == have.end()) {
                        bad(key, key + ": '" + val + "' is not in the loaded voices file " + ctx_ref.tts_cfg.kokoro_voices); return;
                    }
                }
                t_vals[key.substr(4)] = val;
                continue;
            }
            if (key == "api_key" && (val.empty() || val == assistant_ui::kSecretMask)) continue;   // unchanged secret
            std::string err;
            if (!easyai::Assistant::set(cfg, key, val, err)) { bad(key, err); return; }
            a_vals[key] = val;
        }

        ordered_json warnings = ordered_json::array();
        std::string backup; bool saved = false;
        if (!a_vals.empty() || !t_vals.empty()) {
            std::string text, err;
            std::lock_guard<std::mutex> cfg_lk(admin::config_mu);   // the Services editor may be saving the same file
            { std::ifstream in(ctx_ref.config_path, std::ios::binary); if (in) text.assign(std::istreambuf_iterator<char>(in), {}); }
            if ((!a_vals.empty() && !easyai::config::set_ini_values(text, "ASSISTANT", a_vals, err)) ||
                (!t_vals.empty() && !easyai::config::set_ini_values(text, "TTS", t_vals, err))) {
                bad("", "not saved — " + err); return;
            }
            if (admin::write_config(ctx_ref.config_path, text, err, backup)) {
                saved = true;
                std::fprintf(stderr, "[easyai-server] assistant: %zu [ASSISTANT] + %zu [TTS] key(s) saved to %s from the dashboard%s\n",
                             a_vals.size(), t_vals.size(), ctx_ref.config_path.c_str(),
                             backup.empty() ? "" : (", previous copy " + backup).c_str());
            } else {
                warnings.push_back("not saved: " + err + " (the values apply to this run only)");
            }
        }

        // The Kokoro voices: re-configure the shared Tts with everything
        // else as it was (the engine reloads; a sentence in flight finishes).
        if (!t_vals.empty()) {
            std::lock_guard<std::mutex> lk(ctx_ref.tts_mu);
            easyai::Tts::Config tc = ctx_ref.tts_cfg;
            if (t_vals.count("kokoro_voice_pt")) tc.kokoro_voice_pt = t_vals["kokoro_voice_pt"];
            if (t_vals.count("kokoro_voice_en")) tc.kokoro_voice_en = t_vals["kokoro_voice_en"];
            ctx_ref.tts_cfg = tc;   // what the next start-up / re-configure uses
            std::string terr;
            // The loaded engine switches voices in place — no model reload, no gap in POST /v1/audio/speech.
            if (ctx_ref.tts.engine() != "kokoro") warnings.push_back("[TTS] engine in effect is " + ctx_ref.tts.engine() + "; the Kokoro voices apply when kokoro is the engine");
            else if (!ctx_ref.tts.set_kokoro_voices(t_vals.count("kokoro_voice_pt") ? tc.kokoro_voice_pt : "", t_vals.count("kokoro_voice_en") ? tc.kokoro_voice_en : "", terr))
                warnings.push_back("[TTS] voices saved to the INI but not applied: " + terr);
            std::fprintf(stderr, "[easyai-server] tts: kokoro voices from the dashboard — pt=%s en=%s (engine %s)\n",
                         ctx_ref.tts.kokoro_voice_pt().c_str(), ctx_ref.tts.kokoro_voice_en().c_str(), ctx_ref.tts.engine().c_str());
        }

        bool applied = false;
        {
            std::lock_guard<std::mutex> lk(ctx_ref.assistant_mu);
            ctx_ref.assistant_cfg = cfg;
            if (apply) {
                if (cfg.enabled) {
                    std::string err;
                    if (!ctx_ref.assistant.start(cfg, ctx_ref.assistant_hooks, err)) {
                        res.status = 500;
                        ordered_json j;
                        j["ok"] = false; j["saved"] = saved; j["backup"] = backup; j["applied"] = false;
                        j["error"] = { {"message", "saved, but the assistant did not start: " + err}, {"type", "server_error"} };
                        j["warnings"] = warnings;
                        res.set_content(j.dump(), "application/json");
                        return;
                    }
                } else {
                    ctx_ref.assistant.stop();
                }
                applied = true;
            }
        }
        ordered_json j;
        j["ok"] = true; j["saved"] = saved; j["backup"] = backup; j["applied"] = applied;
        j["status"] = assistant_status_obj(ctx_ref); j["warnings"] = warnings;
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/models/api/assistant/say", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        std::string text, lang;
        try { auto j = nlohmann::json::parse(req.body); text = j.value("text", ""); lang = j.value("lang", "auto"); }
        catch (...) { res.status = 400; res.set_content(error_json("invalid JSON"), "application/json"); return; }
        if (text.empty()) { res.status = 400; res.set_content(error_json("'text' is required"), "application/json"); return; }
        if (assistant_ui::utf8_chars(text) > assistant_ui::kSayMaxChars) {
            res.status = 400; res.set_content(error_json("'text' longer than " + std::to_string(assistant_ui::kSayMaxChars) + " characters"), "application/json"); return;
        }
        if (lang.empty()) lang = "auto";
        if (lang != "auto" && lang != "pt" && lang != "en") { res.status = 400; res.set_content(error_json("'lang' must be pt, en or auto"), "application/json"); return; }
        assistant_ui::InflightSlot slot;
        if (!slot.taken) { res.status = 429; res.set_content(error_json("the assistant is busy with another say / ask — try again in a moment", "rate_limit_error"), "application/json"); return; }
        std::string err;
        const auto t0 = std::chrono::steady_clock::now();
        if (!assistant_say_now(ctx_ref, text, lang, err)) {
            res.status = 500; res.set_content(error_json("say failed: " + err, "server_error"), "application/json"); return;
        }
        ordered_json j; j["ok"] = true;
        j["ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/models/api/assistant/ask", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        std::string text;
        try { auto j = nlohmann::json::parse(req.body); text = j.value("text", ""); }
        catch (...) { res.status = 400; res.set_content(error_json("invalid JSON"), "application/json"); return; }
        if (text.empty()) { res.status = 400; res.set_content(error_json("'text' is required"), "application/json"); return; }
        if (assistant_ui::utf8_chars(text) > assistant_ui::kAskMaxChars) {
            res.status = 400; res.set_content(error_json("'text' longer than " + std::to_string(assistant_ui::kAskMaxChars) + " characters"), "application/json"); return;
        }
        assistant_ui::InflightSlot slot;
        if (!slot.taken) { res.status = 429; res.set_content(error_json("the assistant is busy with another say / ask — try again in a moment", "rate_limit_error"), "application/json"); return; }
        std::string answer, lang, err;
        const auto t0 = std::chrono::steady_clock::now();
        if (!assistant_ask_now(ctx_ref, text, answer, lang, err)) {
            res.status = 500; res.set_content(error_json("ask failed: " + err, "server_error"), "application/json"); return;
        }
        ordered_json j; j["ok"] = true; j["answer"] = answer; j["lang"] = lang;
        j["ms"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        res.set_content(j.dump(), "application/json");
    });


    // Comprehensive runtime status for the dashboard's Status tab: process,
    // running model + live execution, active parameters, enabled services +
    // tool catalogue, request/process metrics, hardware, catalog + download.
    svr.Get("/models/api/status", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;

        const long long uptime = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::steady_clock::now() - ctx_ref.started_at).count();
        const int in_flight = (int) ctx_ref.n_in_flight.load();
        // Engine reads are lock-free here (same convention as /health): the
        // model path / context are immutable during generation, and a hot-swap
        // (the only writer) excludes generation under engine_mu. perf counters
        // are benignly racy.
        auto perf = ctx_ref.engine.perf_data();
        auto tps = [](int n, double ms) { return ms > 0 ? n * 1000.0 / ms : 0.0; };

        ordered_json server = {
            {"status", in_flight > 0 ? "executing" : "idle"},
            {"version", "0.1.0"},
            {"uptime_seconds", uptime},
            {"backend", ctx_ref.engine.backend_summary()},
            {"host", args.host}, {"port", args.port},
            {"pid", (long) ::getpid()},
        };

        ordered_json model = {
            {"model_id", ctx_ref.model_id},
            {"model_path", ctx_ref.engine.model_path()},
            {"alias", args.alias.empty() ? ctx_ref.model_id : args.alias},
            {"context_window", ctx_ref.engine.n_ctx()},
            {"kv_cache_used", perf.n_ctx_used},
            {"executing", in_flight > 0},
            {"in_flight", in_flight},
            {"last_prompt_tokens", perf.n_prompt_tokens},
            {"last_predicted_tokens", perf.n_predicted_tokens},
            {"last_prompt_tps", tps(perf.n_prompt_tokens, perf.prompt_ms)},
            {"last_gen_tps", tps(perf.n_predicted_tokens, perf.predicted_ms)},
        };
        if (ctx_ref.engine.is_loaded()) model["memory"] = memory_json(ctx_ref.engine.memory_info());

        ordered_json params = {
            {"context", args.n_ctx}, {"gpu_layers", args.ngl},
            {"threads", args.n_threads}, {"threads_batch", args.threads_batch},
            {"batch", args.n_batch}, {"parallel", args.parallel},
            {"flash_attn", args.flash_attn}, {"mlock", args.mlock}, {"mmap", !args.no_mmap},
            {"memory_mode", args.memory_mode}, {"expert_cache", args.expert_cache},
            {"expert_prefetch", !args.no_expert_prefetch},
            {"max_tokens", args.max_tokens},
            {"rope_scaling", args.rope_scaling.empty() ? "auto" : args.rope_scaling},
            {"temperature", ctx_ref.def_temperature}, {"top_p", ctx_ref.def_top_p},
            {"top_k", ctx_ref.def_top_k}, {"min_p", ctx_ref.def_min_p},
            {"preset", ctx_ref.default_preset.name},
            {"preset_authoritative", ctx_ref.preset_authoritative()},
            {"reasoning", args.reasoning},
            {"reasoning_effort", ctx_ref.default_reasoning_effort.empty()
                                     ? std::string("auto") : ctx_ref.default_reasoning_effort},
            {"no_think", ctx_ref.no_think},
        };

        ordered_json tools = ordered_json::array();
        for (const auto & t : ctx_ref.default_tools)
            tools.push_back({ {"name", t.name},
                              {"description", t.short_description.empty() ? t.description
                                                                         : t.short_description} });
        bool tts_avail; std::string tts_eng;
        { std::lock_guard<std::mutex> lk(ctx_ref.tts_mu); tts_avail = ctx_ref.tts.available(); tts_eng = ctx_ref.tts.engine(); }
        ordered_json services = {
            {"tools_count", (int) ctx_ref.default_tools.size()},
            {"tools", tools},
            {"mcp", true},
            {"mcp_auth", !ctx_ref.mcp_keys.empty() && !args.no_mcp_auth},
            {"api_auth", !ctx_ref.api_key.empty()},
            {"models_auth", !ctx_ref.webui_password.empty()},
            {"memory_rag", !ctx_ref.memory_root.empty()},
            {"memory_dir", ctx_ref.memory_root},
            {"allow_fs", args.allow_fs}, {"allow_bash", args.allow_bash},
            {"sandbox", args.sandbox},
            {"google_search", args.use_google},
            {"metrics", args.metrics},
            {"verbose", ctx_ref.verbose},
            {"datetime_injection", ctx_ref.inject_datetime},
            {"knowledge_cutoff", ctx_ref.knowledge_cutoff},
            {"webui_mode", args.webui_mode},
            {"tls", ctx_ref.tls},
            {"stt_available", easyai::Stt::available()},
            {"stt_loaded", ctx_ref.stt.is_loaded()},
            {"stt_model", stt_model_id(ctx_ref)},
            {"stt_language", ctx_ref.stt_language},
            {"tts_available", tts_avail},
            {"tts_engine", tts_eng},
            {"transcriptions", ctx_ref.n_transcriptions.load()},
            {"assistant", assistant_brief_json(ctx_ref)},
        };

        std::uint64_t rss_kb = 0, hwm_kb = 0; metrics::read_proc_self_status(rss_kb, hwm_kb);
        double load[3] = { -1, -1, -1 }; metrics::load_avg_3(load);
        ordered_json metrics_j = {
            {"requests", ctx_ref.n_requests.load()},
            {"errors", ctx_ref.n_errors.load()},
            {"tool_calls", ctx_ref.n_tool_calls.load()},
            {"in_flight", in_flight},
            {"bytes_in", ctx_ref.n_bytes_in.load()},
            {"bytes_out", ctx_ref.n_bytes_out.load()},
            {"rss_bytes", rss_kb << 10}, {"peak_rss_bytes", hwm_kb << 10},
            {"load_avg", { load[0], load[1], load[2] }},
            {"open_fds", metrics::open_fd_count()}, {"fd_limit", metrics::fd_soft_limit()},
        };

        ordered_json models_side;
        try { models_side = nlohmann::json::parse(ctx_ref.models->status_json()); } catch (...) {}

        ordered_json j = {
            {"server", server}, {"model", model}, {"parameters", params},
            {"services", services}, {"metrics", metrics_j}, {"models", models_side},
            {"endpoints", endpoint_directory(ctx_ref, args)},
        };
        res.set_content(j.dump(), "application/json");
    });
    svr.Get("/models/api/models", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        res.set_content(ctx_ref.models->models_json(httplib::detail::params_to_query_str(req.params)),
                        "application/json");
    });
    svr.Post("/models/api/plan", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        res.set_content(ctx_ref.models->plan_json(req.body), "application/json");
    });
    // Rebuild the static model list from HuggingFace (the Refresh button).
    svr.Post("/models/api/refresh", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        ctx_ref.models->start_refresh(true);
        res.set_content("{\"refreshing\":true}", "application/json");
    });
    // Precise fit for a HuggingFace model — reads its remote GGUF header.
    svr.Get("/models/api/hf/detail", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        std::string repo = req.has_param("repo") ? req.get_param_value("repo") : "";
        res.set_content(ctx_ref.models->hf_detail_json(repo, httplib::detail::params_to_query_str(req.params)),
                        "application/json");
    });
    // ---- local model directory: list / detail / delete ----
    svr.Get("/models/api/local", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        res.set_content(ctx_ref.models->local_models_json(), "application/json");
    });
    svr.Get("/models/api/local/detail", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        std::string file = req.has_param("file") ? req.get_param_value("file") : "";
        res.set_content(ctx_ref.models->local_model_json(file, httplib::detail::params_to_query_str(req.params)),
                        "application/json");
    });
    svr.Post("/models/api/local/delete", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        std::string name;
        try { name = nlohmann::json::parse(req.body).value("name", ""); }
        catch (...) { res.status = 400; res.set_content(error_json("invalid JSON"), "application/json"); return; }
        std::string err;
        if (!ctx_ref.models->delete_local(name, err)) {
            res.status = 400; res.set_content(error_json(err), "application/json"); return;
        }
        res.set_content("{\"ok\":true}", "application/json");
    });

    // ---- RUN: hot-swap the live model + re-point the ai.gguf symlink ----
    svr.Post("/models/api/run", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        std::string name; bool want_link = false;
        try { auto b = nlohmann::json::parse(req.body); name = b.value("name", ""); want_link = b.value("link", false); }
        catch (...) { res.status = 400; res.set_content(error_json("invalid JSON"), "application/json"); return; }
        std::string target, err;
        if (!ctx_ref.models->resolve_local(name, target, err)) {
            res.status = 400; res.set_content(error_json(err), "application/json"); return;
        }
        // Hot-swap under the engine lock (serialised against in-flight chats).
        // The ai.gguf symlink is NOT touched here — a plain Run is an in-memory
        // swap that reverts to the configured --model on restart. Pass
        // link:true (the "Run + slink" button) to also persist the choice.
        bool ok; std::string load_err;
        {
            std::lock_guard<std::mutex> lk(ctx_ref.engine_mu);
            ok = ctx_ref.engine.reload(target);
            if (ok) {
                ctx_ref.load_error.clear();
                ctx_ref.reset_engine_defaults();
                std::string p = ctx_ref.engine.model_path();
                auto slash = p.find_last_of("/\\"); if (slash != std::string::npos) p = p.substr(slash + 1);
                auto dot = p.find_last_of('.');     if (dot != std::string::npos) p = p.substr(0, dot);
                if (!p.empty()) ctx_ref.model_id = p;
            } else load_err = ctx_ref.engine.last_error();
        }
        if (!ok) {
            res.status = 500;
            res.set_content(error_json("failed to load model: " + load_err, "internal_error"), "application/json");
            return;
        }
        bool linked = false; std::string link_err;
        if (want_link) linked = set_model_symlink(args.model_path, target, link_err);
        std::fprintf(stderr, "[easyai-server] hot-swapped model -> %s%s\n",
                     name.c_str(), (want_link && linked) ? " (symlinked as default)" : "");
        nlohmann::ordered_json j{{"ok", true}, {"model", name}, {"model_id", ctx_ref.model_id}, {"linked", linked}};
        if (want_link && !linked) j["link_error"] = link_err;
        res.set_content(j.dump(), "application/json");
    });
    // Point the model symlink (ai.gguf convention) at a local model WITHOUT
    // reloading — makes it the default on the next start; the running model is
    // unchanged. Created at the --model path, targeting the downloaded file.
    svr.Post("/models/api/symlink", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        std::string name;
        try { name = nlohmann::json::parse(req.body).value("name", ""); }
        catch (...) { res.status = 400; res.set_content(error_json("invalid JSON"), "application/json"); return; }
        std::string target, err;
        if (!ctx_ref.models->resolve_local(name, target, err)) {
            res.status = 400; res.set_content(error_json(err), "application/json"); return;
        }
        std::string link_err;
        if (!set_model_symlink(args.model_path, target, link_err)) {
            res.status = 400; res.set_content(error_json(link_err), "application/json"); return;
        }
        std::fprintf(stderr, "[easyai-server] model symlink %s -> %s\n", args.model_path.c_str(), name.c_str());
        nlohmann::ordered_json j{{"ok", true}, {"model", name}, {"link", args.model_path}, {"target", target}};
        res.set_content(j.dump(), "application/json");
    });

    // ---- voice transcription model (whisper ggml-*.bin) ----
    svr.Get("/models/api/stt", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        ordered_json j = stt_status_json(ctx_ref, ctx_ref.models->download_dir());
        auto s = ctx_ref.models->download_status();
        j["download"] = { {"id", s.id}, {"repo", s.repo}, {"filename", s.filename}, {"state", s.state},
                          {"downloaded_bytes", s.downloaded_bytes}, {"total_bytes", s.total_bytes},
                          {"percent", s.percent}, {"error", s.error} };
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/models/api/stt/download", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        std::string name;
        try { name = nlohmann::json::parse(req.body).value("name", ""); }
        catch (...) { res.status = 400; res.set_content(error_json("invalid JSON"), "application/json"); return; }
        if (!stt_safe_name(name)) { res.status = 400; res.set_content(error_json("invalid model name"), "application/json"); return; }
        std::string err; const std::string file = stt_file_for(name);
        int id = ctx_ref.models->start_download_file(kSttHfRepo, file, err);
        if (id < 0) { res.status = 409; res.set_content(error_json(err), "application/json"); return; }
        res.set_content(ordered_json({{"id", id}, {"repo", kSttHfRepo}, {"filename", file}, {"state", "downloading"}}).dump(),
                        "application/json");
    });
    svr.Post("/models/api/stt/run", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        std::string name; bool want_link = false;
        try { auto b = nlohmann::json::parse(req.body); name = b.value("name", ""); want_link = b.value("link", false); }
        catch (...) { res.status = 400; res.set_content(error_json("invalid JSON"), "application/json"); return; }
        if (!stt_safe_name(name)) { res.status = 400; res.set_content(error_json("invalid file name"), "application/json"); return; }
        const std::string target = (std::filesystem::path(ctx_ref.models->download_dir()) / name).string();
        std::error_code ec;
        if (!std::filesystem::is_regular_file(target, ec)) {
            res.status = 400; res.set_content(error_json("no such file: " + name), "application/json"); return;
        }
        bool ok; std::string load_err;
        {
            std::lock_guard<std::mutex> lk(ctx_ref.stt_mu);
            ok = ctx_ref.stt.load(target);
            if (ok) ctx_ref.stt_error.clear(); else load_err = ctx_ref.stt.last_error();
        }
        if (!ok) {
            res.status = 500;
            res.set_content(error_json("failed to load STT model: " + load_err, "internal_error"), "application/json");
            return;
        }
        bool linked = false; std::string link_err;
        if (want_link) linked = set_model_symlink(ctx_ref.stt_model_arg, target, link_err);
        std::fprintf(stderr, "[easyai-server] hot-swapped STT model -> %s%s\n",
                     name.c_str(), (want_link && linked) ? " (symlinked as default)" : "");
        ordered_json j{{"ok", true}, {"model", stt_model_id(ctx_ref)}, {"file", name}, {"linked", linked}};
        if (want_link && !linked) j["link_error"] = link_err;
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/models/api/stt/symlink", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        std::string name;
        try { name = nlohmann::json::parse(req.body).value("name", ""); }
        catch (...) { res.status = 400; res.set_content(error_json("invalid JSON"), "application/json"); return; }
        if (!stt_safe_name(name)) { res.status = 400; res.set_content(error_json("invalid file name"), "application/json"); return; }
        const std::string target = (std::filesystem::path(ctx_ref.models->download_dir()) / name).string();
        std::string link_err;
        if (ctx_ref.stt_model_arg.empty()) {
            res.status = 400;
            res.set_content(error_json("no --stt-model / [STT] model path configured to link"), "application/json");
            return;
        }
        if (!set_model_symlink(ctx_ref.stt_model_arg, target, link_err)) {
            res.status = 400; res.set_content(error_json(link_err), "application/json"); return;
        }
        res.set_content(ordered_json({{"ok", true}, {"file", name}, {"link", ctx_ref.stt_model_arg}, {"target", target}}).dump(),
                        "application/json");
    });
    svr.Post("/models/api/stt/unload", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        { std::lock_guard<std::mutex> lk(ctx_ref.stt_mu); ctx_ref.stt.unload(); ctx_ref.stt_error = "unloaded from /models"; }
        res.set_content("{\"ok\":true}", "application/json");
    });
    svr.Post("/models/api/stt/delete", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        std::string name;
        try { name = nlohmann::json::parse(req.body).value("name", ""); }
        catch (...) { res.status = 400; res.set_content(error_json("invalid JSON"), "application/json"); return; }
        if (!stt_safe_name(name)) { res.status = 400; res.set_content(error_json("invalid file name"), "application/json"); return; }
        const std::string target = (std::filesystem::path(ctx_ref.models->download_dir()) / name).string();
        if (ctx_ref.stt.is_loaded() && stt_canonical(ctx_ref.stt.model_path()) == stt_canonical(target)) {
            res.status = 409; res.set_content(error_json("that STT model is running — unload it first"), "application/json"); return;
        }
        std::error_code ec;
        if (!std::filesystem::remove(target, ec) || ec) {
            res.status = 400; res.set_content(error_json("delete failed: " + (ec ? ec.message() : "no such file")), "application/json"); return;
        }
        res.set_content("{\"ok\":true}", "application/json");
    });

    // ---- download manager (native libcurl → HuggingFace) ----
    svr.Get("/models/api/hf/files", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        std::string repo = req.has_param("repo") ? req.get_param_value("repo") : "";
        std::vector<easyai::ModelsEngine::RepoFile> files; std::string err;
        if (!ctx_ref.models->hf_repo_files(repo, files, err)) {
            res.status = 502; res.set_content(error_json(err, "bad_gateway"), "application/json"); return;
        }
        nlohmann::ordered_json arr = nlohmann::ordered_json::array();
        for (const auto & f : files) arr.push_back({{"path", f.path}, {"size_bytes", f.size_bytes}});
        res.set_content(nlohmann::ordered_json({{"repo", repo}, {"files", arr}}).dump(), "application/json");
    });
    svr.Post("/models/api/download", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        std::string repo, filename;
        try { auto b = nlohmann::json::parse(req.body); repo = b.value("repo", ""); filename = b.value("filename", ""); }
        catch (...) { res.status = 400; res.set_content(error_json("invalid JSON"), "application/json"); return; }
        if (repo.empty()) { res.status = 400; res.set_content(error_json("'repo' is required"), "application/json"); return; }
        std::string err; int id = ctx_ref.models->start_download(repo, filename, err);
        if (id < 0) { res.status = 409; res.set_content(error_json(err), "application/json"); return; }
        res.set_content(nlohmann::ordered_json({{"id", id}, {"repo", repo}, {"state", "downloading"}}).dump(), "application/json");
    });
    svr.Get("/models/api/download/status", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        auto s = ctx_ref.models->download_status();
        nlohmann::ordered_json j{
            {"id", s.id}, {"repo", s.repo}, {"filename", s.filename}, {"state", s.state},
            {"downloaded_bytes", s.downloaded_bytes}, {"total_bytes", s.total_bytes},
            {"percent", s.percent}, {"error", s.error},
        };
        res.set_content(j.dump(), "application/json");
    });
    svr.Post("/models/api/download/cancel", [&](const httplib::Request & req, httplib::Response & res) {
        if (!models_require_auth(ctx_ref, req, res)) return;
        if (!models_ready(res)) return;
        ctx_ref.models->cancel_download();
        res.set_content("{\"ok\":true}", "application/json");
    });

    // Last-chance error handler — never let a thrown exception propagate
    // out of the HTTP layer (httplib would close the socket abruptly).
    svr.set_exception_handler([](const auto & req, auto & res, std::exception_ptr ep) {
        try { if (ep) std::rethrow_exception(ep); }
        catch (const std::exception & e) {
            // Always log to stderr — operators reading journalctl need
            // to see uncaught exceptions / timeouts even without
            // --verbose. The mark_problem() call below also drops a
            // greppable banner into the raw log file.
            std::fprintf(stderr,
                "[easyai-server] EXCEPTION on %s %s from %s:%d : %s\n",
                req.method.c_str(), req.path.c_str(),
                req.remote_addr.c_str(), req.remote_port,
                e.what());
            easyai::log::mark_problem(
                "Server: uncaught exception on %s %s from %s:%d : %s",
                req.method.c_str(), req.path.c_str(),
                req.remote_addr.c_str(), req.remote_port,
                e.what());
            res.status = 500;
            res.set_content(error_json(std::string("uncaught: ") + e.what(),
                                        "internal_error"),
                            "application/json");
        }
    });

    // cpp-httplib hands any read/write timeout (including the long
    // SSE-stream cuts that prompt a "Failed to read connection" on the
    // client side) to its error handler with status 408 Request Timeout
    // when no other handler set the body. Hook it so a timeout doesn't
    // disappear silently from the operator's stderr.
    svr.set_error_handler([](const auto & req, auto & res) {
        if (res.status == 408 || res.status == 504) {
            std::fprintf(stderr,
                "[easyai-server] WARN HTTP %d timeout on %s %s from %s:%d "
                "(check --http-timeout, currently logged in startup banner)\n",
                res.status,
                req.method.c_str(), req.path.c_str(),
                req.remote_addr.c_str(), req.remote_port);
        } else if (res.status >= 500) {
            std::fprintf(stderr,
                "[easyai-server] ERROR HTTP %d on %s %s from %s:%d\n",
                res.status,
                req.method.c_str(), req.path.c_str(),
                req.remote_addr.c_str(), req.remote_port);
        }
    });

    // -------- the built-in voice assistant ------------------------------
    // Its chat goes through the loopback endpoint, so it starts once the
    // listener is up (a thread waits for svr.is_running()) and stops after
    // listen() returns. The hooks lend it the server's Stt / Tts.
    build_assistant_hooks(*ctx, args);
    { std::lock_guard<std::mutex> lk(ctx->assistant_mu); ctx->assistant_cfg = args.assistant; }
    std::atomic<bool> listen_done{false};
    std::thread assistant_starter;
    if (args.assistant.enabled) {
        assistant_starter = std::thread([&ctx_ref, &svr, &listen_done]() {
            while (!svr.is_running() && !listen_done.load(std::memory_order_relaxed))
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            if (listen_done.load(std::memory_order_relaxed)) return;
            std::lock_guard<std::mutex> lk(ctx_ref.assistant_mu);
            std::string err;
            if (!ctx_ref.assistant.start(ctx_ref.assistant_cfg, ctx_ref.assistant_hooks, err)) {
                std::fprintf(stderr, "[easyai-server] assistant: FAILED to start — %s (fix [ASSISTANT] or start it from /models \xe2\x86\x92 Assistant)\n",
                             err.c_str());
            } else {
                const auto & c = ctx_ref.assistant_cfg;
                std::fprintf(stderr, "[easyai-server] assistant: started — say \"hello %s\" (mic %s, speaker %s, wake model %s, tts %s; /models \xe2\x86\x92 Assistant)\n",
                             c.name.c_str(), c.mic.c_str(), c.speaker.c_str(), c.wake_model.c_str(), c.tts.c_str());
            }
        });
    } else {
        std::fprintf(stderr, "[easyai-server] assistant: disabled ([ASSISTANT] enabled = off; turn it on from /models \xe2\x86\x92 Assistant or --assistant-enabled on)\n");
    }

    g_server.store(&svr);
    std::signal(SIGINT,  on_signal);
    std::signal(SIGTERM, on_signal);

    bool ok = svr.listen(args.host.c_str(), args.port);
    g_server.store(nullptr);

    // The assistant first: its thread talks to the listener that just closed.
    listen_done.store(true, std::memory_order_relaxed);
    if (assistant_starter.joinable()) assistant_starter.join();
    {
        std::lock_guard<std::mutex> lk(ctx->assistant_mu);
        if (ctx->assistant.running()) std::fprintf(stderr, "[easyai-server] assistant: stopping\n");
        ctx->assistant.stop();
    }

    // The MODELS engine is owned by `ctx` (unique_ptr); its destructor joins
    // any in-flight download worker when ctx unwinds at the end of main().

    // Wake the metrics ticker so it exits its wait_for promptly, then join.
    g_metrics_stop.store(true, std::memory_order_relaxed);
    g_metrics_cv.notify_all();
    if (metrics_thread.joinable()) metrics_thread.join();

    std::fprintf(stderr, "[easyai-server] %s\n", ok ? "stopped cleanly" : "listen failed");
    return ok ? 0 : 1;
}
