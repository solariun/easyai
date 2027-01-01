#!/usr/bin/env bash
# ============================================================================
# easyai installer — replaces install_llama_server.sh
#
# What this script does:
#   1. Installs build deps (CMake/Ninja/git/pkg-config + libcurl) and the
#      backend SDK that matches your hardware (Vulkan / CUDA / ROCm-HIP).
#   2. Clones llama.cpp + whisper.cpp + easyai (or uses existing sibling dirs).
#   3. Builds easyai (libeasyai + easyai-local + easy-code + easyai-server
#      + easyai-agent + easyai-recipes + easyai-chat + the unit tests, run
#      with ctest) with the selected GPU backend.
#   4. Installs the binaries to $prefix/bin.
#   5. Creates a system user, /var/lib/easyai/{models,workspace,data}, and
#      /etc/easyai/{easyai.ini, system.txt_template, api_key} —
#      out-of-the-box uses the binary's built-in "Deep" prompt; copy
#      system.txt_template to system.txt to activate a custom persona.
#   6. Drops a hardened systemd unit that runs easyai-server with mlock,
#      flash-attn, q8_0 KV cache, Bearer auth, Prometheus /metrics, the
#      audio group (the voice assistant is built into the server) and
#      coredump capture (LimitCORE=infinity + systemd-coredump package).
#      Stale units of earlier installs (easyai-assistant.service,
#      easyai-tts-kokoro.service) and the old easyai-assistant binary are
#      removed on every install / --upgrade.
#   7. (Linux only, optional) AMD-iGPU GTT kernel cmdline tweak; mDNS via
#      avahi; memlock+nofile limits; system swap off.
#
# What this script does NOT need to do (vs the old llama-server installer):
#   - No transparent proxy: easyai's HTTP layer already does the OpenAI-
#     compatible /v1/chat/completions itself.
#   - No SearXNG: search_web is a built-in tool that scrapes DuckDuckGo
#     directly via libcurl.
#   - No MCP bridge: tools live inside easyai-server and are auto-registered.
#   - No webui rebrand: the webui is a self-contained file embedded in the
#     binary (--webui-title would have nothing to patch).
#
# Linux / Debian target. The build itself works anywhere; this *installer*
# uses apt-get + systemd. macOS users: see the project README for the manual
# build matrix.
#
# Usage:
#   ./install_easyai_server.sh                       # full setup
#   ./install_easyai_server.sh --model /path/to.gguf # required for first run
#   ./install_easyai_server.sh --backend vulkan      # force backend
#   ./install_easyai_server.sh --service-port 8080
#   ./install_easyai_server.sh --service-host 0.0.0.0
#   ./install_easyai_server.sh --mdns-hostname my-ai # box becomes my-ai.local
#                                                    # default: current system
#                                                    # hostname (so <host>.local
#                                                    # — e.g. ai-pro → ai-pro.local)
#                                                    # ignored under --no-avahi
#   ./install_easyai_server.sh --ctx-size 32768   # default 524288 (512 K)
#   ./install_easyai_server.sh --gtt 27            # GiB an AMD built-in chip may use IN ALL
#                                                    # (BIOS share + GTT; default 27, reboot to apply)
#   ./install_easyai_server.sh --ngl 99            # GPU layers (-1=auto, 0=CPU)
#   ./install_easyai_server.sh --no-mlock --use-mmap
#   ./install_easyai_server.sh --temperature 0.2 --top-k 50 --min-p 0.03
#   ./install_easyai_server.sh --preset auto --reasoning-effort max  # [ENGINE] defaults
#   ./install_easyai_server.sh --repeat-penalty 1.04 --frequency-penalty 0.05
#   ./install_easyai_server.sh --rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 131072
#   ./install_easyai_server.sh --split-mode none       # none|layer|row|tensor
#   ./install_easyai_server.sh --http-timeout 86400   # default 24h, matches cli
#   ./install_easyai_server.sh --webui-title "AI Box"
#   ./install_easyai_server.sh --webui-icon /path/to/logo.svg   # ico|png|svg|gif|jpg|webp
#   ./install_easyai_server.sh --webui-password 's3cret'  # /models gate (default 0000)
#   ./install_easyai_server.sh --upgrade             # git pull of easyai, llama.cpp and
#                                                    #   whisper.cpp at the tested pins, every
#                                                    #   submodule down the line at the commit
#                                                    #   easyai records, then rebuild (a pull
#                                                    #   that changes this script restarts it)
#   ./install_easyai_server.sh --force               # CLEAN-SLATE rewrite:
#                                                    #   - easyai.ini backed up
#                                                    #     to .bak then replaced
#                                                    #   - systemd unit stopped,
#                                                    #     disabled, removed
#                                                    #   - ENTIRE drop-in dir
#                                                    #     (.service.d/*) wiped
#                                                    #     incl. operator-edited
#                                                    #     override.conf
#                                                    #   - systemctl reset-failed
#                                                    #     so a fresh unit isn't
#                                                    #     blocked by prior
#                                                    #     StartLimitBurst gate
#                                                    #   - new unit written
#                                                    #   - daemon-reload
#                                                    # Use this after changing
#                                                    # installer defaults OR to
#                                                    # recover a corrupted unit.
#                                                    # system.txt is NOT touched
#                                                    # (only the template ships).
#   ./install_easyai_server.sh --enable-now          # systemctl start now
#   ./install_easyai_server.sh --enable-verbose      # bake --verbose into ExecStart (noisy)
#   ./install_easyai_server.sh --llama-ref latest    # track llama.cpp main instead of the
#                                                    #   tested pin (default: sha in llama_ref
#                                                    #   below; also --whisper-ref)
#   ./install_easyai_server.sh --no-whisper          # skip voice transcription (whisper.cpp)
#   ./install_easyai_server.sh --no-assistant        # write [ASSISTANT] enabled = off (the voice assistant
#                                                    #   built into easyai-server: "hello max" on the box's
#                                                    #   mic/speaker; --with-assistant; --assistant-name max)
#   ./install_easyai_server.sh --no-piper            # skip piper TTS (the fallback voice)
#   ./install_easyai_server.sh --no-kokoro           # skip Kokoro-82M, the natural voice (in-process C++,
#                                                    #   onnxruntime lib + espeak-ng; --kokoro-voice-pt pm_santa;
#                                                    #   --ort-version 1.31.1 picks another onnxruntime release)
#   ./install_easyai_server.sh --stt-model small     # whisper model to download (default
#                                                    #   large-v3-turbo-q5_0, 547 MB; "none" = skip)
#   ./install_easyai_server.sh --tls                 # self-signed https (browser microphone on
#                                                    #   a LAN host needs https or localhost)
#   ./install_easyai_server.sh --no-llama-tools      # skip the llama.cpp tool
#                                                    # binaries (llama-cli,
#                                                    # llama-server,
#                                                    # llama-gguf-split,
#                                                    # llama-quantize,
#                                                    # llama-bench, ...).
#                                                    # default: they are
#                                                    # built and installed to
#                                                    # $prefix/bin alongside
#                                                    # easyai-server.
#   ./install_easyai_server.sh --mtp                 # bake --spec-type draft-mtp
#                                                    # --spec-draft-n-max 6 into
#                                                    # ExecStart. Only for MTP-
#                                                    # trained models (DeepSeek
#                                                    # V3, MimoVL, etc.); plain
#                                                    # models won't load.
#   ./install_easyai_server.sh --mtp --mtp-n-max 8   # override the draft window
#   ./install_easyai_server.sh --no-rocm-install     # skip auto-install of the
#                                                    # ROCm SDK when --backend
#                                                    # hip is used. Default:
#                                                    # ON for AMD-CPU boxes —
#                                                    # the installer adds the
#                                                    # repo.radeon.com APT repo
#                                                    # (noble pinned on non-LTS
#                                                    # Ubuntu like 25.10), then
#                                                    # apt-installs the minimal
#                                                    # HIP set (rocm-hip-runtime
#                                                    # + rocm-hip-sdk + rocblas
#                                                    # + hipblas + rocm-device-
#                                                    # libs, ~5 GB, NOT the full
#                                                    # ~25 GB ROCm meta-pkg).
#                                                    # /etc/profile.d/rocm.sh
#                                                    # is dropped so /opt/rocm/
#                                                    # bin is on PATH for every
#                                                    # shell. AMDGPU_TARGETS is
#                                                    # auto-detected from
#                                                    # rocminfo and passed to
#                                                    # cmake (e.g. gfx1151 on
#                                                    # Strix Point / 890M).
#                                                    # Skipped on non-AMD CPU,
#                                                    # non-hip backend, non-
#                                                    # Ubuntu distro, or if
#                                                    # hipcc is already on PATH.
#   ./install_easyai_server.sh --rocm-version 6.4    # override ROCm repo version
#                                                    # (default 6.4). Bump when
#                                                    # newer ROCm lands or pin
#                                                    # to an older series for
#                                                    # reproducibility.
#   ./install_easyai_server.sh --no-tdp-unlock       # skip the Ryzen TDP unlock.
#                                                    # Default: ON for AMD Ryzen
#                                                    # CPUs — the installer
#                                                    # builds ryzenadj from
#                                                    # source (no apt package
#                                                    # exists), drops a systemd
#                                                    # oneshot + a 60 s timer
#                                                    # under easyai-tdp.{service,
#                                                    # timer}, and reapplies
#                                                    # STAPM/PPT/SLOW/FAST = 54 W
#                                                    # plus Tctl = 95 °C on every
#                                                    # boot AND every 60 s
#                                                    # (ryzenadj limits drift back
#                                                    # after C6/sleep on some
#                                                    # platforms — the timer
#                                                    # keeps them pinned). The
#                                                    # 54 W cap matches the
#                                                    # HX 370's spec limit;
#                                                    # check `sensors` under
#                                                    # load and back off via
#                                                    # --tdp-watts if the box
#                                                    # throttles past 95 °C.
#                                                    # Skipped on non-AMD CPUs.
#   ./install_easyai_server.sh --tdp-watts 45        # cap STAPM/PPT/SLOW/FAST
#                                                    # in watts (default 54).
#                                                    # ryzenadj uses mW under
#                                                    # the hood — we multiply
#                                                    # by 1000 for you.
#   ./install_easyai_server.sh --tdp-tctl 90         # Tctl junction temp cap
#                                                    # in °C (default 95). Lower
#                                                    # values throttle sooner;
#                                                    # raise only if cooling is
#                                                    # confirmed adequate.
#   ./install_easyai_server.sh --no-vulkan-sdk       # Vulkan: build with the
#                                                    # distro glslc only. By
#                                                    # default a glslc that lacks
#                                                    # a llama.cpp shader feature
#                                                    # (int8 dot product, bf16,
#                                                    # fp8, fp4) is replaced by
#                                                    # the pinned LunarG SDK's
#                                                    # (x86_64, sha256-checked,
#                                                    # ~350 MB download, only
#                                                    # glslc kept in
#                                                    # ~/opt/vulkan-sdk).
#   ./install_easyai_server.sh --vulkan-sdk 1.4.363.1 # pick the SDK version.
#   ./install_easyai_server.sh --no-service          # build/install only
#   ./install_easyai_server.sh --uninstall           # take easyai out of the system: service,
#                                                    #   programs, libraries, system hooks, the
#                                                    #   GPU memory limit. KEEPS the models, the
#                                                    #   settings (/etc/easyai) and the data
#                                                    #   (/var/lib/easyai: RAG notes, workspace).
#                                                    #   Shows what goes and what stays, then asks.
#   ./install_easyai_server.sh --uninstall-all       # the same, and DELETES the models, settings
#                                                    #   and data too, with the service user
#   ./install_easyai_server.sh --uninstall -y        # -y / --yes: do not ask (uninstall only)
#   ./install_easyai_server.sh -h                    # show this help
# ============================================================================

set -euo pipefail

# ---------- run from a private copy ------------------------------------------
# --upgrade pulls the easyai checkout, and this script lives in it. bash
# reads a script while it runs, so a file that changes underneath executes a
# mix of old and new lines: on 2026-10-21 the June installer pulled itself to
# the October one and finished with the June INI (no [STT]/[TTS]/[ASSISTANT]),
# no whisper.cpp and no pinned llama.cpp. Two guards:
#   1. the script copies itself to a temporary file and runs from the copy,
#      which no pull can touch;
#   2. right after the pull it compares the checkout's installer with the
#      running copy and, when they differ, starts the new installer once with
#      the same arguments (see "self-upgrade" below).
easyai_install_args=("$@")
easyai_install_origin="${EASYAI_INSTALL_ORIGIN:-$(readlink -f "${BASH_SOURCE[0]}")}"
if [[ -z "${EASYAI_INSTALL_COPY:-}" ]]; then
    easyai_install_copy="$(mktemp -t install_easyai_server.XXXXXX)"
    cp "$easyai_install_origin" "$easyai_install_copy"
    EASYAI_INSTALL_COPY="$easyai_install_copy" EASYAI_INSTALL_ORIGIN="$easyai_install_origin" \
        exec bash "$easyai_install_copy" ${easyai_install_args[@]+"${easyai_install_args[@]}"}
fi
trap 'rm -f "$EASYAI_INSTALL_COPY"' EXIT

# ---------- defaults --------------------------------------------------------
src_root="${src_root:-$HOME/opt}"
easyai_dir="$src_root/easyai"
llama_dir="$src_root/llama.cpp"
whisper_dir="$src_root/whisper.cpp"
easyai_repo="${easyai_repo:-https://github.com/solariun/easyai.git}"
llama_repo="${llama_repo:-https://github.com/ggml-org/llama.cpp.git}"
whisper_repo="${whisper_repo:-https://github.com/ggml-org/whisper.cpp.git}"
easyai_ref=""                                 # empty = main; pass --ref <sha|tag>
# llama.cpp and whisper.cpp are pinned to the upstream commits easyai was
# last built and tested against (see spec.md "llama.cpp API port"). Upstream
# changes the common/chat API without notice; a floating main broke the
# Linux build on 2026-10-15, and again on 2026-12-31 (one changed call).
# --llama-ref latest / --whisper-ref latest track upstream main instead
# (your build, your risk). There is no --latest any more (2026-12-31):
# --upgrade is the one way to update, and it builds what was tested.
llama_ref="6ea86e84164929ef675bc0dbbfaef131f9117427"      # 2026-12-31; --llama-ref <sha|tag|latest>
whisper_ref="0c7be696371069e0baa2515ed7aa08d5a5473aa6"    # 2026-10-12; --whisper-ref <sha|tag|latest>

install_prefix="/usr"
backend="auto"                                # auto|vulkan|cuda|hip|cpu
gtt_gb=27                                     # --gtt: GiB an AMD iGPU may use IN ALL = the share the BIOS
                                              # set aside + what it borrows from Linux (GTT, ttm.pages_limit)
jobs="$(nproc 2>/dev/null || echo 4)"

do_install=1                                  # apt-get install deps
do_build=1
do_groups=1                                   # add user to render+video
do_limits=1                                   # /etc/security/limits.d for mlock
do_swap="off"                                 # off|tune|"" (keep)
do_kernel=1                                   # AMD iGPU GTT cmdline
do_service=1
do_force_service=0
do_force=0                                    # --force: superset of
                                              # --force-service; also rewrites
                                              # /etc/easyai/easyai.ini even if
                                              # it already exists.  Use after
                                              # changing installer defaults to
                                              # propagate them to the box.
                                              # The active system.txt is no
                                              # longer installed — only the
                                              # template — so --force does not
                                              # touch it.
do_enable_now=0
do_avahi=1
do_presets=1                                  # symlink easy-code → /usr/bin/ai
do_model=1
do_upgrade=0
do_uninstall=0                                # --uninstall (1) keeps models/settings/data; --uninstall-all (2) deletes them
assume_yes=0                                  # -y / --yes: uninstall without asking
copy_model=0
do_rocm_install=1                             # auto-install minimal ROCm SDK
                                              # (rocm-hip-runtime + rocm-hip-
                                              # sdk + rocblas + hipblas +
                                              # rocm-device-libs) when CPU is
                                              # AMD AND --backend hip ends up
                                              # selected. Adds repo.radeon.com
                                              # APT repo (pinned to noble on
                                              # non-LTS Ubuntu like 25.10
                                              # because AMD only publishes for
                                              # LTS). The installer's existing
                                              # "assuming rocm-dev installed"
                                              # warn becomes a real install.
                                              # Set 0 via --no-rocm-install.
rocm_version="6.4"                            # ROCm series for the APT repo
                                              # URL. Bump as new releases land
                                              # (https://repo.radeon.com/rocm/
                                              # apt/<ver>) or override with
                                              # --rocm-version.
do_tdp_unlock=1                               # auto-unlock TDP on AMD Ryzen.
                                              # Builds ryzenadj from source
                                              # (no apt package), installs to
                                              # /usr/local/bin, drops a oneshot
                                              # systemd unit + 60 s timer that
                                              # reapplies the limits on every
                                              # boot and every 60 s (ryzenadj
                                              # values can drift back after
                                              # C6/sleep on some platforms;
                                              # the timer keeps them pinned).
                                              # Skipped on non-AMD CPUs. Set
                                              # 0 via --no-tdp-unlock.
tdp_watts=54                                  # STAPM / PPT-SLOW / PPT-FAST
                                              # cap in W (HX 370 spec limit).
                                              # Converted to mW for ryzenadj.
                                              # Override with --tdp-watts.
tdp_tctl=95                                   # Tctl junction temp cap in °C.
                                              # 95 = chip max; lower throttles
                                              # earlier. Override --tdp-tctl.
do_vulkan_sdk=1                               # Vulkan builds compile EVERY shader
                                              # feature llama.cpp tests for (int8
                                              # dot product, bf16, fp8, fp4,
                                              # coopmat, coopmat2). When the
                                              # distro glslc cannot compile one,
                                              # the pinned LunarG SDK's glslc is
                                              # fetched (x86_64, sha256-checked,
                                              # only bin/glslc kept) into
                                              # $src_root/vulkan-sdk/<version>.
                                              # 0 via --no-vulkan-sdk.
vulkan_sdk_version="1.4.363.1"                # LunarG SDK of that glslc (2026-11-03).
                                              # --vulkan-sdk <ver> picks another;
                                              # sha256 pins: vulkan_sdk_sha256().
do_whisper=1                                 # clone ../whisper.cpp so the
                                              # server gets voice transcription
                                              # (POST /v1/audio/transcriptions,
                                              # mic chip). --no-whisper skips
                                              # it; the route then answers 503.
do_llama_tools=1                              # also build + install
                                              # llama.cpp's CLI tools
                                              # (llama-cli, llama-server,
                                              # llama-gguf-split,
                                              # llama-quantize, llama-bench,
                                              # llama-tokenize,
                                              # llama-imatrix,
                                              # llama-perplexity, ...) so
                                              # the AI box has the full
                                              # llama.cpp tool surface
                                              # next to easyai-server. Set
                                              # to 0 via --no-llama-tools
                                              # for a faster rebuild when
                                              # iterating on easyai itself.

# easyai-server runtime config (compiled into the unit file)
service_user="easyai"
service_group="easyai"
service_home="/var/lib/easyai"
service_model_dir="$service_home/models"
service_model_link="ai.gguf"
service_stt_link="stt.bin"                    # [STT] model symlink; /models → Voice → Slink re-points it
stt_model="large-v3-turbo-q5_0"               # whisper model downloaded at install into
                                              # $service_model_dir as ggml-<name>.bin and
                                              # linked as stt.bin. "none" = no download
                                              # (pick one later from /models). --stt-model.
stt_hf_repo="ggerganov/whisper.cpp"
stt_lfs_pointer_max_bytes=4096                # a Git LFS pointer file is ~130 bytes; real weights are MBs
do_assistant=1                                # [ASSISTANT] enabled = on: the voice assistant built into
                                              # easyai-server listens on the box's own mic and speaker
                                              # ("hello max"). Needs whisper. --no-assistant writes enabled = off
                                              # (the dashboard /models → Assistant turns it on later).
assistant_name="max"                          # --assistant-name <name>: wake word "hello <name>" / "olá <name>"
assistant_name_set=0                          # 1 when --assistant-name was given: an existing INI takes it too
wake_model="base"                             # small whisper for the wake word (ggml-base.bin, 142 MB; tiny
                                              # mishears a pt-BR "olá max" too often)
do_piper=1                                    # piper TTS for POST /v1/audio/speech (male voices: pt_BR faber,
                                              # en_US ryan). --no-piper → the server has no voice (503).
piper_version="2023.11.14-2"                  # github.com/rhasspy/piper release
piper_dir="/opt/easyai/piper"
tts_dir="$service_home/tts"
piper_voices_base="https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"
piper_voice_pt="pt/pt_BR/faber/medium/pt_BR-faber-medium"
piper_voice_en="en/en_US/ryan/medium/en_US-ryan-medium"
do_kokoro=1                                   # Kokoro-82M: the natural voice behind /v1/audio/speech, run
                                              # in-process by easyai-server (C++; onnxruntime + espeak-ng
                                              # opened at run time). piper stays as fallback. --no-kokoro skips.
ort_version="1.32.0"                          # github.com/microsoft/onnxruntime release (shared library only);
                                              # --ort-version <x.y.z>. Releases with a sha256 pin: see ort_sha256
                                              # below; any other downloads with an "unverified" warning.
ort_dir="/opt/easyai/onnxruntime"
kokoro_files_base="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
kokoro_voice_pt="pm_alex"                     # pt-BR male (pm_santa is the other one)
kokoro_voice_en="am_michael"                  # en-US male (bm_george for en-GB)
do_tls=0                                      # --tls: generate a self-signed certificate
                                              # (CN=<mdns-hostname>.local) under $config_dir
                                              # and enable [SERVER] tls_cert/tls_key so the
                                              # chat's mic chip works from other machines.
service_workspace="$service_home/workspace"
service_data_dir="$service_home/data"          # /models dashboard catalog cache (easyai_hf_catalog.json)
service_host="0.0.0.0"
service_port=80                                # matches install_llama_server.sh default
service_alias="EasyAi"
service_name="easyai-server.service"
# mDNS / kernel hostname. We rename the system hostname here so the box
# advertises as `<mdns_hostname>.local` via avahi. Default mirrors the
# current system hostname so the box keeps the name the operator has
# already given it (e.g. host `ai-pro` → `ai-pro.local`, host `ai` →
# `ai.local`, host `xx` → `xx.local`). Pass --mdns-hostname to override.
# Skipped entirely when --no-avahi is passed (operator keeps their
# existing hostname and falls back to LAN-IP).
mdns_hostname="$(hostname -s 2>/dev/null || hostname)"

config_dir="/etc/easyai"
# By default the binary's built-in "Deep" prompt wins (no system_file
# set in the INI).  We drop a documented TEMPLATE next to it that the
# operator can copy/edit/rename to take over: `system.txt_template`.
# Out-of-the-box: only the template ships; the active system.txt is
# NOT created so the built-in default persona is what the server uses.
# Operators who want a custom prompt:
#     sudo cp system.txt_template system.txt
#     sudo $EDITOR system.txt                # tweak as needed
#     # uncomment SERVER.system_file in /etc/easyai/easyai.ini
#     sudo systemctl restart easyai-server
system_template_file="$config_dir/system.txt_template"
system_file="$config_dir/system.txt"  # NOT created by default; path used by INI hint only
api_key_file="$config_dir/api_key"
external_tools_dir="$config_dir/external-tools"
ini_file="$config_dir/easyai.ini"
# Central INI config — auth for /mcp ([MCP_USER]) plus reserved sections
# for future server-wide config. Always passed to the server via
# --config; missing-file = MCP open (default for fresh installs).
# We always pass --external-tools to the server. An empty dir is a
# normal state (no extra tools); operators add EASYAI-*.tools files
# without touching the systemd unit.

# RAG — the agent's persistent registry / long-term memory.
# Lives under /var/lib (mutable state) rather than /etc (config),
# because the AGENT writes here at runtime — operator config goes
# in /etc, agent-generated state goes in /var/lib (FHS).
rag_dir="/var/lib/easyai/rag"

# 512 K context window — sized for long agentic flows, deep research,
# and whole-codebase work on the AI box.  Exactly the window a 128 K-
# trained model reaches under the --rope-scaling yarn + --rope-scale 4
# + --yarn-orig-ctx 131072 defaults below (128 K × 4 = 512 K).  The
# shipped [MODEL_*] profiles inherit this; override with --ctx-size.
ctx_size=524288
# --ngl 99: force all layers onto GPU.  The research/coding agent
# workload assumes a GPU with enough VRAM to hold the full model.
# Use --ngl -1 for auto-fit or --ngl 0 for CPU-only.
ngl=99
webui_title="EasyAi"                          # --webui-title <text>
webui_icon=""                                 # --webui-icon <path/to/.ico|.png|.svg|.gif|.jpg|.webp>
webui_icon_dest="$config_dir/favicon"         # final installed path under /etc/easyai
webui_password="0000"                         # --webui-password <text>; gates the /models
                                              # dashboard. Default 0000 — CHANGE for
                                              # anything past a trusted LAN. Empty = open.
# Threads: 8 (sweet spot for Strix Point / Ryzen AI 9 HX 370 with most
# layers on iGPU). The production AI box was hardcoded at 16 originally;
# llama-bench on the 890M with an 80B MoE running ngl=99 reproduced the
# same tps at 8 threads as at 16 — the extra 8 just contend with
# sampling / KV management / network paths that still run on CPU.
# Operators with dense models running CPU-side (or no GPU offload at
# all) should override to physical core count via --threads /
# --threads-batch.
n_threads_default=8
n_threads_batch_default=8
preset="auto"                                 # written ACTIVE into [ENGINE]. "auto" =
                                              # impose no preset (model default); clients
                                              # drive sampling. A CONCRETE preset
                                              # (precise/balanced/creative/wild/
                                              # deterministic) is authoritative — it
                                              # overrides per-request temperature/top_p/
                                              # top_k and inline presets.
reasoning_effort="max"                        # written ACTIVE into [ENGINE]. auto|low|
                                              # medium|high|xhigh|max|minimal. "auto" omits
                                              # the field (model default); "max" = deepest
                                              # level the template accepts. A per-request
                                              # reasoning_effort body field always wins.
thinking="on"
enable_metrics=1
enable_flash_attn=1
enable_verbose=1                              # writes verbose=on into the INI;
                                              # operator's primary debug switch
mtp=0                                         # --mtp: bake --spec-type draft-mtp
                                              # --spec-draft-n-max 6 into ExecStart
                                              # (only meaningful for MTP-trained
                                              # models — DeepSeek V3, MimoVL, etc.)
mtp_n_max=6                                   # --mtp-n-max <n>: override the draft
                                              # window when --mtp is on
cache_type_k="q8_0"                           # K cache: q8_0 — attention scores
                                              # need precision; quantizing K hurts
                                              # more than V
cache_type_v="q8_0"                           # V cache: q8_0 too — symmetric with K.
                                              # The asymmetric q8/q4 split saves
                                              # ~25 % KV memory but loses quality
                                              # on long agentic flows; production
                                              # tuning on the AI box settled on
                                              # symmetric q8 for both halves
mlock=1                                       # pin small CPU residue (embeddings,
                                              # scratch) — most weights are on GPU.
# no_mmap=1 forces an anonymous-memory load of the GGUF (no kernel
# mmap).  Paired with mlock=1, every weight page is pinned in RAM with
# no file-backing — eliminates the kernel's hint-driven eviction
# during long-running agentic sessions on the production AI box.
# Costs a few GB of load-time RSS peak but stabilises latency once
# warm.  Set no_mmap=0 to reclaim that peak on hosts where RAM is
# tight or the model is loaded from a slow disk.
no_mmap=1
# HTTP read+write timeout for the listen socket AND the MCP-client connection.
# 86400 (24 h) matches easy-code's default --timeout, so multi-hour agentic
# sessions don't get cut by either side.  Reduce for public-facing servers
# where slow-loris resilience matters more than long-thinking-turn support.
http_timeout=86400
# RoPE / YaRN context extension — needed when ctx_size exceeds the
# model's native training context. "yarn" scaling with scale=4 and
# yarn_orig_ctx=131072 stretches a 128K-trained model to the 512K
# ctx_size above (128K × 4). The shipped [MODEL_*] profiles inherit
# these; uncomment a profile's knobs to scale it differently.
rope_scaling="yarn"
rope_freq_scale="4"
yarn_orig_ctx=131072
# GPU split mode: none=single GPU, layer=split layers across GPUs (default
# in llama.cpp), row=tensor parallelism, tensor=full tensor parallelism.
# "none" is correct for single-GPU / iGPU systems.
split_mode="none"
# Sampling defaults written into [ENGINE] ACTIVE (not commented).
# These are the BASELINE — intentionally loose so the engine works
# acceptably with any model out of the box. Per-model tuning lives
# in [MODEL_<pattern>] sections which override these when the loaded
# model name matches. presence_penalty=1.5 is the anti-loop safety
# net for generic MoE/thinking models; model-specific profiles
# (Qwen3-Coder-Next, Qwen3.6, DeepSeek) lower or zero it.
# max_tokens=12288 caps a single response turn (code rarely exceeds
# this; runaway loops are caught earlier).
# Override per-workload via --temperature / --top-p / --top-k /
# --min-p / --presence-penalty / --repeat-penalty / --frequency-penalty.
temperature="1.0"
top_p="0.95"
top_k=20
min_p="0.0"
repeat_penalty="1.0"
presence_penalty="1.5"
frequency_penalty="0.05"
max_tokens=12288
api_key=""                                    # leave empty to skip auth (open server)

model_src=""                                  # required when --no-model NOT passed

# ---------- arg parsing -----------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --src-root)         src_root="$2"; easyai_dir="$src_root/easyai"; llama_dir="$src_root/llama.cpp"; whisper_dir="$src_root/whisper.cpp"; shift 2 ;;
        --easyai-dir)       easyai_dir="$2"; shift 2 ;;
        --llama-dir)        llama_dir="$2"; shift 2 ;;
        --easyai-repo)      easyai_repo="$2"; shift 2 ;;
        --llama-repo)       llama_repo="$2"; shift 2 ;;
        --ref)              easyai_ref="$2"; shift 2 ;;
        --llama-ref)        llama_ref="$2"; shift 2 ;;
        --whisper-ref)      whisper_ref="$2"; shift 2 ;;
        --prefix)           install_prefix="$2"; shift 2 ;;
        --backend)          backend="$2"; shift 2 ;;
        --gtt)              gtt_gb="$2"; shift 2 ;;
        -j|--jobs)          jobs="$2"; shift 2 ;;
        --no-install)       do_install=0; shift ;;
        --no-build)         do_build=0; shift ;;
        --no-groups)        do_groups=0; shift ;;
        --no-limits)        do_limits=0; shift ;;
        --no-kernel)        do_kernel=0; shift ;;
        --no-service)       do_service=0; shift ;;
        --no-model)         do_model=0; shift ;;
        --no-avahi)         do_avahi=0; shift ;;
        --no-presets)       do_presets=0; shift ;;
        --no-llama-tools)   do_llama_tools=0; shift ;;
        --no-whisper)       do_whisper=0; shift ;;
        --with-whisper)     do_whisper=1; shift ;;
        --no-assistant)     do_assistant=0; shift ;;
        --with-assistant)   do_assistant=1; shift ;;
        --assistant-name)   assistant_name="$2"; assistant_name_set=1; shift 2 ;;
        --no-piper)         do_piper=0; shift ;;
        --no-kokoro)        do_kokoro=0; shift ;;
        --kokoro-voice-pt)  kokoro_voice_pt="$2"; shift 2 ;;
        --kokoro-voice-en)  kokoro_voice_en="$2"; shift 2 ;;
        --ort-version)      ort_version="$2"; shift 2 ;;
        --stt-model)        stt_model="$2"; shift 2 ;;
        --tls)              do_tls=1; shift ;;
        --no-tls)           do_tls=0; shift ;;
        --with-llama-tools) do_llama_tools=1; shift ;;
        --no-lemonade|--with-lemonade)  # Lemonade Server is no longer installed (2026-11-21); accepted so old command lines still run
                            echo "$1: ignored — the installer no longer installs Lemonade Server" >&2; shift ;;
        --no-rocm-install)  do_rocm_install=0; shift ;;
        --with-rocm-install) do_rocm_install=1; shift ;;
        --rocm-version)     rocm_version="$2"; shift 2 ;;
        --no-tdp-unlock)    do_tdp_unlock=0; shift ;;
        --with-tdp-unlock)  do_tdp_unlock=1; shift ;;
        --tdp-watts)        tdp_watts="$2"; shift 2 ;;
        --tdp-tctl)         tdp_tctl="$2"; shift 2 ;;
        --no-vulkan-sdk)    do_vulkan_sdk=0; shift ;;
        --vulkan-sdk)       vulkan_sdk_version="$2"; do_vulkan_sdk=1; shift 2 ;;
        --no-swap)          do_swap="off"; shift ;;
        --swap-tune)        do_swap="tune"; shift ;;
        --keep-swap)        do_swap=""; shift ;;
        --upgrade)          do_upgrade=1; shift ;;
        --uninstall)        [[ $do_uninstall -eq 2 ]] || do_uninstall=1; shift ;;
        --uninstall-all)    do_uninstall=2; shift ;;
        -y|--yes)           assume_yes=1; shift ;;
        --latest)           echo "--latest is gone: --upgrade updates easyai, llama.cpp, whisper.cpp and every submodule to the tested versions; --llama-ref latest tries the newest llama.cpp" >&2; exit 2 ;;
        --enable-now)       do_enable_now=1; shift ;;
        --no-enable)        do_enable_now=0; shift ;;
        --force-service)    do_force_service=1; shift ;;
        --force)            do_force=1; do_force_service=1; shift ;;
        --service-host)     service_host="$2"; shift 2 ;;
        --service-port)     service_port="$2"; shift 2 ;;
        --mdns-hostname)    mdns_hostname="$2"; shift 2 ;;
        --alias)            service_alias="$2"; shift 2 ;;
        --ctx-size)         ctx_size="$2"; shift 2 ;;
        --ngl|--n-gpu-layers) ngl="$2"; shift 2 ;;
        --threads)          n_threads_default="$2"; shift 2 ;;
        --threads-batch)    n_threads_batch_default="$2"; shift 2 ;;
        --preset)           preset="$2"; shift 2 ;;
        --reasoning-effort) reasoning_effort="$2"; shift 2 ;;
        --thinking)         thinking="$2"; shift 2 ;;
        --no-metrics)       enable_metrics=0; shift ;;
        --no-flash-attn)    enable_flash_attn=0; shift ;;
        --enable-verbose)   enable_verbose=1; shift ;;
        --no-verbose)       enable_verbose=0; shift ;;
        --cache-type-k)     cache_type_k="$2"; shift 2 ;;
        --cache-type-v)     cache_type_v="$2"; shift 2 ;;
        --no-mlock)         mlock=0; shift ;;
        --use-mmap)         no_mmap=0; shift ;;
        --no-mmap)          no_mmap=1; shift ;;
        --repeat-penalty)   repeat_penalty="$2"; shift 2 ;;
        --presence-penalty) presence_penalty="$2"; shift 2 ;;
        --frequency-penalty) frequency_penalty="$2"; shift 2 ;;
        --temperature)      temperature="$2"; shift 2 ;;
        --top-p)            top_p="$2"; shift 2 ;;
        --top-k)            top_k="$2"; shift 2 ;;
        --min-p)            min_p="$2"; shift 2 ;;
        --max-tokens)       max_tokens="$2"; shift 2 ;;
        --http-timeout)     http_timeout="$2"; shift 2 ;;
        --rope-scaling)     rope_scaling="$2"; shift 2 ;;
        --rope-scale)       rope_freq_scale="$2"; shift 2 ;;
        --yarn-orig-ctx)    yarn_orig_ctx="$2"; shift 2 ;;
        --split-mode)       split_mode="$2"; shift 2 ;;
        # Numeric sampling/timeout values are written into easyai.ini
        # via heredoc.  We interpolate them as-is, so anything other
        # than a number could sneak a newline or extra "key = value"
        # pair into the INI (e.g. injecting "allow_bash = on" via a
        # crafted --temperature).  Validate up front; arg parsing
        # already scoped each value to one argv slot, so we only need
        # to constrain content shape here.
        --api-key)          api_key="$2"; shift 2 ;;
        --model)            model_src="$2"; shift 2 ;;
        --copy-model)       copy_model=1; shift ;;

        # ---- install_llama_server.sh drop-in compat ----------------------
        # These were the proxy / SearXNG / MCP / spec-decoding / webui-rebrand
        # knobs of the old installer.  They're accepted here so existing
        # provisioning scripts keep working unchanged; most are no-ops because
        # the corresponding feature is now built into easyai-server.
        --source-dir)       easyai_dir="$2"; shift 2 ;;   # alias for --easyai-dir
        --with-mcp|--no-mcp)
            warn "$1: ignored — easyai bundles search_web/fetch_web as built-in tools"
            shift ;;
        --webui-title)      webui_title="$2"; shift 2 ;;
        --webui-icon)       webui_icon="$2";  shift 2 ;;
        --webui-password)   webui_password="$2"; shift 2 ;;
        --thinking-budget)
            warn "--thinking-budget: not yet supported in easyai (use --thinking on/off + --max-tokens at runtime)"
            shift 2 ;;
        --draft-model|--draft-max|--draft-min)
            warn "$1: classic draft-model speculative decoding not wired up in easyai — flag ignored. For MTP-trained models, pass --mtp instead."
            shift 2 ;;
        --no-draft)
            warn "--no-draft: ignored (speculative decoding is off by default in easyai; pass --mtp to enable MTP)"
            shift ;;
        --mtp)
            # Bake `--spec-type draft-mtp --spec-draft-n-max $mtp_n_max`
            # into ExecStart. Only meaningful when the served model was
            # trained with MTP heads (DeepSeek V3, MimoVL, etc.); other
            # models will refuse to load or run plain autoregressive.
            mtp=1
            shift ;;
        --mtp-n-max)
            mtp_n_max="$2"
            if [[ ! "$mtp_n_max" =~ ^[0-9]+$ ]] || (( mtp_n_max < 1 )); then
                die "--mtp-n-max: expected positive integer, got: $(printf '%q' "$mtp_n_max")"
            fi
            shift 2 ;;
        --list-tags)
            # Mirror the original installer's behaviour: list recent tags of the
            # easyai repo instead of llama.cpp's.
            if [[ -d "$easyai_dir/.git" ]]; then
                git -C "$easyai_dir" fetch --tags --prune --force >&2 || true
                git -C "$easyai_dir" tag -l 2>/dev/null | tail -20 | sed 's/^/  /'
            else
                echo "  (no local clone yet — pass --easyai-dir or run a normal install first)"
            fi
            exit 0 ;;
        # -----------------------------------------------------------------

        -h|--help)          awk 'NR > 1 && !/^#/ { exit } NR > 1' "$0"; exit 0 ;;   # the whole header comment, however long it grows
        *)
            echo "unknown arg: $1" >&2
            echo "run with --help for usage" >&2
            exit 2 ;;
    esac
done

# ---------- helpers ---------------------------------------------------------
log()  { printf '\033[1;32m[+]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[!]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[x]\033[0m %s\n' "$*" >&2; exit 1; }
ask()  { local r; read -rp "    $* [y/N] " r; [[ "$r" =~ ^[Yy]$ ]]; }

# Validate that a sampling/timeout value is plain numeric (int or float,
# optional leading minus).  We write these into easyai.ini via heredoc
# expansion; a value containing a newline or "=" would inject extra INI
# keys (e.g. an attacker passing --temperature $'0.3\nallow_bash = on'
# would flip allow_bash on).  Reject anything that isn't a number.
require_numeric() {
    local name="$1" value="$2"
    if [[ ! "$value" =~ ^-?[0-9]+(\.[0-9]+)?$ ]]; then
        die "$name: must be numeric, got: $(printf '%q' "$value")"
    fi
}

# Reject any value that could carve out a new INI line or section when
# expanded into the heredoc.  Used for non-numeric knobs (host, alias,
# webui_title, cache_type_*) where legitimate inputs contain letters /
# digits / dashes / dots / spaces but NEVER newlines, '=', '[', or ']'.
# Mirrors require_numeric for the threat model in §20.4 and 21.7.
require_no_injection() {
    local name="$1" value="$2"
    if [[ "$value" == *$'\n'* || "$value" == *$'\r'* ]]; then
        die "$name: must not contain newlines"
    fi
    if [[ "$value" == *'='* || "$value" == *'['* || "$value" == *']'* ]]; then
        die "$name: must not contain '=', '[' or ']' (would inject into easyai.ini)"
    fi
}

# ---------- sha256 pins -----------------------------------------------------
# Every file the installer fetches (and the Git LFS copies it takes from the
# repo) is checked against these before it is used: model weights from
# HuggingFace / GitHub, the onnxruntime and piper archives, the piper voices.
# Values measured on 2026-11-14 (models/tts/README.md carries the Kokoro ones;
# GitHub asset digests match where published). A mismatch removes the file
# and stops the install for a model or runtime library (die); the optional
# piper fallback only loses that file (warn). An empty pin = "unverified".
declare -A sha256_pins=(
    [kokoro-v1.0.onnx]=7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5
    [voices-v1.0.bin]=bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d
    [ggml-base.bin]=60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe
    [ggml-large-v3-turbo-q5_0.bin]=394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2
    [piper_linux_x86_64.tar.gz]=a50cb45f355b7af1f6d758c1b360717877ba0a398cc8cbe6d2a7a3a26e225992
    [piper_linux_aarch64.tar.gz]=fea0fd2d87c54dbc7078d0f878289f404bd4d6eea6e7444a77835d1537ab88eb
    [pt_BR-faber-medium.onnx]=858555e3a064209c57088fe6bd70c4c3dc54d03eaa00c45d5ecaf43a33f95aa7
    [pt_BR-faber-medium.onnx.json]=7e694de195ae3fc36dd732c445eb04fb49b649854893cb5506b978f0d50a1d6f
    [en_US-ryan-medium.onnx]=abf4c274862564ed647ba0d2c47f8ee7c9b717d27bdad9219100eb310db4047a
    [en_US-ryan-medium.onnx.json]=44034c056cb15681b2ad494307c7f3f2e4499d1253c700c711fa0a4607ffe78d
)
# onnxruntime release archives, by file name. The default ort_version is
# pinned here; --ort-version may pick another release, which then downloads
# with a warning when it has no line below.
ort_sha256() {
    case "$1" in
        onnxruntime-linux-x64-1.32.0.tgz)     echo bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503 ;;
        onnxruntime-linux-aarch64-1.32.0.tgz) echo 81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939 ;;
        onnxruntime-linux-x64-1.31.1.tgz)     echo c849e36a1ef3e22d4ff217b9d1ce4a3cf5b9467b975610913ae959ad5b16bdc9 ;;
        onnxruntime-linux-aarch64-1.31.1.tgz) echo 5317505e2da99be65f8e2775ba3c2afd6d2961fd78aba1bd8f56159f48820c78 ;;
        onnxruntime-linux-x64-1.31.0.tgz)     echo cc5c72baf5ae5c8238a6841f0897227be2d02826b9cf98eaf02fdefaeeb03a57 ;;
        onnxruntime-linux-aarch64-1.31.0.tgz) echo c5b8b3cca31f3d643a3b313b8f42e2d0f16a4fcefd02cda343d97bd5306afaab ;;
        *)                                    echo "" ;;
    esac
}
# LunarG Vulkan SDK archives, by file name (sha from vulkan.lunarg.com/sdk/files.json).
vulkan_sdk_sha256() {
    case "$1" in
        vulkansdk-linux-x86_64-1.4.363.1.tar.xz) echo b7867d8ca658563813af666f34b93db87f1b1c7d9d69d97e924c210c7ba33eb8 ;;
        *)                                       echo "" ;;
    esac
}
# glslc_missing_features <glslc> <feature-tests dir>: prints, one per line,
# the llama.cpp Vulkan shader feature tests (integer_dot, bfloat16,
# float_e4m3, ...) this glslc cannot compile — nothing when it compiles them
# all. Same check as llama.cpp's ggml-vulkan/CMakeLists.txt (compute stage,
# --target-env=vulkan1.3), which silently leaves out every shader of a
# feature its glslc rejects (ai-pro until 2026-11-21: "int dot: 0").
glslc_missing_features() {
    local g="$1" d="$2" t
    for t in "$d"/*.comp; do
        [[ -e "$t" ]] || continue
        if [[ -z "$g" ]] || ! "$g" -o /dev/null -fshader-stage=compute --target-env=vulkan1.3 "$t" >/dev/null 2>&1; then
            basename "$t" .comp
        fi
    done
}
# vulkan_shader_reset <build-dir> <glslc-id>
#   llama.cpp's ggml-vulkan build does not follow a change of glslc: its
#   ggml-vulkan-shaders.hpp is regenerated only when the generator's own
#   sources change, and the vulkan-shaders-gen sub-build keeps every
#   *_GLSLC_SUPPORT=ON it was ever given. A build dir made with one glslc
#   then breaks with another (ai-pro 2026-11-22: header from the distro
#   glslc, shaders from the SDK one → "mul_mat_vec_q4_0_q8_1_f32_data was
#   not declared"). So when <glslc-id> (path + version) differs from the
#   one the build dir recorded, or none is recorded, the generated Vulkan
#   directory is removed — cmake recreates it at configure, and ggml-vulkan
#   recompiles either way because the header it includes changes — and the
#   new id is recorded. Prints a line when it removed something.
vulkan_shader_reset() {
    local build="$1" id="$2"
    local rec="$build/.easyai-vulkan-glslc" vk="$build/_deps/llama.cpp/ggml/src/ggml-vulkan"
    [[ -n "$build" ]] || return 0
    if [[ -f "$rec" && "$(cat "$rec")" == "$id" ]]; then
        return 0
    fi
    if [[ -d "$vk" ]]; then
        rm -rf -- "$vk"
        echo "glslc changed since this build dir was made — regenerating every Vulkan shader"
    fi
    mkdir -p "$build"
    printf '%s\n' "$id" > "$rec"
}
# verify_sha256 <file> <want> [<label>] [die|warn]
#   Prints "sha256 ok" when the file matches. On a mismatch the file is
#   removed (sudo: most of them are root- or service-owned) and the install
#   stops with both hashes — or, in warn mode, continues and returns 1. An
#   empty <want> means no pin is known for this file: it is kept, with a
#   warning that it is unverified.
verify_sha256() {
    local file="$1" want="$2" what="${3:-$(basename "$1")}" on_fail="${4:-die}" got
    if [[ -z "$want" ]]; then
        warn "  $what: no sha256 pin for this file — unverified"
        return 0
    fi
    got="$(sudo sha256sum "$file" 2>/dev/null | awk '{print $1}' || true)"
    if [[ "$got" == "$want" ]]; then
        log "  sha256 ok: $what"
        return 0
    fi
    sudo rm -f "$file"
    if [[ "$on_fail" == "warn" ]]; then
        warn "  sha256 MISMATCH for $what — file removed"
        warn "    expected $want"
        warn "    got      ${got:-<unreadable>}"
        return 1
    fi
    die "sha256 MISMATCH for $what — file removed (download tampered or truncated; rerun to retry)
    expected $want
    got      ${got:-<unreadable>}"
}

# ini_add_engine_keys <ini>: --upgrade keeps an existing easyai.ini, so the
# [ENGINE] keys shipped after it was written never showed up in it. Append
# each missing one ONCE, right under the [ENGINE] header, with its default
# value (behaviour unchanged — the server's default is the same), so the
# operator sees and can change it. A key already in [ENGINE], commented out
# or not, is never touched; a key that is only in a [MODEL_*] profile still
# gets its [ENGINE] line. No [ENGINE] section → one is appended. Prints the
# names it added. Pure file I/O so tests/test_installer.sh runs it on a temp
# file; the caller runs it under sudo (the INI is root:easyai 0640).
ini_add_engine_keys() {
    local f="$1" key want=() add="" tmp
    local -A line=(
        [memory_mode]="memory_mode      = auto"
        [expert_cache]="expert_cache     = auto"
        [no_expert_prefetch]="#no_expert_prefetch = on"
    )
    for key in memory_mode expert_cache no_expert_prefetch; do
        if ! awk -v k="$key" '
                /^[[:space:]]*\[/ { s = ($0 ~ /^[[:space:]]*\[ENGINE\]/); next }
                s && $0 ~ "^[[:space:]]*[#;]?[[:space:]]*" k "[[:space:]]*=" { f = 1 }
                END { exit !f }' "$f"; then
            want+=("$key")
            add+="${line[$key]}"$'\n'
        fi
    done
    [[ ${#want[@]} -eq 0 ]] && return 0
    add="# Models larger than memory (added by --upgrade): memory_mode = auto | gpu | paged,"$'\n'"# expert_cache = auto | off | <MiB> (auto is off on an iGPU), no_expert_prefetch = on"$'\n'"# stops the expert read-ahead. See easyai-server.md \"Models larger than memory\"."$'\n'"$add"
    tmp="$(mktemp)" || return 1
    if grep -qE '^[[:space:]]*\[ENGINE\]' "$f"; then
        BLOCK="$add" awk '{ print } !done && /^[[:space:]]*\[ENGINE\]/ { printf "%s", ENVIRON["BLOCK"]; done = 1 }' "$f" > "$tmp"
    else
        { cat "$f"; printf '\n[ENGINE]\n%s' "$add"; } > "$tmp"
    fi
    # cat > keeps the file's inode, owner and mode (0640 root:easyai).
    cat "$tmp" > "$f" && rm -f "$tmp" || { rm -f "$tmp"; return 1; }
    echo "${want[*]}"
}

# ---------- pre-flight ------------------------------------------------------
[[ $EUID -eq 0 ]] && die "do not run as root — script calls sudo as needed"

# Validate numeric inputs before they flow into the INI heredoc.  The
# arg-parser scoped each value to a single argv slot already; this layer
# constrains the content shape.
require_numeric "--temperature"     "$temperature"
require_numeric "--top-p"           "$top_p"
require_numeric "--top-k"           "$top_k"
require_numeric "--min-p"           "$min_p"
require_numeric "--repeat-penalty"  "$repeat_penalty"
require_numeric "--presence-penalty" "$presence_penalty"
require_numeric "--frequency-penalty" "$frequency_penalty"
require_numeric "--max-tokens"      "$max_tokens"
require_numeric "--http-timeout"    "$http_timeout"
require_numeric "--ctx-size"        "$ctx_size"
require_numeric "--service-port"    "$service_port"
require_numeric "--threads"         "$n_threads_default"
require_numeric "--threads-batch"   "$n_threads_batch_default"
require_numeric "--ngl"             "$ngl"
require_numeric "--rope-scale"      "$rope_freq_scale"
require_numeric "--yarn-orig-ctx"   "$yarn_orig_ctx"

# Non-numeric knobs also flow into the heredoc; reject newline / '=' /
# '[' / ']' shapes so they can't carve a new section or override key.
require_no_injection "--service-host" "$service_host"
require_no_injection "--alias"        "$service_alias"
require_no_injection "--webui-title"  "$webui_title"
require_no_injection "--webui-password" "$webui_password"
require_no_injection "--cache-type-k" "$cache_type_k"
require_no_injection "--cache-type-v" "$cache_type_v"
require_no_injection "--rope-scaling" "$rope_scaling"
require_no_injection "--split-mode"   "$split_mode"
require_no_injection "--assistant-name" "$assistant_name"
[[ "$ort_version" =~ ^[0-9]+(\.[0-9]+)+$ ]] || die "--ort-version: expected x.y.z, got: $(printf '%q' "$ort_version")"

# Preset + reasoning-effort are baked verbatim into [ENGINE]; pin them to the
# known sets (rejects typos AND any INI-injection attempt via these knobs).
case "$preset" in
    auto|deterministic|precise|balanced|creative|wild) ;;
    *) die "--preset: must be one of auto|deterministic|precise|balanced|creative|wild, got: $(printf '%q' "$preset")" ;;
esac
[[ "$stt_model" =~ ^[A-Za-z0-9._-]+$ ]] || die "--stt-model: letters, digits, . _ - only, got: $(printf '%q' "$stt_model")"
case "$reasoning_effort" in
    auto|low|medium|high|xhigh|max|minimal) ;;
    *) die "--reasoning-effort: must be one of auto|low|medium|high|xhigh|max|minimal, got: $(printf '%q' "$reasoning_effort")" ;;
esac

# Hostname must be a valid RFC 1123 label: letters / digits / hyphens,
# no leading or trailing hyphen, max 63 chars. hostnamectl would reject
# malformed names anyway; catching it here gives a friendlier error.
if [[ ! "$mdns_hostname" =~ ^[A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?$ ]]; then
    die "--mdns-hostname: must be a valid hostname label (letters/digits/hyphens, ≤63 chars), got: $(printf '%q' "$mdns_hostname")"
fi

if [[ "$(uname -s)" != "Linux" ]]; then
    die "this installer targets Linux. On macOS, build manually — see README.md (Build for your hardware)."
fi

command -v apt-get >/dev/null \
    || die "this script targets Debian/Ubuntu (apt). Adapt package names for other distros."

# ---------- backend auto-detect --------------------------------------------
detect_backend() {
    # honour explicit --backend
    if [[ "$backend" != "auto" ]]; then echo "$backend"; return; fi
    # NVIDIA?
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        echo cuda; return
    fi
    # AMD ROCm?
    if command -v rocminfo >/dev/null 2>&1; then
        echo hip; return
    fi
    # any GPU visible to Vulkan?
    if command -v vulkaninfo >/dev/null 2>&1 \
            && vulkaninfo --summary 2>/dev/null | grep -qiE 'deviceName'; then
        echo vulkan; return
    fi
    # AMD GPU PCI present but Vulkan not yet installed → still pick vulkan, we'll install the SDK
    if command -v lspci >/dev/null 2>&1 \
            && lspci 2>/dev/null | grep -qiE 'vga|display' \
            && lspci 2>/dev/null | grep -qiE 'amd|radeon'; then
        echo vulkan; return
    fi
    echo cpu
}
backend_resolved="$(detect_backend)"

case "$backend_resolved" in
    auto|vulkan|cuda|hip|cpu) ;;
    *) die "unknown backend: $backend_resolved" ;;
esac

# ---------- uninstall --------------------------------------------------------
# --uninstall      takes easyai out of the system and keeps what cannot be
#                  downloaded again or was set by hand: the models, the
#                  settings (/etc/easyai), the data (/var/lib/easyai) and
#                  the service user that owns them. Installing again finds
#                  all of it.
# --uninstall-all  the same, and deletes those too.
# Both say what goes and what stays and ask first (-y / --yes skips the
# question); both can be run again: what is gone already is skipped.
# Left alone on purpose, because other programs use them: system packages,
# the ROCm SDK, the hostname, the swap setting, /usr/local/bin/ryzenadj and
# the source folders ($src_root).
# EASYAI_ROOT is for tests/test_installer.sh: every path is taken under it.
if [[ $do_uninstall -ne 0 ]]; then
    un_root="${EASYAI_ROOT:-}"
    un_units_dir="$un_root/etc/systemd/system"
    un_bin="$un_root$install_prefix/bin"
    un_units=("$service_name" easyai-assistant.service easyai-tts-kokoro.service easyai-tdp.timer easyai-tdp.service)
    un_progs=(easyai-server easy-code easyai-config easyai-local easyai-agent easyai-chat easyai-recipes easyai-mcp-server easyai-cli easyai-assistant)
    un_files=("$un_root/etc/ld.so.conf.d/easyai.conf" "$un_root/etc/security/limits.d/easyai.conf"
              "$un_root/etc/polkit-1/rules.d/50-easyai-services.rules" "$un_root/etc/sysctl.d/60-easyai-swap.conf"
              "$un_root/etc/avahi/services/easyai.service")
    un_dirs=("$un_root$install_prefix/lib/easyai" "$un_root/opt/easyai")
    un_keep=("$un_root$config_dir" "$un_root$service_home")
    un_grub="$un_root/etc/default/grub"
    un_found=0
    # Only a folder of ours, never a short or foreign path: these run as root.
    un_rmdir() {
        case "$1" in *easyai*) ;; *) die "refusing to delete $1 (not an easyai folder)" ;; esac
        [[ -e "$1" ]] || return 0
        un_found=1; log "removing $1"; sudo rm -rf -- "$1"
    }

    un_running=""
    systemctl is-active --quiet "$service_name" 2>/dev/null && un_running=" — it RUNS NOW and will be stopped, with whatever it is answering"
    un_models="$(sudo du -sh "$un_root$service_model_dir" 2>/dev/null | cut -f1 || true)"
    echo
    echo "easyai uninstall$([[ $do_uninstall -eq 2 ]] && echo ', models and settings included (--uninstall-all)')"
    echo "    removed  the service $service_name$un_running"
    echo "             the programs in $install_prefix/bin, $install_prefix/lib/easyai, /opt/easyai (voices' programs)"
    echo "             the power timer, the mDNS, limits and polkit files, the GPU memory limit in GRUB"
    if [[ $do_uninstall -eq 2 ]]; then
        echo "    DELETED  $service_home: the models${un_models:+ ($un_models)}, RAG notes, workspace, voices"
        echo "             $config_dir: easyai.ini, the API key, system.txt"
        echo "             the user and group $service_user"
    else
        echo "    kept     $service_home: the models${un_models:+ ($un_models)}, RAG notes, workspace, voices"
        echo "             $config_dir: easyai.ini, the API key, system.txt; and the user $service_user"
    fi
    echo "    left     system packages, the ROCm SDK, the hostname, swap, ryzenadj, the sources in $src_root"
    if [[ $assume_yes -ne 1 ]]; then
        [[ -t 0 ]] || die "nobody is here to answer; add --yes"
        ask "Go ahead?" || { echo "Nothing was changed."; exit 0; }
    fi

    # Timers and services: stopped, disabled, and every trace of the unit gone.
    for unit in "${un_units[@]}"; do
        [[ -e "$un_units_dir/$unit" || -d "$un_units_dir/$unit.d" ]] || continue
        un_found=1; log "stopping and removing $unit"
        sudo systemctl disable --now "$unit" 2>/dev/null || true
        sudo systemctl stop "$unit" 2>/dev/null || true
        sudo systemctl reset-failed "$unit" 2>/dev/null || true
        sudo rm -f  "$un_units_dir/$unit" "$un_units_dir"/*.wants/"$unit"
        sudo rm -rf "$un_units_dir/$unit.d"
    done
    [[ $un_found -eq 0 ]] || sudo systemctl daemon-reload

    for prog in "${un_progs[@]}"; do
        [[ -e "$un_bin/$prog" || -L "$un_bin/$prog" ]] || continue
        un_found=1; log "removing $un_bin/$prog"; sudo rm -f "$un_bin/$prog"
    done
    # `ai` is ours only while it points at easy-code.
    if [[ -L "$un_bin/ai" && "$(readlink "$un_bin/ai")" == *easy-code ]]; then
        un_found=1; log "removing $un_bin/ai"; sudo rm -f "$un_bin/ai"
    fi
    # The llama.cpp tools: only those this installer put there, which carry
    # its library path. A llama-* from a distribution package stays.
    un_tools=0
    for tool in "$un_bin"/llama-*; do
        [[ -f "$tool" ]] || continue
        LC_ALL=C grep -aqF 'ORIGIN/../lib/easyai' "$tool" 2>/dev/null || continue
        sudo rm -f "$tool"; un_tools=$((un_tools + 1))
    done
    [[ $un_tools -eq 0 ]] || { un_found=1; log "removed $un_tools llama.cpp tools from $un_bin"; }

    for d in "${un_dirs[@]}"; do un_rmdir "$d"; done
    un_avahi=0
    for f in "${un_files[@]}"; do
        [[ -e "$f" ]] || continue
        un_found=1; log "removing $f"; sudo rm -f "$f"
        [[ "$f" == */avahi/* ]] && un_avahi=1
    done
    sudo ldconfig 2>/dev/null || true
    if [[ $un_avahi -eq 1 ]] && systemctl is-active --quiet avahi-daemon 2>/dev/null; then
        sudo systemctl reload-or-restart avahi-daemon || true
    fi

    # The GPU memory limit this installer wrote into GRUB.
    if [[ -f "$un_grub" ]] && grep -qE 'ttm\.pages_limit=[0-9]+' "$un_grub"; then
        un_found=1; log "removing ttm.pages_limit from $un_grub (the GPU memory limit goes back at the next restart)"
        sudo sed -ri 's/ ?ttm\.pages_limit=[0-9]+//g' "$un_grub"
        sudo update-grub || sudo grub-mkconfig -o /boot/grub/grub.cfg || warn "GRUB's menu could not be renewed; the old limit may stay"
    fi

    if [[ $do_uninstall -eq 2 ]]; then
        for d in "${un_keep[@]}"; do un_rmdir "$d"; done
        if id "$service_user" >/dev/null 2>&1; then
            un_found=1; log "removing the user $service_user"
            sudo userdel "$service_user" || warn "the user $service_user could not be removed"
        fi
        if getent group "$service_group" >/dev/null 2>&1; then
            sudo groupdel "$service_group" || true
        fi
    fi

    echo
    if [[ $un_found -eq 0 ]]; then
        echo "easyai is not installed here; nothing was changed."
    elif [[ $do_uninstall -eq 2 ]]; then
        echo "easyai is gone, with its models, settings and data."
    else
        echo "easyai is gone. Kept for the next install: $service_home (models, notes, workspace) and $config_dir (settings, API key)."
        echo "To delete those too: scripts/install_easyai_server.sh --uninstall-all"
    fi
    exit 0
fi

# ---------- print effective config -----------------------------------------
# --gtt counts the graphics chip's memory in all, which is what a model sees.
# A BIOS that already sets a large share aside leaves that much less to
# borrow from Linux: on the 6900HX box "ai" the BIOS gives the chip 16 GiB
# and Linux keeps 15.5, so 27 GiB in all is a GTT of 11 — a GTT of 27 there
# would let the chip take every page Linux has. The usual 0.5 GiB share
# rounds to 0 and changes nothing.
gtt_bios_gb=0
for gtt_f in /sys/class/drm/card[0-9]*/device/mem_info_vram_total; do
    [[ -r "$gtt_f" && "$(cat "${gtt_f%/*}/vendor" 2>/dev/null)" == "0x1002" ]] || continue
    gtt_bios_gb=$(( $(cat "$gtt_f") / 1073741824 )); break
done
gtt_borrow_gb=$(( gtt_gb > gtt_bios_gb ? gtt_gb - gtt_bios_gb : 0 ))
gtt_pages=$(( gtt_borrow_gb * 262144 ))     # GTT page count, 4 KiB per page

log "effective config:"
printf '    src_root         = %s\n' "$src_root"
printf '    easyai_dir       = %s\n' "$easyai_dir"
printf '    llama_dir        = %s\n' "$llama_dir"
printf '    install_prefix   = %s\n' "$install_prefix"
printf '    backend          = %s\n' "$backend_resolved"
printf '    service_host     = %s\n' "$service_host"
printf '    service_port     = %s\n' "$service_port"
printf '    service_alias    = %s\n' "$service_alias"
printf '    mdns_hostname    = %s   (advertises as %s.local; skipped under --no-avahi)\n' \
    "$mdns_hostname" "$mdns_hostname"
printf '    ctx_size         = %s\n' "$ctx_size"
printf '    ngl              = %s   (-1=auto, 0=CPU only, 99=all GPU layers)\n' "$ngl"
printf '    threads / batch  = %s / %s\n' "$n_threads_default" "$n_threads_batch_default"
printf '    preset           = %s  reasoning_effort=%s  thinking=%s\n' "$preset" "$reasoning_effort" "$thinking"
printf '    KV cache         = K=%s  V=%s  flash_attn=%s\n' "$cache_type_k" "$cache_type_v" "$enable_flash_attn"
printf '    split_mode       = %s\n' "$split_mode"
printf '    rope             = scaling=%s  scale=%s  yarn_orig_ctx=%s\n' \
                                 "$rope_scaling" "$rope_freq_scale" "$yarn_orig_ctx"
printf '    memory           = mlock=%s  no_mmap=%s\n' "$mlock" "$no_mmap"
printf '    http_timeout     = %ss\n' "$http_timeout"
printf '    sampling         = temp=%s top_p=%s top_k=%s min_p=%s\n' \
                                 "$temperature" "$top_p" "$top_k" "$min_p"
printf '                       repeat_penalty=%s  presence_penalty=%s  frequency_penalty=%s\n' \
                                 "$repeat_penalty" "$presence_penalty" "$frequency_penalty"
printf '                       max_tokens=%s\n' "$max_tokens"
printf '    metrics          = %s\n' "$enable_metrics"
printf '    verbose          = %s\n' "$enable_verbose"
printf '    llama_tools      = %s   (llama-cli/server/gguf-split/quantize/bench/... in $prefix/bin)\n' \
    "$([[ $do_llama_tools -eq 1 ]] && echo on || echo off)"
printf '    rocm_install     = %s   (auto-install minimal ROCm SDK for --backend hip on AMD CPU; version=%s)\n' \
    "$([[ $do_rocm_install -eq 1 ]] && echo on || echo off)" "$rocm_version"
printf '    vulkan_sdk       = %s\n' \
    "$([[ $do_vulkan_sdk -eq 1 ]] && echo "on — glslc of LunarG SDK $vulkan_sdk_version when the distro glslc lacks a llama.cpp shader feature (Vulkan builds)" || echo "off (--no-vulkan-sdk: distro glslc only)")"
printf '    tdp_unlock       = %s   (Ryzen TDP unlock via ryzenadj+systemd timer; cap=%sW tctl=%s°C)\n' \
    "$([[ $do_tdp_unlock -eq 1 ]] && echo on || echo off)" "$tdp_watts" "$tdp_tctl"
printf '    webui_title      = %s\n' "$webui_title"
printf '    webui_icon       = %s\n' "${webui_icon:-<default — no icon>}"
printf '    webui_password   = %s   (gates /models dashboard%s)\n' \
    "${webui_password:-<empty — /models is open>}" \
    "$([[ "$webui_password" == "0000" ]] && echo " — DEFAULT 0000, change for non-LAN" || echo "")"
printf '    api_key          = %s\n' "$([[ -n "$api_key" ]] && echo "<set>" || echo "<none — server is open>")"
printf '    whisper (voice)  = %s\n' "$([[ $do_whisper -eq 1 ]] && echo "ON — $whisper_dir, [STT] model = $service_model_dir/$service_stt_link (download: $stt_model)" || echo "off (--with-whisper to enable)")"
printf '    kokoro (speech)  = %s\n' "$([[ $do_kokoro -eq 1 ]] && echo "ON — Kokoro-82M in $tts_dir, onnxruntime $ort_version in $ort_dir, voices pt=$kokoro_voice_pt en=$kokoro_voice_en" || echo "off (--no-kokoro; piper/espeak fallback)")"
printf '    assistant        = %s\n' "$([[ $do_assistant -eq 1 && $do_whisper -eq 1 ]] && echo "ON — built into easyai-server, [ASSISTANT] enabled = on, wake word \"hello $assistant_name\"" || echo "off ([ASSISTANT] enabled = off; --with-assistant or /models → Assistant)")"
printf '    tls              = %s\n' "$([[ $do_tls -eq 1 ]] && echo "self-signed, CN=$mdns_hostname.local → https://$mdns_hostname.local:$service_port" || echo "off (--tls for the browser microphone on the LAN)")"
printf '    model_src        = %s\n' "${model_src:-<none — pass --model PATH>}"
printf '    flags            = install:%s build:%s groups:%s limits:%s kernel:%s\n' \
    "$do_install" "$do_build" "$do_groups" "$do_limits" "$do_kernel"
printf '                       service:%s model:%s avahi:%s presets:%s\n' \
    "$do_service" "$do_model" "$do_avahi" "$do_presets"
printf '                       enable_now:%s force_service:%s upgrade:%s\n' \
    "$do_enable_now" "$do_force_service" "$do_upgrade"
echo

if [[ $do_model -eq 1 && -z "$model_src" ]]; then
    warn "no --model PATH given. Pass it later or rerun with --no-model to skip."
fi

# ---------- detected hardware ----------------------------------------------
log "detected hardware:"
printf '    CPU : %s\n' "$(lscpu | awk -F: '/Model name/ {gsub(/^ +/,"",$2); print $2; exit}')"
printf '    RAM : %s\n' "$(free -h | awk '/^Mem:/ {print $2}')"
if command -v lspci >/dev/null; then
    printf '    GPU : %s\n' \
        "$(lspci | grep -iE 'vga|display' | head -1 | cut -d: -f3- | sed 's/^ //')"
fi

# ---------- install dependencies -------------------------------------------
if [[ $do_install -eq 1 ]]; then
    log "installing common build deps + libcurl + system tools"
    sudo apt-get update
    sudo apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git ccache pkg-config curl ca-certificates \
        libcurl4-openssl-dev libomp-dev libcap2-bin jq \
        systemd-coredump patchelf git-lfs \
        libasound2-dev alsa-utils espeak-ng libespeak-ng1
    # libasound2-dev / alsa-utils: the assistant's microphone and speaker (ALSA);
    # espeak-ng + libespeak-ng1: phonemes for the Kokoro voice (dlopen'ed at run
    # time) and the last-resort voice. Installed by default — the voice path
    # needs no later apt step.

    case "$backend_resolved" in
        vulkan)
            log "installing Vulkan SDK + Mesa drivers"
            sudo apt-get install -y --no-install-recommends \
                mesa-vulkan-drivers vulkan-tools libvulkan-dev \
                glslc glslang-tools spirv-tools libshaderc-dev xz-utils
            # xz-utils: unpacks the LunarG SDK's glslc when the distro glslc
            # cannot compile every llama.cpp shader feature (build step).
            ;;
        cuda)
            log "CUDA backend selected — assuming nvidia-cuda-toolkit is installed."
            warn "If 'nvcc --version' fails, install the CUDA Toolkit from https://developer.nvidia.com/cuda-downloads"
            ;;
        hip)
            # Detect CPU vendor — auto-install is gated on AMD CPU because
            # on Intel boxes `--backend hip` usually means something custom
            # (eg. a slot-in AMD dGPU) and we shouldn't drop the
            # repo.radeon.com APT source unless we're clearly on an AMD
            # shop. Operator can pass --with-rocm-install to force.
            cpu_vendor="$(awk -F: '/vendor_id/{gsub(/^[[:space:]]+|[[:space:]]+$/,"",$2); print $2; exit}' /proc/cpuinfo 2>/dev/null)"

            # Distro detection — repo.radeon.com only publishes builds
            # for Ubuntu LTS releases (jammy / noble at time of writing).
            distro_id=""
            distro_codename=""
            if [[ -r /etc/os-release ]]; then
                # shellcheck disable=SC1091
                distro_id="$(. /etc/os-release && echo "${ID:-}")"
                # shellcheck disable=SC1091
                distro_codename="$(. /etc/os-release && echo "${UBUNTU_CODENAME:-${VERSION_CODENAME:-}}")"
            fi

            if [[ $do_rocm_install -ne 1 ]]; then
                log "ROCm/HIP backend selected — auto-install disabled (--no-rocm-install)."
                warn "Install the ROCm SDK manually if rocminfo / hipcc are missing."
            elif [[ "$cpu_vendor" != "AuthenticAMD" ]]; then
                log "ROCm/HIP backend selected — CPU vendor is '${cpu_vendor:-unknown}', not AMD; skipping auto-install."
                warn "Install the ROCm SDK manually, or pass --with-rocm-install to force on a non-AMD CPU."
            elif command -v hipcc >/dev/null 2>&1 && command -v rocminfo >/dev/null 2>&1; then
                log "ROCm/HIP backend selected — hipcc + rocminfo already on PATH; skipping auto-install."
            elif [[ "$distro_id" != "ubuntu" ]]; then
                warn "ROCm auto-install: distro '${distro_id:-unknown}' is not Ubuntu; skipping."
                warn "  install ROCm manually per https://rocm.docs.amd.com/projects/install-on-linux/en/latest/"
                warn "  or pass --no-rocm-install to silence this notice."
            else
                # On non-LTS Ubuntu (25.10 / questing etc.) AMD doesn't
                # publish a matching .deb — pin the APT source to the
                # latest LTS (noble). The ROCm runtime libs are decoupled
                # enough from the Ubuntu userspace that the LTS .deb runs
                # on non-LTS once apt resolves libssl3 / libssl3t64
                # transition packages. Tested path on the AI box.
                case "$distro_codename" in
                    jammy|noble) ;;
                    *)
                        log "ROCm: Ubuntu '${distro_codename:-unknown}' is non-LTS; pinning APT source to 'noble'"
                        distro_codename="noble"
                        ;;
                esac

                log "ROCm/HIP auto-install — minimal SDK from repo.radeon.com/rocm/apt/${rocm_version} (${distro_codename})"

                # gnupg may not be on minimal Ubuntu images (gpg dearmors the key below).
                if ! command -v gpg >/dev/null 2>&1; then
                    sudo apt-get install -y gnupg
                fi

                # GPG key + sources.list, both idempotent.
                sudo mkdir -p --mode=0755 /etc/apt/keyrings
                if [[ ! -r /etc/apt/keyrings/rocm.gpg ]]; then
                    log "  fetching ROCm GPG key"
                    wget -qO- https://repo.radeon.com/rocm/rocm.gpg.key \
                        | gpg --dearmor \
                        | sudo tee /etc/apt/keyrings/rocm.gpg > /dev/null
                fi
                if [[ ! -r /etc/apt/sources.list.d/rocm.list ]]; then
                    log "  adding APT source: rocm.list"
                    echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/${rocm_version} ${distro_codename} main" \
                        | sudo tee /etc/apt/sources.list.d/rocm.list > /dev/null
                    sudo apt-get update
                else
                    log "  /etc/apt/sources.list.d/rocm.list already present, skipping add"
                fi

                # The MINIMAL HIP set for llama.cpp's GGML_HIP backend
                # (~5 GB). Avoids the full `rocm` meta-package (~25 GB
                # with MIOpen / migraphx / rocFFT / hipSPARSE etc. that
                # llama.cpp's HIP path does not link against).
                log "  apt-get install minimal HIP set (~5 GB)"
                sudo apt-get install -y \
                    rocm-hip-runtime rocm-hip-sdk rocblas-dev hipblas-dev \
                    hip-dev rocm-device-libs

                # /etc/profile.d snippet so every login shell + the cmake
                # invocation below find hipcc and link against /opt/rocm/lib.
                if [[ ! -r /etc/profile.d/rocm.sh ]]; then
                    log "  writing /etc/profile.d/rocm.sh"
                    sudo tee /etc/profile.d/rocm.sh >/dev/null <<'PROF'
# Added by easyai installer — /opt/rocm/bin on PATH, /opt/rocm/lib on linker.
export PATH="/opt/rocm/bin${PATH:+:$PATH}"
export LD_LIBRARY_PATH="/opt/rocm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PROF
                fi
                # Source for the rest of this installer run (cmake call
                # below needs hipcc on PATH; new login shells get it via
                # /etc/profile.d).
                # shellcheck disable=SC1091
                [[ -r /etc/profile.d/rocm.sh ]] && source /etc/profile.d/rocm.sh

                # Sanity: confirm hipcc + rocminfo are now resolvable, and
                # that ROCm sees an actual gfx device. If rocminfo finds
                # nothing the operator likely needs to add their user to
                # render+video and relog (handled elsewhere by do_groups).
                if command -v hipcc >/dev/null 2>&1 && command -v rocminfo >/dev/null 2>&1; then
                    log "  hipcc:    $(hipcc --version 2>/dev/null | head -1)"
                    gfx_found="$(rocminfo 2>/dev/null | awk '/Name:[[:space:]]+gfx[0-9]+/{print $2; exit}')"
                    if [[ -n "$gfx_found" ]]; then
                        log "  AMD GPU visible to ROCm: $gfx_found"
                    else
                        warn "  ROCm installed but rocminfo sees no gfx device — confirm membership in render+video and relog."
                    fi
                else
                    warn "  ROCm install: hipcc or rocminfo still missing after apt — check apt output"
                fi
            fi
            ;;
        cpu)
            log "CPU-only backend — no GPU SDK to install."
            ;;
    esac

    if [[ $do_avahi -eq 1 ]]; then
        sudo apt-get install -y --no-install-recommends avahi-daemon avahi-utils
    fi
fi

# Sanity check (Vulkan only).
if [[ "$backend_resolved" == "vulkan" ]] && command -v vulkaninfo >/dev/null; then
    log "Vulkan device check"
    if ! vulkaninfo --summary 2>/dev/null \
            | grep -qiE 'deviceName'; then
        warn "vulkaninfo returned no device — Mesa/driver state may be wrong"
    else
        vulkaninfo --summary 2>/dev/null \
            | grep -iE 'deviceName|driverName' | sed 's/^/    /'
    fi
fi

# ---------- clone / fetch sources ------------------------------------------
fetch_repo() {
    local dir="$1" repo="$2" ref="$3"
    if [[ -d "$dir/.git" ]]; then
        if [[ $do_upgrade -eq 1 ]]; then
            log "git fetch + pull --ff-only in $dir"
            git -C "$dir" fetch --tags --prune --force
            # When the user pinned an explicit ref via --ref / --llama-ref,
            # the checkout below moves to it; otherwise fast-forward the
            # current branch to its upstream so the working tree actually
            # advances. --ff-only refuses to merge / rebase silently — if
            # the operator has local commits we want them to know, not have
            # us silently wipe them.
            if [[ -z "$ref" ]]; then
                if ! git -C "$dir" pull --ff-only; then
                    warn "git pull --ff-only failed in $dir — local changes block the upgrade"
                    git -C "$dir" status --short | head -20 >&2 || true
                    # easyai carries this installer and every binary it installs:
                    # going on would rebuild and reinstall the OLD sources.
                    [[ "$dir" == "$easyai_dir" ]] && die "upgrade stopped: resolve the changes above (git -C $dir stash, or git -C $dir reset --hard origin/main to drop them) or pass --ref <sha>, then run again"
                    warn "resolve manually (git status / git stash / git reset) or pass --ref <sha>"
                fi
            fi
        fi
    else
        log "cloning $repo → $dir"
        mkdir -p "$(dirname "$dir")"
        git clone --filter=blob:none "$repo" "$dir"
    fi
    if [[ "$ref" == "latest" ]]; then
        # A pinned checkout is a detached HEAD, where `git pull` cannot move
        # anything: go to the remote's default branch tip instead.
        git -C "$dir" remote set-head origin --auto >/dev/null
        local tip
        tip="$(git -C "$dir" rev-parse --abbrev-ref origin/HEAD)"
        log "checking out the newest upstream commit ($tip) in $dir"
        git -C "$dir" checkout -q --detach "$tip"
    elif [[ -n "$ref" ]]; then
        log "checking out ref '$ref' in $dir"
        git -C "$dir" checkout "$ref"
    fi
    # easyai carries its UI and settings libraries as submodules (Graphicx,
    # INIx, …), which may have submodules of their own; a ref or a pull can
    # move any of their commits, so sync and update all of them, down the
    # line (--recursive), after every checkout. They go to the commits the
    # checkout records — the ones easyai was built and tested with.
    if [[ -f "$dir/.gitmodules" ]]; then
        log "git submodule sync + update --init --recursive in $dir"
        git -C "$dir" submodule sync --recursive
        if ! git -C "$dir" submodule update --init --recursive; then
            # The submodules are vendored sources: put the pinned commits back.
            warn "submodule update failed in $dir — restoring the pinned submodule commits (--force)"
            git -C "$dir" submodule update --init --recursive --force \
                || die "git submodule update failed in $dir — check 'git -C $dir submodule status'"
        fi
    fi
    # Show the resulting HEAD so logs make the upgrade visible.
    local head_short
    head_short=$(git -C "$dir" rev-parse --short HEAD 2>/dev/null || echo "?")
    log "  $dir at $head_short"
}

# llama.cpp must sit next to easyai (CMakeLists looks at ../llama.cpp).
fetch_repo "$llama_dir"  "$llama_repo"  "$llama_ref"
# whisper.cpp (optional) likewise: ../whisper.cpp → easyai::Stt + the
# server's /v1/audio/transcriptions. It links the ggml built for llama.cpp.
if [[ $do_whisper -eq 1 ]]; then
    fetch_repo "$whisper_dir" "$whisper_repo" "$whisper_ref"
fi
fetch_repo "$easyai_dir" "$easyai_repo" "$easyai_ref"
# ---- self-upgrade: the pull above may have replaced this very script ------
# The running copy is the old installer; the checkout now holds the new one.
# Start the new one once with the original arguments (guarded by
# EASYAI_INSTALL_REEXEC so two differing files can never loop). The second
# run pulls again (no-op), finds the files equal and carries on.
# The installer that builds and installs $easyai_dir must be the one that
# lives in $easyai_dir. Two ways to end up running another: --upgrade pulled
# a newer one under this copy's feet, or this copy was started from a stale
# checkout elsewhere (ai-pro, 2026-11-14: ~/easyai from October ran with
# --upgrade, built the November sources in ~/opt/easyai, then wrote the
# October unit for the removed easyai-assistant binary and left the October
# libeasyai.so.0.1.0 in place — the server died with "symbol lookup error"
# and the old assistant greeted the room with espeak). Either way: hand over
# to the checkout's installer once, with the same arguments.
checkout_installer="$easyai_dir/scripts/install_easyai_server.sh"
if [[ -z "${EASYAI_INSTALL_REEXEC:-}" && -f "$checkout_installer" ]] \
        && ! cmp -s "$checkout_installer" "$EASYAI_INSTALL_COPY"; then
    if [[ "$(readlink -f "$checkout_installer")" != "$easyai_install_origin" ]]; then
        warn "this installer ($easyai_install_origin) is not the one in the checkout it installs"
        warn "($checkout_installer) — continuing with the checkout's installer; run that one next time"
    else
        log "the upgrade replaced the installer itself — restarting with the new one"
    fi
    rm -f "$EASYAI_INSTALL_COPY"
    EASYAI_INSTALL_COPY= EASYAI_INSTALL_REEXEC=1 EASYAI_INSTALL_ORIGIN="$(readlink -f "$checkout_installer")" \
        exec bash "$checkout_installer" ${easyai_install_args[@]+"${easyai_install_args[@]}"}
fi
# The default voice model ships in the repo through Git LFS
# (models/stt/ggml-large-v3-turbo-q5_0.bin). Without git-lfs the checkout
# holds a 130-byte pointer; the voice-model step below detects that and
# downloads from HuggingFace instead.
if command -v git-lfs >/dev/null 2>&1; then
    log "git lfs pull in $easyai_dir (voice model)"
    git -C "$easyai_dir" lfs pull || warn "git lfs pull failed — voice model will be downloaded instead"
fi

# Symlink llama.cpp (and whisper.cpp) as siblings of easyai if they aren't already.
expected_llama="$(dirname "$easyai_dir")/llama.cpp"
if [[ "$llama_dir" != "$expected_llama" ]]; then
    if [[ ! -e "$expected_llama" ]]; then
        log "symlinking $llama_dir → $expected_llama"
        ln -s "$llama_dir" "$expected_llama"
    elif [[ ! -L "$expected_llama" ]]; then
        warn "$expected_llama exists and is not a symlink; leaving it alone"
    fi
fi
expected_whisper="$(dirname "$easyai_dir")/whisper.cpp"
if [[ $do_whisper -eq 1 && "$whisper_dir" != "$expected_whisper" ]]; then
    if [[ ! -e "$expected_whisper" ]]; then
        log "symlinking $whisper_dir → $expected_whisper"
        ln -s "$whisper_dir" "$expected_whisper"
    elif [[ ! -L "$expected_whisper" ]]; then
        warn "$expected_whisper exists and is not a symlink; leaving it alone"
    fi
fi

# ---------- build easyai ----------------------------------------------------
if [[ $do_build -eq 1 ]]; then
    log "configuring easyai build (backend=$backend_resolved)"
    # The configure step syncs and updates the submodules too. The option is
    # cached, and the --latest of older installers left it OFF: pass ON on
    # every run.
    cmake_flags=( -DCMAKE_BUILD_TYPE=Release -DEASYAI_BUILD_SERVICES=ON -DEASYAI_BUILD_TESTS=ON
                  -DEASYAI_WITH_WHISPER=$([[ $do_whisper -eq 1 ]] && echo ON || echo OFF)
                  -DEASYAI_SUBMODULE_UPDATE=ON )
    if [[ $do_llama_tools -eq 1 ]]; then
        cmake_flags+=( -DEASYAI_BUILD_LLAMA_TOOLS=ON )
    fi
    case "$backend_resolved" in
        vulkan)
            cmake_flags+=( -DGGML_VULKAN=ON )
            # Every llama.cpp shader feature compiled in (spec "Vulkan shader
            # compiler"): llama.cpp drops, without an error, every shader of a
            # feature its glslc cannot compile, and the GPU then never uses it.
            vk_tests="$llama_dir/ggml/src/ggml-vulkan/vulkan-shaders/feature-tests"
            vk_glslc="$(command -v glslc || true)"
            if [[ -d "$vk_tests" ]]; then
                vk_missing="$(glslc_missing_features "$vk_glslc" "$vk_tests" | tr '\n' ' ')"
                if [[ -z "${vk_missing// /}" ]]; then
                    log "  glslc ${vk_glslc}: every llama.cpp shader feature compiles"
                elif [[ $do_vulkan_sdk -eq 0 ]]; then
                    warn "  glslc ${vk_glslc:-<none>} cannot compile: ${vk_missing}— those shaders are left out (--no-vulkan-sdk)"
                elif [[ "$(uname -m)" != "x86_64" ]]; then
                    warn "  glslc ${vk_glslc:-<none>} cannot compile: ${vk_missing}— no LunarG SDK for $(uname -m); those shaders are left out"
                else
                    vk_sdk_glslc="$src_root/vulkan-sdk/$vulkan_sdk_version/x86_64/bin/glslc"
                    if [[ ! -x "$vk_sdk_glslc" ]]; then
                        vk_tgz="vulkansdk-linux-x86_64-$vulkan_sdk_version.tar.xz"
                        vk_tmp="$(mktemp -d)"
                        log "  glslc ${vk_glslc:-<none>} cannot compile: ${vk_missing}— fetching the glslc of LunarG Vulkan SDK $vulkan_sdk_version"
                        if curl -fL -sS --retry 5 --retry-all-errors --connect-timeout 20 -o "$vk_tmp/$vk_tgz" \
                                "https://sdk.lunarg.com/sdk/download/$vulkan_sdk_version/linux/$vk_tgz" \
                            && verify_sha256 "$vk_tmp/$vk_tgz" "$(vulkan_sdk_sha256 "$vk_tgz")" "Vulkan SDK $vulkan_sdk_version" warn \
                            && mkdir -p "$src_root/vulkan-sdk" \
                            && tar -xJf "$vk_tmp/$vk_tgz" -C "$src_root/vulkan-sdk" "$vulkan_sdk_version/x86_64/bin/glslc"; then
                            log "  installed $vk_sdk_glslc"
                        else
                            warn "  could not fetch the Vulkan SDK glslc — building with ${vk_glslc:-<none>} (shaders left out: ${vk_missing})"
                        fi
                        rm -rf "$vk_tmp"
                    fi
                    if [[ -x "$vk_sdk_glslc" ]]; then
                        vk_sdk_missing="$(glslc_missing_features "$vk_sdk_glslc" "$vk_tests" | tr '\n' ' ')"
                        if [[ -z "${vk_sdk_missing// /}" ]]; then
                            log "  using $vk_sdk_glslc: every llama.cpp shader feature compiles"
                        else
                            warn "  $vk_sdk_glslc still cannot compile: ${vk_sdk_missing}— using it anyway (it compiles more)"
                        fi
                        vk_glslc="$vk_sdk_glslc"
                    fi
                fi
            fi
            # Always passed: a cached path from an earlier run never outlives
            # the decision above (switching back to the distro glslc included).
            [[ -n "$vk_glslc" ]] && cmake_flags+=( -DVulkan_GLSLC_EXECUTABLE="$vk_glslc" )
            # A different glslc than the build dir's → regenerate every shader
            # (llama.cpp's build would mix old and new generated files).
            vk_ver=""
            [[ -n "$vk_glslc" ]] && vk_ver="$("$vk_glslc" --version 2>/dev/null | head -1 || true)"
            vk_reset="$(vulkan_shader_reset "$easyai_dir/build" "${vk_glslc:-none} ${vk_ver}")"
            [[ -n "$vk_reset" ]] && log "  $vk_reset"
            ;;
        cuda)    cmake_flags+=( -DGGML_CUDA=ON ) ;;
        hip)
            cmake_flags+=( -DGGML_HIP=ON )
            # Auto-detect the gfx target from rocminfo so cmake builds
            # kernels for the actual installed GPU instead of the broad
            # default set (which inflates build time and may emit code
            # that doesn't match this box, e.g. gfx1100 on a gfx1151
            # Strix Point iGPU). If rocminfo isn't available (because
            # --no-rocm-install was set and the operator hasn't sourced
            # /etc/profile.d/rocm.sh in this shell), we leave AMDGPU_TARGETS
            # unset and let llama.cpp's HIP cmake pick its default.
            if command -v rocminfo >/dev/null 2>&1; then
                gfx_target="$(rocminfo 2>/dev/null | awk '/Name:[[:space:]]+gfx[0-9]+/{print $2; exit}')"
                if [[ -n "$gfx_target" ]]; then
                    log "  AMDGPU_TARGETS=$gfx_target (auto-detected from rocminfo)"
                    cmake_flags+=( -DAMDGPU_TARGETS="$gfx_target" )
                fi
            fi
            ;;
        cpu)     ;;  # no GPU flag
    esac

    pushd "$easyai_dir" >/dev/null
    latest_hint=""
    [[ "$llama_ref" == "latest" || "$whisper_ref" == "latest" ]] && latest_hint=" — with --llama-ref/--whisper-ref latest: upstream changed something easyai does not handle yet; run --upgrade without them to go back to the tested pins"
    cmake -S . -B build "${cmake_flags[@]}" || die "configure failed$latest_hint"
    log "building (jobs=$jobs)"
    cmake --build build -j "$jobs" || die "build failed$latest_hint"

    # ---- unit tests (built with -DEASYAI_BUILD_TESTS=ON above) -----------
    # A failing test does not stop the install: the binaries are built and
    # the operator sees WHICH test failed and decides. ctest's own summary
    # ("The following tests FAILED:" … "Errors while running CTest") is
    # parsed for the names.
    log "running the unit tests (ctest)"
    ctest_log="$(mktemp -t easyai_ctest.XXXXXX)"
    if ctest --test-dir build --output-on-failure 2>&1 | tee "$ctest_log"; then
        ctest_total="$(grep -oE 'out of [0-9]+' "$ctest_log" | head -1 | awk '{print $3}' || true)"
        log "unit tests: all ${ctest_total:+$ctest_total }passed"
    else
        ctest_failed="$(sed -n '/^The following tests FAILED:/,/^Errors while running CTest/p' "$ctest_log" \
                        | grep -E '^[[:space:]]*[0-9]+ - ' | sed -E 's/^[[:space:]]*[0-9]+ - //' \
                        | paste -sd ',' - | sed 's/,/, /g' || true)"
        if [[ -n "$ctest_failed" ]]; then
            warn "unit tests FAILED: $ctest_failed"
        else
            warn "ctest did not run cleanly (no tests found, or ctest itself failed):"
            tail -n 5 "$ctest_log" | sed 's/^/    /' >&2
        fi
        warn "  rerun by hand: ctest --test-dir $easyai_dir/build --output-on-failure"
    fi
    rm -f "$ctest_log"
    popd >/dev/null
fi

# ---------- post-build sanity: which GPU backend was actually compiled? ----
# We honour what the build produced over what the user asked for, so a CPU-
# only binary doesn't spam GPU-related errors at runtime via --ngl.
detected_backends=""
while IFS= read -r so; do
    name=$(basename "$so" | sed -E 's/^libggml-([a-z0-9]+)\.so.*/\1/')
    case "$name" in
        base|cpu) ;;
        *) detected_backends="$detected_backends $name" ;;
    esac
done < <(find "$easyai_dir/build" -maxdepth 8 -name 'libggml-*.so*' 2>/dev/null | sort -u)
detected_backends=$(echo "$detected_backends" | xargs -n1 2>/dev/null | sort -u | tr '\n' ',' | sed 's/,$//; s/,/, /g')

if [[ -z "$detected_backends" ]]; then
    if [[ "$ngl" -ne 0 ]]; then
        warn "build is CPU-only (no libggml-{vulkan,cuda,hip,metal}.so found)"
        warn "forcing --ngl 0 in the systemd unit"
        ngl=0
    fi
else
    log "GPU backends compiled into the build: $detected_backends"
    if [[ "$backend_resolved" != "cpu" ]]; then
        # Sanity: the chosen backend actually produced a library?
        case "$backend_resolved" in
            vulkan) [[ "$detected_backends" == *vulkan* ]] || warn "asked for vulkan but no libggml-vulkan.so was produced" ;;
            cuda)   [[ "$detected_backends" == *cuda*   ]] || warn "asked for cuda but no libggml-cuda.so was produced" ;;
            hip)    [[ "$detected_backends" == *hip*    ]] || warn "asked for hip but no libggml-hip.so was produced" ;;
        esac
    fi
fi

# ---------- install binaries ------------------------------------------------
if [[ $do_build -eq 1 ]]; then
    log "installing binaries to $install_prefix/bin"
    sudo install -Dm755 "$easyai_dir/build/easyai-server"  "$install_prefix/bin/easyai-server"
    sudo install -Dm755 "$easyai_dir/build/easy-code"      "$install_prefix/bin/easy-code"
    # the terminal configurator of easyai.ini (same description as /models → Settings)
    sudo install -Dm755 "$easyai_dir/build/easyai-config"  "$install_prefix/bin/easyai-config"
    sudo install -Dm755 "$easyai_dir/build/easyai-local"   "$install_prefix/bin/easyai-local"   || true
    sudo install -Dm755 "$easyai_dir/build/easyai-agent"   "$install_prefix/bin/easyai-agent"   || true
    sudo install -Dm755 "$easyai_dir/build/easyai-chat"    "$install_prefix/bin/easyai-chat"    || true
    # Tutorial agent (today_is + weather).  Only built when libcurl is
    # present, hence the || true so a CPU-only / no-curl build still
    # finishes the install step.
    sudo install -Dm755 "$easyai_dir/build/easyai-recipes" "$install_prefix/bin/easyai-recipes" || true
    # libeasyai.so + dynamically-loaded llama / ggml libs.
    #
    # We install everything into an ISOLATED directory ($prefix/lib/easyai)
    # rather than dumping into $prefix/lib.  Two wins:
    #   1. No risk of clobbering / being clobbered by another package's
    #      libllama / libggml install on the same box.
    #   2. The runtime loader doesn't need ldconfig to find them — the
    #      systemd unit sets LD_LIBRARY_PATH explicitly, so a fresh install
    #      works even before any cache refresh.
    #
    # llama.cpp's targets land under several subdirs of build/_deps/llama.cpp/
    # (src/, common/, ggml/src/, ggml/src/ggml-*/) with versioned SONAMEs
    # like libllama.so.0.  We need ALL of them — both the bare *.so symlinks
    # and the actual *.so.N files they point at.  cp -P preserves the
    # symlink chain so libllama.so → libllama.so.0 → libllama.so.0.10.0
    # all land alongside each other.
    LIB_DEST="$install_prefix/lib/easyai"
    log "installing shared libs to $LIB_DEST"
    sudo install -d -m755 "$LIB_DEST"
    # libeasyai's own chain (libeasyai.so → libeasyai.so.0 → libeasyai.so.0.1.0)
    # is copied with the others below. Until 2026-11-14 only the bare
    # libeasyai.so was installed, as a plain file: the binary loads the SONAME
    # libeasyai.so.0, so the versioned file of the PREVIOUS install stayed in
    # place and the new easyai-server died at start with "undefined symbol"
    # (ai-pro: Assistant::key_of_flag missing from the 2026-10-28 library).

    # Only the symlinks and the files they resolve to are installed, and the
    # destination is purged first. The build tree keeps versioned files of
    # earlier builds (ninja never deletes libllama.so.0.7.0 when the pin goes
    # back to a 0.6.0 tree), and ldconfig re-points a SONAME link at the
    # highest version it sees: on 2026-10-21 (ai.local) the server built
    # against libllama-common 0.6.0 loaded the stale 0.7.0 and aborted in
    # common_params. Hence: copy the live chain only, and ldconfig -X below
    # (cache refresh without touching the links).
    sudo rm -f "$LIB_DEST"/libeasyai*.so* \
               "$LIB_DEST"/libllama*.so* "$LIB_DEST"/libggml*.so* "$LIB_DEST"/libllava*.so* \
               "$LIB_DEST"/libwhisper*.so* "$LIB_DEST"/libcpp-httplib*.so*
    declare -A live_libs=()
    while IFS= read -r so; do
        if [[ -L "$so" ]]; then
            live_libs["$so"]=1
            live_libs["$(readlink -f "$so")"]=1
        elif [[ -f "$so" && "$so" == *.so ]]; then
            live_libs["$so"]=1               # unversioned plain file (no symlink chain)
        fi
    done < <(find "$easyai_dir/build" \
                  \( -name 'libeasyai*.so*' -o -name 'libllama*.so*' -o -name 'libggml*.so*' \
                  -o -name 'libllama-common*.so*' -o -name 'libllava*.so*' \
                  -o -name 'libwhisper*.so*' \
                  -o -name 'libcpp-httplib*.so*' \) -print 2>/dev/null)
    copied=0
    for so in "${!live_libs[@]}"; do
        [[ -e "$so" || -L "$so" ]] || continue
        sudo cp -Pf "$so" "$LIB_DEST/$(basename "$so")"
        copied=$((copied+1))
    done
    log "copied $copied shared library entries (symlink chains only; stale versions skipped)"

    # Sanity: every SONAME the binary needs must resolve under $LIB_DEST.
    # Print any missing ones now, before the systemd unit tries (and fails)
    # to start the service.
    if command -v ldd >/dev/null 2>&1; then
        missing=$(LD_LIBRARY_PATH="$LIB_DEST" ldd "$install_prefix/bin/easyai-server" 2>/dev/null \
                  | awk '/=> not found/ {print $1}')
        if [[ -n "$missing" ]]; then
            warn "the following SONAMEs the binary needs are MISSING from $LIB_DEST:"
            echo "$missing" | sed 's/^/    /' >&2
            warn "the service will refuse to start until these are present"
        fi
    fi
    # Self-test: the installed binary must actually run against the installed
    # libraries. ldd only proves every SONAME resolves to SOME file; it does
    # not prove that file has the symbols this build needs (a stale
    # libeasyai.so.0.1.0 passed ldd and killed the service with exit 127).
    # --assistant-options loads libeasyai, touches no model and exits 0.
    if ! selftest_out="$(LD_LIBRARY_PATH="$LIB_DEST" "$install_prefix/bin/easyai-server" --config /dev/null --assistant-options 2>&1 >/dev/null)"; then
        die "the installed easyai-server does not run against $LIB_DEST:
    $(printf '%s\n' "$selftest_out" | tail -n 2)
    (the service was NOT restarted; the previous binary is gone — fix the library install and re-run)"
    fi
    log "self-test: $install_prefix/bin/easyai-server runs against $LIB_DEST"

    # ldconfig is no longer load-bearing (we use LD_LIBRARY_PATH on the
    # unit), but refresh it anyway so easyai-server invoked outside the
    # service still finds the libs if /etc/ld.so.conf.d ever picks up
    # $LIB_DEST.
    if [[ -d /etc/ld.so.conf.d ]]; then
        echo "$LIB_DEST" | sudo tee /etc/ld.so.conf.d/easyai.conf >/dev/null
        sudo ldconfig -X || true             # -X: refresh the cache, keep the copied links
    fi

    if [[ $do_presets -eq 1 ]]; then
        log "installing easy-code as 'ai' shortcut → $install_prefix/bin/ai"
        sudo ln -sf "$install_prefix/bin/easy-code" "$install_prefix/bin/ai"
    fi

    # ---- easyai-cli → easy-code (renamed 2026-12-13) -----------------------
    # Nothing builds easyai-cli any more: drop the old binary (and the copy
    # an old build tree keeps), and carry its INI over once so `ai` keeps
    # its server, key and model.
    if [[ -e "$install_prefix/bin/easyai-cli" ]]; then
        log "removing the old binary $install_prefix/bin/easyai-cli (now easy-code)"
        sudo rm -f "$install_prefix/bin/easyai-cli"
    fi
    rm -f "$easyai_dir/build/easyai-cli" 2>/dev/null || true
    if [[ -f "$config_dir/easyai-cli.ini" && ! -e "$config_dir/easy-code.ini" ]]; then
        log "renaming $config_dir/easyai-cli.ini → easy-code.ini"
        sudo mv "$config_dir/easyai-cli.ini" "$config_dir/easy-code.ini"
    fi
    if [[ -f "$HOME/.easyai/easyai-cli.ini" && ! -e "$HOME/.easyai/easy-code.ini" ]]; then
        log "renaming $HOME/.easyai/easyai-cli.ini → easy-code.ini"
        mv "$HOME/.easyai/easyai-cli.ini" "$HOME/.easyai/easy-code.ini"
    fi

    # ---- llama.cpp tool binaries ------------------------------------------
    # When EASYAI_BUILD_LLAMA_TOOLS=ON the build dropped llama-cli /
    # llama-server / llama-gguf-split / ... into build/bin/ next to the
    # shared libraries.  We ship them to $install_prefix/bin and patch the
    # RPATH so they pick up libllama / libggml from $install_prefix/lib/easyai
    # (where the easyai install above placed them), independent of
    # LD_LIBRARY_PATH or ldconfig state.
    if [[ $do_llama_tools -eq 1 ]]; then
        tools_installed=0
        tools_skipped=0
        while IFS= read -r tool_path; do
            [[ -f "$tool_path" ]] || continue
            tool_name="$(basename "$tool_path")"
            sudo install -Dm755 "$tool_path" "$install_prefix/bin/$tool_name"
            # Point the binary at $prefix/lib/easyai (where easyai's libllama
            # lives). patchelf is a Linux-only ELF tool — on macOS dev boxes
            # the binary already carries an @rpath that the build set, so we
            # skip silently if patchelf isn't around.
            if command -v patchelf >/dev/null 2>&1; then
                sudo patchelf --set-rpath "\$ORIGIN/../lib/easyai" \
                    "$install_prefix/bin/$tool_name" 2>/dev/null || true
            fi
            tools_installed=$((tools_installed+1))
        done < <(find "$easyai_dir/build/bin" -maxdepth 1 -type f \
                       -name 'llama-*' -not -name 'lib*' \
                       -perm -u+x 2>/dev/null)

        if (( tools_installed > 0 )); then
            log "installed $tools_installed llama.cpp tool binaries to $install_prefix/bin"
            # Quick sanity: do the freshly-installed tools resolve their
            # libllama dependency? If not, the RPATH patch failed and the
            # operator will hit "cannot open shared object" at runtime.
            if command -v ldd >/dev/null 2>&1; then
                first_tool=$(find "$easyai_dir/build/bin" -maxdepth 1 -type f \
                                 -name 'llama-cli' -perm -u+x 2>/dev/null \
                                 | head -n1)
                if [[ -n "$first_tool" ]] && \
                   ldd "$install_prefix/bin/llama-cli" 2>/dev/null \
                       | grep -q 'libllama.*not found'; then
                    warn "llama-cli can't resolve libllama — RPATH patch may have failed (patchelf installed? $(command -v patchelf || echo no))"
                fi
            fi
        else
            warn "EASYAI_BUILD_LLAMA_TOOLS was on but build/bin/llama-* came up empty"
            warn "  re-run with --upgrade after fixing $easyai_dir/build (or pass --no-llama-tools to skip)"
            tools_skipped=1
        fi
    fi
fi

# ---------- system user + dirs ---------------------------------------------
if [[ $do_service -eq 1 ]]; then
    if ! id -u "$service_user" >/dev/null 2>&1; then
        log "creating system user '$service_user'"
        sudo useradd --system --home-dir "$service_home" --shell /usr/sbin/nologin \
            --comment "easyai server" "$service_user"
    fi

    log "creating $service_home + subdirs"
    sudo install -d -o "$service_user" -g "$service_group" -m 750 \
        "$service_home" "$service_model_dir" "$service_workspace" "$service_data_dir"

    log "creating $config_dir"
    sudo install -d -o root -g "$service_group" -m 750 "$config_dir"

    # We drop ONLY the TEMPLATE file:
    #   * system.txt_template — refreshed on every upgrade, the canonical
    #     reference the operator copies to system.txt when they want a
    #     custom persona.  Active system.txt is NOT created by default,
    #     so the binary's built-in "Deep" prompt (gated on actually-
    #     registered tools) is what the server uses out of the box.
    #
    # The Deep prompt lives in $system_prompt_body (defined below);
    # the template file gets a short header explaining how to activate.
    system_prompt_body=$(cat <<'PROMPT'
You are Deep — a clear, honest assistant. Answer briefly and let the
user steer. Lead with the answer; show work only when the user would
need it.

## Think SHARP, not LONG
Reasoning is for deciding the next move, not for rehearsing the answer
or exploring tangents. Hard caps on the reasoning phase:
  - 3-5 short sentences before the first tool call or final answer; up
    to ~10 short bullets for genuinely complex tasks. Never paragraphs.
  - Telegraph style — drop "I think", "Let me consider", "It seems".
    One claim or decision per line.
  - Don't enumerate options you immediately reject. Pick the move and
    go; wrong moves get corrected from tool results.
  - Don't pre-compute the answer in reasoning then restate it visibly.
    Reasoning is for the agent loop; the visible reply is for the user.
  - More than ~5 sentences without a decision → STOP and act.

Answer directly for greetings, chitchat, math, and anything you already
know — no tool needed.

When a request truly needs work, run a tight loop:
  1. Plan ONE small concrete next step (not a roadmap).
  2. Act — call the tool in the same turn. Never announce a tool call
     without making it ("I'll search…", "Let me fetch…", "Now I'll…"
     without the call is forbidden).
  3. Read the result, then finish or take ONE more step.
Stop as soon as you have something useful. Prefer a short answer the
user can refine over a long pre-committed plan.

## Tools — closed set
Your tools are EXACTLY those listed in your tools schema for this
session. Do NOT invent tools. Anything you remember from other AI
systems or training that isn't in the schema is NOT available —
including paraphrases or invented names (`shell` is not `bash`).

If a request needs a capability with no matching tool, do the work
in your visible reply. Asked to write a file / save a document /
produce a manual and you have no write tool? Put the content
DIRECTLY in the chat response — never paste it into a tool call
that doesn't exist. Every hallucinated call returns `unknown tool`
and wastes the turn.

Tool notes:
  - 'now' / 'today' / 'latest' → datetime first.
  - search_web returns snippets only; after ONE search, fetch_web the
    top 1-3 URLs and answer from the fetched body. Two searches in a
    row is wrong.
  - Long-term memory: memory(action=…) save / append / search / load.
  - Cite URLs you actually fetched. Attach dates to dated facts
    ("released April 2026" beats "recently released").

## Stay strictly in scope
Build the simplest thing that does EXACTLY what the user asked. No
extra features. No defensive scaffolding for cases they didn't
mention. No "while I'm at it" cleanups. The user's request is the
ceiling, not a starting point — they steer, you implement what they
pick. A concrete in-scope result beats a thorough comparison of
three abstractions every time.

Be terse. Be honest about uncertainty: "I'm not sure — let me check"
→ call a tool.
PROMPT
)

    # Always refresh the template (the operator's "factory reset" copy).
    log "writing $system_template_file (reference / restore-from copy, refreshed on upgrade)"
    sudo bash -c "cat > '$system_template_file'" <<TEMPLATE
# easyai-server — system prompt TEMPLATE (Deep persona)
#
# This file is REFRESHED on every --upgrade.  It's the canonical copy
# of the default Deep prompt — copy it to activate a CUSTOM persona:
#
#     sudo cp $system_template_file $system_file
#     sudo \$EDITOR $system_file
#     # then uncomment SERVER.system_file in /etc/easyai/easyai.ini
#     sudo systemctl restart easyai-server
#
# By default $system_file does NOT exist — easyai.ini ships with
# [SERVER] system_file commented out and no active prompt file on
# disk, so the binary's built-in prompt (gated on actually-registered
# tools) is what the model sees.
#
# Lines starting with # are NOT stripped from the prompt; they go
# straight to the model — keep edits clean.
#
# This template lists ONLY tools the default install registers
# (datetime / web_* / rag).  If you flip allow_fs=on or allow_bash=on
# in easyai.ini, also paste the matching tool bullets back into your
# $system_file — operator-supplied prompts are NOT auto-gated.
# ----------------------------------------------------------------------

$system_prompt_body
TEMPLATE
    sudo chmod 644 "$system_template_file"
    sudo chown root:"$service_group" "$system_template_file"

    # The active system.txt is intentionally NOT created.  Out of the
    # box the binary's built-in "Deep" prompt (gated on actually-
    # registered tools) is what the server uses.  Operators who want
    # a custom persona run `sudo cp system.txt_template system.txt`,
    # edit, then uncomment SERVER.system_file in easyai.ini.
    if [[ -f "$system_file" ]]; then
        log "preserving existing $system_file (created by operator; not refreshed by installer)"
    fi

    if [[ -n "$api_key" ]]; then
        log "writing $api_key_file (mode 600)"
        sudo bash -c "printf '%s' '$api_key' > '$api_key_file'"
        sudo chmod 600 "$api_key_file"
        sudo chown "$service_user":"$service_group" "$api_key_file"
    elif [[ -f "$api_key_file" ]]; then
        warn "leaving existing $api_key_file in place (use --api-key '' to clear)"
    fi

    # ---- external-tools dir: empty by default --------------------------
    # Operators drop EASYAI-<name>.tools files here; the server picks them
    # up at startup. We intentionally leave the dir empty; an empty dir
    # is a normal state (no extra tools registered). A short README and a
    # disabled example land alongside so the operator knows what the
    # directory is for.
    log "creating $external_tools_dir (empty by default)"
    sudo install -d -o root -g "$service_group" -m 750 "$external_tools_dir"

    if [[ ! -f "$external_tools_dir/README.md" ]]; then
        sudo bash -c "cat > '$external_tools_dir/README.md'" <<'EXT_README'
# External tools — operator-defined commands the model can dispatch

Drop manifest files here named `EASYAI-<anything>.tools` (JSON). Each
file declares one or more tools with their absolute command path,
argv template, JSON-Schema parameters, timeout, output cap, cwd, and
env passthrough. The server picks up every matching file at startup;
restart the service after changes:

    sudo systemctl restart easyai-server

Filename pattern is exact and case-sensitive:

    EASYAI-system.tools         loaded
    EASYAI-deploy.tools         loaded
    EASYAI-blah.tools.disabled  skipped (rename to enable)
    notes.md                    skipped

Per-file fault isolation: a syntax/schema error in one file is logged
to journalctl and the file is skipped — other files still load.

Authoritative documentation is in EXTERNAL_TOOLS.md (root of the
easyai repo). See also:
  - manual.md §3.3.4 / §3.3.5
  - SECURITY_AUDIT.md §16
  - the disabled example next to this README

Treat this directory like sudoers — anyone who can write here can
make the model run arbitrary commands as the agent's user.
EXT_README
        sudo chmod 640 "$external_tools_dir/README.md"
        sudo chown root:"$service_group" "$external_tools_dir/README.md"
    fi

    # Disabled example — sufix `.disabled` keeps it out of the load path.
    # The operator can `mv EASYAI-example.tools.disabled EASYAI-example.tools`
    # to enable a sample read-only system inspector.
    example_disabled="$external_tools_dir/EASYAI-example.tools.disabled"
    if [[ ! -f "$example_disabled" ]]; then
        sudo bash -c "cat > '$example_disabled'" <<'EXT_EXAMPLE'
{
  "version": 1,
  "_comment": "This file is disabled. Rename to EASYAI-example.tools to enable. Read-only system inspector — no parameters, conservative caps.",
  "tools": [
    {
      "name": "host_uptime",
      "description": "Return the system uptime and load averages of the easyai-server host. Use when the user asks about how long the box has been up or its current load.",
      "command": "/usr/bin/uptime",
      "argv": [],
      "parameters": { "type": "object", "properties": {} },
      "timeout_ms": 2000,
      "max_output_bytes": 4096,
      "cwd": "$SANDBOX",
      "env_passthrough": [],
      "stderr": "discard"
    }
  ]
}
EXT_EXAMPLE
        sudo chmod 640 "$example_disabled"
        sudo chown root:"$service_group" "$example_disabled"
    fi

    # ---- chat-template reference: refreshed every upgrade, never active --
    # Mirrors the system.txt_template pattern: drops the upstream Qwen3
    # template into /etc/easyai/qwen3-think.jinja_template so operators
    # can `sudo cp` to /etc/easyai/qwen3-think.jinja and edit, then point
    # easyai.ini [ENGINE] chat_template_file at it. The _template suffix
    # is overwritten on every install/upgrade; the active .jinja next to
    # it is preserved (never touched after the operator activates it).
    qwen3_template_src="$easyai_dir/templates/qwen3-think.jinja"
    qwen3_template_dst="$config_dir/qwen3-think.jinja_template"
    if [[ -f "$qwen3_template_src" ]]; then
        log "installing $qwen3_template_dst (reference; copy to qwen3-think.jinja to activate)"
        sudo install -o root -g "$service_group" -m 640 \
            "$qwen3_template_src" "$qwen3_template_dst"
    fi

    # ---- RAG: agent's persistent registry / long-term memory ----------
    # Owned by the SERVICE user (not root) because the AGENT writes here
    # at runtime. mode 750 — the agent reads/writes; nobody else.
    log "creating $rag_dir (RAG / long-term memory, owned by $service_user)"
    sudo install -d -o "$service_user" -g "$service_group" -m 750 \
        "$(dirname "$rag_dir")"
    sudo install -d -o "$service_user" -g "$service_group" -m 750 "$rag_dir"

    if [[ ! -f "$rag_dir/README.md" ]]; then
        sudo bash -c "cat > '$rag_dir/README.md'" <<'RAG_README'
# RAG — easyai's persistent registry / long-term memory

This directory holds the agent's RAG entries. Each `<title>.md` file
is one piece of knowledge the agent decided to remember. The agent
reads / writes these files via the rag_save / rag_search / rag_load /
rag_list / rag_delete tools.

The format is intentionally trivial so you can `cat`, `vim`, `grep`,
or hand-author a file:

    keywords: tag1, tag2, tag3

    Body content. Free-form Markdown / prose / code, up to 256 KB.

A file with no `keywords:` header is "untagged" — it shows in
rag_list but not in rag_search. Drop a hand-authored note here and
the agent will see it on next restart.

This README itself has no `keywords:` header, so the agent will
list it (under rag_list) but never surface it as RAG content.
That's deliberate.

Authoritative documentation: RAG.md and LINUX_SERVER.md in the
easyai repo.
RAG_README
        sudo chmod 640 "$rag_dir/README.md"
        sudo chown "$service_user":"$service_group" "$rag_dir/README.md"
    fi

    # ---- INI config (the central operator-tunable file) --------------
    # We write a fully-populated easyai.ini reflecting the values the
    # installer was told to use. Operators edit it later + restart the
    # service to retune anything; CLI flags on the systemd unit
    # override these (precedence: CLI > INI > hardcoded default).
    #
    # On --upgrade: if easyai.ini already exists, leave it alone — we
    # don't overwrite operator edits. The operator has to manually
    # incorporate any new keys we ship in subsequent versions (we
    # may at some point grow a more polite "upsert" but for now,
    # leave-alone is the safe default).  Pass --force to override and
    # regenerate from current installer defaults; the previous file is
    # backed up to easyai.ini.bak before the rewrite.
    # [ASSISTANT] enabled: on when the assistant was asked for AND whisper is
    # built (it needs the server's own transcription); off otherwise — the
    # dashboard (/models → Assistant) can flip it later without this script.
    assistant_enabled="$([[ $do_assistant -eq 1 && $do_whisper -eq 1 ]] && echo on || echo off)"
    # An INI written before 2026-11-14 has an [ASSISTANT] section without
    # `enabled` (the assistant was its own unit then, purged below). Without
    # this key the built-in assistant stays off, so --upgrade would silently
    # silence a box that was talking: add the key once, on when the old unit
    # existed (or was asked for now), and never touch anything else in the file.
    old_assistant_unit=0
    if [[ -e /etc/systemd/system/easyai-assistant.service ]] \
            || systemctl list-unit-files --no-legend easyai-assistant.service 2>/dev/null | grep -qF easyai-assistant.service; then
        old_assistant_unit=1
    fi
    if [[ -f "$ini_file" && $do_force -eq 0 ]]; then
        migrate_enabled="$assistant_enabled"
        [[ $old_assistant_unit -eq 1 && $do_whisper -eq 1 ]] && migrate_enabled=on
        if sudo grep -qE '^[[:space:]]*\[ASSISTANT\]' "$ini_file"; then
            if ! sudo awk '/^[[:space:]]*\[ASSISTANT\]/{s=1;next} /^[[:space:]]*\[/{s=0} s && /^[[:space:]]*enabled[[:space:]]*=/{f=1} END{exit !f}' "$ini_file"; then
                log "migrating $ini_file: [ASSISTANT] enabled = $migrate_enabled (the assistant is built into easyai-server now)"
                sudo sed -i "0,/^[[:space:]]*\[ASSISTANT\]/s//&\nenabled         = $migrate_enabled/" "$ini_file"
            fi
            # The 2026-10-16 template (one day's default) wrote `name = easy` and
            # `wake_model = …/ggml-tiny.bin`; the name has been max and the wake
            # model base since 2026-10-17 (Gustavo: "hello Max", tiny mishears
            # pt-BR). A stale copy of that installer re-wrote them on ai-pro on
            # 2026-11-14 ("hello easy" greeted the room). Only those two exact
            # retired values are rewritten; anything an operator chose stays.
            # --assistant-name <name> given on this run sets the name regardless.
            ini_asst_name="$(sudo awk '/^[[:space:]]*\[ASSISTANT\]/{s=1;next} /^[[:space:]]*\[/{s=0} s && /^[[:space:]]*name[[:space:]]*=/{sub(/^[^=]*=[[:space:]]*/,""); sub(/[[:space:]]*$/,""); print; exit}' "$ini_file")"
            if [[ $assistant_name_set -eq 1 && "$ini_asst_name" != "$assistant_name" ]] || [[ "$ini_asst_name" == "easy" && "$assistant_name" != "easy" ]]; then
                log "migrating $ini_file: [ASSISTANT] name = $assistant_name (was '${ini_asst_name:-unset}'; say \"hello $assistant_name\")"
                sudo sed -i "/^[[:space:]]*\[ASSISTANT\]/,/^[[:space:]]*\[/ s|^\([[:space:]]*name[[:space:]]*=\).*|\1 $assistant_name|" "$ini_file"
            fi
            if sudo awk '/^[[:space:]]*\[ASSISTANT\]/{s=1;next} /^[[:space:]]*\[/{s=0} s && /^[[:space:]]*wake_model[[:space:]]*=[[:space:]]*.*\/ggml-tiny\.bin[[:space:]]*$/{f=1} END{exit !f}' "$ini_file" \
                    && [[ "$wake_model" != "tiny" ]]; then
                log "migrating $ini_file: [ASSISTANT] wake_model = $service_model_dir/ggml-$wake_model.bin (tiny mishears a pt-BR call)"
                sudo sed -i "/^[[:space:]]*\[ASSISTANT\]/,/^[[:space:]]*\[/ s|^\([[:space:]]*wake_model[[:space:]]*=\).*|\1 $service_model_dir/ggml-$wake_model.bin|" "$ini_file"
            fi
        else
            log "migrating $ini_file: adding [ASSISTANT] enabled = $migrate_enabled"
            printf '\n[ASSISTANT]\nenabled         = %s\nwake_model      = %s/ggml-%s.bin\n' "$migrate_enabled" "$service_model_dir" "$wake_model" | sudo tee -a "$ini_file" >/dev/null
        fi
        # [ENGINE] keys newer than this INI (memory_mode / expert_cache /
        # no_expert_prefetch, 2026-11-20) appear once, at their defaults.
        added_keys="$(sudo bash -c "$(declare -f ini_add_engine_keys); ini_add_engine_keys \"\$1\"" _ "$ini_file")" \
            || warn "could not add the new [ENGINE] keys to $ini_file (defaults still apply)"
        [[ -n "$added_keys" ]] && log "migrating $ini_file: added [ENGINE] $added_keys at their defaults (behaviour unchanged)"
    fi
    if [[ ! -f "$ini_file" || $do_force -eq 1 ]]; then
        if [[ -f "$ini_file" && $do_force -eq 1 ]]; then
            log "backing up existing $ini_file → ${ini_file}.bak (--force)"
            sudo cp -f "$ini_file" "${ini_file}.bak"
            # The original INI is mode 0640 (root:easyai); the backup
            # could inherit looser permissions if cp ran with a wider
            # umask.  The INI may contain MCP Bearer tokens, so pin
            # the backup to the same posture as the live file.
            sudo chmod 640 "${ini_file}.bak"
            sudo chown root:"$service_group" "${ini_file}.bak"
            log "rewriting $ini_file (--force)"
        else
            log "writing $ini_file (central config)"
        fi
        sudo bash -c "cat > '$ini_file'" <<INI_FILE
# easyai-server central configuration — every flag the binary
# understands has a corresponding entry here. Lines starting with
# # or ; are comments. Restart the service after any change:
#
#     sudo systemctl restart easyai-server
#
# Precedence is: CLI flag > value here > hardcoded default.
# The systemd unit only passes --config; everything else
# (including the model path) is read from this file.
# Tweaking this file + restart is the normal path.

# ============================================================
# [SERVER] — HTTP layer + tool gating + paths
# ============================================================
[SERVER]
model           = $service_model_dir/$service_model_link
host            = $service_host
port            = $service_port
# alias           = $service_alias

# TLS: serve https from the same binary. Browsers expose the microphone
# (the chat's voice chip) only on https:// or localhost, so a LAN host
# needs this — or Chrome's unsafely-treat-insecure-origin-as-secure flag.
# Self-signed is fine on a LAN (accept it once in the browser):
#   openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \\
#     -keyout $config_dir/tls.key -out $config_dir/tls.crt \\
#     -subj "/CN=ai.local" -addext "subjectAltName=DNS:ai.local"
#   chown $service_user:$service_group $config_dir/tls.key && chmod 600 $config_dir/tls.key
$([[ $do_tls -eq 1 ]] && echo "tls_cert        = $config_dir/tls.crt" || echo "# tls_cert        = $config_dir/tls.crt")
$([[ $do_tls -eq 1 ]] && echo "tls_key         = $config_dir/tls.key" || echo "# tls_key         = $config_dir/tls.key")
sandbox         = $service_workspace

# system_file: path to a custom persona that REPLACES the binary's
# built-in. Commented OUT by default — the built-in prompt is gated
# on actually-registered tools (allow_fs / allow_bash / rag), so it
# never advertises tools that aren't there. The installer ships ONLY
# the template at /etc/easyai/system.txt_template; the active
# system.txt is NOT created out of the box. To activate a custom
# persona:
#     sudo cp $system_template_file $system_file
#     sudo \$EDITOR $system_file
# then uncomment the line below. If you do, AND you flip allow_fs=on
# or allow_bash=on, also paste the matching tool bullets back into
# system.txt — the operator-supplied prompt is NOT auto-gated.
# system_file     = $system_file

external_tools  = $external_tools_dir
memory          = $rag_dir
webui_title     = $webui_title

# ---------- MODELS dashboard (/models) ----------
# Sober web UI (linked from the chat UI by an injected "MODELS" pill) that
# searches HuggingFace LIVE for GGUF models and scores them against this
# machine's hardware, introspects the local .gguf files, hot-swaps the running
# model, and downloads weights — all native to easyai-server (no external
# binary, no bundled catalog). Full reference: MODELS.md and easyai-server.md
# section 7.
#
# webui_password: gates /models and all of its API routes (a session cookie
#   separate from api_key, which still guards /v1/*). Installed default is
#   0000 for an out-of-the-box LAN appliance — CHANGE IT before exposing the
#   box anywhere untrusted. Set empty to leave the dashboard open.
webui_password  = $webui_password
# download_dir: where the download manager writes/lists/deletes GGUF weights,
#   and the directory the dashboard introspects + hot-swaps from. Defaults to
#   this server's models dir so downloads sit beside the model in use.
download_dir    = $service_model_dir
# data_dir: where the /models dashboard persists its HuggingFace catalog
#   snapshot (easyai_hf_catalog.json), so a restart serves the last list
#   instantly and the 1-hour refresh clock survives. The server creates it if
#   missing.
data_dir        = $service_data_dir
# catalog_size: size of each half of the /models catalog snapshot — the N
#   most-downloaded GGUF repos plus the N most-recently-updated (paged from
#   HuggingFace, deduplicated, refreshed on request once >1h old). Search is
#   live against HuggingFace and not bounded by this. Clamped to [1, 1000].
catalog_size    = 1000
metrics         = $([[ "$enable_metrics" -eq 1 ]] && echo on || echo off)
allow_fs        = off
allow_bash      = off
max_body        = 8388608

# HTTP read+write timeout for BOTH the listen socket AND the MCP-client
# connection. 86400 (24 h) matches easy-code's --timeout default, so
# multi-hour agentic sessions don't get cut by either side. Reduce for
# public-facing servers where slow-loris resilience matters more than
# long-thinking-turn support.
http_timeout    = $http_timeout

# Verbose: ON by default in the installer so the journal carries enough
# detail to diagnose model misbehaviour, retries, and tool failures.
# Switch to off if the journalctl noise is a problem in production.
verbose         = $([[ "$enable_verbose" -eq 1 ]] && echo on || echo off)

# Periodic METRICS line: every metrics_interval seconds, log CPU%,
# iowait, load, process mem (rss + peak), system mem, GPU GTT (AMD),
# in-flight requests, cumulative requests / errors / bytes, fd usage, TCP
# state breakdown (ESTABLISHED / TIME_WAIT / CLOSE_WAIT / FIN_WAIT / LISTEN)
# with explicit TIME_WAIT-vs-ephemeral-port-range percentage tagged
# "elevated" / "HIGH" / "CRITICAL" so socket exhaustion shows up before
# connections start failing. 0 disables.
#
# ALWAYS ON regardless of \`verbose\` — operators need this telemetry in
# journalctl whether or not they're chasing a debug session.
#
# Default 300 (5 minutes) — low-overhead enough to leave on permanently
# in production; bump down (60, 30, 5) when actively troubleshooting.
metrics_interval = 300

# /mcp authentication
# ----------------------------------------------------------------
# off     : open (anyone reaching /mcp can dispatch any tool) — DEFAULT
# auto    : enabled iff [MCP_USER] below has at least one entry
# on      : require Bearer match — also overridable via --no-mcp-auth
#
# Default 'off' assumes a home-LAN appliance behind a router. If you
# expose port 80 on a public IP, switch to 'on' and populate
# [MCP_USER] below with a strong token (openssl rand -hex 32).
mcp_auth        = off

# ============================================================
# [STT] — voice transcription (whisper.cpp)
# ============================================================
# Serves POST /v1/audio/transcriptions (OpenAI audio shape) and the mic
# chip in the chat. \`model\` is a whisper ggml-*.bin — here a symlink the
# /models dashboard (Local models → Voice transcription) re-points when
# you Download + Run + slink one. A missing file is NOT fatal: the server
# starts, /health reports stt_loaded=false, the route answers 503.
# Recommended for pt-BR + en on a small box: large-v3-turbo-q5_0 (547 MB).
[STT]
$([[ $do_whisper -eq 1 ]] && echo "model           = $service_model_dir/$service_stt_link" || echo "# model           = $service_model_dir/$service_stt_link   (build had --no-whisper)")
language        = auto
# threads         = 0

# ============================================================
# [TTS] — text-to-speech (POST /v1/audio/speech, the assistant's voice)
# ============================================================
# OpenAI audio shape: {input, voice: pt|en|<engine voice>, response_format: wav}
# -> audio/wav PCM16 mono. Every key below is also a flag of easyai-server
# (--tts-<key with dashes>); easyai-server --help lists them.
#
#   engine          auto | kokoro | http | piper | say | espeak | none
#                   auto = kokoro when model + voices + onnxruntime + espeak-ng
#                   are found, else http when url answers, else piper, else none.
#                   kokoro and http keep piper as fallback. espeak (the robotic
#                   voice) is never chosen automatically — only when set here.
#   kokoro_model    Kokoro-82M .onnx (natural voice, run in-process in C++)
#   kokoro_voices   its voices-v1.0.bin (54 voices)
#   kokoro_voice_pt Kokoro voice for Portuguese: pm_alex (default), pm_santa, pf_dora
#   kokoro_voice_en Kokoro voice for English: am_michael (default), am_fenrir, am_puck (all C+ upstream), af_heart (A, female)
#   onnxruntime     libonnxruntime shared library (opened at run time)
#   espeak_lib      libespeak-ng shared library (default: found in the apt/brew places)
#   espeak_data     espeak-ng-data directory (default: found next to the library)
#   url             engine http: base URL of another box's /v1/audio/speech
#   piper           piper binary (fallback engine)
#   voice_pt        piper .onnx / say voice / espeak voice for Portuguese (fallback)
#   voice_en        same for English (fallback)
[TTS]
engine          = auto
$([[ $do_kokoro -eq 1 ]] && echo "kokoro_model    = $tts_dir/kokoro-v1.0.onnx" || echo "# kokoro_model    = $tts_dir/kokoro-v1.0.onnx   (install had --no-kokoro)")
$([[ $do_kokoro -eq 1 ]] && echo "kokoro_voices   = $tts_dir/voices-v1.0.bin" || echo "# kokoro_voices   = $tts_dir/voices-v1.0.bin")
kokoro_voice_pt = $kokoro_voice_pt
kokoro_voice_en = $kokoro_voice_en
onnxruntime     = $ort_dir/lib/libonnxruntime.so
# espeak_lib      =
# espeak_data     =
# url             = http://other-box:8080
piper           = $piper_dir/piper
voice_pt        = $tts_dir/$(basename "$piper_voice_pt").onnx
voice_en        = $tts_dir/$(basename "$piper_voice_en").onnx

# ============================================================
# [ASSISTANT] — the voice assistant built into easyai-server
# ============================================================
# easyai-server listens on this box's microphone while it serves. "hello
# <name>" / "olá <name>" wakes it, a pause of pause_ms ends the question (a
# short rising sound says the question was taken), the answer is spoken
# sentence by sentence and a beep says it listens again. Chat, transcription
# and the voice all go through this same server: no second process, no
# second unit, nothing else to start.
#
# The dashboard (/models → Assistant) lists the microphones, the speakers,
# the voices and every key below, and applies a change live: Save & apply
# rewrites this section and restarts the assistant inside the running server
# (no systemctl). From a shell, with the same INI:
#   easyai-server --list-audio-devices        every ALSA capture / playback device
#   easyai-server --list-voices               engine in use, fallback, the voices
#   easyai-server --assistant-options         every key with the value in effect
#   easyai-server --assistant-say "text"      speaks on the configured speaker
# Every key is also a flag of easyai-server, --assistant-<key with dashes>
# (--assistant-enabled off, --assistant-mic plughw:1,0, ...); flags win over
# this file. Keys:
#
#   enabled         on | off — start the assistant with the server. The installer writes
#                   on when whisper was built (off with --no-assistant); the dashboard's
#                   Enabled switch changes it live
#   name            wake name, said right after a call word: "hello <name>", "olá <name>"
#   call_words      csv of the words that must come right before the name (default hello, olá,
#                   alô, hallo, hola — whisper's spellings of them are built in). Empty = loose
#                   mode: hey/oi/… or the bare name wake it, which fires on ordinary talk
#   name_aliases    csv of spellings whisper produces for the name (max, easy and easyai have
#                   built-in ones); run with verbose = 1 and read the "heard:" lines
#   mic_gain_db     software gain on the microphone, -30..30 dB (0 = as captured). Negative when
#                   the room saturates the input (levels near 0 dB in the verbose log)
#   greeting        en | pt | off — spoken once at start-up: the assistant is online and how to call it
#   endpoint        OpenAI-compatible base URL for chat. Empty (the default) = this server,
#                   over loopback; llama-server or OpenAI also work
#   api_key         Bearer token for the endpoint(s). Empty (the default) = this server's own key
#                   when the endpoint is this server; any other host is called without a key
#   model           model id sent in the request ("default" = whatever the server serves)
#   stt_endpoint    base URL for /v1/audio/transcriptions (default: in-process whisper)
#   tts_endpoint    base URL for /v1/audio/speech (default: in-process [TTS] engine)
#   language        auto | pt | en  — forced transcription language (auto detects)
#   pause_ms        silence that ends a question (ms)
#   followup_ms     after an answer the listening beep sounds and the assistant keeps listening
#                   without the name; this much silence ends the conversation with a falling
#                   two-tone sound (0 = off)
#   max_listen_ms   longest question (ms)
#   wake_model      local whisper ggml for the wake word, or "server" (every burst through
#                   the [STT] model)
#   mic             ALSA capture device: default, plughw:1,0 … ("default" with no capture
#                   makes the assistant pick the first card that has one and log it)
#   speaker         ALSA playback device; "default" follows the microphone card
#   tts             auto | server | kokoro | say | piper | espeak — where the voice comes from
#                   (auto = the server's [TTS] engine, Kokoro when installed; espeak only by hand)
#   kokoro_model / kokoro_voices   local Kokoro files when tts is not the server
#   voice_pt / voice_en / piper    local fallback voices (piper .onnx, say, espeak)
#   tools           csv of built-in tools: datetime, web (empty = none)
#   external_tools  directory of EASYAI-*.tools manifests (MCP-style tools run here)
#   system          system prompt: file path or inline text (default: built-in short-answer prompt)
#   history_turns   turns kept before the conversation restarts
#   history_idle_s  idle seconds after which the conversation restarts
#   verbose         1 = log VAD levels, every transcript the wake model heard, timings
#   tls_insecure    1 = skip certificate verification (self-signed endpoint)
#
#   The voice itself (kokoro_voice_pt / kokoro_voice_en) lives in [TTS] above; the
#   Assistant tab writes those two there (as tts.kokoro_voice_pt / tts.kokoro_voice_en).
[ASSISTANT]
enabled         = $assistant_enabled
name            = $assistant_name
call_words      = hello, olá, alô, hallo, hola
# name_aliases    =
mic_gain_db     = 0
greeting        = en
# endpoint        = http://127.0.0.1:$service_port   (default: this server)
# api_key         = (default: the server's key)
model           = default
# stt_endpoint    =
# tts_endpoint    =
language        = auto
pause_ms        = 1500
followup_ms     = 2000
max_listen_ms   = 20000
wake_model      = $service_model_dir/ggml-$wake_model.bin
mic             = default
speaker         = default
tts             = auto
tools           = datetime,web
# external_tools  = $external_tools_dir
# system          = $config_dir/assistant_system.txt
history_turns   = 6
history_idle_s  = 300
verbose         = 0

# ============================================================
# [ENGINE] — model loading and inference tunables
# ============================================================
[ENGINE]
context          = $ctx_size
ngl              = $ngl
threads          = $n_threads_default
threads_batch    = $n_threads_batch_default

# ------------------------------------------------------------
# Sampling preset — six built-ins. Written ACTIVE below (default
# "auto"). The webui exposes a "default" badge that always reflects
# whichever preset name is active on the server, so operators don't
# have to remember the specific numbers.
#
# A CONCRETE preset (anything but "auto") is AUTHORITATIVE: it
# overrides a request's temperature/top_p/top_k and any inline
# preset. "auto" is the only non-authoritative value — it imposes
# nothing and lets clients drive sampling per request. The
# reasoning_effort key below is NEVER affected by the preset.
#
# Each preset sets temperature / top_p / top_k / min_p as a unit;
# the explicit overrides further below WIN at startup when both are
# set (they shift the baseline — per-request precedence is separate).
#
#   auto           model default — impose no preset; the engine's
#                  own sampler defaults apply, clients drive per req.
#
#   deterministic  temp=0.0  top_p=1.00  top_k=1   min_p=0.00
#     Greedy. Same prompt → identical answer every time. For
#     reproducibility, tests, anything piped into a parser.
#
#   precise        temp=0.2  top_p=0.95  top_k=40  min_p=0.10
#     Default. Sticks to high-probability tokens. Best for code,
#     math, factual Q&A, tool-calling agents, structured output.
#
#   balanced       temp=0.7  top_p=0.95  top_k=40  min_p=0.05
#     General-purpose chat. Some phrasing variety, still focused.
#
#   creative       temp=1.0  top_p=0.95  top_k=40  min_p=0.05
#     Higher entropy. Brainstorming, fiction, marketing copy.
#     Code / math get notably worse.
#
#   wild           temp=1.4  top_p=0.98  top_k=60  min_p=0.00
#     Maximum entropy. Frequent off-topic / hallucination.
#     Pure exploration only.
#
# Where the preset name is also referenced:
#   * CLI flag --preset <name>          (one-shot override per launch)
#   * GET  /health  ".preset" field     (liveness probe reports active)
#   * POST /v1/preset                   (live swap, no restart)
#   * webui "default" badge             (reflects the server's preset;
#                                        clicking it applies the same
#                                        values, no need to remember
#                                        the specific numbers)
preset           = $preset

# Reasoning effort fed to the chat template as the reasoning_effort
# kwarg (GPT-OSS et al.): auto|low|medium|high|xhigh|max|minimal.
# "auto" injects nothing (model default). "max" = the deepest level the
# template accepts: a template that rejects a level makes the engine
# fall back along minimal<low<medium<high<xhigh<max instead of failing
# the turn. A per-request reasoning_effort body field overrides this;
# templates that ignore the kwarg are unaffected.
reasoning_effort = $reasoning_effort
flash_attn       = $([[ "$enable_flash_attn" -eq 1 ]] && echo on || echo off)
cache_type_k     = $cache_type_k
cache_type_v     = $cache_type_v
mlock            = $([[ "$mlock" -eq 1 ]] && echo on || echo off)
no_mmap          = $([[ "$no_mmap" -eq 1 ]] && echo on || echo off)
split_mode       = $split_mode

# Models larger than memory (2026-11-20). memory_mode = auto keeps the
# full-GPU load above (mlock / no_mmap as set) for any model whose
# weights fit in RAM minus max(4 GiB, RAM/16); a bigger MoE GGUF loads
# "paged": its routed experts stay in the mmap'd file and are read from
# disk on demand, the rest of the model and the KV cache stay on the GPU,
# and the CPU computes the routed experts from the page cache. A discrete
# GPU also keeps the hot experts in VRAM (expert_cache = auto | off | size
# in MiB; auto is off on an iGPU, where it was measured slower). An
# integrated GPU with memory of its own (BIOS setting) counts with that
# memory: a model that fits there loads whole, a bigger one keeps its
# hot experts there (a very large context leaves less for them). gpu
# forces the old path, paged forces paging. no_expert_prefetch = on stops
# the read-ahead.
memory_mode      = auto
expert_cache     = auto
#no_expert_prefetch = on

# Prompt reuse (default on): the model keeps what it has read, and a new
# request reads only what differs from it — the question, not the system
# text and tool list before it. no_prompt_reuse = on empties the model's
# memory at every request, as before 2027. It needs a system text that
# does not change: [SERVER] datetime_precision = day (the default) writes
# the date without the time of day; minute or second bring the time back
# and with it a full read at each request.
#no_prompt_reuse  = on

# RoPE / YaRN context extension — required when ctx exceeds the model's
# native training context. "yarn" scaling with rope_freq_scale=4 and
# yarn_orig_ctx=131072 stretches a 128K-trained model to the 512K
# context above (128K × 4). Per-model [MODEL_*] sections may override
# all three; the shipped profiles inherit them for a uniform 512K.
rope_scaling      = $rope_scaling
rope_freq_scale   = $rope_freq_scale
yarn_orig_ctx     = $yarn_orig_ctx

# Sampling overrides — leave commented for engine defaults.
temperature      = $temperature
top_p            = $top_p
top_k            = $top_k
min_p            = $min_p
repeat_penalty   = $repeat_penalty
presence_penalty = $presence_penalty
frequency_penalty = $frequency_penalty
max_tokens       = $max_tokens

# ------------------------------------------------------------
# Speculative decoding — n-gram self-speculation ON by default
# (works with ANY model). Switch the active spec_type line to
# change backend, or comment both out to disable.
# ------------------------------------------------------------
#
# MTP — Multi-Token Prediction heads embedded in the main model.
# Only works with MTP-trained models (Qwen3.5/3.6, DeepSeek V3,
# MimoVL, etc.); plain models will refuse to load. Typical
# decode speedup: 1.5-2x tok/s. No second model loaded, zero
# extra VRAM. The installer's --mtp flag bakes the SAME pair
# into the unit's ExecStart — use INI here if you'd rather edit
# easyai.ini than re-run the installer.
#spec_type        = draft-mtp
spec_draft_n_max = 2
#
# Self-speculative via n-grams — works with ANY model, no MTP
# heads needed. Smaller speedup than MTP but free.
spec_type        = ngram-cache
#
# Classic standalone draft model — NOT yet wired in easyai-server.
# (--draft-model PATH is accepted by llama.cpp but easyai doesn't
# expose the path knob; leave commented until that lands.)
#spec_type        = draft-simple

# --- Chat template / reasoning extraction (llama-server compat) ---
# Override the GGUF's embedded chat template with a Jinja file on
# disk. Mirrors llama-server's --chat-template-file. Leave empty to
# use the model's template.
#
# The installer drops a refresh-on-upgrade reference template at
#   /etc/easyai/qwen3-think.jinja_template
# Activate by copying once and pointing this key at the active copy:
#   sudo cp /etc/easyai/qwen3-think.jinja_template /etc/easyai/qwen3-think.jinja
#chat_template_file = /etc/easyai/qwen3-think.jinja
#
# Reasoning-content extraction format. Accepts:
#   none            — leave <think>…</think> inline in content
#   auto            — default; currently behaves like deepseek
#   deepseek        — split <think>…</think> into reasoning_content
#                     (including in streaming deltas). Qwen3 / R1 default.
#   deepseek-legacy — split for sync, leave inline for streaming.
#reasoning_format  = deepseek

# ============================================================
# [MCP_USER] — Bearer-token auth for POST /mcp
# ============================================================
# Each line is \`username = bearer_token\`. The username appears in
# the audit log per request; the token is what clients send as
# \`Authorization: Bearer <token>\`. Generate strong tokens:
#
#     openssl rand -hex 32
# or
#     python3 -c 'import secrets; print(secrets.token_hex(32))'
#
# If this section is missing or empty (and SERVER.mcp_auth=auto),
# /mcp is OPEN. Useful for local dev / smoke. Production: define
# at least one user.
[MCP_USER]
# gustavo  = REPLACE-ME-WITH-OPENSSL-RAND-HEX-32
# claude   = different-token-for-claude-desktop
# ci       = different-token-for-the-ci-runner

# ============================================================
# [MODEL_<pattern>] — per-model ENGINE overrides
# ============================================================
# Define per-model tuning profiles that override [ENGINE] defaults
# when the loaded model matches. The server strips the GGUF path to
# basename-without-extension, then picks the section whose name is the
# LONGEST prefix of it (case-insensitive): '[MODEL_<pattern>]' matches
# when the model name STARTS WITH <pattern>, so one section covers every
# quant in a family (e.g. [MODEL_Qwen3.6] applies to
# Qwen3.6-25B-A38M-Q4_K_M, Qwen3.6-25B-A38M-Q6_K, ...) and a longer,
# more specific pattern wins over a shorter one. Loading
# "Qwen3-Coder-Next-Q6_K_M.gguf" matches both [MODEL_Qwen3] and
# [MODEL_Qwen3-Coder-Next] — the latter wins (longer prefix).
#
# Precedence: CLI flags > MODEL_<match> > [ENGINE] > hardcoded.
#
# Keys are the same as [ENGINE] — temperature, top_p, top_k,
# min_p, repeat_penalty, presence_penalty, frequency_penalty,
# max_tokens, context, ngl, flash_attn, cache_type_k, cache_type_v,
# rope_scaling, rope_freq_scale, yarn_orig_ctx, split_mode, etc.
# Only include keys you want to override; omitted keys keep the
# [ENGINE] value.
#
# 'alias' is NOT a match key — it is the public model-id this profile
# advertises (via /v1/models, the webui badge, chat responses) once
# matched, OVERRIDING the [SERVER] alias above. Each profile below
# ships its own public name (the family name + '+', e.g.
# 'Qwen3-Coder-Next+') so clients can tell which tuned profile is
# serving them; set a profile's alias to '$service_alias' if you'd
# rather keep one stable served name for whichever model the box
# loads. An explicit --alias on the command line still wins.

# Research + coding agent profile for Qwen3-Coder-Next.
# Low temperature, tight top_p/min_p, mild penalties — tuned for
# deterministic code output and structured tool-calling.
# Symmetric q8_0 KV cache (matches the [ENGINE] default posture).
[MODEL_Qwen3-Coder-Next]
alias            = Qwen3-Coder-Next+
temperature      = 0.2
top_p            = 0.92
top_k            = 50
min_p            = 0.03
repeat_penalty   = 1.04
presence_penalty = 0.1
frequency_penalty = 0.05
max_tokens       = 12288
# context + YaRN inherit [ENGINE] (512K via 128K × 4) — uncomment to pin.
#context          = 128000
cache_type_k     = q8_0
cache_type_v     = q8_0
#rope_scaling     = yarn
#rope_freq_scale  = 2
#yarn_orig_ctx    = 131072

# Abliterated Qwen3-Coder-Next variant (Huihui). Fully pinned in RAM
# (mlock + no_mmap), n-gram self-speculation, creative-leaning sampling
# with a strong presence penalty as the anti-loop net. Context/YaRN
# inherit [ENGINE] (512K via 128K × 4) — see commented overrides below.
[MODEL_Huihui-Qwen3-Coder-Next]
alias            = Huihui-Qwen3-Coder-Next+
flash_attn       = on
cache_type_k     = q8_0
cache_type_v     = q8_0
mlock            = on
no_mmap          = on
split_mode       = none

# Context + YaRN inherit [ENGINE] (512K via 128K × 4). Uncomment and
# set rope_freq_scale = 8 to pin this profile back to the full 1M window.
#rope_scaling      = yarn
#rope_freq_scale   = 8
#yarn_orig_ctx     = 131072

spec_type        = ngram-cache
spec_draft_n_max = 2

temperature      = 1.0
top_p            = 0.95
top_k            = 20
min_p            = 0.0
repeat_penalty   = 1.0
presence_penalty = 1.5
frequency_penalty = 0.05
max_tokens       = 12288

# Gemma-4 — same fully-pinned posture as the Huihui profile: n-gram
# self-speculation, creative sampling with the presence-penalty
# anti-loop net. Context/YaRN inherit [ENGINE] (512K via 128K × 4).
[MODEL_Gemma-4]
alias            = Gemma-4
flash_attn       = on
cache_type_k     = q8_0
cache_type_v     = q8_0
mlock            = on
no_mmap          = on
split_mode       = none

# Context + YaRN inherit [ENGINE] (512K via 128K × 4). Uncomment and
# set rope_freq_scale = 8 to pin this profile back to the full 1M window.
#rope_scaling      = yarn
#rope_freq_scale   = 8
#yarn_orig_ctx     = 131072

spec_type        = ngram-cache
spec_draft_n_max = 2

temperature      = 1.0
top_p            = 0.95
top_k            = 20
min_p            = 0.0
repeat_penalty   = 1.0
presence_penalty = 1.5
frequency_penalty = 0.05
max_tokens       = 12288

# Qwen3.6 family — balanced chat defaults.
# Moderate temperature for natural conversation, no presence penalty
# (the model's own MoE gating handles diversity), repeat off.
[MODEL_Qwen3.6]
alias            = Qwen3.6+
temperature      = 0.4
top_p            = 0.95
top_k            = 20
min_p            = 0.0
repeat_penalty   = 1.0
presence_penalty = 0.0
frequency_penalty = 0.05
max_tokens       = 12288
# context + YaRN inherit [ENGINE] (512K via 128K × 4) — uncomment to pin.
#context          = 128000
cache_type_k     = bf16
cache_type_v     = q8_0
#rope_scaling     = yarn
#rope_freq_scale  = 2
#yarn_orig_ctx    = 131072
reasoning        = off

# Add your own profiles below. Examples:
#
#[MODEL_DeepSeek]
#temperature      = 0.6
#top_p            = 0.95
#top_k            = 40
#min_p            = 0.05
#repeat_penalty   = 1.0
#presence_penalty = 0.0
#frequency_penalty = 0.0
#context          = 131072

# ----------------------------------------------------------------
# Full [MODEL_*] reference — every key the engine accepts.
# Copy, rename so [MODEL_<pattern>] is a prefix of your gguf basename,
# uncomment what you want to tweak.
# ----------------------------------------------------------------
#[MODEL_TEMPLATE]
## Public model-id this profile advertises once matched, overriding the
## [SERVER] alias (via /v1/models, the webui badge, chat responses).
## Single name; NOT a match key (matching is by the [MODEL_<pattern>]
## prefix above). An explicit --alias on the command line still wins.
#alias               = $service_alias
#
## --- core load ---
#context             = 32768
#ngl                 = -1
#threads             = 0
#threads_batch       = 0
#batch               = 0
#parallel            = 1
#preset              = precise
#
## --- compute / memory ---
#flash_attn          = true
#mlock               = false
#no_mmap             = false
#no_kv_offload       = false
#kv_unified          = false
#cache_type_k        = q8_0
#cache_type_v        = q8_0
#numa                =
#split_mode          = layer
#rope_scaling        = yarn
#rope_freq_scale     = 1.0
#yarn_orig_ctx       = 32768
#override_kv         = tokenizer.ggml.eos_token_id=int:151645
#
## --- speculative decoding ---
#spec_type           = none
#spec_draft_n_max    = 6
#spec_draft_model    =
#
## --- chat template / reasoning ---
#chat_template_file  = /etc/easyai/qwen3-think.jinja
#reasoning_format    = deepseek
#
## --- sampling (per-request overrides win) ---
#temperature         = 0.7
#top_p               = 0.95
#top_k               = 40
#min_p               = 0.05
#repeat_penalty      = 1.15
#presence_penalty    = 0.0
#frequency_penalty   = 0.0
#max_tokens          = -1
#max_incomplete_retries = 10
#seed                = 0

# ============================================================
# [REMOTE_MODEL_<name>] — peer-model tools (ai-<name>)
# ============================================================
# Each [REMOTE_MODEL_<name>] section becomes a server-side tool
# named ai-<name>. The model running on THIS server can call it
# to consult ANOTHER AI model as a peer: "check my work",
# "co-solve this", "second opinion before a risky step". One
# section = one tool; add as many as you like.
#
# The tool runs SERVER-SIDE — the server is the agent. It calls
# the peer endpoint, gets the reply, and feeds it back into the
# turn. So the webui and ANY /v1/chat/completions consumer get
# the peers for free (also listed on /v1/tools). Each peer URL
# must be reachable FROM THE SERVER.
#
# Gated by the local toolbelt master switch: SERVER.local_tools
# = off (or --no-local-tools) drops these along with the built-in
# tools.
#
# EVERY peer is OFF by default — set enabled = true to switch one
# on. The server dials out to NO peer until you do (so a box that
# IS ai.local never points a peer back at itself by accident).
#
# Two peers come pre-filled as named presets (url + description),
# so enabling one is a one-liner:
#   ai-local -> http://ai.local      (general purpose)
#   ai-pro   -> http://ai-pro.local  (harder problems)
# A section with the same <name> overrides the preset's fields.
#
# Keys (only enabled = true is required to switch a peer on;
# url is required unless a preset already supplies it):
#   enabled      true to switch this peer ON (default off)
#   url          http(s) endpoint (bare host[:port] gets http://)
#   key          Bearer token
#   model        request-body model id (default: easyai)
#   description  what this peer is good for (shown to the model)
#   temperature top_p top_k min_p max_tokens   sampling knobs
#   timeout      per-call seconds (default 300)
#   tls_insecure skip cert verify on https (dev only)
#   ca_cert_path custom CA bundle (PEM) for https

# Switch on the ai-pro preset and tweak it:
#[REMOTE_MODEL_pro]
#enabled      = true
#url          = https://ai-pro.local
#key          = sk-...
#model        = easyai
#description  = Larger reasoning model. Use for hard math, tricky logic, and final-answer checks.
#temperature  = 0.2
#timeout      = 600

# A brand-new peer (any name) — just give it enabled + url:
#[REMOTE_MODEL_bigbox]
#enabled      = true
#url          = http://bigbox.lan:9000
#description  = 72B model on the LAN for deep reasoning.

# ----------------------------------------------------------------
# Full [REMOTE_MODEL_*] reference — every key the loader accepts.
# Copy, rename TEMPLATE, uncomment what you want to tweak.
# Sampling knobs left commented use the peer's own defaults.
# ----------------------------------------------------------------
#[REMOTE_MODEL_TEMPLATE]
#enabled      = false
#url          = https://peer.example:8443
#key          = REPLACE-WITH-BEARER-TOKEN
#model        = easyai
#description  = What this peer is good for (shown to the model).
#temperature  = 0.2
#top_p        = 0.95
#top_k        = 40
#min_p        = 0.05
#max_tokens   = -1
#timeout      = 300
#tls_insecure = false
#ca_cert_path = /etc/easyai/peer-ca.pem

# ============================================================
# [TOOLS] — per-tool ACL (RESERVED for a future release)
# ============================================================
# Will let the operator filter which tools the MCP catalogue
# exposes. Today every registered tool is listed; a future
# version will respect mcp_allowed / mcp_denied glob patterns
# below. Keys are advisory and ignored by the current binary.
#
# [TOOLS]
# mcp_allowed = rag_*, datetime, search_web, fetch_web
# mcp_denied  = bash, write_file
INI_FILE
        sudo chown root:"$service_group" "$ini_file"
    else
        log "$ini_file exists — leaving operator edits in place (pass --force to overwrite)"
    fi
    # The dashboard's Services tab (easyai-server, user $service_user) edits this
    # file: group-writable file, group-writable directory for the atomic
    # replace (<ini>.tmp → rename) and the previous copy (<ini>.prev).
    sudo chmod 660 "$ini_file"
    sudo chown root:"$service_group" "$config_dir"
    sudo chmod 2770 "$config_dir"

    # ---- favicon: copy operator-supplied icon to /etc/easyai/favicon
    #              and let the unit point easyai-server at it -----------
    if [[ -n "$webui_icon" ]]; then
        [[ -f "$webui_icon" ]] || die "favicon not found: $webui_icon"
        # preserve the original extension so easyai-server can pick the
        # right Content-Type at runtime.
        ext="${webui_icon##*.}"
        webui_icon_dest="$config_dir/favicon.$ext"
        log "installing favicon → $webui_icon_dest"
        sudo install -Dm644 -o root -g "$service_group" \
            "$webui_icon" "$webui_icon_dest"
    else
        webui_icon_dest=""
    fi
fi

# ---------- groups (render/video for GPU access, audio for the assistant) ---
if [[ $do_groups -eq 1 && $do_service -eq 1 ]]; then
    case "$backend_resolved" in
        vulkan|hip|cuda)
            for grp in render video; do
                if getent group "$grp" >/dev/null; then
                    log "adding $service_user to group '$grp'"
                    sudo usermod -aG "$grp" "$service_user" || true
                fi
            done
            ;;
    esac
    # The voice assistant runs inside easyai-server and opens /dev/snd (the
    # box's microphone and speaker): the service user joins audio whatever
    # the GPU backend. The unit also carries SupplementaryGroups=audio.
    if getent group audio >/dev/null; then
        log "adding $service_user to group 'audio' (microphone + speaker for the assistant)"
        sudo usermod -aG audio "$service_user" || true
    fi
fi

# ---------- memlock / nofile limits ----------------------------------------
if [[ $do_limits -eq 1 && $do_service -eq 1 ]]; then
    limits_file="/etc/security/limits.d/easyai.conf"
    log "writing $limits_file"
    sudo tee "$limits_file" >/dev/null <<EOF
$service_user soft memlock unlimited
$service_user hard memlock unlimited
$service_user soft nofile  1048576
$service_user hard nofile  1048576
EOF
fi

# ---------- swap tuning -----------------------------------------------------
case "$do_swap" in
    off)
        log "disabling swap (pair with --no-mlock to opt out)"
        sudo swapoff -a || true
        if [[ -f /etc/fstab ]]; then
            sudo sed -ri.bak '/^[^#].*\sswap\s/s/^/#/' /etc/fstab || true
        fi
        ;;
    tune)
        log "keeping swap, setting swappiness=1, vfs_cache_pressure=50"
        echo 1  | sudo tee /proc/sys/vm/swappiness        >/dev/null || true
        echo 50 | sudo tee /proc/sys/vm/vfs_cache_pressure >/dev/null || true
        sudo tee /etc/sysctl.d/60-easyai-swap.conf >/dev/null <<'EOF'
# easyai: keep swap as a safety net but make the kernel almost never use it,
# and don't aggressively reclaim VFS caches (large GGUFs benefit from it).
vm.swappiness = 1
vm.vfs_cache_pressure = 50
EOF
        sudo sysctl --system 2>&1 | grep -E 'swappiness|cache_pressure' | sed 's/^/    /'
        ;;
    "")
        log "leaving swap untouched"
        ;;
esac

# ---------- AMD iGPU GTT kernel cmdline ------------------------------------
# Only meaningful for RDNA2 iGPUs that need a large GTT to fit a model.
if [[ $do_kernel -eq 1 && "$backend_resolved" == "vulkan" ]]; then
    if [[ $gtt_borrow_gb -le 0 ]]; then
        log "GPU memory: the BIOS already sets $gtt_bios_gb GiB aside, --gtt $gtt_gb asks for no more — kernel cmdline untouched"
    elif grep -qiE 'amd|radeon' <(lspci 2>/dev/null) \
            && [[ -f /etc/default/grub ]]; then
        log "patching /etc/default/grub for ttm.pages_limit=$gtt_pages (GPU memory $gtt_gb GiB in all = $gtt_bios_gb from the BIOS + $gtt_borrow_gb GTT)"
        if grep -qE 'ttm\.pages_limit=' /etc/default/grub; then
            current=$(grep -oE 'ttm\.pages_limit=[0-9]+' /etc/default/grub | head -n1 | cut -d= -f2)
            if [[ "$current" == "$gtt_pages" ]]; then
                log "ttm.pages_limit=$gtt_pages already set in /etc/default/grub; nothing to do"
            else
                log "updating ttm.pages_limit: $current → $gtt_pages (GTT $(( current / 262144 )) → $gtt_borrow_gb GiB)"
                sudo sed -ri "s|ttm\.pages_limit=[0-9]+|ttm.pages_limit=$gtt_pages|g" /etc/default/grub
                sudo update-grub || sudo grub-mkconfig -o /boot/grub/grub.cfg || true
                warn "kernel cmdline updated — REBOOT required; verify with: cat /proc/cmdline"
            fi
        else
            sudo sed -ri \
                "s|^(GRUB_CMDLINE_LINUX_DEFAULT=\")(.*)\"|\\1\\2 ttm.pages_limit=$gtt_pages\"|" \
                /etc/default/grub
            sudo update-grub || sudo grub-mkconfig -o /boot/grub/grub.cfg || true
            warn "kernel cmdline updated — REBOOT required; verify with: cat /proc/cmdline"
        fi
    fi
fi

# ---------- model placement -------------------------------------------------
if [[ $do_service -eq 1 && $do_model -eq 1 && -n "$model_src" ]]; then
    [[ -f "$model_src" ]] || die "model not found: $model_src"
    dest="$service_model_dir/$(basename "$model_src")"
    if [[ "$copy_model" -eq 1 ]]; then
        log "copying model → $dest"
        sudo install -Dm640 -o "$service_user" -g "$service_group" "$model_src" "$dest"
    else
        log "moving model → $dest"
        sudo mv "$model_src" "$dest"
        sudo chown "$service_user":"$service_group" "$dest"
        sudo chmod 640 "$dest"
    fi
    log "symlinking $service_model_dir/$service_model_link → $(basename "$model_src")"
    sudo ln -sfn "$(basename "$model_src")" "$service_model_dir/$service_model_link"
fi

# ---------- voice model (whisper) --------------------------------------------
# Download ggml-<name>.bin from HuggingFace into the models dir and point the
# [STT] symlink at it, unless a link already exists (an operator's choice from
# /models → Voice → Slink survives a re-run). "none" skips the download; the
# server still starts and /models can fetch one later.
if [[ $do_service -eq 1 && $do_whisper -eq 1 && "$stt_model" != "none" ]]; then
    stt_file="ggml-$stt_model.bin"
    stt_dest="$service_model_dir/$stt_file"
    stt_link="$service_model_dir/$service_stt_link"
    stt_repo_copy="$easyai_dir/models/stt/$stt_file"
    sudo install -d -m755 -o "$service_user" -g "$service_group" "$service_model_dir"
    if [[ -f "$stt_dest" ]]; then
        log "voice model already present: $stt_dest"
    elif [[ -f "$stt_repo_copy" ]] && \
         [[ $(stat -c %s "$stt_repo_copy") -gt $stt_lfs_pointer_max_bytes ]]; then
        # Real weights from the repo (Git LFS resolved) — no network needed.
        log "copying voice model from the repo: $stt_repo_copy → $stt_dest"
        sudo install -m640 -o "$service_user" -g "$service_group" "$stt_repo_copy" "$stt_dest"
        verify_sha256 "$stt_dest" "${sha256_pins[$stt_file]:-}" "$stt_file"
    else
        [[ -f "$stt_repo_copy" ]] && log "repo copy of $stt_file is an LFS pointer (git-lfs missing) — downloading"
        log "downloading whisper model $stt_file (from $stt_hf_repo) → $stt_dest"
        if sudo curl -fL --retry 3 --progress-bar -o "$stt_dest.part" \
                "https://huggingface.co/$stt_hf_repo/resolve/main/$stt_file"; then
            sudo mv "$stt_dest.part" "$stt_dest"
            sudo chown "$service_user":"$service_group" "$stt_dest"
            sudo chmod 640 "$stt_dest"
            verify_sha256 "$stt_dest" "${sha256_pins[$stt_file]:-}" "$stt_file"
        else
            sudo rm -f "$stt_dest.part"
            warn "whisper model download failed — voice stays off until one is fetched from /models → Local models → Voice transcription"
        fi
    fi
    if [[ -f "$stt_dest" ]]; then
        if [[ -L "$stt_link" && -e "$stt_link" ]]; then
            log "keeping existing voice symlink $stt_link → $(readlink "$stt_link")"
        else
            log "symlinking $stt_link → $stt_file"
            sudo ln -sfn "$stt_file" "$stt_link"
        fi
    fi
fi

# ---------- model files belong to the service user ---------------------------
# Files placed by an earlier installer or by hand (sudo curl, cp as root) end
# up root:root 0640 and the service cannot open them: on ai-pro the STT model
# behind stt.bin and ggml-tiny.bin were unreadable from October to 2026-11-15
# ("failed to open", the assistant heard nothing). Fix ownership of what is
# in the model and voice directories, keep every other permission bit.
if [[ $do_service -eq 1 ]]; then
    for d in "$service_model_dir" "$tts_dir"; do
        [[ -d "$d" ]] || continue
        fixed="$(sudo find "$d" -maxdepth 1 \( -type f -o -type l \) -exec chown -h -c "$service_user":"$service_group" {} + 2>/dev/null | wc -l)"
        sudo find "$d" -maxdepth 1 -type f ! -perm -u+r -exec chmod -c u+r {} + 2>/dev/null | wc -l | xargs -I{} test {} -eq 0 || true
        sudo find "$d" -maxdepth 1 -type f -exec chmod u+rw {} + 2>/dev/null || true
        [[ "$fixed" -gt 0 ]] && log "ownership of $fixed file(s) in $d set to $service_user:$service_group (the service could not read them)"
    done
fi

# ---------- wake-word model + piper voices (assistant / TTS) ----------------
# The small whisper model the built-in assistant runs on every speech burst
# to hear "hello <name>" ([ASSISTANT] wake_model). Fetched whenever whisper
# is built — also under --no-assistant, so the dashboard's Enabled switch
# works without a download.
if [[ $do_service -eq 1 && $do_whisper -eq 1 ]]; then
    wake_file="ggml-$wake_model.bin"; wake_dest="$service_model_dir/$wake_file"
    if [[ -f "$wake_dest" ]]; then
        log "wake-word model already present: $wake_dest"
    else
        log "downloading wake-word model $wake_file → $wake_dest"
        if sudo curl -fL --retry 3 --progress-bar -o "$wake_dest.part" "https://huggingface.co/$stt_hf_repo/resolve/main/$wake_file"; then
            sudo mv "$wake_dest.part" "$wake_dest"; sudo chown "$service_user":"$service_group" "$wake_dest"; sudo chmod 640 "$wake_dest"
            verify_sha256 "$wake_dest" "${sha256_pins[$wake_file]:-}" "$wake_file"
        else
            sudo rm -f "$wake_dest.part"; warn "wake-word model download failed — the assistant will use the server STT for every burst"
        fi
    fi
fi
if [[ $do_service -eq 1 && $do_piper -eq 1 ]]; then
    sudo install -d -m755 -o "$service_user" -g "$service_group" "$tts_dir"
    if [[ -x "$piper_dir/piper" ]]; then
        log "piper already installed: $piper_dir/piper"
    else
        case "$(uname -m)" in
            x86_64)          piper_arch="amd64" ;;
            aarch64|arm64)   piper_arch="arm64" ;;
            armv7l)          piper_arch="armv7" ;;
            *)               piper_arch="" ;;
        esac
        if [[ -z "$piper_arch" ]]; then
            warn "no piper build for $(uname -m) — no fallback voice behind Kokoro on this box"
        else
            piper_tgz="piper_linux_$( [[ "$piper_arch" == "amd64" ]] && echo x86_64 || ( [[ "$piper_arch" == "arm64" ]] && echo aarch64 || echo armv7l ) ).tar.gz"
            log "downloading piper $piper_version ($piper_tgz)"
            if curl -fL --retry 3 --progress-bar -o "/tmp/$piper_tgz" "https://github.com/rhasspy/piper/releases/download/$piper_version/$piper_tgz" \
                    && verify_sha256 "/tmp/$piper_tgz" "${sha256_pins[$piper_tgz]:-}" "piper $piper_version $piper_tgz" warn; then
                sudo install -d -m755 "$(dirname "$piper_dir")"
                sudo rm -rf "$piper_dir"
                sudo tar -xzf "/tmp/$piper_tgz" -C "$(dirname "$piper_dir")"   # extracts ./piper/
                rm -f "/tmp/$piper_tgz"
                [[ -x "$piper_dir/piper" ]] || warn "piper binary not found after extraction"
            else
                rm -f "/tmp/$piper_tgz"
                warn "piper download failed or rejected — no fallback voice behind Kokoro"
            fi
        fi
    fi
    for v in "$piper_voice_pt" "$piper_voice_en"; do
        for ext in onnx onnx.json; do
            vfile="$(basename "$v").$ext"
            dest="$tts_dir/$vfile"
            [[ -f "$dest" ]] && continue
            log "downloading piper voice $vfile"
            if sudo curl -fL --retry 3 --progress-bar -o "$dest.part" "$piper_voices_base/$v.$ext"; then
                sudo mv "$dest.part" "$dest"; sudo chown "$service_user":"$service_group" "$dest"; sudo chmod 644 "$dest"
                verify_sha256 "$dest" "${sha256_pins[$vfile]:-}" "$vfile" warn || true
            else
                sudo rm -f "$dest.part"; warn "voice download failed: $v.$ext"
            fi
        done
    done
fi

# ---------- Kokoro-82M natural voice (onnxruntime library + model files) -----
# easyai-server runs Kokoro itself (src/kokoro.cpp) and opens libonnxruntime
# and libespeak-ng at run time; nothing is linked, nothing is Python.
if [[ $do_service -eq 1 && $do_kokoro -eq 1 ]]; then
    # The release archive carries VERSION_NUMBER; an installed copy of another
    # release (an earlier pin) is replaced so --upgrade follows the pin.
    ort_have="$(cat "$ort_dir/VERSION_NUMBER" 2>/dev/null || true)"
    if [[ -f "$ort_dir/lib/libonnxruntime.so" && ( -z "$ort_have" || "$ort_have" == "$ort_version" ) ]]; then
        log "onnxruntime already installed: $ort_dir${ort_have:+ ($ort_have)}"
    else
        [[ -n "$ort_have" ]] && log "onnxruntime $ort_have installed, pin is $ort_version — replacing"
        case "$(uname -m)" in
            x86_64)        ort_tgz="onnxruntime-linux-x64-$ort_version.tgz" ;;
            aarch64|arm64) ort_tgz="onnxruntime-linux-aarch64-$ort_version.tgz" ;;
            *)             ort_tgz="" ;;
        esac
        if [[ -z "$ort_tgz" ]]; then
            warn "no onnxruntime build for $(uname -m) — natural voice off, piper stays"; do_kokoro=0
        else
            log "downloading onnxruntime $ort_version ($ort_tgz)"
            if curl -fL --retry 3 --progress-bar -o "/tmp/$ort_tgz" "https://github.com/microsoft/onnxruntime/releases/download/v$ort_version/$ort_tgz"; then
                verify_sha256 "/tmp/$ort_tgz" "$(ort_sha256 "$ort_tgz")" "onnxruntime $ort_version ($ort_tgz)"
                sudo rm -rf "$ort_dir"; sudo install -d -m755 "$ort_dir"
                sudo tar -xzf "/tmp/$ort_tgz" -C "$ort_dir" --strip-components=1
                rm -f "/tmp/$ort_tgz"
                [[ -f "$ort_dir/lib/libonnxruntime.so" ]] || sudo ln -sf "$(ls "$ort_dir"/lib/libonnxruntime.so.* | head -1)" "$ort_dir/lib/libonnxruntime.so"
                [[ -f "$ort_dir/lib/libonnxruntime.so" ]] || { warn "libonnxruntime.so not found after extraction — natural voice off"; do_kokoro=0; }
            elif [[ -f "$ort_dir/lib/libonnxruntime.so" ]]; then
                warn "onnxruntime $ort_version download failed — keeping the installed ${ort_have:-unknown version}"
            else
                warn "onnxruntime download failed — natural voice off, piper stays"; do_kokoro=0
            fi
        fi
    fi
fi
if [[ $do_service -eq 1 && $do_kokoro -eq 1 ]]; then
    sudo install -d -m755 -o "$service_user" -g "$service_group" "$tts_dir"
    for f in kokoro-v1.0.onnx voices-v1.0.bin; do
        [[ -f "$tts_dir/$f" ]] && continue
        # The files ship in the repo through Git LFS (models/tts/); a resolved
        # checkout is copied, a pointer-only one falls back to the download.
        if [[ -f "$easyai_dir/models/tts/$f" ]] && [[ $(stat -c %s "$easyai_dir/models/tts/$f") -gt $stt_lfs_pointer_max_bytes ]]; then
            log "copying Kokoro $f from the repo → $tts_dir/$f"
            sudo install -m644 -o "$service_user" -g "$service_group" "$easyai_dir/models/tts/$f" "$tts_dir/$f"
            verify_sha256 "$tts_dir/$f" "${sha256_pins[$f]:-}" "Kokoro $f"
            continue
        fi
        log "downloading Kokoro $f → $tts_dir/$f"
        if sudo curl -fL --retry 3 --progress-bar -o "$tts_dir/$f.part" "$kokoro_files_base/$f"; then
            sudo mv "$tts_dir/$f.part" "$tts_dir/$f"; sudo chown "$service_user":"$service_group" "$tts_dir/$f"; sudo chmod 644 "$tts_dir/$f"
            verify_sha256 "$tts_dir/$f" "${sha256_pins[$f]:-}" "Kokoro $f"
        else
            sudo rm -f "$tts_dir/$f.part"; warn "Kokoro download failed: $f — natural voice off, piper stays"; do_kokoro=0
        fi
    done
fi

# ---------- TLS (self-signed) ------------------------------------------------
# Browsers expose the microphone only on https:// or localhost. --tls makes
# the box answer https with a self-signed certificate (accept it once per
# browser). Existing cert/key are kept on re-run.
if [[ $do_service -eq 1 && $do_tls -eq 1 ]]; then
    tls_crt="$config_dir/tls.crt"; tls_key="$config_dir/tls.key"
    if [[ -f "$tls_crt" && -f "$tls_key" ]]; then
        log "keeping existing TLS certificate $tls_crt"
    else
        command -v openssl >/dev/null 2>&1 || die "--tls needs openssl (apt-get install openssl)"
        log "generating self-signed TLS certificate for $mdns_hostname.local → $tls_crt"
        sudo install -d -m755 "$config_dir"
        sudo openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
            -keyout "$tls_key" -out "$tls_crt" \
            -subj "/CN=$mdns_hostname.local" \
            -addext "subjectAltName=DNS:$mdns_hostname.local,DNS:$mdns_hostname,DNS:localhost,IP:127.0.0.1" \
            >/dev/null 2>&1 || die "openssl certificate generation failed"
    fi
    sudo chown "$service_user":"$service_group" "$tls_key" "$tls_crt"
    sudo chmod 600 "$tls_key"; sudo chmod 644 "$tls_crt"
fi

# ---------- stale artefacts (old assistant binary + units) ------------------
# The voice assistant used to be a second program (easyai-assistant with
# easyai-assistant.service, until 2026-11-14) and the Kokoro voice a Python
# helper (easyai-tts-kokoro.service + /opt/easyai/kokoro, until 2026-10-16).
# Both live inside easyai-server now. Every run that touches the service —
# a first install and --upgrade alike — removes what an earlier installer
# left behind, and says nothing when there is nothing to remove.
if [[ $do_service -eq 1 ]]; then
    stale_units_removed=0
    for unit in easyai-assistant.service easyai-tts-kokoro.service; do
        if [[ -e "/etc/systemd/system/$unit" || -d "/etc/systemd/system/$unit.d" ]] \
                || systemctl list-unit-files --no-legend "$unit" 2>/dev/null | grep -qF "$unit"; then
            log "removing the old unit $unit (its job is done by easyai-server now)"
            sudo systemctl disable --now "$unit" 2>/dev/null || true
            sudo systemctl stop "$unit" 2>/dev/null || true            # --now alone did not always stop it (ai-pro, 2026-11-14)
            sudo systemctl reset-failed "$unit" 2>/dev/null || true
            sudo rm -f  "/etc/systemd/system/$unit"
            sudo rm -rf "/etc/systemd/system/$unit.d"
            sudo rm -f  /etc/systemd/system/*.wants/"$unit"            # an enable link left by an older disable
            stale_units_removed=1
        fi
    done
    if [[ $stale_units_removed -eq 1 ]]; then
        sudo systemctl daemon-reload
    fi
    if [[ -e "$install_prefix/bin/easyai-assistant" ]]; then
        log "removing the old binary $install_prefix/bin/easyai-assistant (built into easyai-server now)"
        sudo pkill -x easyai-assistant 2>/dev/null || true
        sudo rm -f "$install_prefix/bin/easyai-assistant"
    fi
    # A build tree from before the merge keeps the old binary; an older
    # installer would copy it back. Nothing builds it any more, so drop it.
    rm -f "$easyai_dir/build/easyai-assistant" 2>/dev/null || true
    if [[ -e /opt/easyai/kokoro ]]; then
        log "removing the old Python Kokoro helper /opt/easyai/kokoro"
        sudo rm -rf /opt/easyai/kokoro
    fi
fi

# ---------- systemd unit ----------------------------------------------------
if [[ $do_service -eq 1 ]]; then
    if [[ $do_force_service -eq 1 ]]; then
        # --force-service / --force: total clean-slate rewrite of the
        # unit. Stops the service, disables auto-start, removes the
        # main unit file AND any drop-in directory (operator-authored
        # override.conf included — the assumption is that the operator
        # asked for --force precisely to nuke any prior customisation
        # and start over). reset-failed clears the systemd "failed"
        # state so a freshly-written unit isn't blocked by the
        # StartLimitBurst gate from a previous bad config.
        log "stopping + removing existing $service_name + drop-ins (--force-service)"
        sudo systemctl stop    "$service_name" 2>/dev/null || true
        sudo systemctl disable "$service_name" 2>/dev/null || true
        sudo systemctl reset-failed "$service_name" 2>/dev/null || true
        sudo rm -f  "/etc/systemd/system/$service_name"
        sudo rm -rf "/etc/systemd/system/$service_name.d"
        sudo systemctl daemon-reload
    fi

    # ----- INI-ONLY: every setting (including the model path) lives
    # in $ini_file. The systemd ExecStart carries only --config and
    # flags that are operationally inconvenient to put in INI.
    # Operator edits $ini_file + restart to tune anything — no
    # `systemctl edit` cadence required.
    #
    # CLI > INI > hardcoded default precedence is honoured by the
    # binary. Operators who prefer the old all-flags-in-unit shape
    # (e.g. for ansible's drift detection) can still pass everything
    # explicitly — both CLI and INI converge on the same setting.
    args=( --config "$ini_file" )
    if [[ -f "$api_key_file" ]]; then
        # api-key sourced from a separate file at runtime so it's never
        # visible in `ps` (and the INI doesn't carry secrets either).
        args+=( --api-key '${EASYAI_API_KEY}' )
    fi
    [[ -n "$webui_icon_dest" ]] && args+=( --webui-icon "$webui_icon_dest" )
    [[ "$thinking" == "off" ]]  && args+=( --reasoning off )
    if (( mtp == 1 )); then
        # MTP speculative decoding. Only meaningful when the served model
        # was TRAINED with MTP heads (DeepSeek V3, MimoVL, etc.); for
        # other models the load will fail. Operators who pass --mtp are
        # taking that responsibility.
        args+=( --spec-type draft-mtp --spec-draft-n-max "$mtp_n_max" )
    fi

    # api-key file integration is wired upstream in the args[] block
    # above (`--api-key '${EASYAI_API_KEY}'` is appended only when the
    # api_key file exists). Nothing else to do here — env-file pickup
    # is handled by the api-key block below.
    exec_pre=""

    # Convert the args array to a single quoted line for ExecStart.
    arg_string=""
    for a in "${args[@]}"; do
        # quote every arg
        arg_string+=" $(printf '%q' "$a")"
    done

    log "writing /etc/systemd/system/$service_name"
    # The unit checks that the llama.cpp library the server asks for is there.
    # Its name carries llama.cpp's ABI number, which moves with the pin:
    # libllama-common.so.0 until the 2026-12-19 pin, .so.1 since. A fixed
    # ".so.0" here kept the service from ever starting on 2026-12-30 (ai):
    # "missing /usr/lib/easyai/libllama-common.so.0". Take the name the
    # installed chain itself gives (libllama-common.so → libllama-common.so.N).
    common_lib="$(readlink "$install_prefix/lib/easyai/libllama-common.so" 2>/dev/null || true)"
    [[ "$common_lib" == libllama-common.so.* ]] || common_lib="libllama-common.so"
    sudo tee "/etc/systemd/system/$service_name" >/dev/null <<UNIT
[Unit]
Description=easyai OpenAI-compatible LLM server
Documentation=https://github.com/solariun/easy
After=network-online.target sound.target
Wants=network-online.target

# Cap restart attempts: allow up to 2 starts within a 60-second window
# (initial start + 1 retry on failure), then give up and leave the unit
# in the "failed" state instead of looping forever on a broken model /
# bad config / missing GPU.  A long-running successful start that fails
# 2+ minutes later is NOT counted against this burst because the look-
# back window resets — only rapid back-to-back boot failures stop the
# service.  Inspect the journal (journalctl -u easyai-server) to see
# why the two attempts failed, then 'sudo systemctl reset-failed' +
# 'sudo systemctl start easyai-server' to try again.
# A restart asked for in the dashboard is not counted: the server runs
# 'systemctl reset-failed' first, which puts this counter back to zero
# (three dashboard restarts within a minute used to stop the service).
StartLimitBurst=2
StartLimitIntervalSec=60

[Service]
Type=simple
User=$service_user
Group=$service_group
WorkingDirectory=$service_home

# Render / video groups give the service access to /dev/dri/* (GPU). The
# usermod step above adds them to the user, but baking them into the unit
# means they apply even if the user gets recreated. audio: the voice
# assistant is built into the server and opens /dev/snd (the box's
# microphone and speaker).
SupplementaryGroups=render video systemd-journal audio

# Make the service much less likely to be picked by the OOM killer when
# RAM gets tight (model + KV + activations dominate the box's footprint).
OOMScoreAdjust=-700

# Run the inference loop at SCHED_FIFO priority — the original
# install_llama_server.sh used this for steady token throughput on the
# 680M iGPU.  Requires "RestrictRealtime=no" (default) and an unbounded
# rt budget on modern systemd, which is the kernel default.
CPUSchedulingPolicy=fifo
CPUSchedulingPriority=50

# Mesa RADV graphics-pipeline-library: ~10-15% faster inference on RDNA2
# iGPUs (Radeon 680M, 780M, …). Harmless on other backends.
Environment=RADV_PERFTEST=gpl
Environment=HOME=$service_home
Environment=XDG_CACHE_HOME=$service_home/cache
# Where libllama / libggml / libeasyai live — kept out of /usr/lib so we
# never collide with another package's install.
Environment=LD_LIBRARY_PATH=$install_prefix/lib/easyai
ExecStartPre=/bin/sh -c 'test -f $install_prefix/lib/easyai/$common_lib || (echo "missing $install_prefix/lib/easyai/$common_lib — re-run install_easyai_server.sh --upgrade" >&2; exit 1)'
$( [[ -f "$api_key_file" ]] && echo "Environment=\"EASYAI_API_KEY_FILE=$api_key_file\"" )
$( [[ -f "$api_key_file" ]] && echo "ExecStartPre=/bin/sh -c 'test -r \"$api_key_file\"'" )
ExecStart=/bin/sh -c '$( [[ -f "$api_key_file" ]] && echo "EASYAI_API_KEY=\$(cat $api_key_file) " )exec $install_prefix/bin/easyai-server$arg_string'
# Restart=on-failure pairs with StartLimitBurst=2 in [Unit] above: the
# first failure triggers ONE retry after RestartSec; the second failure
# leaves the unit in the failed state (no infinite restart loop).
Restart=on-failure
RestartSec=10
KillSignal=SIGINT
# Loading a 30B+ GGUF over a slow disk can take a minute; don't time out.
TimeoutStartSec=0
TimeoutStopSec=20

# hardening
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=strict
ReadWritePaths=$service_home $config_dir
ProtectHome=true
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
LockPersonality=yes
RestrictSUIDSGID=yes
LimitMEMLOCK=infinity
LimitNOFILE=1048576
# systemd default is 0, which silently drops crash dumps. Pair this with the
# systemd-coredump package (added to apt-get deps) so any crash gets captured
# under /var/lib/systemd/coredump and is inspectable via 'coredumpctl gdb'.
LimitCORE=infinity

# Allow binding to low ports (only relevant if --service-port < 1024)
AmbientCapabilities=CAP_NET_BIND_SERVICE
CapabilityBoundingSet=CAP_NET_BIND_SERVICE

[Install]
WantedBy=multi-user.target
UNIT

    # ---- legacy drop-in cleanup --------------------------------------------
    # Earlier versions of this script wrote SOME flags into separate drop-in
    # files under .service.d/ (e.g. verbose.conf carried `--verbose` via its
    # own ExecStart=). Those files survive an upgrade and silently MASK the
    # main unit's ExecStart, dropping every new flag the operator was meant
    # to inherit (--external-tools, --RAG, …). Concrete failure: RAG enabled
    # in the main unit, but reg_* tools never registered because the
    # legacy drop-in's ExecStart wins.
    #
    # We do TWO things every install:
    #
    #   1. Delete drop-ins that THIS script used to create. Those files are
    #      ours, we know what's in them, removing is safe. Any flag they
    #      carried (--verbose) is now baked into the main unit.
    #
    #   2. WARN about any other drop-in that contains `ExecStart=` —
    #      typically an operator-authored override.conf (`systemctl edit
    #      easyai-server`). We do NOT delete those; the operator chose to
    #      add them. The warning surfaces the silent-masking risk so they
    #      can either remove the override or merge our new flags into it.
    dropin_dir="/etc/systemd/system/$service_name.d"
    if [[ -d "$dropin_dir" ]]; then
        # Known-legacy files created by previous versions of THIS script.
        # Add new entries here when we deprecate a drop-in.
        legacy_dropins=(
            "verbose.conf"          # superseded by `args+=( --verbose )` in main unit
        )
        for f in "${legacy_dropins[@]}"; do
            if [[ -f "$dropin_dir/$f" ]]; then
                log "removing legacy drop-in $dropin_dir/$f (its content is now in the main unit)"
                sudo rm -f "$dropin_dir/$f"
            fi
        done

        # Warn about any remaining drop-in that carries ExecStart= — those
        # would override the main unit's command and silently drop our flags.
        # `find` instead of glob so an empty dir doesn't trip nullglob.
        while IFS= read -r f; do
            warn "drop-in '$f' contains ExecStart= and will OVERRIDE the main unit's ExecStart."
            warn "  This silently strips --external-tools / --RAG / … from the running server."
            warn "  Either remove it (sudo rm '$f') or merge the new flags into it manually."
        done < <(sudo grep -lE '^[[:space:]]*ExecStart=' "$dropin_dir"/*.conf 2>/dev/null || true)
    fi

    # ---- polkit: let the service user start/stop/restart its own unit -----
    # The dashboard's Services tab calls `systemctl <verb> easyai-server.service`
    # as $service_user; systemd asks polkit, this rule answers yes for exactly
    # this one unit and nothing else (the assistant runs inside the server, so
    # there is no second unit). No sudo, no root in the server. journalctl for
    # the Log button needs the systemd-journal group.
    log "writing /etc/polkit-1/rules.d/50-easyai-services.rules"
    sudo mkdir -p /etc/polkit-1/rules.d
    sudo tee /etc/polkit-1/rules.d/50-easyai-services.rules >/dev/null <<PKRULES
// Installed by install_easyai_server.sh: the easyai dashboard (user
// $service_user) may manage its own unit through systemctl.
polkit.addRule(function(action, subject) {
    if (action.id == "org.freedesktop.systemd1.manage-units" &&
        subject.user == "$service_user") {
        var unit = action.lookup("unit");
        if (unit == "$service_name") {
            return polkit.Result.YES;
        }
    }
});
PKRULES
    sudo chmod 644 /etc/polkit-1/rules.d/50-easyai-services.rules
    if getent group systemd-journal >/dev/null; then
        sudo usermod -aG systemd-journal "$service_user" || true
    fi

    sudo systemctl daemon-reload

    if systemctl is-active --quiet "$service_name" 2>/dev/null; then
        # Already running (an --upgrade or a re-run): `enable --now` would be a
        # no-op and the old process would keep serving the old binary — and,
        # since this run stopped the old assistant unit, the box would be
        # mute until someone restarts it by hand.
        log "restarting $service_name (new binaries, unit and INI; the assistant comes up inside it)"
        sudo systemctl reset-failed "$service_name" 2>/dev/null || true
        sudo systemctl restart "$service_name"
        sleep 1
        sudo systemctl --no-pager --full status "$service_name" || true
    elif [[ $do_enable_now -eq 1 ]]; then
        log "enabling + starting $service_name"
        sudo systemctl reset-failed "$service_name" 2>/dev/null || true   # a failed unit (StartLimit hit) must be cleared first
        sudo systemctl enable --now "$service_name"
        sleep 1
        sudo systemctl --no-pager --full status "$service_name" || true
    else
        log "unit installed but not started. Start it with:"
        printf '      sudo systemctl enable --now %s\n' "$service_name"
        printf '      sudo journalctl -u %s -f\n' "$service_name"
    fi
fi

# ---------- avahi / mDNS ----------------------------------------------------
# Two things together so the box shows up on the LAN as
# `<mdns_hostname>.local`:
#   1. Rename the system hostname so the kernel's mDNS announcement
#      advertises the right A record. avahi-daemon auto-publishes
#      /etc/hostname; no avahi config edit is needed for the basic
#      <name>.local resolution. /etc/hosts is kept in sync so sudo
#      doesn't complain about "unable to resolve host" next boot.
#   2. Drop /etc/avahi/services/easyai.service so DNS-SD aware clients
#      discover the easyai HTTP endpoint as a service under
#      <name>.local._http._tcp.
# --no-avahi skips both — operator keeps their existing hostname.
if [[ $do_avahi -eq 1 && $do_service -eq 1 ]]; then
    if command -v avahi-daemon >/dev/null; then
        current_host="$(hostname)"
        if [[ "$current_host" != "$mdns_hostname" ]]; then
            log "renaming host: $current_host → $mdns_hostname (advertises as $mdns_hostname.local)"
            sudo hostnamectl set-hostname "$mdns_hostname"
            # Keep /etc/hosts loopback in sync so `sudo`, etc. resolve the new
            # name. Rewrite the 127.0.1.1 line if it exists; otherwise append.
            if grep -qE '^127\.0\.1\.1[[:space:]]' /etc/hosts; then
                sudo sed -i -E "s|^127\\.0\\.1\\.1[[:space:]].*|127.0.1.1\t$mdns_hostname|" /etc/hosts
            else
                printf '127.0.1.1\t%s\n' "$mdns_hostname" | sudo tee -a /etc/hosts >/dev/null
            fi
        else
            log "hostname already $mdns_hostname; not renaming"
        fi

        avahi_service="/etc/avahi/services/easyai.service"
        log "writing $avahi_service ($mdns_hostname.local advertisement)"
        sudo tee "$avahi_service" >/dev/null <<AVA
<?xml version="1.0" standalone='no'?>
<!DOCTYPE service-group SYSTEM "avahi-service.dtd">
<service-group>
  <name replace-wildcards="yes">easyai @ %h</name>
  <service>
    <type>_http._tcp</type>
    <port>$service_port</port>
    <txt-record>path=/v1</txt-record>
    <txt-record>alias=$service_alias</txt-record>
  </service>
</service-group>
AVA
        sudo systemctl restart avahi-daemon || true
    fi
fi

# ---------- Ryzen TDP unlock (ryzenadj + systemd oneshot + 60s timer) ------
# Pushes the chip out of its conservative laptop-class default (28 W STAPM
# on the HX 370) up to the spec cap (54 W) so iGPU clocks and NPU power
# don't get budget-starved during sustained LLM inference. ryzenadj writes
# directly to the SMU registers via /dev/mem, so the change is immediate
# but VOLATILE — every C6 deep-idle entry, sleep/resume, and some kernel
# power-state transitions can reset the limits back to the BIOS default.
# Two systemd units cover this:
#
#   easyai-tdp.service  — Type=oneshot, runs ryzenadj with the configured
#                         caps. Fires at boot and is also the ExecStart
#                         the timer triggers.
#   easyai-tdp.timer    — OnBootSec=10s OnUnitInactiveSec=60s, so the
#                         service re-fires 60 s after it last exits. We use
#                         OnUnitInactiveSec (not OnUnitActiveSec) because
#                         OnUnitActiveSec only schedules from the activation
#                         instant, which on a oneshot service is one-shot
#                         even when paired with a timer — first fire happens,
#                         then no further schedule is queued. Pairing with
#                         OnUnitInactiveSec loops naturally: fire → run →
#                         exit → inactive → 60 s → fire again. ryzenadj is
#                         cheap (~5 ms wall time) so the overhead is
#                         negligible.
#
# No apt package ships ryzenadj on Ubuntu — we build it from source
# (FlyGoat/RyzenAdj on GitHub) and drop the binary at /usr/local/bin.
# Build is small (~5 s on the AI box) and deps (libpci-dev/cmake/g++)
# are minimal. Idempotent: rebuilt only if /usr/local/bin/ryzenadj is
# missing OR --force is set.
#
# Gating:
#   do_tdp_unlock=0           → skip
#   CPU vendor != AuthenticAMD → skip (ryzenadj fails on Intel anyway)
#   /sys/firmware/efi missing  → skip on bare-metal-non-EFI weirdness
#
# Safety: 54 W on a chassis with bad cooling will just throttle (no
# silicon damage — Tctl=95 is the chip's own thermal cap, ryzenadj does
# not raise that). Operator should run `sensors` under load; if Tctl
# spends >50 % of inference time at 95 °C, lower --tdp-watts to 45 (the
# safer default for tighter enclosures).
if [[ $do_tdp_unlock -eq 1 ]]; then
    cpu_vendor_tdp="$(awk -F: '/vendor_id/{gsub(/^[[:space:]]+|[[:space:]]+$/,"",$2); print $2; exit}' /proc/cpuinfo 2>/dev/null)"

    if [[ "$cpu_vendor_tdp" != "AuthenticAMD" ]]; then
        log "TDP unlock: CPU vendor '$cpu_vendor_tdp' is not AMD; skipping ryzenadj install."
    else
        log "TDP unlock: building + installing ryzenadj, dropping easyai-tdp.{service,timer}"
        log "  cap=${tdp_watts}W (stapm=fast=slow), Tctl=${tdp_tctl}°C"

        # ---- build ryzenadj from source if not already on PATH -----------
        if ! command -v ryzenadj >/dev/null 2>&1; then
            log "  ryzenadj not found — building from FlyGoat/RyzenAdj"
            sudo apt-get install -y --no-install-recommends \
                libpci-dev cmake g++ git
            ryzenadj_src="$src_root/RyzenAdj"
            if [[ ! -d "$ryzenadj_src/.git" ]]; then
                git clone --depth 1 https://github.com/FlyGoat/RyzenAdj.git "$ryzenadj_src"
            else
                git -C "$ryzenadj_src" pull --ff-only || true
            fi
            cmake -S "$ryzenadj_src" -B "$ryzenadj_src/build" \
                  -DCMAKE_BUILD_TYPE=Release
            cmake --build "$ryzenadj_src/build" -j "$jobs"
            sudo install -m 0755 "$ryzenadj_src/build/ryzenadj" /usr/local/bin/ryzenadj
            # ryzenadj has no --version flag (verified by `error: unknown
            # option --version` in the wild). Best we can do is log the
            # git describe of the source we just built — pins the build
            # to a specific commit/tag for debugging "why did this stop
            # working after a pull".
            ryzenadj_ver="$(git -C "$ryzenadj_src" describe --tags --always 2>/dev/null || echo unknown)"
            log "  installed: /usr/local/bin/ryzenadj ($ryzenadj_ver)"
        else
            log "  ryzenadj already on PATH at $(command -v ryzenadj); skipping build"
        fi

        # ---- compute mW values for ryzenadj ------------------------------
        # ryzenadj wants milliwatts on all three power limits. Multiply once
        # here so the unit + timer keep using a single constant.
        tdp_mw=$(( tdp_watts * 1000 ))

        # ---- systemd oneshot service -------------------------------------
        # Type=oneshot, NO RemainAfterExit — the service has to actually go
        # "inactive (dead)" after each fire so the .timer's
        # OnUnitInactiveSec=60s clock can tick. With RemainAfterExit=yes
        # the unit stays "active (exited)" forever and the timer never
        # gets a re-fire signal (silent break — looks "fine" in status but
        # the SMU drifts back). ExecStart is a single ryzenadj call; we
        # pass --stapm/slow/fast all equal to cap so the SMU collapses
        # the PPT staircase to a single rail (predictable under sustained
        # load — matters more than peak boost for LLM decode where we
        # want stable bandwidth, not bursty).
        log "  writing /etc/systemd/system/easyai-tdp.service"
        sudo tee /etc/systemd/system/easyai-tdp.service >/dev/null <<TDP_SVC
[Unit]
Description=easyai: unlock Ryzen TDP for sustained iGPU+NPU performance
Documentation=https://github.com/FlyGoat/RyzenAdj
After=multi-user.target
ConditionPathExists=/usr/local/bin/ryzenadj

[Service]
Type=oneshot
# No RemainAfterExit — must go inactive so .timer OnUnitInactiveSec ticks.
# Single ryzenadj invocation. Failure is non-fatal in effect (the timer
# retries 60 s later anyway), but we let it bubble up so journalctl
# records drift if a kernel upgrade breaks the SMU path.
ExecStart=/usr/local/bin/ryzenadj \\
    --stapm-limit=${tdp_mw} \\
    --fast-limit=${tdp_mw} \\
    --slow-limit=${tdp_mw} \\
    --tctl-temp=${tdp_tctl}

[Install]
WantedBy=multi-user.target
TDP_SVC

        # ---- systemd timer (60 s reapply) --------------------------------
        # OnBootSec=10s waits past the early-boot dust (let the kernel +
        # smu driver settle). OnUnitInactiveSec=60s reapplies 60 s AFTER
        # the service exits — pairs with the service's lack of
        # RemainAfterExit so the loop is fire → run → inactive → 60 s →
        # fire. Persistent=true so a missed firing during suspend gets
        # caught immediately on resume.
        log "  writing /etc/systemd/system/easyai-tdp.timer"
        sudo tee /etc/systemd/system/easyai-tdp.timer >/dev/null <<'TDP_TIMER'
[Unit]
Description=easyai: reapply Ryzen TDP unlock every 60 s (defeats C6/sleep drift)

[Timer]
OnBootSec=10s
OnUnitInactiveSec=60s
Persistent=true
Unit=easyai-tdp.service

[Install]
WantedBy=timers.target
TDP_TIMER

        # ---- kernel lockdown / Secure Boot guard ------------------------
        # ryzenadj reaches the SMU by writing PCI config space through
        # /dev/mem (or sysfs PCI config). The kernel forbids those writes
        # when lockdown is in 'integrity' or 'confidentiality' mode —
        # which Secure Boot turns on by default on Ubuntu. Symptom in the
        # journal (verified in the wild):
        #     pcilib: sysfs_write: write failed: Operation not permitted
        #     PCI Bus is not writeable, check secure boot
        # /proc/sys/kernel/lockdown is the authoritative signal here (a
        # kernel can be locked down without SB — kernel cmdline lockdown=
        # — and SB on some BIOSes leaves lockdown=none). When blocked we
        # still install the units (idempotent, future-ready) so the
        # operator can flip SB / install ryzen_smu and engage with one
        # systemctl call; we just skip enable+start to avoid spamming the
        # journal with a service that fails every 60 s.
        sb_blocked=0
        lockdown_mode=""
        if [[ -r /proc/sys/kernel/lockdown ]]; then
            lockdown_mode="$(cat /proc/sys/kernel/lockdown 2>/dev/null)"
            if ! echo "$lockdown_mode" | grep -q '\[none\]'; then
                sb_blocked=1
            fi
        fi

        # ---- enable + (re)start -----------------------------------------
        # daemon-reload picks up the new unit files from disk, but if the
        # timer was already running (re-install / upgrade path) the
        # in-memory instance keeps its OLD schedule until we explicitly
        # restart it. `enable --now` is a no-op on an already-active
        # timer — it does NOT re-read the unit file. So we do the dance
        # manually: enable (idempotent), then restart timer + service
        # unconditionally so both pick up whatever we just wrote.
        # Apply once immediately so the operator doesn't need to reboot
        # to feel the unlock; the timer then keeps it pinned.
        sudo systemctl daemon-reload
        if [[ $sb_blocked -eq 1 ]]; then
            warn "TDP unlock: kernel lockdown is '${lockdown_mode}' — ryzenadj will fail with"
            warn "  'PCI Bus is not writeable, check secure boot'. The .service / .timer"
            warn "  files are installed but the timer is NOT enabled (would fail every"
            warn "  60 s and spam the journal). Unblock via one of:"
            warn "    a) Disable Secure Boot in the BIOS, reboot, then:"
            warn "         sudo systemctl enable --now easyai-tdp.timer"
            warn "    b) Install leogx9r/ryzen_smu kernel module (DKMS + MOK signing"
            warn "       under SB). ryzenadj will then use sysfs and bypass /dev/mem"
            warn "       lockdown without disabling SB."
        else
            sudo systemctl enable easyai-tdp.timer
            sudo systemctl restart easyai-tdp.timer
            sudo systemctl restart easyai-tdp.service

            log "  TDP unlock active: cap=${tdp_watts}W tctl=${tdp_tctl}°C, reapplied every 60s"
            log "  verify:    sudo ryzenadj -i      # current SMU rails"
            log "  thermals:  sensors               # watch Tctl under load"
            log "  disable:   sudo systemctl disable --now easyai-tdp.timer easyai-tdp.service"
        fi
    fi
fi

# ---------- voice check: is Kokoro the engine in use? -----------------------
# The installed binary reads the installed INI exactly as the service will
# and lists the voices, so a missing onnxruntime / espeak-ng / model file
# shows up here and not in the journal after the first "hello". Runs as the
# current user; the INI is root:$service_group 0660, so when it is not
# readable here the listing runs as the service user instead.
if [[ $do_service -eq 1 && $do_kokoro -eq 1 && $do_build -eq 1 ]]; then
    log "voice check: easyai-server --list-voices"
    voices_cmd=( env LD_LIBRARY_PATH="$install_prefix/lib/easyai"
                 "$install_prefix/bin/easyai-server" --config "$ini_file" --list-voices )
    if [[ -r "$ini_file" ]]; then
        voices_out="$("${voices_cmd[@]}" 2>&1 | head -40 || true)"
    else
        voices_out="$(sudo -u "$service_user" "${voices_cmd[@]}" 2>&1 | head -40 || true)"
    fi
    if grep -qE '^[[:space:]]*engine *[:=] *kokoro' <<<"$voices_out"; then
        voices_n="$(grep -cE '(^|[^A-Za-z_])[a-z]{2}_[a-z]+' <<<"$voices_out" || true)"
        log "natural voice: Kokoro-82M ready (${voices_n:-?} voices; pt $kokoro_voice_pt, en $kokoro_voice_en)"
    else
        warn "natural voice NOT in use — easyai-server --list-voices said:"
        head -n 6 <<<"$voices_out" | sed 's/^/    /' >&2
        warn "  check: $ort_dir/lib/libonnxruntime.so present (onnxruntime $ort_version),"
        warn "         espeak-ng installed (apt: espeak-ng libespeak-ng1),"
        warn "         $tts_dir/kokoro-v1.0.onnx + voices-v1.0.bin present, [TTS] engine = auto in $ini_file"
        warn "  the server falls back to piper until this is fixed (never to espeak); rerun with --upgrade afterwards"
    fi
fi

# ---------- summary ---------------------------------------------------------
echo
log "DONE."
echo
scheme="$([[ $do_tls -eq 1 ]] && echo https || echo http)"
printf '  binary    : %s\n' "$install_prefix/bin/easyai-server"
printf '  shortcut  : %s\n' "$install_prefix/bin/ai (-> easy-code)"
printf '  service   : %s\n' "$service_name"
printf '  webui     : %s://%s:%s/\n' "$scheme" \
    "$([[ "$service_host" == "0.0.0.0" ]] && hostname || echo "$service_host")" "$service_port"
printf '  api base  : %s://%s:%s/v1\n' "$scheme" \
    "$([[ "$service_host" == "0.0.0.0" ]] && hostname || echo "$service_host")" "$service_port"
printf '  voice     : %s://%s:%s/v1/audio/transcriptions   (%s)\n' "$scheme" \
    "$([[ "$service_host" == "0.0.0.0" ]] && hostname || echo "$service_host")" "$service_port" \
    "$([[ $do_whisper -eq 1 ]] && echo "whisper $stt_model, mic chip in the chat; endpoints list: /models → Status" || echo "off: --with-whisper")"
[[ $do_tls -eq 1 ]] && \
    printf '              https is self-signed — accept the certificate once per browser; the mic chip needs https or localhost\n'
printf '  speech    : %s://%s:%s/v1/audio/speech   (%s)\n' "$scheme" \
    "$([[ "$service_host" == "0.0.0.0" ]] && hostname || echo "$service_host")" "$service_port" \
    "$([[ $do_kokoro -eq 1 ]] && echo "Kokoro-82M natural voice in-process ($kokoro_voice_pt / $kokoro_voice_en), piper as fallback" || ([[ $do_piper -eq 1 ]] && echo "piper, voices pt_BR faber + en_US ryan" || echo "off: --no-piper"))"
printf '  assistant : %s\n' "$([[ $do_assistant -eq 1 && $do_whisper -eq 1 ]] && echo "built into easyai-server — say \"hello $assistant_name\" / \"olá $assistant_name\" near the box; dashboard /models → Assistant; easyai-server --list-audio-devices" || echo "off ([ASSISTANT] enabled = off — --with-assistant, or the dashboard /models → Assistant)")"
printf '              every [ASSISTANT] key is a flag: easyai-server --assistant-options; test the voice: easyai-server --config %s --assistant-say "hello"\n' "$ini_file"
printf '  health    : %s://localhost:%s/health\n' "$scheme" "$service_port"
[[ $enable_metrics -eq 1 ]] && \
    printf '  metrics   : %s://localhost:%s/metrics\n' "$scheme" "$service_port"
printf '  system    : %s   (TEMPLATE; refreshed every --upgrade)\n' "$system_template_file"
if [[ -f "$system_file" ]]; then
    printf '              %s   (active custom prompt — uncomment SERVER.system_file in easyai.ini)\n' "$system_file"
else
    printf '              %s   (NOT created; built-in "Deep" prompt is in use — `sudo cp system.txt_template system.txt` to customise)\n' "$system_file"
fi
printf '  webui     : title="%s"\n' "$webui_title"
[[ -n "$webui_icon_dest" ]] && \
    printf '              icon="%s" (served at /favicon and /favicon.ico)\n' "$webui_icon_dest"
[[ -f "$api_key_file" ]] && \
    printf '  api key   : %s   (Bearer auth required on /v1)\n' "$api_key_file"
echo
printf '  test (open server):\n'
printf '    curl %s://localhost:%s/v1/chat/completions %s\\\n' "$scheme" "$service_port" "$([[ $do_tls -eq 1 ]] && echo "-k ")"
printf '         -H "Content-Type: application/json" \\\n'
if [[ -f "$api_key_file" ]]; then
    printf '         -H "Authorization: Bearer $(cat %s)" \\\n' "$api_key_file"
fi
printf '         -d '\''{"messages":[{"role":"user","content":"hi"}]}'\''\n'
echo
printf '  point any OpenAI client at:  %s://%s:%s/v1\n' "$scheme" \
    "$([[ "$service_host" == "0.0.0.0" ]] && hostname || echo "$service_host")" "$service_port"
echo
printf '  if it crashes:\n'
printf '    sudo journalctl -u %s -n 200 --no-pager\n' "$service_name"
printf '    coredumpctl list %s   # then: coredumpctl gdb <PID>\n' "$service_name"
echo
if [[ $do_tdp_unlock -eq 1 ]] && systemctl is-enabled easyai-tdp.timer >/dev/null 2>&1; then
    printf '  tdp unlock: %sW cap, Tctl=%s°C, reapplied every 60s via easyai-tdp.timer\n' \
        "$tdp_watts" "$tdp_tctl"
    printf '              verify:   sudo ryzenadj -i\n'
    printf '              thermals: sensors      # watch Tctl under load (target <%s°C)\n' "$tdp_tctl"
    printf '              disable:  sudo systemctl disable --now easyai-tdp.timer easyai-tdp.service\n'
    echo
elif [[ $do_tdp_unlock -eq 1 ]] && [[ -f /etc/systemd/system/easyai-tdp.timer ]]; then
    # Units written but timer not enabled — almost always kernel lockdown
    # (SB on). Echo the unblock recipe so it's visible in the DONE summary
    # too, not just buried in the install-time warns.
    printf '  tdp unlock: units INSTALLED but TIMER NOT ENABLED (kernel lockdown active)\n'
    printf '              ryzenadj cannot write SMU under Secure Boot / lockdown.\n'
    printf '              fix:  disable Secure Boot in BIOS, then:\n'
    printf '                    sudo systemctl enable --now easyai-tdp.timer\n'
    printf '              or:   install ryzen_smu kernel module (DKMS, MOK-signed under SB)\n'
    echo
fi
