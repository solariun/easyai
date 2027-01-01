#!/usr/bin/env bash
# Checks on scripts/install_easyai_server.sh that need no box:
#   1. bash -n parses it;
#   2. the INI template (the unquoted <<INI_FILE heredoc) holds no unescaped
#      backtick: on 2026-10-21 a comment with `easyai-assistant --list-options`
#      ran that command at install time and pasted its table into the INI
#      (every line "missing '=' in entry");
#   3. the self-upgrade guard is present (private copy + one restart);
#   4. the assistant is built into easyai-server (2026-11-14): no second unit
#      is written, the INI template carries [ASSISTANT] enabled, the server
#      unit has the audio group, the stale binary + units are purged, the
#      tests are built and run, the downloads are sha256-verified and the
#      Kokoro voice is checked with --list-voices.
set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
script="$here/../scripts/install_easyai_server.sh"
fail=0
check() { if "$@"; then echo "ok   $name"; else echo "FAIL $name"; fail=1; fi; }
ini_template() { awk '/<<INI_FILE$/{p=1;next} /^INI_FILE$/{p=0} p' "$script"; }
server_unit()  { awk '/<<UNIT$/{p=1;next} /^UNIT$/{p=0} p' "$script"; }

name="bash -n";              check bash -n "$script"
name="heredoc backticks";    check test "$(ini_template | grep -c '[^\\]`')" = 0
name="heredoc single open";  check test "$(grep -cE "<<'?INI_FILE'?$" "$script")" = 1
name="private copy guard";   check grep -q 'EASYAI_INSTALL_COPY="\$easyai_install_copy"' "$script"
name="self-upgrade restart"; check grep -q 'EASYAI_INSTALL_REEXEC=1' "$script"
name="ldconfig keeps links";  check grep -q 'sudo ldconfig -X' "$script"
name="live lib chain only";   check grep -q 'live_libs\["\$(readlink -f "\$so")"\]=1' "$script"
name="--help via the copy";  check test "$(bash "$script" --help | grep -c 'easyai installer')" = 1

# ---- the assistant lives inside easyai-server ------------------------------
name="no AUNIT heredoc";        check test "$(grep -c '<<AUNIT' "$script")" = 0
name="no assistant unit tee";   check test "$(grep -cE 'tee .*easyai-assistant\.service|\$assistant_service' "$script")" = 0
name="no assistant binary install"; check test "$(grep -c 'install .*easyai-assistant' "$script")" = 0
name="INI [ASSISTANT] enabled"; check test "$(ini_template | grep -cE '^enabled *=')" = 1
name="server unit audio group"; check test "$(server_unit | grep -cE '^SupplementaryGroups=.*\baudio\b')" = 1
name="server unit sound.target"; check test "$(server_unit | grep -cE '^After=.*sound\.target')" = 1
name="usermod audio";           check grep -q 'usermod -aG audio "\$service_user"' "$script"
name="purge names old units";   check grep -q 'for unit in easyai-assistant.service easyai-tts-kokoro.service' "$script"
name="purge names old binary";  check grep -q 'sudo rm -f "\$install_prefix/bin/easyai-assistant"' "$script"
name="polkit server unit only"; check test "$(grep -c 'unit == "\$service_name" ||' "$script")" = 0
name="tests built";             check grep -q -- '-DEASYAI_BUILD_TESTS=ON' "$script"
name="tests run (ctest)";       check grep -q 'ctest --test-dir build --output-on-failure' "$script"
name="voice check --list-voices"; check grep -q -- '--config "\$ini_file" --list-voices' "$script"
name="sha256 helper defined";   check grep -q '^verify_sha256()' "$script"
name="sha256 helper used >= 6"; check test "$(grep -cE '^[^#]*\bverify_sha256 ' "$script")" -ge 6
name="espeak runtime lib";      check grep -q 'libespeak-ng1' "$script"
name="libeasyai chain purged";  check grep -q '"\$LIB_DEST"/libeasyai\*\.so\*' "$script"
name="libeasyai chain copied";  check grep -q "\-name 'libeasyai\*\.so\*'" "$script"
name="no bare libeasyai.so install"; check test "$(grep -c 'install -Dm644 .*libeasyai\.so"' "$script")" = 0
name="post-install self-test";  check grep -q 'LD_LIBRARY_PATH="\$LIB_DEST" "\$install_prefix/bin/easyai-server" --config /dev/null --assistant-options' "$script"
name="re-exec the checkout installer"; check grep -q 'exec bash "\$checkout_installer"' "$script"
name="reset-failed before start"; check test "$(grep -c 'systemctl reset-failed "\$service_name"' "$script")" -ge 2
# 2027-01-01: three restarts from the dashboard within a minute hit the unit's
# StartLimitBurst=2 and left the service failed. The server now runs
# `systemctl reset-failed` before a start or restart someone asked for.
server_cpp="$here/../services/server.cpp"
name="dashboard restart clears the start counter"; check grep -q 'cmds.push_back({sc, "reset-failed", name + ".service"})' "$server_cpp"
name="dashboard: no bare systemctl action left";   check test "$(grep -c 'run_capture({sc, action, name' "$server_cpp")" = 0
name="dashboard actions go through run_action";    check test "$(grep -c 'admin::run_action(sc, name, action, err)' "$server_cpp")" = 2
name="unit keeps its crash limit";                 check test "$(server_unit | grep -cE '^StartLimitBurst=2$')" = 1
# 2027-01-01: the aarch64 and armhf CI jobs failed because the build ran a
# program it had just compiled (for the target). Generated sources come from
# `cmake -P` scripts; no COMMAND may name one of the build's own programs.
cmakelists="$here/../CMakeLists.txt"
name="build runs none of its own programs";  check test "$(grep -cE '^[[:space:]]*COMMAND[[:space:]]+easyai' "$cmakelists")" = 0
name="INIx assets come from a cmake script"; check grep -q -- '-P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/inix_embed.cmake' "$cmakelists"
name="the embed script is there";            check test -f "$here/../cmake/inix_embed.cmake"
name="purge drops wants links"; check grep -qF '/etc/systemd/system/*.wants/"$unit"' "$script"
name="espeak never automatic";  check test "$(grep -c 'engine = espeak after apt' "$script")" = 0
name="model ownership pass";    check grep -q 'chown -h -c "\$service_user":"\$service_group"' "$script"
name="migrate name easy";       check grep -q '"\$ini_asst_name" == "easy"' "$script"
name="migrate wake tiny";       check grep -q 'ggml-tiny\\.bin' "$script"
name="--assistant-name on upgrade"; check grep -q 'assistant_name_set=1' "$script"

# ---- models larger than memory: the keys are in the INI (2026-11-21) -------
name="INI template memory_mode";  check test "$(ini_template | grep -cE '^memory_mode *= *auto$')" = 1
name="INI template expert_cache"; check test "$(ini_template | grep -cE '^expert_cache *= *auto$')" = 1
name="INI template no_expert_prefetch"; check test "$(ini_template | grep -cE '^#no_expert_prefetch *= *on$')" = 1
name="upgrade calls ini_add_engine_keys"; check grep -q 'declare -f ini_add_engine_keys); ini_add_engine_keys' "$script"
# Run the real helper (extracted from the installer) on temp INIs.
eval "$(awk '/^ini_add_engine_keys\(\) \{/{p=1} p{print} p&&/^}/{exit}' "$script")"
tmpd="$(mktemp -d)"; trap 'rm -rf "$tmpd"' EXIT
engine_block() { awk '/^[[:space:]]*\[/{s=($0 ~ /^[[:space:]]*\[ENGINE\]/); next} s' "$1"; }
# 1. an old INI: [ENGINE] without the keys, a [MODEL_*] that has one
printf '[SERVER]\nport = 80\n\n[ENGINE]\nngl = 99\nmlock = on\n\n[MODEL_Big]\nmemory_mode = paged\n' > "$tmpd/a.ini"
out="$(ini_add_engine_keys "$tmpd/a.ini")"
name="upgrade adds the three keys"; check test "$out" = "memory_mode expert_cache no_expert_prefetch"
name="added inside [ENGINE]";       check test "$(engine_block "$tmpd/a.ini" | grep -cE '^memory_mode *= *auto$|^expert_cache *= *auto$|^#no_expert_prefetch *= *on$')" = 3
name="[ENGINE] values kept";        check test "$(engine_block "$tmpd/a.ini" | grep -cE '^ngl = 99$|^mlock = on$')" = 2
name="[MODEL_*] untouched";         check grep -q '^memory_mode = paged$' "$tmpd/a.ini"
cp "$tmpd/a.ini" "$tmpd/a2.ini"; out="$(ini_add_engine_keys "$tmpd/a.ini")"
name="second upgrade adds nothing"; check test -z "$out"
name="second upgrade same bytes";   check cmp -s "$tmpd/a.ini" "$tmpd/a2.ini"
# 2. an operator's own value (and a commented key) is never touched
printf '[ENGINE] ; tuned\nmemory_mode = gpu\n;expert_cache = 4096\n' > "$tmpd/b.ini"
out="$(ini_add_engine_keys "$tmpd/b.ini")"
name="only the missing key added";  check test "$out" = "no_expert_prefetch"
name="operator value kept";         check test "$(grep -c '^memory_mode = gpu$' "$tmpd/b.ini")" = 1
name="no second memory_mode";       check test "$(grep -cE '^[#;]?memory_mode' "$tmpd/b.ini")" = 1
# 3. no [ENGINE] at all → one is appended
printf '[SERVER]\nport = 80\n' > "$tmpd/c.ini"
ini_add_engine_keys "$tmpd/c.ini" >/dev/null
name="[ENGINE] appended";           check test "$(grep -c '^\[ENGINE\]$' "$tmpd/c.ini")" = 1
name="appended keys in [ENGINE]";   check test "$(engine_block "$tmpd/c.ini" | grep -cE '^memory_mode|^expert_cache|^#no_expert_prefetch')" = 3

# ---- Vulkan: every llama.cpp shader feature compiled in (2026-11-21) -------
eval "$(awk '/^glslc_missing_features\(\) \{/{p=1} p{print} p&&/^}/{exit}' "$script")"
eval "$(awk '/^vulkan_sdk_sha256\(\) \{/{p=1} p{print} p&&/^}/{exit}' "$script")"
mkdir -p "$tmpd/ft"; for t in coopmat integer_dot bfloat16; do echo "// $t" > "$tmpd/ft/$t.comp"; done
printf '#!/bin/sh\nexit 0\n' > "$tmpd/glslc-new"
printf '#!/bin/sh\nfor a; do last="$a"; done\ncase "$last" in *integer_dot*|*bfloat16*) echo "extension not supported" >&2; exit 1 ;; esac\nexit 0\n' > "$tmpd/glslc-old"
chmod +x "$tmpd/glslc-new" "$tmpd/glslc-old"
name="glslc that compiles all: nothing missing"; check test -z "$(glslc_missing_features "$tmpd/glslc-new" "$tmpd/ft")"
name="old glslc: int dot + bf16 missing";        check test "$(glslc_missing_features "$tmpd/glslc-old" "$tmpd/ft" | tr '\n' ' ')" = "bfloat16 integer_dot "
name="no glslc: every feature missing";          check test "$(glslc_missing_features "" "$tmpd/ft" | wc -l)" = 3
vk_default="$(awk -F'"' '/^vulkan_sdk_version=/{print $2; exit}' "$script")"
name="default Vulkan SDK has a sha256 pin";      check test "$(vulkan_sdk_sha256 "vulkansdk-linux-x86_64-$vk_default.tar.xz" | grep -cE '^[0-9a-f]{64}$')" = 1
name="SDK download is sha256-verified";          check grep -q 'verify_sha256 "\$vk_tmp/\$vk_tgz" "\$(vulkan_sdk_sha256 "\$vk_tgz")"' "$script"
name="only glslc is extracted";                  check grep -q 'tar -xJf "\$vk_tmp/\$vk_tgz" -C "\$src_root/vulkan-sdk" "\$vulkan_sdk_version/x86_64/bin/glslc"; then' "$script"
name="glslc passed to cmake";                    check grep -q 'cmake_flags+=( -DVulkan_GLSLC_EXECUTABLE="\$vk_glslc" )' "$script"
name="feature tests of the pinned llama.cpp";    check grep -q 'vk_tests="\$llama_dir/ggml/src/ggml-vulkan/vulkan-shaders/feature-tests"' "$script"
name="--no-vulkan-sdk flag";                     check grep -q -- '--no-vulkan-sdk)    do_vulkan_sdk=0' "$script"

# ---- A build dir follows its glslc (2026-11-22) -----------------------------
# llama.cpp keeps a shader header made by an earlier glslc → ggml-vulkan breaks.
eval "$(awk '/^vulkan_shader_reset\(\) \{/{p=1} p{print} p&&/^}/{exit}' "$script")"
vkb="$tmpd/vkbuild"; vkd="$vkb/_deps/llama.cpp/ggml/src/ggml-vulkan"
out="$(vulkan_shader_reset "$vkb" "/usr/bin/glslc shaderc v2025.2")"
name="fresh build dir: nothing removed";          check test -z "$out"
name="fresh build dir: glslc recorded";           check test "$(cat "$vkb/.easyai-vulkan-glslc")" = "/usr/bin/glslc shaderc v2025.2"
mkdir -p "$vkd"; echo old > "$vkd/ggml-vulkan-shaders.hpp"
out="$(vulkan_shader_reset "$vkb" "/usr/bin/glslc shaderc v2025.2")"
name="same glslc: nothing removed";               check test -z "$out" -a -f "$vkd/ggml-vulkan-shaders.hpp"
out="$(vulkan_shader_reset "$vkb" "/sdk/glslc shaderc v2026.4")"
name="other glslc: Vulkan dir removed";           check test ! -e "$vkd"
name="other glslc: says so";                      check grep -q 'regenerating every Vulkan shader' <<<"$out"
name="other glslc: new one recorded";             check test "$(cat "$vkb/.easyai-vulkan-glslc")" = "/sdk/glslc shaderc v2026.4"
name="other glslc: sibling build output kept";    check test -d "$vkb/_deps/llama.cpp"
mkdir -p "$vkd"; rm "$vkb/.easyai-vulkan-glslc"
out="$(vulkan_shader_reset "$vkb" "/sdk/glslc shaderc v2026.4")"
name="no record (pre-2026-11-22 dir): reset once"; check test ! -e "$vkd"
mkdir -p "$vkd"
out="$(vulkan_shader_reset "$vkb" "/usr/bin/glslc shaderc v2025.2")"
name="back to fewer features: reset";             check test -n "$out" -a ! -e "$vkd"
name="installer resets before configuring";      check grep -q 'vk_reset="\$(vulkan_shader_reset "\$easyai_dir/build" "\${vk_glslc:-none} \${vk_ver}")"' "$script"

# ---- Lemonade Server is no longer installed (2026-11-21) -------------------
name="no Lemonade PPA";             check test "$(grep -c 'lemonade-team' "$script")" = 0
name="no lemonade-server install";  check test "$(grep -cE 'apt-get install .*lemonade' "$script")" = 0
name="no do_lemonade switch";       check test "$(grep -c 'do_lemonade' "$script")" = 0
# Old command lines still run: the two flags are accepted and ignored under set -euo pipefail.
awk '/^while \[\[ \$# -gt 0 \]\]; do$/{p=1} p{print} p&&/^done$/{exit}' "$script" > "$tmpd/argloop.sh"
name="--no-lemonade / --with-lemonade accepted"; check bash -c 'set -euo pipefail; f="$1"; set -- --no-lemonade --with-lemonade; source "$f" 2>/dev/null; test $# -eq 0' _ "$tmpd/argloop.sh"

# ---- CI builds the installer's pinned llama.cpp (2026-11-21) ---------------
wf="$here/../.github/workflows"
ci_clone="$here/../scripts/ci_clone_llama.sh"
name="installer pins a 40-hex llama_ref"; check test "$(grep -cE '^llama_ref="[0-9a-f]{40}"' "$script")" = 1
name="ci_clone_llama.sh reads that pin"; check test "$(sed -n 's/^llama_ref="\([0-9a-f]\{40\}\)".*/\1/p' "$script" | head -1)" = "$(grep -oE '^llama_ref="[0-9a-f]{40}"' "$script" | grep -oE '[0-9a-f]{40}')"
name="ci_clone_llama.sh parses";       check bash -n "$ci_clone"
name="no unpinned llama.cpp clone in CI"; check test "$(grep -hE 'git clone .*llama\.cpp' "$wf"/*.yml | wc -l)" = 0
name="every CI job uses the pinned clone"; check test "$(grep -h 'bash scripts/ci_clone_llama.sh ../llama.cpp' "$wf"/*.yml | wc -l)" = 6

# ---- --upgrade is the one way to update (2026-12-31; --latest is gone) -------
# The real fetch_repo on temp repos: --upgrade pulls easyai and brings every
# submodule, down the line, to the commit the pulled checkout records — also
# one that sat at a newer commit; a pinned (detached) llama.cpp checkout
# moves to the upstream tip with `--llama-ref latest` and back to the pin.
name="--latest is refused";           check grep -q -- '--latest)           echo "--latest is gone: --upgrade updates' "$script"
name="no do_latest left";             check test "$(grep -c 'do_latest' "$script")" = 0
name="no submodule --remote";         check test "$(grep -c -- 'submodule update --init --recursive --remote' "$script")" = 0
name="cmake always updates submodules"; check grep -q -- '-DEASYAI_SUBMODULE_UPDATE=ON )' "$script"
name="build failure names the latest refs"; check grep -q 'cmake --build build -j "$jobs" || die "build failed$latest_hint"' "$script"
lt="$tmpd/latest"; mkdir -p "$lt"
(
    cd "$lt" || exit 1
    export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t@t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t@t
    export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=protocol.file.allow GIT_CONFIG_VALUE_0=always
    q() { "$@" >/dev/null 2>&1; }
    q git init -b master up; git -C up commit -q --allow-empty -m l1; l1=$(git -C up rev-parse HEAD)
    q git clone up pinned; git -C pinned checkout -q --detach "$l1"
    git -C up commit -q --allow-empty -m l2; l2=$(git -C up rev-parse HEAD)
    # easyai -> third/sub -> deep/nested: a submodule with a submodule of its own
    q git init -b main nested; git -C nested commit -q --allow-empty -m n1
    q git init -b main sub; ( cd sub && q git submodule add "$lt/nested" deep/nested && git commit -q -m s1 )
    q git init -b main eup; ( cd eup && q git submodule add "$lt/sub" third/sub && git commit -q -m e1 )
    q git clone --recurse-submodules eup easyai
    # upstream moves all three: nested n2, sub records it (s2), easyai records s2 (e2)
    git -C nested commit -q --allow-empty -m n2; n2=$(git -C nested rev-parse HEAD)
    ( cd sub && q git submodule update --init && q git -C deep/nested pull && git add deep/nested && git commit -q -m s2 ); s2=$(git -C sub rev-parse HEAD)
    ( cd eup && q git submodule update --init --recursive && q git -C third/sub pull && git add third/sub && git commit -q -m e2 ); e2=$(git -C eup rev-parse HEAD)
    # and one commit further that easyai does not record
    git -C sub commit -q --allow-empty -m s3; s3=$(git -C sub rev-parse HEAD)
    { echo 'log(){ :; }; warn(){ :; }; die(){ exit 1; }'
      awk '/^fetch_repo\(\) \{/{p=1} p{print} p&&/^}/{exit}' "$script"; } > fn.sh
    run() { ( source ./fn.sh; do_upgrade=1; easyai_dir="$lt/easyai"; fetch_repo "$1" "$2" "$3" ) >/dev/null 2>&1; }
    run "$lt/pinned" x latest;      echo "pinned->latest $([[ $(git -C pinned rev-parse HEAD) == "$l2" ]] && echo 1)"
    run "$lt/pinned" x "$l1";       echo "latest->pin $([[ $(git -C pinned rev-parse HEAD) == "$l1" ]] && echo 1)"
    run "$lt/easyai" x "";          echo "upgrade-pulls $([[ $(git -C easyai rev-parse HEAD) == "$e2" ]] && echo 1)"
                                    echo "upgrade-sub $([[ $(git -C easyai/third/sub rev-parse HEAD) == "$s2" ]] && echo 1)"
                                    echo "upgrade-nested $([[ $(git -C easyai/third/sub/deep/nested rev-parse HEAD) == "$n2" ]] && echo 1)"
    q git -C easyai/third/sub fetch; q git -C easyai/third/sub checkout --detach "$s3"
    run "$lt/easyai" x "";          echo "sub->recorded $([[ $(git -C easyai/third/sub rev-parse HEAD) == "$s2" ]] && echo 1)"
    run "$lt/fresh" "$lt/up" latest; echo "clone+latest $([[ $(git -C fresh rev-parse HEAD) == "$l2" ]] && echo 1)"
) > "$lt/out" 2>&1
for c in pinned-\>latest latest-\>pin upgrade-pulls upgrade-sub upgrade-nested sub-\>recorded clone+latest; do
    name="fetch_repo $c"; check grep -q "^$c 1$" "$lt/out"
done

# ---- the unit's library check follows llama.cpp's ABI number ----------------
name="unit guard: no fixed .so.0";   check test "$(server_unit | grep -c 'libllama-common\.so\.0')" = 0
name="unit guard: name from the chain"; check grep -q 'common_lib="\$(readlink "\$install_prefix/lib/easyai/libllama-common.so"' "$script"
name="unit guard uses it";           check test "$(server_unit | grep -c 'test -f \$install_prefix/lib/easyai/\$common_lib ')" = 1

# ---- --uninstall / --uninstall-all, run against a stand-in system -----------
# EASYAI_ROOT puts every path under a temporary folder; sudo, systemctl and
# the tools that change the system are stand-ins that write what they were
# asked into $ut/calls.
ut="$(mktemp -d)"; trap 'rm -rf "$tmpd" "$ut"' EXIT
mkdir -p "$ut/s"
ustub() { printf '#!/bin/sh\necho "%s $*" >> "%s/calls"\n%s\n' "$1" "$ut" "$2" > "$ut/s/$1"; chmod +x "$ut/s/$1"; }
ustub sudo 'exec "$@"'
ustub systemctl 'case "$1" in is-active) exit 1 ;; esac'
ustub update-grub ''; ustub ldconfig ''; ustub userdel ''; ustub groupdel ''
ustub id 'exit 0'; ustub getent 'exit 0'
utree() {   # an installed easyai, with a model, settings and notes
    rm -rf "$ut/r" "$ut/calls"; : > "$ut/calls"
    mkdir -p "$ut/r/etc/systemd/system/multi-user.target.wants" "$ut/r/etc/systemd/system/easyai-server.service.d" \
             "$ut/r/usr/bin" "$ut/r/usr/lib/easyai" "$ut/r/opt/easyai/piper" "$ut/r/etc/ld.so.conf.d" "$ut/r/etc/security/limits.d" \
             "$ut/r/etc/polkit-1/rules.d" "$ut/r/etc/avahi/services" "$ut/r/etc/default" "$ut/r/etc/easyai" \
             "$ut/r/var/lib/easyai/models" "$ut/r/var/lib/easyai/rag"
    for f in etc/systemd/system/easyai-server.service etc/systemd/system/easyai-tdp.timer etc/systemd/system/easyai-tdp.service \
             etc/systemd/system/multi-user.target.wants/easyai-server.service etc/systemd/system/easyai-server.service.d/override.conf \
             etc/systemd/system/other.service usr/bin/easyai-server usr/bin/easy-code usr/bin/easyai-local usr/bin/other-tool \
             usr/lib/easyai/libllama.so opt/easyai/piper/piper etc/ld.so.conf.d/easyai.conf etc/security/limits.d/easyai.conf \
             etc/polkit-1/rules.d/50-easyai-services.rules etc/avahi/services/easyai.service etc/easyai/easyai.ini etc/easyai/api_key \
             var/lib/easyai/models/ai.gguf var/lib/easyai/rag/note.md; do : > "$ut/r/$f"; done
    ln -s /usr/bin/easy-code "$ut/r/usr/bin/ai"
    printf 'x\0$ORIGIN/../lib/easyai\0x' > "$ut/r/usr/bin/llama-cli"       # put there by this installer
    printf 'x\0/usr/lib/x86_64-linux-gnu\0x' > "$ut/r/usr/bin/llama-server"  # from a distribution package
    echo 'GRUB_CMDLINE_LINUX_DEFAULT="quiet ttm.pages_limit=2883584 splash"' > "$ut/r/etc/default/grub"
}
urun() { PATH="$ut/s:$PATH" EASYAI_ROOT="$ut/r" bash "$script" "$@" > "$ut/out" 2>&1 < /dev/null; urc=$?; }
ucalls() { grep -q -- "$1" "$ut/calls"; }
gone() { local f; for f in "$@"; do [[ ! -e "$ut/r/$f" && ! -L "$ut/r/$f" ]] || return 1; done; }
here_() { local f; for f in "$@"; do [[ -e "$ut/r/$f" ]] || return 1; done; }

utree; urun --uninstall
name="uninstall asks first";           check test "$urc" -ne 0
name="uninstall: no answer, no change"; check here_ etc/systemd/system/easyai-server.service usr/bin/easyai-server var/lib/easyai/models/ai.gguf
urun --uninstall --yes
name="uninstall runs";                 check test "$urc" -eq 0
name="uninstall: units gone";          check gone etc/systemd/system/easyai-server.service etc/systemd/system/easyai-tdp.timer etc/systemd/system/easyai-tdp.service etc/systemd/system/multi-user.target.wants/easyai-server.service etc/systemd/system/easyai-server.service.d
name="uninstall: service stopped";     check ucalls 'systemctl disable --now easyai-server.service'
name="uninstall: programs gone";       check gone usr/bin/easyai-server usr/bin/easy-code usr/bin/easyai-local usr/bin/ai usr/bin/llama-cli usr/lib/easyai opt/easyai
name="uninstall: system hooks gone";   check gone etc/ld.so.conf.d/easyai.conf etc/security/limits.d/easyai.conf etc/polkit-1/rules.d/50-easyai-services.rules etc/avahi/services/easyai.service
name="uninstall: GPU limit out of GRUB"; check grep -qx 'GRUB_CMDLINE_LINUX_DEFAULT="quiet splash"' "$ut/r/etc/default/grub"
name="uninstall: GRUB menu renewed";   check ucalls '^update-grub'
name="uninstall: foreign files stay";  check here_ usr/bin/other-tool usr/bin/llama-server etc/systemd/system/other.service
name="uninstall keeps models";         check here_ var/lib/easyai/models/ai.gguf
name="uninstall keeps settings+notes"; check here_ etc/easyai/easyai.ini etc/easyai/api_key var/lib/easyai/rag/note.md
name="uninstall keeps the user";       check test "$(grep -c '^userdel' "$ut/calls")" = 0
urun --uninstall --yes
name="uninstall twice is no error";    check test "$urc" -eq 0
name="uninstall twice says so";        check grep -q 'nothing was changed' "$ut/out"

utree; rm "$ut/r/usr/bin/ai"; ln -s /usr/bin/other-tool "$ut/r/usr/bin/ai"; urun --uninstall-all
name="uninstall-all asks first";       check test "$urc" -ne 0
name="uninstall-all: no answer, models stay"; check here_ var/lib/easyai/models/ai.gguf etc/easyai/easyai.ini usr/bin/easyai-server
urun --uninstall --uninstall-all --yes
name="uninstall-all runs";             check test "$urc" -eq 0
name="uninstall-all: models gone";     check gone var/lib/easyai etc/easyai
name="uninstall-all: program gone";    check gone usr/bin/easyai-server usr/lib/easyai opt/easyai etc/systemd/system/easyai-server.service
name="uninstall-all: user removed";    check ucalls '^userdel easyai'
name="uninstall-all: an ai of another program stays"; check test -L "$ut/r/usr/bin/ai"
name="uninstall-all: foreign files stay"; check here_ usr/bin/other-tool usr/bin/llama-server
name="GPU memory default 27 in all";   check grep -q '^gtt_gb=27 ' "$script"
name="GPU memory counts the BIOS share"; check grep -q 'gtt_borrow_gb=\$(( gtt_gb > gtt_bios_gb ? gtt_gb - gtt_bios_gb : 0 ))' "$script"
exit $fail
