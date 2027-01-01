cmake_minimum_required(VERSION 3.18)

# Single-source-of-truth version — bumped via `git tag` + this line.
project(easyai
    VERSION   0.1.0
    LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# RPATH for installed binaries.  Without this, `cmake --install` strips
# the build-time RPATH and leaves the installed easyai-* binaries
# unable to locate libeasyai{,-cli}.{so,dylib} unless they happen to
# be on the system loader path.  We point the binary at its sibling
# lib dir relative to its own location, so a `--prefix /opt/easyai`
# (or any prefix) Just Works without LD_LIBRARY_PATH gymnastics.
if (APPLE)
    set(CMAKE_INSTALL_RPATH "@loader_path/../lib")
else()
    set(CMAKE_INSTALL_RPATH "\$ORIGIN/../lib")
endif()
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

option(EASYAI_BUILD_SERVICES "Build the easyai service apps (server, easy-code, mcp-server, local, …)" ON)
# Back-compat: the apps directory + this flag were renamed from "examples".
# Honour a legacy -DEASYAI_BUILD_EXAMPLES=ON/OFF if a caller still passes it.
if (DEFINED EASYAI_BUILD_EXAMPLES)
    set(EASYAI_BUILD_SERVICES "${EASYAI_BUILD_EXAMPLES}")
endif()
option(EASYAI_WITH_CURL      "Build fetch_web / search_web"            ON)
option(EASYAI_BUILD_WEBUI    "Embed the llama-server-style webui"      ON)
option(EASYAI_INSTALL        "Generate install + find_package targets" ON)
# Also build the standard llama.cpp tool binaries (llama-cli, llama-server,
# llama-gguf-split, llama-quantize, llama-bench, ...) alongside easyai.
# OFF keeps configure/build fast; the installer flips this ON so the
# AI box ships with the full tool set under $prefix/bin.
option(EASYAI_BUILD_LLAMA_TOOLS "Also build llama.cpp tool binaries"   OFF)
option(EASYAI_BUILD_TESTS       "Build the easyai unit tests (ctest)"    OFF)
# Speech-to-text over the sibling ../whisper.cpp (links the ggml already
# built for llama.cpp). Missing sibling → warning, Stt compiled out.
option(EASYAI_WITH_WHISPER      "Build easyai::Stt against ../whisper.cpp" ON)

# ----- 64-bit std::atomic probe ---------------------------------------------
# Some service binaries declare `std::atomic<int64_t>` /
# `std::atomic<uint64_t>` (server.cpp's /metrics counters,
# local.cpp's signal-debounce timestamp). On aarch64 / x86_64 those
# compile to native instructions and need no extra link; on 32-bit
# ARM (`arm-linux-gnueabihf`, the default Pi OS 32-bit toolchain
# AND any aarch64 host whose default compiler still defaults to
# armhf) the compiler emits __atomic_load_8 / __atomic_fetch_add_8
# calls that live in libatomic.so.1.
#
# Probe once here; targets that use 64-bit atomics link `atomic` iff
# the probe failed. Variable is cached so reconfigures don't re-run
# the test.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
    #include <atomic>
    #include <cstdint>
    int main() {
        std::atomic<uint64_t> x{0};
        return (int) x.fetch_add(1);
    }
" EASYAI_HAVE_NATIVE_64BIT_ATOMICS)
if (NOT EASYAI_HAVE_NATIVE_64BIT_ATOMICS)
    set(EASYAI_ATOMIC_LIBS atomic)
    message(STATUS "easyai: 32-bit-ARM-style 64-bit atomics — linking libatomic on server + local")
else()
    set(EASYAI_ATOMIC_LIBS "")
endif()

# ------------------------------------------------------------------ llama.cpp
# Pulled in as a sibling directory; we disable its own apps so the build
# is fast and we only get the libraries we need.
set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
if (EASYAI_BUILD_LLAMA_TOOLS)
    set(LLAMA_BUILD_TOOLS    ON  CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER   ON  CACHE BOOL "" FORCE)
else()
    set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
endif()
set(LLAMA_CURL           OFF CACHE BOOL "" FORCE)
# We DO need the `common` static library — it provides chat templates,
# tool-call parsing and the high-level sampler used by easyai.
set(LLAMA_BUILD_COMMON   ON  CACHE BOOL "" FORCE)

# GPU backends — auto-enable per platform, user can override via -D...=OFF.
if (APPLE)
    set(GGML_METAL              ON  CACHE BOOL "" FORCE)
    set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "" FORCE)
endif()
option(GGML_VULKAN "ggml: enable Vulkan backend" OFF)

if (NOT TARGET llama)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp
                     ${CMAKE_BINARY_DIR}/_deps/llama.cpp
                     EXCLUDE_FROM_ALL)
endif()

# llama.cpp is added EXCLUDE_FROM_ALL, so its tool/server targets exist but
# aren't built by `cmake --build` unless we depend on them.  This aggregate
# target pulls in every llama-* tool target that actually got defined, so a
# normal build produces llama-cli / llama-server / llama-gguf-split / ... in
# build/bin alongside the libraries.  Skipped tools (toggled off in
# llama.cpp upstream, removed between versions) are silently ignored.
if (EASYAI_BUILD_LLAMA_TOOLS)
    set(_easyai_llama_tool_targets
        llama-cli
        llama-server
        llama-gguf-split
        llama-quantize
        llama-bench
        llama-batched-bench
        llama-tokenize
        llama-imatrix
        llama-perplexity
        llama-cvector-generator
        llama-export-lora
        llama-tts)
    add_custom_target(easyai_llama_tools ALL)
    foreach(_tool IN LISTS _easyai_llama_tool_targets)
        if (TARGET ${_tool})
            add_dependencies(easyai_llama_tools ${_tool})
        endif()
    endforeach()
endif()

# ============================================================================
# libeasyai — UNIFIED easyai library
# ----------------------------------------------------------------------------
# Single library target.  Carries everything: the local llama.cpp Engine,
# the OpenAI-protocol Client, the canonical built-in / external / RAG /
# MCP tools, the system-prompt composer (preamble), the Backend
# abstraction + LocalBackend/RemoteBackend, the high-level Session, and
# the CLI helpers (Toolbelt, log tee, sandbox validation).
#
# We deliberately do NOT split into libeasyai + libeasyai-cli.  Splitting
# was a layering convenience that asked downstream agents to pick the
# right link line per feature.  The product is the library; demos
# (easy-code, easyai-server, easyai-mcp-server) consume the same single
# library.  Anything pulled in by HTTPS / cpp-httplib is conditional on
# CMake-time finds (libcurl, OpenSSL), not on linkage choice.
#
# NOTE: cpp-httplib's httplib.cpp is compiled DIRECTLY into libeasyai
# instead of consuming the vendored cpp-httplib static target.  Reason:
# llama.cpp's cpp-httplib build doesn't define CPPHTTPLIB_OPENSSL_SUPPORT,
# so the static lib has no SSLClient symbols — defining the macro on our
# side and instantiating SSLClient would fail the link.  Re-compiling
# the .cpp here lets us add the macro and link OpenSSL ourselves, without
# touching the upstream vendor build that easyai-server already relies on.
# ============================================================================
set(EASYAI_SOURCES
    # core
    src/engine.cpp
    src/paging.cpp
    src/prompt_reuse.cpp
    src/tool.cpp
    src/builtin_tools.cpp
    src/remote_model_tool.cpp
    src/config.cpp
    src/external_tools.cpp
    src/rag_tools.cpp
    src/preamble.cpp
    src/mcp.cpp
    src/mcp_client.cpp
    src/presets.cpp
    src/plan.cpp
    src/models_dashboard.cpp
    src/model_manager.cpp
    src/ui.cpp
    src/tui.cpp
    src/log.cpp
    src/cli.cpp
    src/backend.cpp
    # remote-side (Client, RemoteBackend, agent runners, Session)
    src/client.cpp
    src/cli_client.cpp
    src/agent.cpp
    src/session.cpp
    src/stt.cpp
    src/tts.cpp
    src/audio_io.cpp
    src/assistant_core.cpp
    src/assistant.cpp
    src/kokoro.cpp
    # vendored httplib (see header comment above)
    ${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/vendor/cpp-httplib/httplib.cpp
)

add_library(easyai ${EASYAI_SOURCES})
# Public alias — `easyai::easyai` is the canonical link target.
# Legacy aliases (`easyai::engine`, `easyai::cli`) kept as no-op aliases
# for one release so existing consumers of the split layout keep
# linking; both now point at the same unified library.
add_library(easyai::easyai ALIAS easyai)
add_library(easyai::engine ALIAS easyai)
add_library(easyai::cli    ALIAS easyai)
set_target_properties(easyai PROPERTIES
    VERSION   ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    OUTPUT_NAME "easyai")
target_include_directories(easyai
    PUBLIC  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime         # onnxruntime C API header (dlopen at runtime)
            ${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/vendor             # nlohmann/json.hpp
            ${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/vendor/cpp-httplib) # httplib.h
# BUILD_INTERFACE wraps the link so the dep doesn't leak into the
# exported `easyaiTargets.cmake` — downstream consumers don't see
# llama / llama-common as required CMake targets, they just link
# libllama.so / libllama-common.so transparently at runtime via the
# installed libeasyai.so's RPATH/system loader.
target_link_libraries(easyai PRIVATE
    "$<BUILD_INTERFACE:llama>"
    "$<BUILD_INTERFACE:llama-common>")
target_compile_features(easyai PUBLIC cxx_std_17)

# ------------------------------------------------------------------ whisper.cpp
# Added AFTER llama.cpp so `TARGET ggml` already exists: whisper.cpp's own
# CMake skips its bundled ggml in that case and links ours (Metal / CUDA /
# Vulkan backends included). EXCLUDE_FROM_ALL keeps its examples and
# tests out of the default build.
if (EASYAI_WITH_WHISPER)
    if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../whisper.cpp/CMakeLists.txt)
        set(WHISPER_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
        set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(WHISPER_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
        set(WHISPER_ALL_WARNINGS   OFF CACHE BOOL "" FORCE)
        if (NOT TARGET whisper)
            add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../whisper.cpp
                             ${CMAKE_BINARY_DIR}/_deps/whisper.cpp
                             EXCLUDE_FROM_ALL)
        endif()
        target_link_libraries(easyai PRIVATE "$<BUILD_INTERFACE:whisper>")
        target_include_directories(easyai PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../whisper.cpp/include)
        target_compile_definitions(easyai PRIVATE EASYAI_HAVE_WHISPER=1)
        message(STATUS "easyai: whisper.cpp found — Stt / POST /v1/audio/transcriptions enabled")
    else()
        message(WARNING "easyai: ../whisper.cpp not found — Stt compiled out (clone ggml-org/whisper.cpp next to easyai)")
    endif()
endif()

if (EASYAI_WITH_CURL)
    find_package(CURL QUIET)
    if (CURL_FOUND)
        target_link_libraries(easyai PRIVATE CURL::libcurl)
        target_compile_definitions(easyai PRIVATE EASYAI_HAVE_CURL=1)
        message(STATUS "easyai: libcurl found — fetch_web / search_web enabled")
    else()
        message(WARNING "easyai: libcurl not found — web tools will return errors at runtime")
    endif()
endif()

# OpenSSL -> HTTPS support inside libeasyai.  Optional: when libssl
# isn't available we skip the define and Client returns a clear
# "HTTPS not in this build" error at request time.
#
# We additionally guard on `TARGET OpenSSL::SSL` because on macOS without
# brew openssl@3 (keg-only), FindOpenSSL can half-detect the system libs:
# it sets OpenSSL_FOUND=TRUE but fails to create the imported targets,
# which would then break the configure with "Target ... links to
# OpenSSL::SSL but the target was not found". The guard makes that case
# degrade to "HTTPS not in this build" instead of a hard error — point
# the build at brew openssl via -DOPENSSL_ROOT_DIR=$(brew --prefix
# openssl@3) (the install + build_macos scripts do this automatically).
# Audio backend for easyai::audio (the voice assistant inside easyai-server: microphone / speaker):
# CoreAudio on macOS, ALSA on Linux when its headers are present. Without
# either, the library builds and the assistant reports "no audio backend".
if (APPLE)
    target_link_libraries(easyai PRIVATE "-framework AudioToolbox" "-framework CoreAudio")
else()
    find_path(EASYAI_ALSA_INCLUDE alsa/asoundlib.h)
    find_library(EASYAI_ALSA_LIB asound)
    if (EASYAI_ALSA_INCLUDE AND EASYAI_ALSA_LIB)
        target_compile_definitions(easyai PRIVATE EASYAI_HAVE_ALSA=1)
        target_include_directories(easyai PRIVATE ${EASYAI_ALSA_INCLUDE})
        target_link_libraries(easyai PRIVATE ${EASYAI_ALSA_LIB})
        message(STATUS "easyai: ALSA found — easyai-server's voice assistant has microphone/speaker")
    else()
        message(STATUS "easyai: ALSA not found (apt install libasound2-dev) — easyai-server builds without audio (no voice assistant)")
    endif()
endif()

# Kokoro (src/kokoro.cpp) dlopens libonnxruntime and libespeak-ng at run time.
target_link_libraries(easyai PRIVATE ${CMAKE_DL_LIBS})

find_package(OpenSSL QUIET)
if (OpenSSL_FOUND AND TARGET OpenSSL::SSL AND TARGET OpenSSL::Crypto)
    target_compile_definitions(easyai PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT=1)
    target_link_libraries(easyai PRIVATE OpenSSL::SSL OpenSSL::Crypto)
    # On macOS, cpp-httplib's SSL build calls CFArray* / SecCertificate* /
    # SecTrust* to load the system keychain — those live in the
    # CoreFoundation and Security frameworks.  No-op on other platforms.
    if (APPLE)
        find_library(EASYAI_COREFOUNDATION CoreFoundation)
        find_library(EASYAI_SECURITY       Security)
        if (EASYAI_COREFOUNDATION AND EASYAI_SECURITY)
            target_link_libraries(easyai PRIVATE
                ${EASYAI_COREFOUNDATION} ${EASYAI_SECURITY})
        else()
            message(WARNING "easyai: CoreFoundation / Security frameworks "
                            "not found — HTTPS link may fail on macOS")
        endif()
    endif()
    message(STATUS "easyai: OpenSSL found — HTTPS endpoints enabled")
elseif (OpenSSL_FOUND)
    message(WARNING "easyai: OpenSSL detected but imported targets "
                    "OpenSSL::SSL/Crypto were not created — HTTPS disabled. "
                    "On macOS, install brew openssl@3 and pass "
                    "-DOPENSSL_ROOT_DIR=$(brew --prefix openssl@3).")
else()
    message(STATUS "easyai: OpenSSL NOT found — HTTPS endpoints will be rejected at runtime")
endif()

# ============================================================================
# examples (binaries)
# ============================================================================
if (EASYAI_BUILD_SERVICES)
    add_executable(easyai-chat services/chat.cpp)
    target_link_libraries(easyai-chat PRIVATE easyai)

    add_executable(easyai-agent services/agent.cpp)
    target_link_libraries(easyai-agent PRIVATE easyai)

    # Tutorial agent paired with manual.md → "Writing your own tools".
    if (CURL_FOUND)
        add_executable(easyai-recipes services/recipes.cpp)
        target_link_libraries(easyai-recipes PRIVATE easyai CURL::libcurl)
    endif()

    # easyai-local — local-only REPL: loads a GGUF model in-process via
    # easyai::Engine.  No HTTP transport here.  For talking to a remote
    # OpenAI-compatible endpoint, see easy-code below.
    add_executable(easyai-local services/local.cpp)
    # local.cpp uses std::atomic<int64_t> for the SIGINT debounce
    # timestamp; same 32-bit-ARM caveat as server.cpp — link
    # libatomic when the probe failed.
    target_link_libraries(easyai-local PRIVATE easyai ${EASYAI_ATOMIC_LIBS})
    target_include_directories(easyai-local PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/vendor)

    # ----- embed the llama-server-derived webui (xxd-style binary embed) ---
    set(EASYAI_WEBUI_HEADERS "")
    if (EASYAI_BUILD_WEBUI)
        set(WEBUI_ASSETS index.html bundle.js bundle.css loading.html models.html)
        foreach(asset ${WEBUI_ASSETS})
            set(_in  "${CMAKE_CURRENT_SOURCE_DIR}/webui/${asset}")
            set(_out "${CMAKE_CURRENT_BINARY_DIR}/webui_${asset}.hpp")
            list(APPEND EASYAI_WEBUI_HEADERS ${_out})
            add_custom_command(
                DEPENDS "${_in}"
                OUTPUT  "${_out}"
                COMMAND ${CMAKE_COMMAND} -DINPUT=${_in} -DOUTPUT=${_out}
                        -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/xxd.cmake
                COMMENT "[easyai] embed webui asset: ${asset}"
            )
            set_source_files_properties(${_out} PROPERTIES GENERATED TRUE)
        endforeach()
    endif()

    # The brand SVG (AI Box favicon) is no longer xxd-generated; it
    # lives inline as `kBrandSvg` in services/server.cpp.  Canonical
    # copy stays at webui/AI-brain.svg for external use / rebrand.

    add_executable(easyai-server services/server.cpp ${EASYAI_WEBUI_HEADERS})
    target_link_libraries(easyai-server PRIVATE easyai cpp-httplib llama-common ${EASYAI_ATOMIC_LIBS})
    # --tls-cert/--tls-key: httplib::SSLServer lives behind this define. The
    # library already builds httplib.cpp with it; the server TU needs the same
    # view of the header to see the class (Request/Response/Server layouts do
    # not change with it).
    if (OpenSSL_FOUND AND TARGET OpenSSL::SSL AND TARGET OpenSSL::Crypto)
        target_compile_definitions(easyai-server PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT=1)
        target_link_libraries(easyai-server PRIVATE OpenSSL::SSL OpenSSL::Crypto)
    endif()

    # easyai-server's VerboseServer subclass overrides the
    # httplib::Server::process_and_close_socket virtual to log per-TCP
    # connect/close events. Upstream declares that virtual `private:`;
    # we widen it to `protected` for our TU only via a tiny macro trick
    # local to services/server.cpp (`#define private protected` around
    # the httplib.h include, scoped by httplib.h's own include guard).
    # That keeps llama.cpp's source untouched and produces no derivative
    # copy of cpp-httplib in our build tree.
    target_include_directories(easyai-server PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/vendor/cpp-httplib
        ${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/vendor
        ${CMAKE_CURRENT_BINARY_DIR})
    if (EASYAI_BUILD_WEBUI)
        target_compile_definitions(easyai-server PRIVATE EASYAI_BUILD_WEBUI=1)
    endif()

    # easy-code — agentic OpenAI-protocol client (formerly easyai-cli).
    # Talks to any /v1/chat/completions endpoint (our easyai-server,
    # llama-server, etc.).  Its full-screen application is built on
    # Graphicx (third_party/Graphicx submodule), linked into this binary
    # only — never into libeasyai.
    set(EASYAI_GRAPHICX_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/Graphicx)
    # Every configure brings the submodules to the commits this checkout
    # pins: `git submodule sync --recursive` (URLs) then
    # `git submodule update --init --recursive`.  Off with
    # -DEASYAI_SUBMODULE_UPDATE=OFF (e.g. while hacking inside
    # third_party/Graphicx).  Skipped outside a git checkout (tarballs).
    option(EASYAI_SUBMODULE_UPDATE "sync + update --init --recursive the git submodules at configure" ON)
    find_package(Git QUIET)
    if (EASYAI_SUBMODULE_UPDATE AND GIT_FOUND AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/.git)
        foreach (easyai_sub_cmd "sync;--recursive" "update;--init;--recursive")
            execute_process(
                COMMAND ${GIT_EXECUTABLE} submodule ${easyai_sub_cmd}
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                RESULT_VARIABLE easyai_sub_rc
                OUTPUT_VARIABLE easyai_sub_out
                ERROR_VARIABLE  easyai_sub_out)
            if (NOT easyai_sub_rc EQUAL 0)
                message(WARNING "easyai: `git submodule ${easyai_sub_cmd}` failed: ${easyai_sub_out}")
            endif()
        endforeach()
    endif()
    if (NOT EXISTS ${EASYAI_GRAPHICX_DIR}/src/widgets.cpp)
        message(FATAL_ERROR "easyai: third_party/Graphicx is missing — run "
                            "`git submodule update --init third_party/Graphicx`")
    endif()
    file(GLOB EASYAI_GRAPHICX_SOURCES ${EASYAI_GRAPHICX_DIR}/src/*.cpp)
    add_library(easyai-graphicx STATIC ${EASYAI_GRAPHICX_SOURCES})
    target_include_directories(easyai-graphicx
        PUBLIC  ${EASYAI_GRAPHICX_DIR}/include
        PRIVATE ${EASYAI_GRAPHICX_DIR}/src)
    target_include_directories(easyai-graphicx SYSTEM PRIVATE
        ${EASYAI_GRAPHICX_DIR}/third_party)

    # INIx (third_party/INIx submodule) — INI files with rules, and the
    # editor drawn from those rules.  easyai-settings is the ONE description
    # of every easyai.ini key (src/settings.cpp) on top of it; the web
    # configurator in easyai-server and the terminal one (easyai-config)
    # are both drawn from it.  Kept out of libeasyai on purpose.
    set(EASYAI_INIX_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/INIx)
    if (NOT EXISTS ${EASYAI_INIX_DIR}/src/Schema.cpp)
        message(FATAL_ERROR "easyai: third_party/INIx is missing — run "
                            "`git submodule update --init third_party/INIx`")
    endif()
    # The editor's page files become C++ arrays.  A CMake script writes what
    # INIx's own tools/embed.cpp writes: a program built here is built for
    # the target, and in a cross build (aarch64, armhf) it cannot run on the
    # build machine.
    set(EASYAI_INIX_WEB
        ${EASYAI_INIX_DIR}/web/inix-editor.js
        ${EASYAI_INIX_DIR}/web/inix-editor.css
        ${EASYAI_INIX_DIR}/web/inix-page.html)
    set(EASYAI_INIX_GEN ${CMAKE_CURRENT_BINARY_DIR}/inix-gen)
    string(REPLACE ";" "|" EASYAI_INIX_WEB_ARG "${EASYAI_INIX_WEB}")
    add_custom_command(
        OUTPUT  ${EASYAI_INIX_GEN}/Assets.h
        COMMAND ${CMAKE_COMMAND} -E make_directory ${EASYAI_INIX_GEN}
        COMMAND ${CMAKE_COMMAND} -DOUT=${EASYAI_INIX_GEN}/Assets.h "-DFILES=${EASYAI_INIX_WEB_ARG}"
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/inix_embed.cmake
        DEPENDS ${EASYAI_INIX_WEB} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/inix_embed.cmake
        COMMENT "[easyai] embed the INIx editor's page files"
        VERBATIM)
    file(GLOB EASYAI_INIX_SOURCES ${EASYAI_INIX_DIR}/src/*.cpp)
    add_library(easyai-inix STATIC ${EASYAI_INIX_SOURCES} ${EASYAI_INIX_GEN}/Assets.h)
    target_include_directories(easyai-inix
        PUBLIC  ${EASYAI_INIX_DIR}/include
        PRIVATE ${EASYAI_INIX_DIR}/src ${EASYAI_INIX_GEN})
    find_package(Threads REQUIRED)
    target_link_libraries(easyai-inix PUBLIC Threads::Threads)

    add_library(easyai-settings STATIC src/settings.cpp)
    target_include_directories(easyai-settings PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(easyai-settings PUBLIC easyai-inix PRIVATE easyai)
    target_link_libraries(easyai-server PRIVATE easyai-settings)

    # easyai-config — the terminal configurator: every easyai.ini key with
    # the control its type calls for and its explanation, from the same
    # description as the web one.  Also checks / gets / sets from scripts.
    add_executable(easyai-config services/easyai_config.cpp services/easyai_config_tui.cpp)
    target_include_directories(easyai-config PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/services)
    target_link_libraries(easyai-config PRIVATE easyai-settings easyai-graphicx easyai)

    add_executable(easy-code
        services/easy_code.cpp
        services/easy_code_tui.cpp
        services/easy_code_widgets.cpp
        services/easy_code_models.cpp)
    target_compile_definitions(easy-code PRIVATE
        EASY_CODE_VERSION_STR="${PROJECT_VERSION}")
    target_link_libraries(easy-code PRIVATE easyai easyai-graphicx)
    target_include_directories(easy-code PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/services
        ${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/vendor)

    # easyai-library-demo — minimum-viable Session demo (OpenAI-Python-
    # SDK shape).  Paired with LIB_GUIDE.md: shows third-party authors
    # the smallest "build an agent, register a tool, chat" program.
    add_executable(easyai-library-demo services/library_demo.cpp)
    target_link_libraries(easyai-library-demo PRIVATE easyai)

    # easyai-mcp-server — standalone Model Context Protocol provider.
    # Links libeasyai (for tools, RAG, external-tools, MCP dispatcher,
    # INI parser) and cpp-httplib for HTTP transport.  Deliberately
    # does NOT link llama-common: there is no engine, no chat template,
    # no GGUF loader — the binary's job is to dispatch tool calls over
    # /mcp, nothing else.  Designed for high-concurrency multi-client
    # deployments (configurable cpp-httplib ThreadPool + per-tool
    # concurrent-call cap inside the binary).
    add_executable(easyai-mcp-server services/mcp_server.cpp)
    # mcp_server.cpp uses std::atomic<uint64_t> for the /metrics
    # counters and std::atomic<int> for the in-flight limiter; the
    # 64-bit case hits the same libatomic-missing error on 32-bit ARM
    # toolchains as server.cpp / local.cpp, so link `${EASYAI_ATOMIC_LIBS}`
    # (empty on hosts with native atomics — see the probe at the top
    # of this file).
    target_link_libraries(easyai-mcp-server PRIVATE easyai cpp-httplib ${EASYAI_ATOMIC_LIBS})
    target_include_directories(easyai-mcp-server PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/vendor/cpp-httplib
        ${CMAKE_CURRENT_SOURCE_DIR}/../llama.cpp/vendor)
endif()

# ---------------------------------------------------------------------------
# Tests — model-free, run with `ctest --test-dir <build>` after configuring
# with -DEASYAI_BUILD_TESTS=ON.
# ---------------------------------------------------------------------------
if (EASYAI_BUILD_TESTS)
    enable_testing()
    add_executable(easyai-test-reasoning-effort tests/test_reasoning_effort.cpp)
    target_link_libraries(easyai-test-reasoning-effort PRIVATE easyai llama-common)
    add_test(NAME reasoning_effort COMMAND easyai-test-reasoning-effort
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/qwen4_chat_template.jinja)
    add_executable(easyai-test-paging tests/test_paging.cpp)
    target_link_libraries(easyai-test-paging PRIVATE easyai)
    add_test(NAME paging COMMAND easyai-test-paging)
    add_executable(easyai-test-prompt-reuse tests/test_prompt_reuse.cpp)
    target_link_libraries(easyai-test-prompt-reuse PRIVATE easyai)
    add_test(NAME prompt_reuse COMMAND easyai-test-prompt-reuse)
    add_executable(easyai-test-stt tests/test_stt.cpp)
    target_link_libraries(easyai-test-stt PRIVATE easyai)
    add_test(NAME stt COMMAND easyai-test-stt)
    add_executable(easyai-test-model-search tests/test_model_search.cpp)
    target_link_libraries(easyai-test-model-search PRIVATE easyai)
    add_test(NAME model_search COMMAND easyai-test-model-search)
    add_executable(easyai-test-assistant tests/test_assistant.cpp)
    target_link_libraries(easyai-test-assistant PRIVATE easyai)
    add_test(NAME assistant COMMAND easyai-test-assistant)
    add_executable(easyai-test-kokoro tests/test_kokoro.cpp)
    target_link_libraries(easyai-test-kokoro PRIVATE easyai)
    add_test(NAME kokoro COMMAND easyai-test-kokoro)
    add_executable(easyai-test-local-models tests/test_local_models.cpp)
    target_link_libraries(easyai-test-local-models PRIVATE easyai)
    add_test(NAME local_models COMMAND easyai-test-local-models)
    if (TARGET easyai-settings)
        add_executable(easyai-test-settings tests/test_settings.cpp)
        target_link_libraries(easyai-test-settings PRIVATE easyai-settings easyai)
        add_test(NAME settings COMMAND easyai-test-settings ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
    # the terminal configurator, driven by keys on Graphicx's test screen
    if (TARGET easyai-settings AND TARGET easyai-graphicx)
        add_executable(easyai-test-config-tui tests/test_config_tui.cpp services/easyai_config_tui.cpp)
        target_include_directories(easyai-test-config-tui PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/services)
        target_link_libraries(easyai-test-config-tui PRIVATE easyai-settings easyai-graphicx easyai)
        add_test(NAME config_tui COMMAND easyai-test-config-tui ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
    add_test(NAME installer COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_installer.sh)
    add_test(NAME ini_keys COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ini_keys.sh)
endif()

# ============================================================================
# install rules + find_package(easyai) support
# ----------------------------------------------------------------------------
# After `cmake --install build`, downstream projects can do:
#
#   find_package(easyai 0.1 REQUIRED)
#   target_link_libraries(myapp PRIVATE easyai::easyai)
#
# (Legacy aliases easyai::engine and easyai::cli still resolve to the
# same unified library for one release.)
#
# The lib target is exported with VERSION/SOVERSION matching the project
# version, public include dir relocated to <prefix>/include, and the
# cmake config files written to <prefix>/lib/cmake/easyai/.
# ============================================================================
if (EASYAI_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)

    # We deliberately DON'T use install(EXPORT) — easyai's transitive
    # link to llama / llama-common from llama.cpp (added via
    # EXCLUDE_FROM_ALL) confuses CMake's exported-target tracker.  Hand-
    # rolling the config + IMPORTED targets sidesteps that and gives
    # downstream projects a clean find_package(easyai) experience.
    install(TARGETS easyai
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

    # The service binaries are installed too when EASYAI_BUILD_SERVICES
    # is on (default).  This is what makes `cmake --install` give you a
    # ready-to-run easyai-server / easy-code / easyai-local on the PATH
    # instead of leaving them under build/.  Skip this block when
    # consumers only want the libs.
    if (EASYAI_BUILD_SERVICES)
        set(_easyai_install_bins
            easyai-local
            easy-code
            easyai-server
            easyai-mcp-server
            easyai-chat
            easyai-agent
            easyai-config)
        if (CURL_FOUND)
            list(APPEND _easyai_install_bins easyai-recipes)
        endif()
        install(TARGETS ${_easyai_install_bins}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()

    install(DIRECTORY include/easyai
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.hpp")

    # llama.cpp's libraries — built under build/bin/ via EXCLUDE_FROM_ALL
    # add_subdirectory, so its own install rules don't run.  We ship
    # them into <prefix>/lib alongside libeasyai{,-cli} so the
    # installed binaries (which carry RUNPATH=$ORIGIN/../lib or
    # @loader_path/../lib) load them transparently — no need for
    # LD_LIBRARY_PATH or an explicit "find_package(llama)" downstream.
    install(CODE "
        file(GLOB _easyai_runtime_libs
            \"\${CMAKE_BINARY_DIR}/bin/libggml*.so*\"
            \"\${CMAKE_BINARY_DIR}/bin/libggml*.dylib\"
            \"\${CMAKE_BINARY_DIR}/bin/libllama*.so*\"
            \"\${CMAKE_BINARY_DIR}/bin/libllama*.dylib\"
            \"\${CMAKE_BINARY_DIR}/bin/libwhisper*.so*\"
            \"\${CMAKE_BINARY_DIR}/bin/libwhisper*.dylib\")
        if (NOT _easyai_runtime_libs)
            file(GLOB _easyai_runtime_libs
                \"${CMAKE_BINARY_DIR}/bin/libggml*.so*\"
                \"${CMAKE_BINARY_DIR}/bin/libggml*.dylib\"
                \"${CMAKE_BINARY_DIR}/bin/libllama*.so*\"
                \"${CMAKE_BINARY_DIR}/bin/libllama*.dylib\"
            \"${CMAKE_BINARY_DIR}/bin/libwhisper*.so*\"
            \"${CMAKE_BINARY_DIR}/bin/libwhisper*.dylib\")
        endif()
        foreach(_lib IN LISTS _easyai_runtime_libs)
            file(INSTALL DESTINATION
                \"\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}\"
                TYPE SHARED_LIBRARY FILES \"\${_lib}\")
        endforeach()
    ")

    configure_package_config_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/easyaiConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/easyaiConfig.cmake
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/easyai
        PATH_VARS CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_INCLUDEDIR)

    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/easyaiConfigVersion.cmake
        VERSION       ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion)

    install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/easyaiConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/easyaiConfigVersion.cmake
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/easyai)
endif()
