// src/model_manager.cpp — server status for terminals and programs.
//
// Reads the server's /models/api/status over an easyai::Client and turns it
// into titled rows (status_panels) or prints it (print_status, behind
// `easy-code --status`). The interactive Models page lives in easy-code
// (services/easy_code_models.cpp, Graphicx). See
// include/easyai/model_manager.hpp.

#include "easyai/model_manager.hpp"
#include "easyai/client.hpp"
#include "easyai/ui.hpp"

#include <nlohmann/json.hpp>

#include <termios.h>
#include <unistd.h>
#include <sys/ioctl.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

using nlohmann::json;

namespace easyai::manager {
namespace {

// ===========================================================================
// Colour
// ===========================================================================
struct RGB { unsigned char r = 0, g = 0, b = 0; };
RGB rgb(unsigned x) { return { (unsigned char)(x >> 16), (unsigned char)(x >> 8), (unsigned char)x }; }

struct Theme {
    RGB primary, accent, secondary, info;
    RGB text, muted;
    RGB success, warning, error;
    RGB border, sel_bg, sel_fg;
};

Theme theme_dark() {
    Theme t;
    t.primary   = rgb(0xfab283); t.accent  = rgb(0x9d7cd8);
    t.secondary = rgb(0x5c9cf5); t.info    = rgb(0x56b6c2);
    t.text      = rgb(0xeeeeee); t.muted   = rgb(0x808080);
    t.success   = rgb(0x7fd88f); t.warning = rgb(0xf5a742); t.error = rgb(0xe06c75);
    t.border    = rgb(0x484848); t.sel_bg  = rgb(0x2a2a40); t.sel_fg = rgb(0xffffff);
    return t;
}
bool g_color     = true;   // emit ANSI at all
bool g_truecolor = true;   // 24-bit vs 256-colour cube

int cube_index(RGB c) {
    auto q = [](unsigned char v) { return v < 48 ? 0 : v < 115 ? 1 : (v - 35) / 40; };
    if (std::abs(c.r - c.g) < 12 && std::abs(c.g - c.b) < 12) {
        int gray = (c.r + c.g + c.b) / 3;
        if (gray < 4) return 16;
        if (gray > 246) return 231;
        return 232 + std::min(23, (gray - 4) / 10);
    }
    return 16 + 36 * q(c.r) + 6 * q(c.g) + q(c.b);
}
std::string fg(RGB c) {
    if (!g_color) return "";
    char b[32];
    if (g_truecolor) std::snprintf(b, sizeof(b), "\033[38;2;%u;%u;%um", c.r, c.g, c.b);
    else             std::snprintf(b, sizeof(b), "\033[38;5;%dm", cube_index(c));
    return b;
}
std::string bg(RGB c) {
    if (!g_color) return "";
    char b[32];
    if (g_truecolor) std::snprintf(b, sizeof(b), "\033[48;2;%u;%u;%um", c.r, c.g, c.b);
    else             std::snprintf(b, sizeof(b), "\033[48;5;%dm", cube_index(c));
    return b;
}
std::string RESET() { return g_color ? "\033[0m" : ""; }
std::string BOLD()  { return g_color ? "\033[1m" : ""; }
std::string DIM()   { return g_color ? "\033[2m" : ""; }

void detect_term() {
    const char * ct = ::getenv("COLORTERM");
    g_truecolor = ct && (std::strstr(ct, "truecolor") || std::strstr(ct, "24bit"));
    if (::getenv("NO_COLOR")) g_color = false;
}

// ===========================================================================
// UTF-8 display width (codepoint-counted — good enough for model metadata)
// ===========================================================================
size_t u8len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 0x6) return 2;
    if ((c >> 4) == 0xe) return 3;
    if ((c >> 3) == 0x1e) return 4;
    return 1;
}
int disp_width(const std::string & s) {
    int w = 0;
    for (size_t i = 0; i < s.size();) { i += u8len((unsigned char) s[i]); ++w; }
    return w;
}
// Clip+pad `s` to EXACTLY `w` display columns (plain text, no ANSI).
std::string fit(const std::string & s, int w) {
    if (w <= 0) return "";
    std::string out; int width = 0; size_t i = 0;
    while (i < s.size() && width < w) {
        size_t l = u8len((unsigned char) s[i]); if (i + l > s.size()) l = 1;
        out.append(s, i, l); i += l; ++width;
    }
    if (i < s.size()) {                       // truncated → w-1 cps + ellipsis
        out.clear(); width = 0; i = 0;
        while (i < s.size() && width < w - 1) {
            size_t l = u8len((unsigned char) s[i]); if (i + l > s.size()) l = 1;
            out.append(s, i, l); i += l; ++width;
        }
        out += "\xe2\x80\xa6"; ++width;       // …
    }
    while (width < w) { out += ' '; ++width; }
    return out;
}
std::string repeat(const char * cp, int n) {
    std::string s; for (int i = 0; i < n; ++i) s += cp; return s;
}

// ===========================================================================
// JSON readers (type-guarded; never throw)
// ===========================================================================
const json & jobj(const json & j, const char * k) {
    static const json null_j;
    if (j.is_object()) { auto it = j.find(k); if (it != j.end()) return *it; }
    return null_j;
}
std::string js(const json & j, const char * k, const std::string & def = "") {
    const json & v = jobj(j, k);
    if (v.is_string()) return v.get<std::string>();
    if (v.is_number_integer()) return std::to_string(v.get<long long>());
    if (v.is_number_float())  { char b[32]; std::snprintf(b, sizeof b, "%g", v.get<double>()); return b; }
    if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    return def;
}
long long ji(const json & j, const char * k, long long def = 0) {
    const json & v = jobj(j, k);
    if (v.is_number()) return (long long) v.get<double>();
    if (v.is_string()) { try { return std::stoll(v.get<std::string>()); } catch (...) {} }
    return def;
}
double jd(const json & j, const char * k, double def = 0) {
    const json & v = jobj(j, k);
    if (v.is_number()) return v.get<double>();
    if (v.is_string()) { try { return std::stod(v.get<std::string>()); } catch (...) {} }
    return def;
}
bool jb(const json & j, const char * k, bool def = false) {
    const json & v = jobj(j, k);
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number())  return v.get<double>() != 0;
    return def;
}

// ===========================================================================
// Formatting
// ===========================================================================
std::string fmt_bytes(double b) {
    const char * u[] = { "B", "KB", "MB", "GB", "TB", "PB" };
    int i = 0; while (b >= 1024.0 && i < 5) { b /= 1024.0; ++i; }
    char out[40];
    std::snprintf(out, sizeof out, (i == 0 ? "%.0f %s" : "%.1f %s"), b, u[i]);
    return out;
}
std::string fmt_int(long long n) {
    std::string s = std::to_string(n < 0 ? -n : n), out;
    int c = 0;
    for (auto it = s.rbegin(); it != s.rend(); ++it) {
        if (c && c % 3 == 0) out += ',';
        out += *it; ++c;
    }
    if (n < 0) out += '-';
    std::reverse(out.begin(), out.end());
    return out;
}
std::string fmt_dur(long long s) {
    if (s < 0) s = 0;
    long long d = s / 86400, h = (s % 86400) / 3600, m = (s % 3600) / 60, sec = s % 60;
    char b[48];
    if (d) std::snprintf(b, sizeof b, "%lldd %lldh", d, h);
    else if (h) std::snprintf(b, sizeof b, "%lldh %lldm", h, m);
    else if (m) std::snprintf(b, sizeof b, "%lldm %llds", m, sec);
    else std::snprintf(b, sizeof b, "%llds", sec);
    return b;
}
std::string fmt_ago(long long epoch_s) {
    if (epoch_s <= 0) return "never";
    long long now = (long long) ::time(nullptr);
    long long d = now - epoch_s;
    if (d < 0) d = 0;
    if (d < 5) return "just now";
    return fmt_dur(d) + " ago";
}
std::string f1(double x) { char b[32]; std::snprintf(b, sizeof b, "%.1f", x); return b; }
std::string f2(double x) { char b[32]; std::snprintf(b, sizeof b, "%.2f", x); return b; }
std::string base_name(const std::string & p) {
    auto s = p.find_last_of('/');
    return s == std::string::npos ? p : p.substr(s + 1);
}

// ===========================================================================
// Status panels
// ===========================================================================
enum { NORMAL = 0, GOOD, WARN, BAD, MUTED, ACCENT };
struct Row { std::string label, value; int tone = NORMAL; };
struct Panel { std::string title; std::vector<Row> rows; };
struct StatusView { std::vector<Panel> colA, colB, colC; };

RGB tone_rgb(int tone, const Theme & th) {
    switch (tone) {
        case GOOD:   return th.success;
        case WARN:   return th.warning;
        case BAD:    return th.error;
        case MUTED:  return th.muted;
        case ACCENT: return th.accent;
        default:     return th.text;
    }
}
// on/off chip — `on` is GOOD by default, or WARN when the on-state is a
// security-relevant surface (fs, bash, mcp_auth=off, etc.).
Row chip(const std::string & label, bool on, bool warn_on = false) {
    return { label, on ? "on" : "off",
             on ? (warn_on ? WARN : GOOD) : MUTED };
}

StatusView build_status(const json & s) {
    StatusView v;
    const json & server = jobj(s, "server");
    const json & model  = jobj(s, "model");
    const json & par    = jobj(s, "parameters");
    const json & svc    = jobj(s, "services");
    const json & met    = jobj(s, "metrics");
    const json & mo     = jobj(s, "models");
    const json & sys    = jobj(mo, "system");
    const json & cat    = jobj(mo, "catalog");
    const json & dl     = jobj(mo, "download");

    // --- Column A: Server / Model / Parameters ----------------------------
    {
        Panel p; p.title = "Server";
        bool exec = js(server, "status") == "executing";
        long long inflight = ji(model, "in_flight");
        p.rows.push_back({ "State", exec ? ("executing (" + std::to_string(inflight) + ")") : "idle",
                           exec ? WARN : GOOD });
        p.rows.push_back({ "Uptime",  fmt_dur(ji(server, "uptime_seconds")) });
        p.rows.push_back({ "Backend", js(server, "backend", "?"), ACCENT });
        p.rows.push_back({ "Listen",  js(server, "host") + ":" + js(server, "port") });
        p.rows.push_back({ "PID",     js(server, "pid") });
        p.rows.push_back({ "Version", js(server, "version") });
        v.colA.push_back(std::move(p));
    }
    {
        Panel p; p.title = "Running model";
        p.rows.push_back({ "Model", js(model, "model_id", "?"), ACCENT });
        if (js(model, "alias") != js(model, "model_id") && !js(model, "alias").empty())
            p.rows.push_back({ "Alias", js(model, "alias") });
        p.rows.push_back({ "File", base_name(js(model, "model_path")) });
        long long nctx = ji(model, "context_window");
        long long kv   = ji(model, "kv_cache_used");
        p.rows.push_back({ "Context", fmt_int(nctx) });
        std::string kvs = fmt_int(kv) + " / " + fmt_int(nctx);
        if (nctx > 0) kvs += "  (" + std::to_string((int) std::lround(100.0 * kv / nctx)) + "%)";
        p.rows.push_back({ "KV cache", kvs });
        p.rows.push_back({ "Last gen", f1(jd(model, "last_gen_tps")) + " tok/s" });
        p.rows.push_back({ "Last tokens", fmt_int(ji(model, "last_prompt_tokens")) + " in / "
                           + fmt_int(ji(model, "last_predicted_tokens")) + " out" });
        v.colA.push_back(std::move(p));
    }
    {
        Panel p; p.title = "Active parameters";
        p.rows.push_back({ "Context",   fmt_int(ji(par, "context")) });
        p.rows.push_back({ "GPU layers", js(par, "gpu_layers") });
        p.rows.push_back({ "Threads",   js(par, "threads") + " / " + js(par, "threads_batch") + " batch" });
        p.rows.push_back({ "Batch",     js(par, "batch") });
        p.rows.push_back({ "Parallel",  js(par, "parallel") });
        p.rows.push_back({ "Max tokens", js(par, "max_tokens") });
        p.rows.push_back({ "RoPE",      js(par, "rope_scaling", "auto") });
        p.rows.push_back({ "Temp / top-p", f2(jd(par, "temperature")) + " / " + f2(jd(par, "top_p")) });
        p.rows.push_back({ "top-k / min-p", js(par, "top_k") + " / " + f2(jd(par, "min_p")) });
        std::string preset = js(par, "preset", "—");
        if (jb(par, "preset_authoritative")) preset += " (forced)";
        p.rows.push_back({ "Preset", preset });
        p.rows.push_back({ "Reasoning", js(par, "reasoning_effort", "auto") });
        p.rows.push_back(chip("flash_attn", jb(par, "flash_attn")));
        p.rows.push_back(chip("mlock", jb(par, "mlock")));
        p.rows.push_back(chip("mmap", jb(par, "mmap")));
        p.rows.push_back(chip("strip-think", jb(par, "no_think"), /*warn_on=*/true));
        v.colA.push_back(std::move(p));
    }

    // --- Column B: Services & tools ---------------------------------------
    {
        Panel p; p.title = "Services & tools";
        p.rows.push_back(chip("MCP",        jb(svc, "mcp", true)));
        p.rows.push_back(chip("MCP auth",   jb(svc, "mcp_auth"), true));
        p.rows.push_back(chip("API auth",   jb(svc, "api_auth")));
        p.rows.push_back(chip("/models gate", jb(svc, "models_auth")));
        p.rows.push_back(chip("RAG",        jb(svc, "memory_rag")));
        p.rows.push_back(chip("fs",         jb(svc, "allow_fs"), true));
        p.rows.push_back(chip("bash",       jb(svc, "allow_bash"), true));
        p.rows.push_back(chip("google",     jb(svc, "google_search")));
        p.rows.push_back(chip("metrics",    jb(svc, "metrics")));
        p.rows.push_back(chip("datetime",   jb(svc, "datetime_injection")));
        p.rows.push_back(chip("verbose",    jb(svc, "verbose"), true));
        p.rows.push_back({ "WebUI", js(svc, "webui_mode", "?") });
        p.rows.push_back({ "Knowledge", js(svc, "knowledge_cutoff", "—") });
        if (!js(svc, "sandbox").empty())    p.rows.push_back({ "Sandbox", js(svc, "sandbox"), WARN });
        if (!js(svc, "memory_dir").empty()) p.rows.push_back({ "Memory dir", js(svc, "memory_dir") });
        const json & tools = jobj(svc, "tools");
        p.rows.push_back({ "Tools", std::to_string(ji(svc, "tools_count")) + " registered", ACCENT });
        if (tools.is_array())
            for (const auto & t : tools)
                p.rows.push_back({ "· " + js(t, "name"), js(t, "description"), MUTED });
        v.colB.push_back(std::move(p));
    }

    // --- Column C: Hardware / Catalog / Download / Metrics ----------------
    {
        Panel p; p.title = "Hardware";
        std::string cpu = std::to_string(ji(sys, "cpu_cores")) + " cores";
        if (!js(sys, "cpu_name").empty()) cpu = js(sys, "cpu_name") + " (" + cpu + ")";
        p.rows.push_back({ "CPU", cpu });
        p.rows.push_back({ "RAM", f1(jd(sys, "total_ram_gb")) + " GB  ("
                           + f1(jd(sys, "available_ram_gb")) + " free)" });
        if (jb(sys, "has_gpu"))
            p.rows.push_back({ "GPU", js(sys, "gpu_name", "GPU") + "  "
                               + f1(jd(sys, "gpu_vram_gb")) + " GB", GOOD });
        else
            p.rows.push_back({ "GPU", "none", MUTED });
        p.rows.push_back({ "Backend", js(sys, "backend", "?"), ACCENT });
        v.colC.push_back(std::move(p));
    }
    {
        Panel p; p.title = "Catalog";
        p.rows.push_back({ "Models", fmt_int(ji(cat, "models")) + " / " + fmt_int(ji(cat, "catalog_size")) });
        p.rows.push_back({ "Updated", jb(cat, "refreshing") ? "refreshing…" : fmt_ago(ji(cat, "last_refresh")),
                           jb(cat, "refreshing") ? WARN : NORMAL });
        p.rows.push_back({ "Local models", fmt_int(ji(mo, "local_models")) });
        if (!js(cat, "data_dir").empty())   p.rows.push_back({ "Data dir", js(cat, "data_dir"), MUTED });
        if (!js(cat, "cache_file").empty()) p.rows.push_back({ "Cache", base_name(js(cat, "cache_file")), MUTED });
        if (!js(cat, "error").empty())      p.rows.push_back({ "Error", js(cat, "error"), BAD });
        v.colC.push_back(std::move(p));
    }
    {
        Panel p; p.title = "Download";
        std::string state = js(dl, "state", "idle");
        if (state == "downloading") {
            p.rows.push_back({ "State", "downloading", WARN });
            p.rows.push_back({ "File", base_name(js(dl, "filename")).empty() ? js(dl, "repo")
                                                                             : base_name(js(dl, "filename")) });
            p.rows.push_back({ "Progress", f1(jd(dl, "percent")) + "%  ("
                               + fmt_bytes(jd(dl, "downloaded_bytes")) + " / "
                               + fmt_bytes(jd(dl, "total_bytes")) + ")", ACCENT });
        } else if (state == "error") {
            p.rows.push_back({ "State", "error", BAD });
            p.rows.push_back({ "Error", js(dl, "error"), BAD });
        } else if (state == "done") {
            p.rows.push_back({ "State", "done", GOOD });
            p.rows.push_back({ "Last", base_name(js(dl, "filename")) });
        } else {
            p.rows.push_back({ "State", "idle — no active download", MUTED });
        }
        v.colC.push_back(std::move(p));
    }
    {
        Panel p; p.title = "Request metrics";
        p.rows.push_back({ "Requests",  fmt_int(ji(met, "requests")) });
        long long errs = ji(met, "errors");
        p.rows.push_back({ "Errors",    fmt_int(errs), errs > 0 ? BAD : NORMAL });
        p.rows.push_back({ "Tool calls", fmt_int(ji(met, "tool_calls")) });
        p.rows.push_back({ "In flight", fmt_int(ji(met, "in_flight")) });
        p.rows.push_back({ "Traffic",   fmt_bytes(jd(met, "bytes_in")) + " in / "
                           + fmt_bytes(jd(met, "bytes_out")) + " out" });
        if (ji(met, "rss_bytes") > 0)
            p.rows.push_back({ "RSS", fmt_bytes(jd(met, "rss_bytes")) });
        const json & la = jobj(met, "load_avg");
        if (la.is_array() && la.size() == 3 && la[0].is_number() && la[0].get<double>() >= 0)
            p.rows.push_back({ "Load avg", f2(la[0].get<double>()) + " " + f2(la[1].get<double>())
                               + " " + f2(la[2].get<double>()) });
        if (ji(met, "fd_limit") > 0)
            p.rows.push_back({ "Open FDs", fmt_int(ji(met, "open_fds")) + " / " + fmt_int(ji(met, "fd_limit")) });
        v.colC.push_back(std::move(p));
    }
    return v;
}

// Render one column of panels to lines that are EXACTLY `innerw` plain cols.
std::vector<std::string> render_column(const std::vector<Panel> & ps, int innerw, const Theme & th) {
    std::vector<std::string> out;
    const std::string blank(innerw, ' ');
    for (size_t pi = 0; pi < ps.size(); ++pi) {
        const Panel & p = ps[pi];
        out.push_back(BOLD() + fg(th.primary) + fit(p.title, innerw) + RESET());
        out.push_back(fg(th.border) + repeat("\xe2\x94\x80", innerw) + RESET());  // ─
        int labelw = 6;
        for (const auto & r : p.rows) labelw = std::max(labelw, disp_width(r.label));
        labelw = std::min(labelw, std::max(6, innerw - 8));
        int valw = innerw - labelw - 1;
        for (const auto & r : p.rows) {
            if (valw <= 0) { out.push_back(fg(th.muted) + fit(r.label, innerw) + RESET()); continue; }
            out.push_back(fg(th.muted) + fit(r.label, labelw) + RESET() + " "
                          + fg(tone_rgb(r.tone, th)) + fit(r.value, valw) + RESET());
        }
        if (pi + 1 < ps.size()) out.push_back(blank);
    }
    return out;
}
std::vector<Panel> concat(std::vector<Panel> a, const std::vector<Panel> & b) {
    for (const auto & p : b) a.push_back(p);
    return a;
}
// Lay the three status column-groups out into 1/2/3 terminal columns by width.
std::vector<std::string> render_status(const StatusView & v, int width, const Theme & th) {
    const int gap = 2;
    std::vector<std::vector<Panel>> cols;
    if (width >= 112)      cols = { v.colA, v.colB, v.colC };
    else if (width >= 74)  cols = { concat(v.colA, v.colB), v.colC };
    else                   cols = { concat(concat(v.colA, v.colB), v.colC) };
    int n = (int) cols.size();
    int innerw = (width - gap * (n - 1)) / n;
    if (innerw < 16) innerw = 16;
    std::vector<std::vector<std::string>> rendered;
    size_t maxrows = 0;
    for (auto & c : cols) { rendered.push_back(render_column(c, innerw, th)); maxrows = std::max(maxrows, rendered.back().size()); }
    const std::string blank(innerw, ' ');
    std::vector<std::string> out;
    for (size_t r = 0; r < maxrows; ++r) {
        std::string line;
        for (int c = 0; c < n; ++c) {
            line += (r < rendered[c].size()) ? rendered[c][r] : blank;
            if (c + 1 < n) line += std::string(gap, ' ');
        }
        out.push_back(line);
    }
    return out;
}

int term_cols() { winsize w{}; return (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &w) == 0 && w.ws_col > 0) ? w.ws_col : 100; }

// ===========================================================================
// Fetch helpers (parse a JSON body out of the Client's get_json/post_json)
// ===========================================================================
bool get(Client & cli, const std::string & path, json & out, std::string & err) {
    std::string body;
    if (!cli.get_json(path, body)) { err = cli.last_error(); return false; }
    try { out = json::parse(body); } catch (const std::exception & e) { err = std::string("parse: ") + e.what(); return false; }
    return true;
}
bool post(Client & cli, const std::string & path, const json & b, json & out, std::string & err) {
    std::string body;
    if (!cli.post_json(path, b.dump(), body)) { err = cli.last_error(); return false; }
    if (body.empty()) { out = json::object(); return true; }
    try { out = json::parse(body); } catch (...) { out = json::object(); }
    return true;
}

// ===========================================================================
// /models gate (--webui-password) — login + interactive prompt
// ===========================================================================
// Read a line from the terminal with echo disabled (password entry). Reads
// stdin in cooked mode, so call this BEFORE any raw-mode term.enter().
std::string read_password(const std::string & prompt) {
    std::fputs(prompt.c_str(), stderr); std::fflush(stderr);
    termios old{}; bool tty = ::isatty(STDIN_FILENO) == 1;
    if (tty && ::tcgetattr(STDIN_FILENO, &old) == 0) {
        termios ne = old; ne.c_lflag &= ~(ECHO);
        ::tcsetattr(STDIN_FILENO, TCSANOW, &ne);
    }
    std::string pw; char buf[512];
    if (std::fgets(buf, sizeof buf, stdin)) pw = buf;
    if (tty) { ::tcsetattr(STDIN_FILENO, TCSANOW, &old); std::fputc('\n', stderr); }
    while (!pw.empty() && (pw.back() == '\n' || pw.back() == '\r')) pw.pop_back();
    return pw;
}

// Get the Client past the /models gate before the screens hit /models/api/*.
// Probes GET /models/api/auth (always open); if a password is required and we
// aren't already authed, log in — using `password`, else (on a TTY) prompting
// for it (echo off). Returns false + sets `err` only when the gate is closed
// and authentication couldn't be completed.
bool ensure_auth(Client & cli, const std::string & password, bool interactive, std::string & err) {
    json a; std::string e;
    if (!get(cli, "/models/api/auth", a, e)) return true;  // let the real call surface transport errors
    if (!jb(a, "required") || jb(a, "authed")) return true;
    std::string pw = password;
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (pw.empty()) {
            if (!interactive) {
                err = "server requires a /models password — pass --webui-password "
                      "(or set EASYAI_WEBUI_PASSWORD)";
                return false;
            }
            pw = read_password("/models password: ");
            if (pw.empty()) { err = "no password entered"; return false; }
        }
        if (cli.models_login(pw)) return true;
        if (!interactive) { err = "login failed: " + cli.last_error(); return false; }
        std::fputs("  invalid password — try again\n", stderr);
        pw.clear();
    }
    err = "authentication failed";
    return false;
}

// ===========================================================================
// print_status — one-shot, to a FILE* (--status / REPL /status)
// ===========================================================================
}  // namespace

int print_status(Client & cli, const ui::Style & st, std::FILE * out,
                 const std::string & webui_password) {
    detect_term();
    g_color = st.color;
    std::string aerr;
    if (!ensure_auth(cli, webui_password, ::isatty(STDIN_FILENO) == 1, aerr)) {
        std::fprintf(stderr, "%serror:%s %s\n", st.red(), st.reset(), aerr.c_str());
        return 1;
    }
    std::string body;
    if (!cli.get_json("/models/api/status", body)) {
        std::fprintf(stderr, "%serror:%s %s\n", st.red(), st.reset(), cli.last_error().c_str());
        return 1;
    }
    json s;
    try { s = json::parse(body); }
    catch (const std::exception & e) {
        std::fprintf(stderr, "%serror:%s could not parse status: %s\n", st.red(), st.reset(), e.what());
        return 1;
    }
    Theme th = theme_dark();
    int w = std::min(std::max(term_cols(), 40), 160);
    for (const auto & line : render_status(build_status(s), w, th)) {
        std::fputs(line.c_str(), out);
        std::fputc('\n', out);
    }
    return 0;
}

bool login_required(Client & cli) {
    json a; std::string e;
    if (!get(cli, "/models/api/auth", a, e)) return false;
    return jb(a, "required") && !jb(a, "authed");
}

std::vector<StatusPanel> status_panels(const std::string & status_json) {
    std::vector<StatusPanel> out;
    json s = json::parse(status_json, nullptr, false);
    if (s.is_discarded() || !s.is_object()) return out;
    const StatusView v = build_status(s);
    auto add = [&out](const std::vector<Panel> & col, int column) {
        for (const auto & p : col) {
            StatusPanel sp;
            sp.title  = p.title;
            sp.column = column;
            for (const auto & r : p.rows)
                sp.rows.push_back({ r.label, r.value, (StatusTone) r.tone });
            out.push_back(std::move(sp));
        }
    };
    add(v.colA, 0);
    add(v.colB, 1);
    add(v.colC, 2);
    return out;
}

}  // namespace easyai::manager
