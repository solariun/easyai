// easyai-config — configure easyai.ini from a terminal.
//
// With no command it opens the full-screen configurator (Graphicx): every
// section and key, the control its type calls for, only the values that are
// allowed, and an explanation of each. The description it is drawn from is
// src/settings.cpp, the same one the web configurator (/models → Settings)
// uses, so the two always offer the same keys under the same rules.
//
// The commands do the same from a script; every change is checked first and
// is all or nothing, comments and order of the file are kept, and the
// previous file is kept beside it in .easyai.ini.history/.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "easyai/settings.hpp"
#include "easyai_config_tui.hpp"
#include "inix/Config.h"
#include "inix/Document.h"

namespace {

const char * kUsage =
    "easyai-config — configure easyai.ini\n"
    "\n"
    "  easyai-config [--config FILE]                    the full-screen configurator\n"
    "  easyai-config check                              every problem with its line; exit 1 on errors\n"
    "  easyai-config list [SECTION]                     every key: value, default, what it is\n"
    "  easyai-config get KEY                            one value (SECTION.key)\n"
    "  easyai-config set KEY=VALUE [KEY=VALUE ...]      all of them, or none\n"
    "  easyai-config explain KEY                        type, limits, allowed values and what they mean\n"
    "  easyai-config add profile|peer|mcp_user NAME     a [MODEL_NAME], a [REMOTE_MODEL_NAME], an MCP user\n"
    "  easyai-config remove profile|peer|mcp_user NAME\n"
    "  easyai-config schema                             the whole description as JSON\n"
    "\n"
    "  --config FILE   the INI file (default /etc/easyai/easyai.ini, or $EASYAI_CONFIG)\n"
    "\n"
    "The server reads the file when it starts: restart it to apply a change\n"
    "(sudo systemctl restart easyai-server, or the Restart button of the dashboard).\n";

bool slurp(const std::string & path, std::string & out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::stringstream ss; ss << in.rdbuf();
    out = ss.str();
    return true;
}

const char * type_name(const inix::Param & p) {
    switch (p.type()) {
    case inix::Text:    return "text";
    case inix::Secret:  return "secret";
    case inix::Integer: return "whole number";
    case inix::Real:    return "number";
    case inix::Switch:  return "on/off";
    case inix::Choice:  return "choice";
    case inix::Path:    return "path";
    case inix::Host:    return "host";
    default:            return "text";
    }
}

int print_problems(const std::vector<inix::Problem> & p) {
    int errors = 0;
    for (const auto & x : p) {
        const bool e = x.level == inix::Problem::Error;
        errors += e;
        if (x.line) std::printf("%s line %d: %s\n", e ? "error  " : "warning", x.line, x.message.c_str());
        else        std::printf("%s %s\n", e ? "error  " : "warning", x.message.c_str());
    }
    return errors;
}

void explain(const inix::Schema & s, const inix::Param & p, const std::string & value) {
    (void) s;
    std::printf("%s  —  %s\n", p.key().c_str(), p.label().c_str());
    std::printf("  %s\n", p.help().c_str());
    std::printf("  type: %s%s%s%s\n", type_name(p), p.isList() ? " (list, comma separated)" : "",
                p.unit().empty() ? "" : ", in ", p.unit().c_str());
    const inix::Json j = p.json();
    if (j.has("min") && j.has("max")) std::printf("  from %s to %s\n", j.get("min").asText().c_str(), j.get("max").asText().c_str());
    if (j.has("regex_says")) std::printf("  must be %s\n", j.get("regex_says").asString().c_str());
    if (j.has("lower") && !j.get("lower").asString().empty())  std::printf("  %s: %s\n", p.type() == inix::Switch ? "off" : "lower", j.get("lower").asString().c_str());
    if (j.has("higher") && !j.get("higher").asString().empty()) std::printf("  %s: %s\n", p.type() == inix::Switch ? "on" : "higher", j.get("higher").asString().c_str());
    for (const auto & o : p.options())
        std::printf("    %-18s %s%s%s\n", o.value.c_str(), o.label == o.value ? "" : o.label.c_str(),
                    o.help.empty() || o.label == o.value ? "" : ": ", o.help.c_str());
    std::printf("  default: %s\n", p.def().empty() ? "(not set)" : p.def().c_str());
    if (!p.isSecret()) std::printf("  now:     %s\n", value.empty() ? "(not set)" : value.c_str());
    else               std::printf("  now:     %s\n", value.empty() ? "(not set)" : "(set, hidden)");
    if (p.isRestart()) std::printf("  applies when the server restarts\n");
}

}  // namespace

int main(int argc, char ** argv) {
    std::string path = "/etc/easyai/easyai.ini";
    if (const char * e = std::getenv("EASYAI_CONFIG")) if (*e) path = e;
    std::vector<std::string> a;
    for (int i = 1; i < argc; ++i) {
        const std::string t = argv[i];
        if (t == "--config" || t == "-c") { if (i + 1 >= argc) { std::fprintf(stderr, "--config needs a file\n"); return 2; } path = argv[++i]; }
        else if (t == "-h" || t == "--help" || t == "help") { std::fputs(kUsage, stdout); return 0; }
        else a.push_back(t);
    }
    const std::string cmd = a.empty() ? "" : a[0];

    std::string text;
    if (!slurp(path, text)) {
        std::fprintf(stderr, "easyai-config: cannot read %s\n", path.c_str());
        if (::access(path.c_str(), F_OK) != 0) std::fprintf(stderr, "  The file does not exist. Give another with --config FILE.\n");
        else std::fprintf(stderr, "  It is not readable by this user; try: sudo -u easyai easyai-config  (or sudo easyai-config)\n");
        return 2;
    }

    if (cmd == "add" || cmd == "remove") {
        if (a.size() != 3) { std::fputs(kUsage, stderr); return 2; }
        std::string err, before = text;
        const bool ok = cmd == "add" ? easyai::settings::add(text, a[1], a[2], err) : easyai::settings::remove(text, a[1], a[2], err);
        if (!ok) { std::fprintf(stderr, "easyai-config: %s\n", err.c_str()); return 1; }
        // through Config, so the previous file is kept and the write is atomic
        inix::Config c(easyai::settings::schema(before), path);
        std::vector<inix::Problem> p;
        if (!c.load(p)) { std::fprintf(stderr, "easyai-config: cannot read %s\n", path.c_str()); return 2; }
        p.clear();
        inix::Config n(easyai::settings::schema(text), path);
        std::vector<inix::Problem> q;
        n.load(q); q.clear();
        if (!n.replaceText(text, q)) { print_problems(q); std::fprintf(stderr, "easyai-config: %s was not changed\n", path.c_str()); return 1; }
        if (cmd == "add" && a[1] == "mcp_user") {
            const inix::Document d = inix::Document::parse(text);
            std::printf("%s added. Its token, shown this once:\n%s\n", a[2].c_str(), d.get("MCP_USER." + a[2]).c_str());
        } else std::printf("%s %s %s. Restart the server to apply.\n", a[1].c_str(), a[2].c_str(), cmd == "add" ? "added" : "removed");
        return 0;
    }

    const inix::Schema schema = easyai::settings::schema(text);
    if (cmd == "schema") { std::printf("%s\n", schema.json().dump().c_str()); return 0; }

    inix::Config config(schema, path);
    std::vector<inix::Problem> problems;
    if (!config.load(problems)) { std::fprintf(stderr, "easyai-config: cannot read %s\n", path.c_str()); return 2; }

    if (cmd.empty()) return easyai_config::run_tui(path);

    if (cmd == "check") {
        const int errors = print_problems(problems);
        std::printf("%s: %d error%s, %zu warning%s\n", path.c_str(), errors, errors == 1 ? "" : "s",
                    problems.size() - (size_t) errors, problems.size() - (size_t) errors == 1 ? "" : "s");
        return errors ? 1 : 0;
    }
    if (cmd == "list") {
        const std::string only = a.size() > 1 ? a[1] : "";
        std::string last;
        const inix::Values all = config.all();
        for (const auto & p : schema.params()) {
            const std::string sec = inix::Document::sectionOf(p.key());
            if (!only.empty() && sec != only) continue;
            if (sec != last) { std::printf("\n[%s]\n", sec.c_str()); last = sec; }
            const std::string v = all.find(p.key())->second;
            std::printf("  %-24s = %-28s  %s%s\n", inix::Document::nameOf(p.key()).c_str(),
                        p.isSecret() ? (v.empty() ? "" : "********") : v.c_str(), p.label().c_str(),
                        v == p.def() ? "" : "  (changed)");
        }
        return 0;
    }
    if (cmd == "get" || cmd == "explain") {
        if (a.size() != 2) { std::fputs(kUsage, stderr); return 2; }
        const inix::Param * p = schema.find(a[1]);
        if (!p) { std::fprintf(stderr, "easyai-config: there is no setting called %s (see: easyai-config list)\n", a[1].c_str()); return 1; }
        if (cmd == "explain") { explain(schema, *p, config.get(a[1])); return 0; }
        if (p->isSecret()) { std::fprintf(stderr, "easyai-config: %s is a secret and is not shown\n", a[1].c_str()); return 1; }
        std::printf("%s\n", config.get(a[1]).c_str());
        return 0;
    }
    if (cmd == "set") {
        if (a.size() < 2) { std::fputs(kUsage, stderr); return 2; }
        inix::Values v;
        for (size_t i = 1; i < a.size(); ++i) {
            const size_t eq = a[i].find('=');
            if (eq == std::string::npos || eq == 0) { std::fprintf(stderr, "easyai-config: expected KEY=VALUE, got %s\n", a[i].c_str()); return 2; }
            v[a[i].substr(0, eq)] = a[i].substr(eq + 1);
        }
        std::vector<inix::Problem> why;
        if (!config.change(v, why)) {
            print_problems(why);
            std::fprintf(stderr, "easyai-config: nothing was changed\n");
            return 1;
        }
        bool restart = false;
        for (const auto & kv : v) { const inix::Param * p = schema.find(kv.first); restart = restart || (p && p->isRestart()); }
        std::printf("saved %s%s\n", path.c_str(), restart ? " — restart the server to apply" : "");
        return 0;
    }
    std::fputs(kUsage, stderr);
    return 2;
}
