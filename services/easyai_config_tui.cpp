// easyai-config — the full-screen configurator (see easyai_config_tui.hpp).
//
// Three panes and nothing hard-coded about easyai.ini:
//
//   sections   every section of the description under its group heading,
//              marked when it holds changes not saved yet or problems
//   settings   the keys of the chosen section under their sub-headings;
//              each row has the control its type calls for
//   about      the explanation of the key under the cursor: what it does,
//              what is allowed, what lower / higher do, every option with
//              its meaning, the default, when it applies, what is wrong
//
// What a key is, what it may hold and what it means all come from the
// inix::Schema built by easyai::settings::schema() for the file's text; the
// repeating parts (model profiles, peer models, MCP users) are found, added
// and removed through easyai::settings. A key added to src/settings.cpp
// shows up here with no change to this file.
//
// Checks: every change is checked by its own Param when it is made, and all
// pending changes together by inix::Config::check, so the rules between
// values run too. Saving goes through inix::Config::change: all or nothing,
// the file's notes and order kept, the previous file kept beside it.
#include "easyai_config_tui.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <dirent.h>
#include <grp.h>
#include <pwd.h>
#include <sys/stat.h>
#include <termios.h>
#include <unistd.h>

#include "easyai/settings.hpp"
#include "graphicx/terminal.h"
#include "graphicx/ui.h"
#include "graphicx/widgets.h"
#include "inix/Config.h"
#include "inix/Document.h"
#include "inix/Json.h"
#include "inix/Schema.h"

namespace easyai_config {

namespace {

namespace ui = gfx::ui;
namespace term = gfx::terminal;
using gfx::Rect;
using gfx::Rgb;
using gfx::Theme;
using gfx::rect;
using term::Event;
using term::EventType;
using term::MouseAction;
using term::MouseButton;

// ---------------------------------------------------------------- sizes ----

const int kMinColumns   = 50;    // under this the screen only says "make it larger"
const int kMinRows      = 12;
const int kWideColumns  = 128;   // from here the explanation stands at the right
const int kValueColumns = 18;    // a value keeps at least this much of its row
const int kFactIndent   = 11;    // where the text of "Default    8192" starts
const int kPopupMargin  = 2;     // cells kept free around a dialog
const int kPageEntries  = 5;     // PgUp / PgDn in a picker
const int kBigStep      = 10;    // PgUp / PgDn while a number is edited
const double kNotice    = 5.0;   // seconds a notice stays
const double kWatchFile = 2.0;   // seconds between looks at the file on disk
const char * const kFoldId = "\x01" "advanced";   // the "Advanced" row of the settings list

// The colours of easy-code's default theme, so both terminal tools look alike.
Theme config_theme() {
    Theme t = gfx::theme("amber");
    t.name       = "easyai";
    t.background = gfx::hex(0x0a0a0a);
    t.panel      = gfx::hex(0x141414);
    t.text       = gfx::hex(0xeeeeee);
    t.dim        = gfx::hex(0x808080);
    t.accent     = gfx::hex(0xfab283);
    t.accentText = gfx::hex(0x0a0a0a);
    t.border     = gfx::hex(0x484848);
    t.focus      = gfx::hex(0x9d7cd8);
    t.good       = gfx::hex(0x7fd88f);
    t.warn       = gfx::hex(0xf5a742);
    t.bad        = gfx::hex(0xe06c75);
    return t;
}

// ----------------------------------------------------------------- text ----

std::string lower(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

int cols(const std::string & s) { return ui::columns(s); }
std::string fit(const std::string & s, int width) { return ui::truncate(s, width); }

// The end of a long text: "…/easyai/easyai.ini".
std::string fit_end(const std::string & s, int width) {
    const int n = cols(s);
    if (n <= width) return s;
    if (width <= 1) return width == 1 ? "…" : "";
    std::size_t pos = 0;
    for (int skip = n - (width - 1); skip > 0 && pos < s.size(); --skip) ui::nextCodePoint(s, pos);
    return "…" + s.substr(pos);
}

// A long label keeps its start and its end, where two alike often differ:
// "Conversation memory p…n (keys)".
std::string fit_mid(const std::string & s, int width) {
    const int n = cols(s);
    if (n <= width) return s;
    if (width < 12) return fit(s, width);
    const int tail = std::min(8, width / 3), head = width - 1 - tail;
    std::size_t a = 0, b = 0;
    for (int i = 0; i < head && a < s.size(); ++i) ui::nextCodePoint(s, a);
    for (int i = 0; i < n - tail && b < s.size(); ++i) ui::nextCodePoint(s, b);
    return s.substr(0, a) + "…" + s.substr(b);
}

// The first `n` columns of `s`, and the rest.
void split_at(const std::string & s, int n, std::string & head, std::string & tail) {
    std::size_t pos = 0;
    for (int i = 0; i < n && pos < s.size(); ++i) ui::nextCodePoint(s, pos);
    head = s.substr(0, pos);
    tail = s.substr(pos);
}

std::string capital(std::string s) {
    if (!s.empty()) s[0] = (char) std::toupper((unsigned char) s[0]);
    return s;
}

std::string plural(std::size_t n, const std::string & one, const std::string & many) {
    return std::to_string(n) + " " + (n == 1 ? one : many);
}

// 8192, -1, 0.05: a number as a person writes it.
std::string num_text(double v) {
    char b[48];
    if (v == std::floor(v) && std::fabs(v) < 1e15) {
        std::snprintf(b, sizeof b, "%.0f", v == 0 ? 0.0 : v);
        return b;
    }
    std::snprintf(b, sizeof b, "%.6f", v);
    std::string s = b;
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s;
}

bool parse_number(const std::string & s, double & v) {
    if (s.empty() || s.find_first_not_of("0123456789+-.eE") != std::string::npos) return false;
    char * end = nullptr;
    v = std::strtod(s.c_str(), &end);
    return end && *end == '\0' && std::isfinite(v);
}

bool is_number(const inix::Param & p) { return (p.type() == inix::Integer || p.type() == inix::Real) && !p.isList(); }
bool is_switch(const inix::Param & p) { return p.type() == inix::Switch && !p.isList(); }
bool is_pick(const inix::Param & p)   { return !p.options().empty() && !p.isList(); }

// ------------------------------------------------- what a Param says ------

// The parts of a Param that have no getter, read once from Param::json().
struct Info {
    std::string group, lower, higher, says, placeholder, path_rule;
    double step = 0, min = 0, max = 0;
    bool ranged = false, advanced = false, strict_step = false, unique = false;
    long min_len = 0, max_len = -1, min_items = 0, max_items = -1;
    std::vector<std::string> when, suggest, forbid;
};

std::vector<std::string> strings_of(const inix::Json & a) {
    std::vector<std::string> v;
    for (std::size_t i = 0; i < a.size(); ++i) v.push_back(a.at(i).asString());
    return v;
}

Info info_of(const inix::Param & p) {
    const inix::Json j = p.json();
    Info i;
    i.group       = j.get("group").asString();
    i.lower       = j.get("lower").asString();
    i.higher      = j.get("higher").asString();
    i.says        = j.get("regex_says").asString();
    i.placeholder = j.get("placeholder").asString();
    i.path_rule   = j.get("path").asString();
    i.step        = j.get("step").asNumber(0);
    i.ranged      = j.has("min") && j.has("max");
    i.min         = j.get("min").asNumber(0);
    i.max         = j.get("max").asNumber(0);
    i.advanced    = j.get("advanced").asBool(false);
    i.strict_step = j.get("strict_step").asBool(false);
    i.unique      = j.get("unique").asBool(false);
    if (j.has("min_length")) i.min_len   = (long) j.get("min_length").asNumber(0);
    if (j.has("max_length")) i.max_len   = (long) j.get("max_length").asNumber(0);
    if (j.has("min_items"))  i.min_items = (long) j.get("min_items").asNumber(0);
    if (j.has("max_items"))  i.max_items = (long) j.get("max_items").asNumber(0);
    i.when    = strings_of(j.get("when"));
    i.suggest = strings_of(j.get("suggest"));
    i.forbid  = strings_of(j.get("forbid"));
    return i;
}

// A value as it is shown: the option's label, the number with its unit.
std::string show(const inix::Param & p, const std::string & v) {
    if (v.empty()) return "";
    if (!p.isList())
        for (const auto & o : p.options()) if (o.value == v) return o.label;
    if (is_number(p) && !p.unit().empty()) return v + " " + p.unit();
    return v;
}

// What an empty value is called: "(from the preset)", "(not set)".
std::string unset_text(const Info & i) { return i.placeholder.empty() ? "(not set)" : "(" + i.placeholder + ")"; }

std::string show_or_unset(const inix::Param & p, const Info & i, const std::string & v) {
    return v.empty() ? unset_text(i) : show(p, v);
}

// May the value be left empty, and does that mean something ("not set")?
bool may_be_unset(const inix::Param & p) { return p.def().empty() && !p.isRequired(); }

const char * type_words(const inix::Param & p, const Info & i) {
    switch (p.type()) {
    case inix::Integer:  return "a whole number";
    case inix::Real:     return "a number";
    case inix::Path:     return i.path_rule == "folder" ? "a folder that exists"
                              : i.path_rule == "file"   ? "a file that exists"
                              : i.path_rule == "parent" ? "a name inside a folder that exists" : "a file or folder name";
    case inix::Color:    return "a color such as #3a7bd5";
    case inix::Host:     return "a host name or IP address";
    case inix::Url:      return "an address such as https://example.org";
    case inix::Email:    return "an e-mail address";
    case inix::Date:     return "a date such as 2026-12-31";
    case inix::Time:     return "a time of day such as 18:30";
    case inix::Duration: return "a length of time such as 90s, 5m or 1h30m";
    case inix::Size:     return "a size such as 512KB, 25MB or 2GB";
    case inix::Secret:   return "text, never shown again";
    default:             return "text";
    }
}

// What a value may be, in words (the same sentence the web editor builds).
std::string allowed_text(const inix::Param & p, const Info & i) {
    std::vector<std::string> out;
    if (!p.options().empty())       out.push_back(p.isList() ? "any of the options listed" : "one of the options listed");
    else if (is_switch(p))          out.push_back("on or off");
    else out.push_back(std::string(p.isList() ? "a list, separated by commas; each entry is " : "") +
                       (i.says.empty() ? type_words(p, i) : i.says));
    if (i.ranged && i.max < 1e300) {
        const std::string unit = p.type() == inix::Duration ? " seconds" : p.type() == inix::Size ? " bytes"
                               : p.unit().empty() ? "" : " " + p.unit();
        out.push_back("from " + num_text(i.min) + " to " + num_text(i.max) + unit);
    }
    if (i.strict_step) out.push_back("in steps of " + num_text(i.step));
    auto count = [&](long lo, long hi, const char * what) {
        if (lo <= 0 && hi < 0) return;
        if (hi < 0)       out.push_back("at least " + std::to_string(lo) + " " + what);
        else if (lo > 0)  out.push_back(std::to_string(lo) + " to " + std::to_string(hi) + " " + what);
        else              out.push_back("up to " + std::to_string(hi) + " " + what);
    };
    count(i.min_len, i.max_len, "characters");
    count(i.min_items, i.max_items, "entries");
    if (i.unique) out.push_back("no entry twice");
    if (!i.forbid.empty()) {
        std::string f;
        for (const auto & s : i.forbid) f += (f.empty() ? "" : ", ") + s;
        out.push_back("not " + f);
    }
    if (may_be_unset(p) && (is_number(p) || is_switch(p) || is_pick(p))) out.push_back("or left empty");
    std::string s;
    for (const auto & part : out) s += (s.empty() ? "" : ", ") + part;
    return capital(s) + ".";
}

// The value one step up or down from `text`, held inside the range.
std::string stepped(const inix::Param & p, const Info & i, const std::string & text, int steps) {
    const double step = i.step > 0 ? i.step : p.type() == inix::Integer ? 1.0 : i.ranged ? (i.max - i.min) / 100.0 : 0.1;
    double v = 0;
    if (parse_number(text, v)) v += steps * step;
    else if (!parse_number(p.def(), v)) v = 0;            // from "not set": start at the default, or 0
    if (i.ranged) v = std::max(i.min, std::min(i.max, v));
    v = p.type() == inix::Integer ? std::floor(v + 0.5) : std::floor(v * 1e6 + 0.5) / 1e6;
    return num_text(v);
}

// ------------------------------------------------------------ the file ----

struct Part { std::string kind, name; };     // "profile" / "peer" / "mcp_user" + its name

const char * kind_words(const std::string & kind) {
    return kind == "profile" ? "model profile" : kind == "peer" ? "peer model" : "MCP user";
}

struct Owner {
    bool known = false;
    uid_t uid = 0;
    gid_t gid = 0;
    mode_t mode = 0600;
};

std::string real_path(const std::string & path) {
    char * r = ::realpath(path.c_str(), nullptr);
    if (!r) return path;
    std::string s = r;
    std::free(r);
    return s;
}

std::string folder_of(const std::string & path) {
    const std::size_t d = path.rfind('/');
    return d == std::string::npos ? "." : d == 0 ? "/" : path.substr(0, d);
}

// Where inix::Config keeps the earlier versions of `path`.
std::string history_dir(const std::string & path) {
    const std::size_t d = path.rfind('/');
    return (d == std::string::npos ? "" : path.substr(0, d + 1)) + "." + (d == std::string::npos ? path : path.substr(d + 1)) + ".history";
}

Owner owner_of(const std::string & path) {
    Owner o;
    struct stat st;
    if (::stat(path.c_str(), &st) == 0) { o.known = true; o.uid = st.st_uid; o.gid = st.st_gid; o.mode = st.st_mode & 0777; }
    return o;
}

// Whether the version being replaced can be kept: the folder for it is
// there and may be written, or can be made. inix::Config saves either way
// and says nothing when it cannot keep one, so the screen must know.
bool history_usable(const std::string & path) {
    const std::string dir = history_dir(path);
    struct stat st;
    if (::stat(dir.c_str(), &st) == 0) return S_ISDIR(st.st_mode) && ::access(dir.c_str(), W_OK | X_OK) == 0;
    const std::string up = folder_of(path);
    return ::access(up.c_str(), W_OK | X_OK) == 0;
}

// One file or folder back to the owner and group `was` names, as far as
// this user may; then, only when the group is the right one, the mode.
void hand_back(const std::string & what, const Owner & was, mode_t mode) {
    struct stat st;
    if (::lstat(what.c_str(), &st) != 0 || S_ISLNK(st.st_mode)) return;
    const bool root = ::geteuid() == 0;
    if (!root && st.st_uid != ::geteuid()) return;                 // not mine to change
    if (st.st_uid != was.uid || st.st_gid != was.gid) {
        if (::chown(what.c_str(), was.uid, was.gid) != 0 && st.st_gid != was.gid && ::chown(what.c_str(), (uid_t) -1, was.gid) != 0) return;
        if (::lstat(what.c_str(), &st) != 0) return;
    }
    if (st.st_gid == was.gid && (st.st_mode & 0777) != mode && ::chmod(what.c_str(), mode) != 0) return;
}

// Saving replaces the file by a new one, which then belongs to whoever
// saved it, and keeps the old one in a folder only the saver can open.
// The installer makes the file root:<service group>, writable by the
// group, so that the server's own page can change it too: give the file
// back its owner and group (root can) or its group (a member can), and
// let the folder of earlier versions be used by exactly who may write the
// file itself — no one gets to read more than the file already shows.
void give_back(const std::string & path, const Owner & was) {
    if (!was.known) return;
    hand_back(real_path(path), was, was.mode);
    const std::string dir = history_dir(path);
    const mode_t shared = was.mode & S_IWGRP ? 0060 : 0;           // the group writes the file: it shares its history
    hand_back(dir, was, 0700 | (shared ? 0070 : 0));
    if (DIR * d = ::opendir(dir.c_str())) {
        while (const dirent * e = ::readdir(d)) {
            const std::string name = e->d_name;
            if (name.size() > 4 && name.compare(name.size() - 4, 4, ".ini") == 0) hand_back(dir + "/" + name, was, 0600 | shared);
        }
        ::closedir(d);
    }
}

std::string user_name(uid_t uid) {
    if (const passwd * pw = ::getpwuid(uid)) return pw->pw_name;
    return "";
}

// The file with its description, its values and the changes not saved yet.
class Model {
public:
    std::string path, text;
    std::unique_ptr<inix::Config> config;
    inix::Values saved, defaults, edits;
    std::map<std::string, std::string> faults;          // key -> what is wrong with the pending changes
    std::vector<std::string> loose;                     // the same, about no single key
    std::vector<inix::Problem> problems;                // what is wrong in the file as it is
    std::map<std::string, std::vector<inix::Problem>> file_faults;
    std::map<std::string, Info> info;
    std::map<std::string, Part> part_of_section, part_of_key;
    std::map<std::string, int> line_of;
    bool writable = true;
    std::string readonly_why, readonly_fix;

    const inix::Schema & schema() const { return config->schema(); }
    const Info & info_for(const std::string & key) const {
        static const Info none;
        const auto i = info.find(key);
        return i == info.end() ? none : i->second;
    }
    static std::string in(const inix::Values & v, const std::string & key) {
        const auto i = v.find(key);
        return i == v.end() ? std::string() : i->second;
    }
    std::string value(const std::string & key) const { return edits.count(key) ? in(edits, key) : in(saved, key); }
    bool edited(const std::string & key) const { return edits.count(key) != 0; }
    bool differs(const std::string & key) const { return value(key) != in(defaults, key); }
    bool blocked() const { return !faults.empty() || !loose.empty(); }
    inix::Values merged() const {
        inix::Values v = saved;
        for (const auto & e : edits) v[e.first] = e.second;
        return v;
    }

    bool load(std::string & err) {
        std::string t;
        if (!inix::readFile(path, t)) { err = "cannot read " + path; return false; }
        std::unique_ptr<inix::Config> c(new inix::Config(easyai::settings::schema(t), path));
        std::vector<inix::Problem> p;
        if (!c->load(p)) { err = "cannot read " + path; return false; }
        config = std::move(c);
        text = config->text(false);
        saved = config->all();
        problems = p;
        edits.clear();
        faults.clear();
        loose.clear();
        index();
        look_at_permissions();
        stamp_ = stamp();
        return true;
    }

    // The file again, with the pending changes that still make sense.
    bool reload_keeping_edits() {
        const inix::Values old = edits;
        std::string err;
        if (!load(err)) return false;
        for (const auto & e : old) {
            const inix::Param * p = schema().find(e.first);
            std::string out, why;
            if (p && p->check(e.second, out, why) && (out != in(saved, e.first) || broken(e.first))) edits[e.first] = out;
        }
        recheck();
        return true;
    }

    bool changed_on_disk() const { return stamp() != stamp_; }

    // The file holds a value for this key that broke its rules, so the default is in use.
    bool broken(const std::string & key) const {
        const auto p = file_faults.find(key);
        if (p == file_faults.end()) return false;
        for (const auto & x : p->second) if (x.level == inix::Problem::Error && x.line > 0) return true;
        return false;
    }

    void set(const std::string & key, const std::string & v) {
        // the same as the file has: no change — unless the file's own text is wrong and this replaces it
        if (v == in(saved, key) && !broken(key)) edits.erase(key);
        else edits[key] = v;
        recheck();
    }

    // All pending changes together, so the rules between values run.
    void recheck() {
        faults.clear();
        loose.clear();
        if (edits.empty()) return;
        for (const auto & pr : config->check(edits)) {
            if (pr.level != inix::Problem::Error) continue;
            if (pr.key.empty()) loose.push_back(pr.message);
            else if (!faults.count(pr.key)) faults[pr.key] = pr.message;
        }
    }

    bool save(std::vector<inix::Problem> & why) {
        const Owner was = owner_of(path);
        if (!config->change(edits, why)) return false;
        give_back(path, was);
        text = config->text(false);
        saved = config->all();
        problems = config->problems();
        edits.clear();
        faults.clear();
        loose.clear();
        index();
        stamp_ = stamp();
        return true;
    }

    // A new text for the whole file (a part added or removed), through a
    // Config built for that text; then everything is read again.
    bool replace_text(const std::string & new_text, std::vector<inix::Problem> & why) {
        const Owner was = owner_of(path);
        inix::Config next(easyai::settings::schema(new_text), path);
        std::vector<inix::Problem> p;
        if (!next.load(p)) { why.push_back(inix::Problem(inix::Problem::Error, 0, "", "The file could not be read: " + path)); return false; }
        if (!next.replaceText(new_text, why)) return false;
        give_back(path, was);
        std::string err;
        return load(err);
    }

    // 0 nothing, 1 a warning, 2 an error; `why` is the sentence.
    int trouble(const std::string & key, std::string & why) const {
        const auto f = faults.find(key);
        if (f != faults.end()) { why = f->second; return 2; }
        if (edited(key)) return 0;                      // the change replaces what was wrong in the file
        const auto p = file_faults.find(key);
        if (p == file_faults.end() || p->second.empty()) return 0;
        const inix::Problem & x = p->second.front();
        why = (x.line ? "line " + std::to_string(x.line) + ": " : "") + x.message;
        return x.level == inix::Problem::Error ? 2 : 1;
    }

    std::size_t edits_in(const std::string & section) const {
        std::size_t n = 0;
        for (const auto & e : edits) n += inix::Document::sectionOf(e.first) == section;
        return n;
    }

    int trouble_in(const std::string & section) const {
        int worst = 0;
        std::string why;
        for (const auto & f : faults) if (inix::Document::sectionOf(f.first) == section) worst = 2;
        for (const auto & f : file_faults)
            if (inix::Document::sectionOf(f.first) == section) worst = std::max(worst, schema().find(f.first) ? trouble(f.first, why) : 1);
        return worst;
    }

private:
    std::string stamp_;

    std::string stamp() const {
        struct stat st;
        if (::stat(path.c_str(), &st) != 0) return "";
        return std::to_string((long long) st.st_mtime) + "/" + std::to_string((long long) st.st_size) + "/" + std::to_string((unsigned long long) st.st_ino);
    }

    void index() {
        const inix::Schema & s = schema();
        defaults = s.defaults();
        info.clear();
        for (const auto & p : s.params()) info[p.key()] = info_of(p);

        file_faults.clear();
        for (const auto & p : problems) if (!p.key.empty()) file_faults[p.key].push_back(p);

        const inix::Document doc = inix::Document::parse(text);
        line_of.clear();
        for (const auto & e : doc.entries()) line_of[e.key] = e.line;

        // Which section or key belongs to which repeating part: asked of
        // easyai::settings, so no section name is written here.
        const easyai::settings::Found found = easyai::settings::scan(text);
        part_of_section.clear();
        part_of_key.clear();
        for (const auto & n : found.profiles) part_of_section[easyai::settings::section_of("profile", n)] = Part{"profile", n};
        for (const auto & n : found.peers)    part_of_section[easyai::settings::section_of("peer", n)]    = Part{"peer", n};
        for (const auto & u : found.mcp_users) {
            std::string without = text, err;
            if (!easyai::settings::remove(without, "mcp_user", u, err)) continue;
            const inix::Document less = inix::Document::parse(without);
            for (const auto & e : doc.entries()) if (!less.has(e.key)) part_of_key[e.key] = Part{"mcp_user", u};
        }
    }

    void look_at_permissions() {
        writable = true;
        readonly_why.clear();
        readonly_fix.clear();
        const std::string real = real_path(path), dir = folder_of(real);
        const std::string me = user_name(::geteuid());
        const std::string as = me.empty() ? "this user" : me;
        struct stat st;
        const bool have = ::stat(real.c_str(), &st) == 0;
        const bool mine = have && st.st_uid == ::geteuid();

        // Who is meant to write it: its owner, or — as the installer sets it up, root:<group>
        // and writable by the group — the service user named like that group.
        std::string who;
        if (have && st.st_uid != 0) who = user_name(st.st_uid);
        else if (have && (st.st_mode & S_IWGRP)) {
            const group * g = ::getgrgid(st.st_gid);
            if (g && ::getpwnam(g->gr_name)) who = g->gr_name;
        }
        const std::string with = path == "/etc/easyai/easyai.ini" ? "" : " --config " + path;

        if (::access(real.c_str(), W_OK) != 0)
            readonly_why = path + " cannot be written by " + as + ".";
        else if (::access(dir.c_str(), W_OK | X_OK) != 0)
            readonly_why = "Saving puts a new file in " + dir + ", and " + as + " may not write there.";
        if (!readonly_why.empty()) {
            writable = false;
            if (mine) readonly_fix = "chmod u+w " + path;
            else if (who.empty()) readonly_fix = (have && st.st_uid == 0 && !(st.st_mode & S_IWGRP) ? "sudo easyai-config" : "sudo -u easyai easyai-config") + with;
            else readonly_fix = "sudo -u " + who + " easyai-config" + with;
        }
    }
};

// ---------------------------------------------------- lines of text ------

enum class Ink { Text, Dim, Accent, Good, Warn, Bad };

Rgb ink_of(const Theme & t, Ink i) {
    switch (i) {
    case Ink::Dim:    return t.dim;
    case Ink::Accent: return t.accent;
    case Ink::Good:   return t.good;
    case Ink::Warn:   return t.warn;
    case Ink::Bad:    return t.bad;
    default:          return t.text;
    }
}

struct Line {
    std::string head, text;     // head at the left edge, text at `indent`
    int indent = 0;
    Ink head_ink = Ink::Dim, ink = Ink::Text;
    int bold = 0;               // leading columns of the text drawn bold
    bool strong = false;        // the whole text bold
};

// Text wrapped to a width, built line by line.
struct Lines {
    int width;
    std::vector<Line> v;
    explicit Lines(int w) : width(std::max(8, w)) {}

    void blank() { if (!v.empty() && (!v.back().text.empty() || !v.back().head.empty())) v.emplace_back(); }

    void add(const std::string & head, const std::string & text, int indent, Ink ink = Ink::Text, Ink head_ink = Ink::Dim,
             int bold = 0, bool strong = false) {
        if (cols(head) >= indent && indent > 0) {       // the head does not fit before the text: its own line
            Line h;
            h.head = head;
            h.head_ink = head_ink;
            v.push_back(h);
            add("", text, std::min(indent, 2), ink, head_ink, bold, strong);
            return;
        }
        std::vector<std::string> parts = ui::wrap(text, std::max(4, width - indent));
        if (parts.empty()) parts.push_back("");
        int left = bold;
        for (std::size_t i = 0; i < parts.size(); ++i) {
            Line l;
            l.head = i == 0 ? head : "";
            l.text = parts[i];
            l.indent = indent;
            l.ink = ink;
            l.head_ink = head_ink;
            l.strong = strong;
            l.bold = std::max(0, std::min(left, cols(parts[i])));
            left -= l.bold + 1;
            v.push_back(l);
        }
    }
    void para(const std::string & text, Ink ink = Ink::Text, bool strong = false) { add("", text, 0, ink, Ink::Dim, 0, strong); }
    void fact(const std::string & head, const std::string & text, Ink ink = Ink::Text, Ink head_ink = Ink::Dim) {
        add(head, text, kFactIndent, ink, head_ink);
    }
};

// Draws lines[top...] into `a`. With `on` set, every colour is that one (a highlighted row).
void draw_lines(ui::Painter & p, const Rect & a, const std::vector<Line> & v, int top, const Theme & t) {
    for (int r = 0; r < a.height; ++r) {
        const std::size_t i = (std::size_t) (top + r);
        if (top + r < 0 || i >= v.size()) break;
        const Line & l = v[i];
        const int y = a.y + r;
        if (!l.head.empty()) p.text(a.x, y, fit(l.head, a.width), ink_of(t, l.head_ink));
        const int x = a.x + l.indent, w = a.width - l.indent;
        if (w <= 0) continue;
        const std::string text = fit(l.text, w);
        const Rgb c = ink_of(t, l.ink);
        if (l.bold > 0 && !l.strong) {
            std::string head, tail;
            split_at(text, l.bold, head, tail);
            const int nx = p.text(x, y, head, c, ui::Bold);
            p.text(nx, y, tail, c);
        } else {
            p.text(x, y, text, c, l.strong ? ui::Bold : ui::Plain);
        }
    }
}

// A rounded frame with a title; returns what is inside it.
Rect draw_frame(ui::Painter & p, const Theme & t, bool focused, const std::string & title, Rgb line,
                const std::string & note = std::string()) {
    p.fill(t.panel);
    p.box(p.bounds(), line, ui::Border::Rounded);
    if (!title.empty() && p.width() > 6) {
        const int x = p.text(2, 0, " " + fit(title, p.width() - 6) + " ", focused ? t.focus : t.text, ui::Bold);
        const int room = p.width() - 3 - x;
        if (!note.empty() && room >= 8) p.text(x, 0, fit(note, room - 1) + " ", t.dim);     // dim words after the title
    }
    return rect(1, 1, std::max(0, p.width() - 2), std::max(0, p.height() - 2));
}

// Words on the bottom line of a frame, at the right.
void draw_foot(ui::Painter & p, const Theme & t, const std::string & words) {
    const int w = cols(words) + 2;
    if (words.empty() || p.width() < w + 4 || p.height() < 2) return;
    p.text(p.width() - w - 2, p.height() - 1, " " + words + " ", t.dim);
}

struct Spot { Rect r; int id; };

int spot_at(const std::vector<Spot> & spots, int x, int y) {
    for (const auto & s : spots) if (s.r.contains(x, y)) return s.id;
    return -1;
}

// "[ Save ]  [ Keep editing ]" centred on row y; remembers where each one is.
void draw_buttons(ui::Painter & p, const Theme & t, int y, const std::vector<std::string> & labels, int selected, std::vector<Spot> & spots) {
    spots.clear();
    int total = 0;
    for (const auto & l : labels) total += cols(l) + 4;
    total += 2 * std::max(0, (int) labels.size() - 1);
    int x = std::max(1, (p.width() - total) / 2);
    for (std::size_t i = 0; i < labels.size(); ++i) {
        const std::string b = "[ " + labels[i] + " ]";
        const bool on = (int) i == selected;
        p.text(x, y, b, on ? t.accentText : t.text, on ? t.accent : gfx::lerp(t.panel, t.text, 0.12), on ? ui::Bold : ui::Plain);
        spots.push_back(Spot{rect(x, y, cols(b), 1), (int) i});
        x += cols(b) + 2;
    }
}

Rect popup_rect(const Rect & screen, int width, int height) {
    const int w = std::max(1, std::min(width, screen.width - (screen.width > 2 * kPopupMargin + 20 ? 2 * kPopupMargin : 0)));
    const int h = std::max(1, std::min(height, screen.height - (screen.height > 12 ? 2 : 0)));
    return ui::centered(screen, w, h);
}

bool is_click(const Event & e) { return e.type == EventType::Mouse && e.action == MouseAction::Press && e.button == MouseButton::Left; }
bool is_wheel(const Event & e) { return e.type == EventType::Mouse && (e.button == MouseButton::WheelUp || e.button == MouseButton::WheelDown); }

// --------------------------------------------------------------- panes ----

// A widget whose drawing and events are the configurator's own functions.
class Pane : public ui::Widget {
public:
    bool can_focus = false;
    std::function<void(ui::Painter &, const Theme &, bool)> on_draw;
    std::function<bool(const Event &)> on_event;
    bool focusable() const override { return can_focus && enabled; }
    void draw(ui::Painter & p, const Theme & t, bool focused) override { if (on_draw) on_draw(p, t, focused); }
    bool handle(const Event & e) override { return on_event ? on_event(e) : false; }
};

// ------------------------------------------------------------- dialogs ----

// A dialog of wrapped text with buttons under it: messages, questions, the
// review before saving, the help. Scrolls when the text is taller than the screen.
class TextPopup : public ui::Widget {
public:
    std::string title;
    std::function<void(Lines &)> build;       // the text, for the width it gets
    std::vector<std::string> buttons;
    int selected = 0;
    int wanted_width = 66;
    Ink line = Ink::Accent;
    std::function<void(int)> on_close;        // the button, or -1 for Esc
    bool opened = false;

    void open(ui::App & app) {
        top_ = 0;
        opened = true;
        place(app.screen());
        app.openPopup(*this, true);
    }
    void close(int result) {
        opened = false;
        const std::function<void(int)> f = on_close;
        if (app()) app()->closePopup(*this);
        if (f) f(result);
    }
    void place(const Rect & screen) {
        const Rect widest = popup_rect(screen, wanted_width, screen.height);
        Lines l(widest.width - 4);
        if (build) build(l);
        lines_ = l.v;
        bounds = popup_rect(screen, wanted_width, (int) lines_.size() + 4);
    }
    bool focusable() const override { return true; }

    void draw(ui::Painter & p, const Theme & t, bool) override {
        const Rect in = draw_frame(p, t, true, title, ink_of(t, line));
        const int rows = std::max(0, in.height - 2);
        top_ = std::max(0, std::min(top_, (int) lines_.size() - rows));
        draw_lines(p, rect(in.x + 1, in.y, in.width - 2, rows), lines_, top_, t);
        draw_buttons(p, t, in.y + in.height - 1, buttons, selected, spots_);
        if ((int) lines_.size() > rows)
            draw_foot(p, t, top_ + rows < (int) lines_.size() ? "↑↓ scroll · more below" : "↑↓ scroll · the end");
    }

    bool handle(const Event & e) override {
        const int rows = std::max(1, bounds.height - 4);
        if (e.type == EventType::Mouse) {
            if (is_wheel(e)) top_ += e.button == MouseButton::WheelUp ? -3 : 3;
            else if (is_click(e)) {
                const int b = spot_at(spots_, e.x, e.y);
                if (b >= 0) close(b);
            }
            return true;
        }
        if (e.type != EventType::Key) return false;
        const int n = (int) buttons.size();
        if (e.isKey(term::KeyEscape)) close(-1);
        else if (e.isKey(term::KeyEnter) || e.isChar(' ')) close(selected);
        else if (n == 1 && (e.isChar('q') || e.isChar('?') || e.isKey(term::KeyF1))) close(-1);
        else if (e.isKey(term::KeyLeft) || e.isKey(term::KeyBackTab)) selected = n ? (selected + n - 1) % n : 0;
        else if (e.isKey(term::KeyRight) || e.isKey(term::KeyTab)) selected = n ? (selected + 1) % n : 0;
        else if (e.isKey(term::KeyUp) || e.isChar('k')) --top_;
        else if (e.isKey(term::KeyDown) || e.isChar('j')) ++top_;
        else if (e.isKey(term::KeyPageUp)) top_ -= rows;
        else if (e.isKey(term::KeyPageDown)) top_ += rows;
        else if (e.isKey(term::KeyHome)) top_ = 0;
        else if (e.isKey(term::KeyEnd)) top_ = (int) lines_.size();
        return true;                              // modal: nothing passes through
    }

private:
    std::vector<Line> lines_;
    std::vector<Spot> spots_;
    int top_ = 0;
};

// A list to choose one entry from; each entry says what it means.
class PickerPopup : public ui::Widget {
public:
    struct Entry { std::string value, label, help, tag; };
    std::string title, note;                  // note: one dim line above the list
    std::vector<Entry> entries;
    int selected = 0;
    std::string current;                      // the value in use, marked ●
    bool mark_current = true;
    std::function<void(int)> on_pick;
    bool opened = false;

    void open(ui::App & app) {
        opened = true;
        top_ = 0;
        selected = std::max(0, std::min(selected, (int) entries.size() - 1));
        place(app.screen());
        app.openPopup(*this, true);
    }
    void close() {
        opened = false;
        if (app()) app()->closePopup(*this);
    }
    void place(const Rect & screen) {
        const Rect widest = popup_rect(screen, 78, screen.height);
        build(widest.width - 4);
        int widest_row = cols(title) + 4;
        for (const auto & r : rows_) widest_row = std::max(widest_row, cols(r.text) + (r.first ? 2 : 4));
        const int width = std::max(44, std::min(widest.width, widest_row + 6));
        bounds = popup_rect(screen, width, (int) rows_.size() + 2 + (note.empty() ? 0 : 1));
    }
    bool focusable() const override { return true; }

    void draw(ui::Painter & p, const Theme & t, bool) override {
        const Rect in = draw_frame(p, t, true, title, t.accent);
        int y = in.y;
        if (!note.empty()) { p.text(in.x + 1, y, fit(note, in.width - 2), t.dim); ++y; }
        list_y_ = y;
        list_h_ = std::max(0, in.y + in.height - y);
        keep_visible();
        for (int r = 0; r < list_h_; ++r) {
            const int i = top_ + r;
            if (i >= (int) rows_.size()) break;
            const Row & row = rows_[(std::size_t) i];
            const Entry & e = entries[(std::size_t) row.entry];
            const bool on = row.entry == selected;
            if (on) p.fill(rect(in.x, y + r, in.width, 1), t.focus);
            if (row.first) {
                const bool cur = mark_current && e.value == current;
                int x = in.x + 1;
                if (mark_current) x = p.text(x, y + r, cur ? "● " : "○ ", on ? t.accentText : cur ? t.good : t.dim);
                x = p.text(x, y + r, fit(e.label, in.width - 4), on ? t.accentText : t.text, ui::Bold);
                if (!e.tag.empty() && x + cols(e.tag) + 2 < in.x + in.width) p.text(x + 2, y + r, e.tag, on ? t.accentText : t.dim);
            } else {
                p.text(in.x + (mark_current ? 5 : 3), y + r, fit(row.text, in.width - 6), on ? t.accentText : t.dim);
            }
        }
        draw_foot(p, t, top_ + list_h_ < (int) rows_.size() || top_ > 0 ? "↑↓ more · Enter choose · Esc cancel" : "Enter choose · Esc cancel");
    }

    bool handle(const Event & e) override {
        const int n = (int) entries.size();
        if (e.type == EventType::Mouse) {
            if (is_wheel(e)) move(e.button == MouseButton::WheelUp ? -1 : 1);
            else if (is_click(e)) {
                const int i = top_ + (e.y - list_y_);
                if (e.y >= list_y_ && e.y < list_y_ + list_h_ && i >= 0 && i < (int) rows_.size()) {
                    selected = rows_[(std::size_t) i].entry;
                    pick();
                }
            }
            return true;
        }
        if (e.type != EventType::Key) return false;
        if (e.isKey(term::KeyEscape)) close();
        else if (e.isKey(term::KeyEnter) || e.isChar(' ')) pick();
        else if (e.isKey(term::KeyUp) || e.isChar('k')) move(-1);
        else if (e.isKey(term::KeyDown) || e.isChar('j') || e.isKey(term::KeyTab)) move(1);
        else if (e.isKey(term::KeyPageUp)) move(-kPageEntries);
        else if (e.isKey(term::KeyPageDown)) move(kPageEntries);
        else if (e.isKey(term::KeyHome)) selected = 0;
        else if (e.isKey(term::KeyEnd)) selected = std::max(0, n - 1);
        else if (!e.ctrl && !e.alt && e.key > 32 && e.key < 127) {          // a letter: the next entry starting with it
            const char c = (char) std::tolower(e.key);
            for (int k = 1; k <= n; ++k) {
                const Entry & x = entries[(std::size_t) ((selected + k) % n)];
                if (!x.label.empty() && std::tolower((unsigned char) x.label[0]) == c) { selected = (selected + k) % n; break; }
            }
        }
        return true;
    }

private:
    struct Row { int entry; std::string text; bool first; };
    std::vector<Row> rows_;
    int top_ = 0, list_y_ = 1, list_h_ = 0;

    void build(int width) {
        rows_.clear();
        for (std::size_t i = 0; i < entries.size(); ++i) {
            rows_.push_back(Row{(int) i, entries[i].label + (entries[i].tag.empty() ? "" : "  " + entries[i].tag), true});
            if (entries[i].help.empty()) continue;
            for (const auto & part : ui::wrap(entries[i].help, std::max(10, width - 6))) rows_.push_back(Row{(int) i, part, false});
        }
    }
    void move(int by) {
        const int n = (int) entries.size();
        if (n) selected = std::max(0, std::min(n - 1, selected + by));
    }
    void keep_visible() {
        int first = -1, last = -1;
        for (int i = 0; i < (int) rows_.size(); ++i)
            if (rows_[(std::size_t) i].entry == selected) { if (first < 0) first = i; last = i; }
        if (first < 0) return;
        if (last >= top_ + list_h_) top_ = last - list_h_ + 1;
        if (first < top_) top_ = first;
        top_ = std::max(0, std::min(top_, std::max(0, (int) rows_.size() - list_h_)));
    }
    void pick() {
        if (selected < 0 || selected >= (int) entries.size()) return;
        const std::function<void(int)> f = on_pick;
        const int i = selected;
        close();
        if (f) f(i);
    }
};

// One line of text to type, checked while typing: text, paths, hosts,
// lists, secrets (masked) and the names of new parts.
class EditPopup : public ui::Widget {
public:
    std::string title, allowed, remove_label;
    std::function<void(Lines &)> about;                              // the words above the field
    std::vector<std::string> suggest;
    bool secret = false;
    ui::TextInput input;
    std::function<std::string(const std::string &)> validate;        // "" when fine
    std::function<void(const std::string &)> on_ok;
    std::function<void()> on_remove;                                 // set: a "remove" button is shown
    std::string error;
    bool opened = false;

    EditPopup() {
        input.onChange = [this](const std::string & s) { error = validate ? validate(s) : std::string(); };
    }
    void open(ui::App & app) {
        opened = true;
        error.clear();
        next_ = 0;
        input.masked = secret;
        app.adopt(input);
        place(app.screen());
        app.openPopup(*this, true);
    }
    void close() {
        opened = false;
        if (app()) app()->closePopup(*this);
    }
    void place(const Rect & screen) {
        const Rect widest = popup_rect(screen, 74, screen.height);
        Lines l(widest.width - 4);
        if (about) about(l);
        about_ = l.v;
        bounds = popup_rect(screen, 74, (int) about_.size() + 8 + (suggest.empty() ? 0 : 2));
    }
    bool focusable() const override { return true; }

    void draw(ui::Painter & p, const Theme & t, bool) override {
        const Rect in = draw_frame(p, t, true, title, error.empty() ? t.accent : t.bad);
        const int x = in.x + 1, w = in.width - 2;
        // from the bottom up, so the field and the buttons stay when the dialog is cut short
        const int buttons_y = in.y + in.height - 1;
        const int suggest_y = suggest.empty() ? -1 : buttons_y - 2;
        const int says_y = (suggest.empty() ? buttons_y : suggest_y) - 3;
        field_y_ = says_y - 1;
        draw_lines(p, rect(x, in.y, w, std::max(0, field_y_ - 1 - in.y)), about_, 0, t);

        field_x_ = x;
        ui::Painter field = p.sub(rect(x, field_y_, w, 1));
        input.draw(field, t, true);

        const std::vector<std::string> says = ui::wrap(error.empty() ? allowed : error, w);
        for (std::size_t i = 0; i < says.size() && i < 2; ++i)
            p.text(x, says_y + (int) i, i == 1 && says.size() > 2 ? fit(says[i] + " …", w) : says[i], error.empty() ? t.dim : t.bad);

        suggest_spots_.clear();
        if (suggest_y >= 0) {
            int sx = p.text(x, suggest_y, "Tab offers: ", t.dim);
            for (std::size_t i = 0; i < suggest.size(); ++i) {
                if (sx + cols(suggest[i]) > x + w) break;
                p.text(sx, suggest_y, suggest[i], t.accent);
                suggest_spots_.push_back(Spot{rect(sx, suggest_y, cols(suggest[i]), 1), (int) i});
                sx += cols(suggest[i]) + 3;
            }
        }
        std::vector<std::string> labels;
        labels.push_back("OK");
        if (on_remove) labels.push_back(remove_label.empty() ? "Remove" : remove_label);
        labels.push_back("Cancel");
        draw_buttons(p, t, buttons_y, labels, 0, button_spots_);
        std::string foot = "Enter OK · Esc cancel";
        if (secret) foot += std::string(" · Ctrl+T ") + (input.masked ? "show" : "hide");
        if (on_remove) foot += " · Ctrl+R remove";
        draw_foot(p, t, foot);
    }

    bool handle(const Event & e) override {
        if (e.type == EventType::Mouse) {
            if (!is_click(e)) return true;
            const int b = spot_at(button_spots_, e.x, e.y);
            const int s = spot_at(suggest_spots_, e.x, e.y);
            if (b == 0) accept();
            else if (b == 1 && on_remove) remove();
            else if (b >= 1) close();
            else if (s >= 0) take(suggest[(std::size_t) s]);
            else if (e.y == field_y_) {
                Event local = e;
                local.x -= field_x_;
                local.y = 0;
                input.handle(local);
            }
            return true;
        }
        if (e.type != EventType::Key) return false;
        if (e.isKey(term::KeyEscape)) close();
        else if (e.isKey(term::KeyEnter)) accept();
        else if (e.ctrl && e.key == 't' && secret) input.masked = !input.masked;
        else if (e.ctrl && e.key == 'r' && on_remove) remove();
        else if (e.isKey(term::KeyTab) && !suggest.empty()) { take(suggest[next_ % suggest.size()]); ++next_; }
        else input.handle(e);
        return true;
    }

private:
    std::vector<Line> about_;
    std::vector<Spot> button_spots_, suggest_spots_;
    std::size_t next_ = 0;
    int field_x_ = 0, field_y_ = 0;

    void take(const std::string & s) {
        input.setText(s);
        error = validate ? validate(s) : std::string();
    }
    void accept() {
        error = validate ? validate(input.text) : std::string();
        if (!error.empty()) return;                       // refused: the dialog stays, the reason is shown
        const std::function<void(const std::string &)> f = on_ok;
        const std::string s = input.text;
        close();
        if (f) f(s);
    }
    void remove() {
        const std::function<void()> f = on_remove;
        close();
        if (f) f();
    }
};

struct SecRow { bool head; std::string id, text; };
struct KeyRow {
    enum Kind { Head, Key, Fault, Fold, Empty };
    Kind kind;
    std::string key, text;
    bool bad;
};
struct Hint { std::string keys, label, action; };

}  // namespace

// ------------------------------------------------------ the configurator ----

struct Tui::Impl {
    ui::App & app;
    Model m;
    std::string error;
    bool ready = false;

    Pane header, sections, keys, explain, footer;
    ui::TextInput number_, search_;
    TextPopup dialog;
    PickerPopup picker;
    EditPopup editor;
    int timer_ = -1;
    bool small_ = false;

    // sections
    std::vector<SecRow> srows;
    std::string section;                     // the id of the one shown
    int sec_top = 0, sec_rows = 1;

    // settings
    std::vector<KeyRow> krows;
    std::string sel;                         // the key (or kFoldId) under the cursor
    int ksel = -1, key_top = 0, key_rows = 1, key_list_y = 1, label_w = 20;
    std::set<std::string> open_advanced;     // sections whose advanced keys are shown
    bool searching = false, typing = false;
    std::string query;
    std::string edit_key, edit_error;        // a number being edited in its row

    // explanation
    bool about_section = true;
    std::string about_what;
    int about_top = 0, about_rows = 1, about_total = 0;

    std::vector<std::pair<Rect, std::string>> hint_spots;

    Impl(ui::App & a, const std::string & path) : app(a) {
        m.path = path;
        ready = m.load(error);
        if (!ready) return;

        app.setTheme(config_theme());
        header.on_draw  = [this](ui::Painter & p, const Theme & t, bool) { draw_header(p, t); };
        footer.on_draw  = [this](ui::Painter & p, const Theme & t, bool) { draw_footer(p, t); };
        footer.on_event = [this](const Event & e) { return footer_event(e); };
        sections.can_focus = keys.can_focus = explain.can_focus = true;
        sections.on_draw  = [this](ui::Painter & p, const Theme & t, bool f) { draw_sections(p, t, f); };
        sections.on_event = [this](const Event & e) { return sections_event(e); };
        keys.on_draw      = [this](ui::Painter & p, const Theme & t, bool f) { draw_keys(p, t, f); };
        keys.on_event     = [this](const Event & e) { return keys_event(e); };
        explain.on_draw   = [this](ui::Painter & p, const Theme & t, bool f) { draw_explain(p, t, f); };
        explain.on_event  = [this](const Event & e) { return explain_event(e); };
        search_.placeholder = "label, key or words of the explanation";
        search_.onChange = [this](const std::string & s) { query = s; rebuild(); first_key(); };

        app.add(header);
        app.add(sections);
        app.add(keys);
        app.add(explain);
        app.add(footer);
        app.adopt(number_);
        app.adopt(search_);
        app.onLayout = [this](const Rect & s) { layout(s); };
        app.focus(sections);
        timer_ = app.every(kWatchFile, [this] { watch_file(); });

        if (!m.schema().sections().empty()) section = m.schema().sections().front().id;
        rebuild();
        first_key();
        greet();
    }

    ~Impl() {
        if (!ready) return;
        app.onLayout = nullptr;
        if (timer_ >= 0) app.cancelTimer(timer_);
    }

    // ------------------------------------------------------------ layout ----

    void layout(const Rect & s) {
        const int w = s.width, h = s.height;
        const Rect none = rect(0, 0, 0, 0);
        small_ = w < kMinColumns || h < kMinRows;
        if (small_) {
            header.bounds = s;
            sections.bounds = keys.bounds = explain.bounds = footer.bounds = none;
        } else {
            header.bounds = rect(0, 0, w, 1);
            footer.bounds = rect(0, h - 1, w, 1);
            const int body = h - 2;
            int longest = 0;
            for (const auto & r : srows) longest = std::max(longest, cols(r.text));
            const int left = std::max(20, std::min(longest + 7, std::max(24, w * 22 / 100)));
            sections.bounds = rect(0, 1, left, body);
            if (w >= kWideColumns) {
                const int right = std::max(40, std::min(60, w * 32 / 100));
                keys.bounds = rect(left, 1, w - left - right, body);
                explain.bounds = rect(w - right, 1, right, body);
            } else {
                const int below = std::max(8, std::min(16, body * 46 / 100));
                keys.bounds = rect(left, 1, w - left, body - below);
                explain.bounds = rect(left, 1 + body - below, w - left, below);
            }
        }
        if (dialog.opened) dialog.place(s);
        if (picker.opened) picker.place(s);
        if (editor.opened) editor.place(s);
    }

    // ------------------------------------------------------- the two lists ----

    const inix::SectionInfo * section_info(const std::string & id) const {
        for (const auto & s : m.schema().sections()) if (s.id == id) return &s;
        return nullptr;
    }

    bool matches(const inix::Param & p, const std::vector<std::string> & words) const {
        const std::string sec = inix::Document::sectionOf(p.key()), name = inix::Document::nameOf(p.key());
        const inix::SectionInfo * s = section_info(sec);
        const std::string hay = lower(p.label() + "\n" + p.key() + "\n[" + sec + "] " + name + "\n" + p.help() + "\n" + (s ? s->title : ""));
        for (const auto & w : words) if (hay.find(w) == std::string::npos) return false;
        return true;
    }

    void rebuild() {
        const inix::Schema & s = m.schema();
        if (!section_info(section) && !s.sections().empty()) section = s.sections().front().id;

        // the sections, under the headings of their groups, each group where it first appears
        srows.clear();
        std::vector<std::string> groups;
        for (const auto & sec : s.sections())
            if (std::find(groups.begin(), groups.end(), sec.group) == groups.end()) groups.push_back(sec.group);
        for (const auto & g : groups) {
            if (!g.empty()) srows.push_back(SecRow{true, "", g});
            for (const auto & sec : s.sections())
                if (sec.group == g) srows.push_back(SecRow{false, sec.id, sec.title.empty() ? sec.id : sec.title});
        }

        // the settings: of the section, or of the search over all of them
        krows.clear();
        const inix::Values now = m.merged();
        auto add_key = [&](const inix::Param & p) {
            krows.push_back(KeyRow{KeyRow::Key, p.key(), "", false});
            std::string why;
            if (p.key() == edit_key && !edit_error.empty()) krows.push_back(KeyRow{KeyRow::Fault, p.key(), edit_error, true});
            else if (const int level = m.trouble(p.key(), why)) krows.push_back(KeyRow{KeyRow::Fault, p.key(), why, level == 2});
        };
        if (searching && !query.empty()) {
            std::vector<std::string> words;
            std::string word;
            for (char c : lower(query) + " ") {
                if (c != ' ') { word += c; continue; }
                if (!word.empty()) words.push_back(word);
                word.clear();
            }
            for (const auto & sec : s.sections()) {
                bool any = false;
                for (const auto & p : s.params()) {
                    if (inix::Document::sectionOf(p.key()) != sec.id || !s.active(p, now) || !matches(p, words)) continue;
                    if (!any) krows.push_back(KeyRow{KeyRow::Head, "", sec.title.empty() ? sec.id : sec.title, false});
                    any = true;
                    add_key(p);
                }
            }
            if (krows.empty()) krows.push_back(KeyRow{KeyRow::Empty, "", "Nothing matches. Esc clears the search.", false});
        } else if (!searching) {
            std::vector<const inix::Param *> plain, more;
            for (const auto & p : s.params()) {
                if (inix::Document::sectionOf(p.key()) != section || !s.active(p, now)) continue;
                (m.info_for(p.key()).advanced ? more : plain).push_back(&p);
            }
            auto add_grouped = [&](const std::vector<const inix::Param *> & list, const std::string & before) {
                std::vector<std::string> order;
                for (const auto * p : list) {
                    const std::string & g = m.info_for(p->key()).group;
                    if (std::find(order.begin(), order.end(), g) == order.end()) order.push_back(g);
                }
                for (const auto & g : order) {
                    const std::string title = before + (g.empty() ? (order.size() > 1 || !before.empty() ? "General" : "") : g);
                    if (!title.empty()) krows.push_back(KeyRow{KeyRow::Head, "", title, false});
                    for (const auto * p : list) if (m.info_for(p->key()).group == g) add_key(*p);
                }
            };
            add_grouped(plain, "");
            if (!more.empty()) {
                bool open = open_advanced.count(section) != 0;
                std::string why;
                for (const auto * p : more) open = open || m.edited(p->key()) || m.trouble(p->key(), why) != 0;   // never hide a change or a problem
                krows.push_back(KeyRow{KeyRow::Fold, kFoldId, std::string(open ? "▾" : "▸") + " Advanced: " + plural(more.size(), "more setting", "more settings") +
                                                               (open ? "" : " (Enter shows them)"), open});
                if (open) add_grouped(more, "Advanced · ");
            }
            if (krows.empty()) krows.push_back(KeyRow{KeyRow::Empty, "", "This section has no settings.", false});
        } else {
            krows.push_back(KeyRow{KeyRow::Empty, "", "Type what you are looking for.", false});
        }

        label_w = 12;
        for (const auto & r : krows)
            if (r.kind == KeyRow::Key) if (const inix::Param * p = s.find(r.key)) label_w = std::max(label_w, cols(p->label()));

        // the cursor stays on its key when that is still there
        ksel = -1;
        for (int i = 0; i < (int) krows.size(); ++i)
            if (selectable(i) && krows[(std::size_t) i].key == sel) { ksel = i; break; }
        if (ksel < 0) first_key();
        app.relayout();
    }

    bool selectable(int i) const {
        if (i < 0 || i >= (int) krows.size()) return false;
        return krows[(std::size_t) i].kind == KeyRow::Key || krows[(std::size_t) i].kind == KeyRow::Fold;
    }

    void first_key() {
        ksel = -1;
        sel.clear();
        key_top = 0;
        for (int i = 0; i < (int) krows.size(); ++i)
            if (selectable(i)) { ksel = i; sel = krows[(std::size_t) i].key; break; }
    }

    void move_key(int by) {
        if (krows.empty()) return;
        int i = ksel, left = std::abs(by);
        const int dir = by < 0 ? -1 : 1;
        while (left > 0) {
            int n = i + dir;
            while (n >= 0 && n < (int) krows.size() && !selectable(n)) n += dir;
            if (n < 0 || n >= (int) krows.size()) break;
            i = n;
            --left;
        }
        if (by < 0 && i == ksel) key_top = 0;            // at the first key: show the heading above it too
        if (selectable(i)) { ksel = i; sel = krows[(std::size_t) i].key; }
    }

    void go_to_key(const std::string & key) {
        const std::string sec = inix::Document::sectionOf(key);
        if (searching) clear_search();
        if (section_info(sec)) section = sec;
        if (m.info_for(key).advanced) open_advanced.insert(section);
        sel = key;
        rebuild();
        app.focus(keys);
    }

    int section_index() const {
        for (int i = 0; i < (int) srows.size(); ++i) if (!srows[(std::size_t) i].head && srows[(std::size_t) i].id == section) return i;
        return -1;
    }

    void move_section(int by) {
        int i = section_index(), left = std::abs(by);
        const int dir = by < 0 ? -1 : 1;
        while (left > 0) {
            int n = i + dir;
            while (n >= 0 && n < (int) srows.size() && srows[(std::size_t) n].head) n += dir;
            if (n < 0 || n >= (int) srows.size()) break;
            i = n;
            --left;
        }
        if (by < 0 && i == section_index()) sec_top = 0;
        if (i >= 0 && i < (int) srows.size()) show_section(srows[(std::size_t) i].id);
    }

    void show_section(const std::string & id) {
        if (searching) { searching = typing = false; query.clear(); }
        if (id == section && !krows.empty() && ksel >= 0) { rebuild(); return; }
        section = id;
        sel.clear();
        rebuild();
        first_key();
    }

    const inix::Param * current() const { return ksel >= 0 && krows[(std::size_t) ksel].kind == KeyRow::Key ? m.schema().find(sel) : nullptr; }

    // --------------------------------------------------------- changing ----

    void say(const std::string & text, ui::Tone tone = ui::Tone::Normal) { app.notify(text, kNotice, tone); }

    // Why this key cannot be changed here, or "".
    std::string locked(const inix::Param & p) const {
        if (!m.writable) return "Read-only: " + m.readonly_why + " Try: " + m.readonly_fix;
        if (p.isReadOnly()) return p.label() + " is shown only; it cannot be changed here.";
        if (m.config->fromEnv(p.key())) return p.label() + " is set by the environment variable " + p.env() + ", which wins over the file.";
        return "";
    }

    // The checked value becomes a pending change. Returns what is wrong, or "".
    std::string set_value(const std::string & key, const std::string & raw) {
        const inix::Param * p = m.schema().find(key);
        if (!p) return "There is no setting called " + key + ".";
        std::string out, why;
        if (!p->check(raw, out, why)) return why;
        m.set(key, out);
        rebuild();
        return "";
    }

    void activate() {
        if (ksel < 0) return;
        if (krows[(std::size_t) ksel].kind == KeyRow::Fold) { toggle_advanced(); return; }
        const inix::Param * p = current();
        if (!p) return;
        const std::string why = locked(*p);
        if (!why.empty()) { say(why, ui::Tone::Warn); return; }
        const std::string key = p->key(), now = m.value(key);
        if (is_switch(*p)) {
            // off and on; a switch that may be left empty passes through "not set" too
            const std::string next = now == "on" ? "off" : now == "off" ? (may_be_unset(*p) ? "" : "on") : "on";
            const std::string err = set_value(key, next);
            if (!err.empty()) say(err, ui::Tone::Bad);
        } else if (is_pick(*p)) {
            choose(*p);
        } else if (is_number(*p)) {
            begin_number(now);
        } else {
            type_value(*p);
        }
    }

    // A choice: only the allowed values, each with what it means.
    void choose(const inix::Param & p) {
        const Info & i = m.info_for(p.key());
        const std::string key = p.key(), now = m.value(key);
        picker.title = p.label();
        picker.note = "[" + inix::Document::sectionOf(key) + "] " + inix::Document::nameOf(key);
        picker.entries.clear();
        picker.current = now;
        picker.mark_current = true;
        picker.selected = 0;
        for (const auto & o : p.options()) {
            PickerPopup::Entry e;
            e.value = o.value;
            e.label = o.label;
            e.help = o.help;
            if (lower(o.label) != lower(o.value)) e.tag = o.value;
            if (o.value == p.def()) e.tag += (e.tag.empty() ? "" : " · ") + std::string("the default");
            if (o.value == now) picker.selected = (int) picker.entries.size();
            picker.entries.push_back(e);
        }
        if (may_be_unset(p)) {
            PickerPopup::Entry e;
            e.label = "Not set";
            e.help = "Leaves the value empty" + (i.placeholder.empty() ? std::string(".") : ": " + i.placeholder + ".");
            e.tag = "the default";
            if (now.empty()) picker.selected = (int) picker.entries.size();
            picker.entries.push_back(e);
        }
        picker.on_pick = [this, key](int n) {
            const std::string err = set_value(key, picker.entries[(std::size_t) n].value);
            if (!err.empty()) say(err, ui::Tone::Bad);
        };
        picker.open(app);
    }

    // Text, a path, a host, a list or a secret: a line editor, checked while typing.
    void type_value(const inix::Param & p) {
        const Info i = m.info_for(p.key());
        const std::string key = p.key(), label = p.label(), help = p.help();
        const bool secret = p.isSecret(), is_set = !m.value(key).empty(), list = p.isList();
        const std::string where = "[" + inix::Document::sectionOf(key) + "] " + inix::Document::nameOf(key);
        editor.title = secret ? label + ": a new secret" : label;
        editor.secret = secret;
        editor.allowed = "Allowed: " + allowed_text(p, i);
        editor.suggest = secret ? std::vector<std::string>() : i.suggest;
        editor.input.placeholder = i.placeholder;
        editor.input.maxLength = 0;
        editor.input.accept = nullptr;
        editor.input.setText(secret ? "" : m.value(key));
        editor.about = [=](Lines & l) {
            l.para(where, Ink::Dim);
            for (const auto & part : ui::wrap(help, l.width)) {
                if (l.v.size() >= 5) { l.v.back().text = fit(l.v.back().text + " …", l.width); break; }
                l.para(part);
            }
            if (secret) l.para(is_set ? "A secret is set. It is never shown; what you type replaces it. Leave the field empty to keep it."
                                      : "No secret is set. What you type is stored and never shown again.", Ink::Dim);
            else if (list) l.para("Separate the entries with commas.", Ink::Dim);
        };
        editor.validate = [this, key, secret](const std::string & s) {
            if (secret && s.empty()) return std::string();
            const inix::Param * q = m.schema().find(key);
            std::string out, why;
            return q && !q->check(s, out, why) ? why : std::string();
        };
        editor.on_ok = [this, key, secret](const std::string & s) {
            if (secret && s.empty()) return;                          // nothing typed: the present one stays
            const std::string err = set_value(key, s);
            if (!err.empty()) say(err, ui::Tone::Bad);
        };
        editor.on_remove = nullptr;
        editor.remove_label = "Remove the secret";
        if (secret && is_set && i.min_len <= 0) editor.on_remove = [this, key] { remove_secret(key); };
        editor.open(app);
    }

    void remove_secret(const std::string & key) {
        const inix::Param * p = m.schema().find(key);
        if (!p || !p->isSecret()) return;
        const std::string why = locked(*p);
        if (!why.empty()) { say(why, ui::Tone::Warn); return; }
        if (m.info_for(key).min_len > 0) {
            say(p->label() + " cannot be empty" + (m.part_of_key.count(key) ? ": x removes the " + std::string(kind_words(m.part_of_key.at(key).kind)) + "." : "."), ui::Tone::Warn);
            return;
        }
        if (m.value(key).empty()) { say(p->label() + " is not set.", ui::Tone::Normal); return; }
        const std::string err = set_value(key, "");
        if (!err.empty()) say(err, ui::Tone::Bad);
        else say(p->label() + " will be removed when you save. u undoes it.", ui::Tone::Warn);
    }

    // A number, edited where it stands.
    void begin_number(const std::string & text) {
        const inix::Param * p = current();
        if (!p) return;
        const bool whole = p->type() == inix::Integer;
        edit_key = p->key();
        edit_error.clear();
        number_.masked = false;
        number_.maxLength = 24;
        number_.accept = [whole](std::uint32_t c) {
            return (c >= '0' && c <= '9') || c == '-' || (!whole && (c == '.' || c == 'e' || c == 'E' || c == '+'));
        };
        number_.setText(text);
        check_number();
    }

    void check_number() {
        const inix::Param * p = m.schema().find(edit_key);
        std::string out, why;
        edit_error = p && !p->check(number_.text, out, why) ? why : std::string();
        rebuild();
    }

    bool commit_number() {
        if (edit_key.empty()) return true;
        const std::string key = edit_key;
        const std::string err = set_value(key, number_.text);
        if (!err.empty()) {                                   // refused: nothing changes, the reason stays at the key
            edit_error = err;
            rebuild();
            say("Not changed. " + err, ui::Tone::Bad);
            return false;
        }
        edit_key.clear();
        edit_error.clear();
        rebuild();
        return true;
    }

    void cancel_number() {
        edit_key.clear();
        edit_error.clear();
        rebuild();
    }

    // Leaves the row editor before something else happens: keeps a good value, drops a bad one.
    void settle() {
        if (edit_key.empty()) return;
        if (edit_error.empty()) commit_number();
        if (!edit_key.empty()) cancel_number();
    }

    void step(int steps) {
        const inix::Param * p = current();
        if (!p) return;
        if (!is_number(*p)) { say("Only numbers step up and down. Enter changes this one.", ui::Tone::Normal); return; }
        const std::string why = locked(*p);
        if (!why.empty()) { say(why, ui::Tone::Warn); return; }
        const std::string err = set_value(p->key(), stepped(*p, m.info_for(p->key()), m.value(p->key()), steps));
        if (!err.empty()) say(err, ui::Tone::Bad);
    }

    void use_default() {
        const inix::Param * p = current();
        if (!p) return;
        const std::string why = locked(*p);
        if (!why.empty()) { say(why, ui::Tone::Warn); return; }
        if (p->isSecret()) { say("A secret has no default. Del removes it.", ui::Tone::Normal); return; }
        if (!m.differs(p->key()) && !m.broken(p->key())) { say(p->label() + " is at its default already.", ui::Tone::Normal); return; }
        const std::string err = set_value(p->key(), p->def());
        if (!err.empty()) say(err, ui::Tone::Bad);
    }

    void undo() {
        const inix::Param * p = current();
        if (!p) return;
        if (!m.edited(p->key())) { say(p->label() + " has no change to undo.", ui::Tone::Normal); return; }
        m.edits.erase(p->key());
        m.recheck();
        rebuild();
    }

    void toggle_advanced() {
        if (searching) return;
        if (open_advanced.count(section)) open_advanced.erase(section);
        else open_advanced.insert(section);
        rebuild();
        bool shown = false;
        for (const auto & r : krows) shown = shown || (r.kind == KeyRow::Fold && r.bad);
        if (shown && !open_advanced.count(section)) say("They stay open while one of them has a change or a problem.", ui::Tone::Normal);
    }

    // ----------------------------------------------------------- search ----

    void start_search() {
        settle();
        searching = typing = true;
        search_.setText(query);
        rebuild();
        first_key();
        app.focus(keys);
    }

    void clear_search() {
        searching = typing = false;
        query.clear();
        search_.setText("");
        const std::string keep = sel;
        if (!keep.empty() && keep != kFoldId && m.schema().find(keep)) {          // stay on the key that was found
            section = inix::Document::sectionOf(keep);
            if (m.info_for(keep).advanced) open_advanced.insert(section);
        }
        rebuild();
    }

    // ---------------------------------------------------------- dialogs ----

    void ask(const std::string & title, std::function<void(Lines &)> build, const std::vector<std::string> & buttons,
             std::function<void(int)> on_close = nullptr, Ink line = Ink::Accent, int width = 66) {
        dialog.title = title;
        dialog.build = std::move(build);
        dialog.buttons = buttons;
        dialog.selected = 0;
        dialog.on_close = std::move(on_close);
        dialog.line = line;
        dialog.wanted_width = width;
        dialog.open(app);
    }

    void list_problems(Lines & l) const {
        for (const auto & p : m.problems) {
            const bool err = p.level == inix::Problem::Error;
            l.add(p.line ? "line " + std::to_string(p.line) : "", p.message + (err ? " The default is used." : ""), 10,
                  err ? Ink::Bad : Ink::Warn, Ink::Dim);
        }
    }

    // What the person should know before the first key: read-only, problems in the file.
    void greet() {
        if (m.writable && m.problems.empty()) return;
        ask(m.writable ? "Problems in the file" : "Read-only", [this](Lines & l) {
            if (!m.writable) {
                l.para(m.readonly_why, Ink::Warn);
                l.para("You can look at every setting and its explanation; nothing can be changed. To change the file, run:");
                l.para("  " + m.readonly_fix, Ink::Accent, true);
            }
            if (!m.problems.empty()) {
                l.blank();
                l.para(plural(m.problems.size(), "problem was", "problems were") + " found in " + m.path + ":", Ink::Text, true);
                list_problems(l);
                l.blank();
                l.para("Each one is marked ! at its section and its setting. p shows this list again.", Ink::Dim);
            }
        }, {"OK"}, nullptr, m.writable ? Ink::Warn : Ink::Accent, 74);
    }

    void show_problems() {
        ask("Problems in the file", [this](Lines & l) {
            if (m.problems.empty()) { l.para("No problem was found in " + m.path + "."); return; }
            l.para(plural(m.problems.size(), "problem", "problems") + " in " + m.path + ":", Ink::Text, true);
            list_problems(l);
        }, {"OK"}, nullptr, m.problems.empty() ? Ink::Accent : Ink::Warn, 74);
    }

    void help() {
        ask("Keys", [](Lines & l) {
            const int at = 15;
            auto head = [&](const char * s) { l.blank(); l.para(s, Ink::Accent, true); };
            auto key = [&](const char * k, const char * what) { l.add(std::string("  ") + k, what, at, Ink::Text, Ink::Text); };
            l.para("Moving", Ink::Accent, true);
            key("↑ ↓", "one row up or down (also j k, PgUp PgDn, Home End)");
            key("Tab  ← →", "sections, settings, explanation");
            key("/", "search all sections: label, key or explanation");
            head("Changing a setting");
            key("Enter Space", "flip a switch, open a choice, or type the value");
            key("+ -", "a number one step up or down, inside its limits");
            key("0-9", "start typing a number");
            key("d", "use the default");
            key("u", "undo the change to this setting");
            key("Del", "remove a secret");
            key("v", "show or hide the advanced settings");
            head("Saving");
            key("s", "review the changes, then save them");
            key("D", "discard every change");
            key("p", "the problems found in the file");
            head("Model profiles, peer models, MCP users");
            key("a", "add one");
            key("x", "remove the one under the cursor");
            head("Marks");
            key("*", "changed here, not saved yet");
            key("≠", "not the default");
            key("!", "a problem; the explanation says which");
            head("Everywhere");
            key("?  F1", "this list");
            key("q", "leave (asks first when changes are not saved)");
            l.blank();
            l.para("The mouse works too: click a row to go there and again to change it, turn the wheel to move.", Ink::Dim);
        }, {"Close"}, nullptr, Ink::Accent, 74);
    }

    // How one pending change reads: "old → new".
    std::string change_words(const inix::Param & p) const {
        const std::string key = p.key(), now = m.value(key), was = Model::in(m.saved, key);
        if (p.isSecret()) return now.empty() ? "removed" : "a new secret";
        const Info & i = m.info_for(key);
        return show_or_unset(p, i, was) + " → " + show_or_unset(p, i, now);
    }

    void review() {
        settle();
        if (!m.writable) { say("Read-only: " + m.readonly_why + " Try: " + m.readonly_fix, ui::Tone::Warn); return; }
        if (m.changed_on_disk()) {
            m.reload_keeping_edits();
            rebuild();
            say("The file was changed by someone else and was read again. Look at your changes once more.", ui::Tone::Warn);
            return;
        }
        if (m.edits.empty()) { say("Nothing to save: no setting was changed.", ui::Tone::Normal); return; }
        if (m.blocked()) {
            if (!m.faults.empty()) go_to_key(m.faults.begin()->first);
            say("Not saved yet: " + (m.faults.empty() ? m.loose.front() : m.faults.begin()->second), ui::Tone::Bad);
            return;
        }
        ask("Save these changes?", [this](Lines & l) {
            const inix::Schema & s = m.schema();
            std::size_t restart = 0;
            for (const auto & sec : s.sections()) {
                bool any = false;
                for (const auto & p : s.params()) {
                    if (!m.edited(p.key()) || inix::Document::sectionOf(p.key()) != sec.id) continue;
                    if (!any) { l.blank(); l.para(sec.title.empty() ? sec.id : sec.title, Ink::Accent, true); }
                    any = true;
                    restart += p.isRestart();
                    l.add("", p.label() + ": " + change_words(p), 2, Ink::Text, Ink::Dim, cols(p.label()) + 1);
                }
            }
            l.blank();
            l.para("Written to " + m.path + ". Its notes and order stay as they are.", Ink::Dim);
            kept_words(l, "The file as it is now is kept in ");
            if (restart) l.para(restart == m.edits.size() ? "They apply when the server restarts."
                                                           : plural(restart, "of them applies", "of them apply") + " when the server restarts.", Ink::Dim);
        }, {"Save", "Keep editing"}, [this](int b) { if (b == 0) save(); }, Ink::Accent, 76);
    }

    // Says where the version about to be replaced goes — or that it cannot be kept.
    void kept_words(Lines & l, const std::string & lead) const {
        const std::string dir = history_dir(m.path) + "/";
        if (history_usable(m.path)) l.para(lead + dir + ".", Ink::Dim);
        else l.para("No copy of the file as it is now can be kept: " + dir + " belongs to another user. Saving still works.", Ink::Warn);
    }

    void save() {
        const std::size_t n = m.edits.size();
        const bool kept = history_usable(m.path);     // asked before the save, which may mend the folder
        std::vector<inix::Problem> why;
        if (!m.save(why)) {
            m.recheck();
            for (const auto & p : why) if (!p.key.empty() && !m.faults.count(p.key)) m.faults[p.key] = p.message;
            rebuild();
            ask("Nothing was saved", [why](Lines & l) {
                l.para("The file was left as it was, because:");
                for (const auto & p : why) l.add("•", p.message, 2, Ink::Bad, Ink::Bad);
            }, {"OK"}, nullptr, Ink::Bad);
            return;
        }
        rebuild();
        ask("Saved", [this, n, kept](Lines & l) {
            l.para(plural(n, "change was", "changes were") + " written to " + m.path + ".", Ink::Good, true);
            l.blank();
            l.para("The server reads this file when it starts. To apply the changes, restart it:");
            l.para("  sudo systemctl restart easyai-server", Ink::Accent, true);
            l.para("or use the Restart button of the dashboard.");
            l.blank();
            if (kept) l.para("The file as it was is kept in " + history_dir(m.path) + "/.", Ink::Dim);
            else l.para("The file as it was has not been kept.", Ink::Warn);
        }, {"OK"}, nullptr, Ink::Good);
    }

    void discard() {
        settle();
        if (m.edits.empty()) { say("There is no change to discard.", ui::Tone::Normal); return; }
        ask("Discard the changes?", [this](Lines & l) {
            l.para(plural(m.edits.size(), "change has", "changes have") + " not been saved. Discarding puts every setting back to what the file says.");
        }, {"Keep them", "Discard"}, [this](int b) {
            if (b != 1) return;
            m.edits.clear();
            m.recheck();
            rebuild();
            say("The changes were discarded.", ui::Tone::Normal);
        }, Ink::Warn);
    }

    void quit() {
        settle();
        if (m.edits.empty()) { app.quit(); return; }
        ask("Leave without saving?", [this](Lines & l) {
            l.para(plural(m.edits.size(), "change has", "changes have") + " not been saved.");
        }, {"Keep editing", "Review and save", "Leave, drop them"}, [this](int b) {
            if (b == 1) review();
            else if (b == 2) app.quit();
        }, Ink::Warn);
    }

    // ------------------------------------------- the parts that repeat ----

    // Adding and removing rewrite the file at once, so nothing may be pending.
    bool may_restructure(const char * doing) {
        settle();
        if (!m.writable) { say("Read-only: " + m.readonly_why + " Try: " + m.readonly_fix, ui::Tone::Warn); return false; }
        if (!m.edits.empty()) {
            ask("Save or discard first", [this, doing](Lines & l) {
                l.para(std::string(doing) + " rewrites the file at once, and " + plural(m.edits.size(), "change is", "changes are") +
                       " not saved yet. Save them (s) or discard them (D), then try again.");
            }, {"OK"}, nullptr, Ink::Warn);
            return false;
        }
        if (m.changed_on_disk()) { m.reload_keeping_edits(); rebuild(); }
        return true;
    }

    void failed(const std::string & title, const std::vector<inix::Problem> & why) {
        ask(title, [why](Lines & l) {
            l.para("The file was left as it was, because:");
            for (const auto & p : why)
                l.add("•", (p.line ? "line " + std::to_string(p.line) + ": " : "") + p.message, 2, Ink::Bad, Ink::Bad);
            if (why.empty()) l.para("It could not be written.", Ink::Bad);
        }, {"OK"}, nullptr, Ink::Bad);
    }

    void add_part() {
        if (!may_restructure("Adding")) return;
        picker.title = "Add what?";
        picker.note.clear();
        picker.mark_current = false;
        picker.current.clear();
        picker.selected = 0;
        picker.entries.clear();
        const auto entry = [&](const char * kind, const char * help) {
            PickerPopup::Entry e;
            e.value = kind;
            e.label = std::string(e.value == "mcp_user" ? "An " : "A ") + kind_words(kind);
            e.help = help;
            const std::string sec = easyai::settings::section_of(kind, "NAME");
            if (!sec.empty()) e.tag = "[" + sec + "]";
            picker.entries.push_back(e);
        };
        entry("profile", "Engine values of its own for one family of models: the ones whose file name starts with the name you give.");
        entry("peer", "Another model, on this or another machine, that this server's model may ask for a second opinion.");
        entry("mcp_user", "Someone who may call this server's tools over MCP. A token is made and shown once.");
        picker.on_pick = [this](int n) { name_part(picker.entries[(std::size_t) n].value); };
        picker.open(app);
    }

    void name_part(const std::string & kind) {
        const bool profile = kind == "profile";
        editor.title = std::string("New ") + kind_words(kind);
        editor.secret = false;
        editor.allowed = std::string("Letters, digits, dash, underscore and plus") + (profile ? ", and dots inside." : ".");
        editor.suggest.clear();
        editor.input.placeholder = profile ? "Qwen3.6" : kind == "peer" ? "pro" : "name";
        editor.input.maxLength = 80;
        editor.input.accept = nullptr;
        editor.input.setText("");
        editor.about = [kind, profile](Lines & l) {
            if (profile) l.para("The start of the model's file name. The profile is used for every model whose file name begins with it; the longest match wins.");
            else if (kind == "peer") l.para("A short name. The model sees the peer as the tool ai-NAME.");
            else l.para("The name of the person or program. It appears in the log beside each call.");
        };
        editor.validate = [this, kind](const std::string & s) {
            std::string copy = m.text, err;
            easyai::settings::add(copy, kind, s, err);
            return err;
        };
        editor.on_remove = nullptr;
        editor.on_ok = [this, kind](const std::string & name) { do_add(kind, name); };
        editor.open(app);
    }

    void do_add(const std::string & kind, const std::string & name) {
        std::string next = m.text, err;
        if (!easyai::settings::add(next, kind, name, err)) { say(err, ui::Tone::Bad); return; }
        const inix::Document before = inix::Document::parse(m.text);
        std::vector<inix::Problem> why;
        if (!m.replace_text(next, why)) { failed("Not added", why); rebuild(); return; }
        // what is new in the file: the section of a profile or peer, the line of an MCP user
        std::string new_key, token;
        for (const auto & e : inix::Document::parse(m.text).entries())
            if (!before.has(e.key)) { new_key = e.key; token = e.value; }
        const std::string sec = easyai::settings::section_of(kind, name);
        if (!sec.empty()) {
            section = sec;
            sel.clear();
            rebuild();
            first_key();
            app.focus(keys);
            say(capital(kind_words(kind)) + " " + name + " was added. Restart the server to apply.", ui::Tone::Good);
            return;
        }
        if (!new_key.empty()) go_to_key(new_key);
        else rebuild();
        ask("Added: " + name, [this, name, token](Lines & l) {
            l.para(name + " may now call this server's tools. The token, shown this once:");
            l.blank();
            l.para(token, Ink::Accent, true);
            l.blank();
            l.para("Copy it now: it is sent as  Authorization: Bearer <token>  and is never shown again here. "
                   "The server reads the file when it starts: restart it to let " + name + " in.", Ink::Dim);
        }, {"I have copied it"}, nullptr, Ink::Good, 76);
    }

    void remove_part() {
        Part part;
        if (!about_section && current() && m.part_of_key.count(sel)) part = m.part_of_key.at(sel);
        else if (m.part_of_section.count(section) && !searching) part = m.part_of_section.at(section);
        else if (const inix::Param * p = current()) {
            const auto s = m.part_of_section.find(inix::Document::sectionOf(p->key()));
            if (s != m.part_of_section.end()) part = s->second;
        }
        if (part.kind.empty()) {
            say("Nothing to remove here: go to a model profile, a peer model or an MCP user first.", ui::Tone::Normal);
            return;
        }
        if (!may_restructure("Removing")) return;
        const std::string what = std::string(kind_words(part.kind)) + " " + part.name;
        const std::string sec = easyai::settings::section_of(part.kind, part.name);
        ask("Remove the " + what + "?", [this, sec, what](Lines & l) {
            if (!sec.empty()) l.para("The section [" + sec + "] and every value in it are deleted from the file.");
            else l.para("Its line is deleted from the file, and its token stops working when the server restarts.");
            l.blank();
            kept_words(l, "The file as it is now is kept in ");
        }, {"Keep it", "Remove"}, [this, part, what](int b) {
            if (b != 1) return;
            std::string next = m.text, err;
            if (!easyai::settings::remove(next, part.kind, part.name, err)) { say(err, ui::Tone::Bad); return; }
            std::vector<inix::Problem> why;
            if (!m.replace_text(next, why)) { failed("Not removed", why); rebuild(); return; }
            sel.clear();
            rebuild();
            if (ksel < 0) first_key();
            say("The " + what + " was removed. Restart the server to apply.", ui::Tone::Good);
        }, Ink::Warn);
    }

    // Someone else wrote the file while it is open here.
    void watch_file() {
        if (app.popupOpen() || !edit_key.empty() || !m.changed_on_disk()) return;
        const std::size_t had = m.edits.size();
        if (!m.reload_keeping_edits()) return;
        rebuild();
        say(had ? "The file changed on disk and was read again; your changes are still here." : "The file changed on disk and was read again.",
            ui::Tone::Warn);
    }

    // ------------------------------------------------------------- keys ----

    void run(const std::string & action) {
        if (action == "save") review();
        else if (action == "search") start_search();
        else if (action == "add") add_part();
        else if (action == "remove") remove_part();
        else if (action == "help") help();
        else if (action == "quit") quit();
        else if (action == "default") use_default();
        else if (action == "undo") undo();
        else if (action == "discard") discard();
        else if (action == "advanced") toggle_advanced();
        else if (action == "problems") show_problems();
        else if (action == "activate") activate();
        else if (action == "up") step(1);
        else if (action == "down") step(-1);
        else if (action == "open") app.focus(keys);
        else if (action == "commit") commit_number();
        else if (action == "cancel") cancel_number();
        else if (action == "found") { typing = false; if (query.empty()) clear_search(); }
        else if (action == "clear") clear_search();
        else if (action == "back") app.focus(keys);
    }

    // The number in its row has the keyboard.
    bool number_key(const Event & e) {
        const inix::Param * p = m.schema().find(edit_key);
        if (!p) { cancel_number(); return true; }
        const Info & i = m.info_for(edit_key);
        if (e.isKey(term::KeyEnter)) commit_number();
        else if (e.isKey(term::KeyEscape)) cancel_number();
        else if (e.isKey(term::KeyUp)) { number_.setText(stepped(*p, i, number_.text, 1)); check_number(); }
        else if (e.isKey(term::KeyDown)) { number_.setText(stepped(*p, i, number_.text, -1)); check_number(); }
        else if (e.isKey(term::KeyPageUp)) { number_.setText(stepped(*p, i, number_.text, kBigStep)); check_number(); }
        else if (e.isKey(term::KeyPageDown)) { number_.setText(stepped(*p, i, number_.text, -kBigStep)); check_number(); }
        else if (e.isKey(term::KeyTab) || e.isKey(term::KeyBackTab)) return !commit_number();     // a good value is kept and Tab moves on
        else if (e.ctrl && (e.key == 'c' || e.key == 'q')) { cancel_number(); quit(); }
        else if (e.ctrl && e.key == 's') { if (commit_number()) review(); }
        else { number_.handle(e); check_number(); }
        return true;
    }

    // The search field has the keyboard.
    bool search_key(const Event & e) {
        if (e.isKey(term::KeyEscape)) clear_search();
        else if (e.isKey(term::KeyEnter)) run("found");
        else if (e.isKey(term::KeyUp)) move_key(-1);
        else if (e.isKey(term::KeyDown)) move_key(1);
        else if (e.isKey(term::KeyPageUp)) move_key(-key_rows);
        else if (e.isKey(term::KeyPageDown)) move_key(key_rows);
        else if (e.isKey(term::KeyTab) || e.isKey(term::KeyBackTab)) { run("found"); return false; }
        else if (e.ctrl && (e.key == 'c' || e.key == 'q')) quit();
        else if (e.ctrl && e.key == 's') review();
        else search_.handle(e);
        return true;
    }

    // Keys that mean the same in every pane. False: not one of them.
    bool common_key(const Event & e) {
        const int k = e.key;
        const bool plain = !e.ctrl && !e.alt;
        if ((e.ctrl && (k == 'c' || k == 'q')) || (plain && k == 'q')) quit();
        else if ((e.ctrl && k == 's') || (plain && k == 's')) review();
        else if ((e.ctrl && k == 'f') || (plain && k == '/')) start_search();
        else if (plain && (k == '?' || k == term::KeyF1)) help();
        else if (plain && k == 'a') add_part();
        else if (plain && k == 'x') remove_part();
        else if (plain && k == 'p') show_problems();
        else if (plain && k == 'D') discard();
        else if (plain && k == 'v') toggle_advanced();
        else return false;
        return true;
    }

    bool sections_event(const Event & e) {
        if (e.type == EventType::Mouse) {
            settle();
            if (is_wheel(e)) move_section(e.button == MouseButton::WheelUp ? -1 : 1);
            else if (is_click(e)) {
                const int i = sec_top + e.y - 1;
                if (e.y >= 1 && e.y <= sec_rows && i >= 0 && i < (int) srows.size() && !srows[(std::size_t) i].head)
                    show_section(srows[(std::size_t) i].id);
            }
            return true;
        }
        if (e.type != EventType::Key) return false;
        if (e.isKey(term::KeyUp) || e.isChar('k')) move_section(-1);
        else if (e.isKey(term::KeyDown) || e.isChar('j')) move_section(1);
        else if (e.isKey(term::KeyPageUp)) move_section(-sec_rows);
        else if (e.isKey(term::KeyPageDown)) move_section(sec_rows);
        else if (e.isKey(term::KeyHome)) move_section(-(int) srows.size());
        else if (e.isKey(term::KeyEnd)) move_section((int) srows.size());
        else if (e.isKey(term::KeyEnter) || e.isKey(term::KeyRight) || e.isChar(' ')) app.focus(keys);
        else return common_key(e);
        return true;
    }

    bool keys_event(const Event & e) {
        if (e.type == EventType::Mouse) {
            if (is_wheel(e)) { settle(); move_key(e.button == MouseButton::WheelUp ? -1 : 1); return true; }
            if (!is_click(e)) return true;
            const int i = key_top + e.y - key_list_y;
            const bool on_list = e.y >= key_list_y && e.y < key_list_y + key_rows && i >= 0 && i < (int) krows.size();
            if (!edit_key.empty() && on_list && i == ksel) return true;          // a click in the row being edited
            settle();
            if (searching && e.y == key_list_y - 1) { typing = true; return true; }
            typing = false;
            if (!on_list) return true;
            const int row = krows[(std::size_t) i].kind == KeyRow::Fault ? i - 1 : i;   // the reason belongs to the key above it
            if (!selectable(row)) return true;
            if (row == ksel) { activate(); return true; }
            ksel = row;
            sel = krows[(std::size_t) row].key;
            return true;
        }
        if (e.type != EventType::Key) return false;
        if (!edit_key.empty()) return number_key(e);
        if (typing) return search_key(e);
        const int k = e.key;
        const bool plain = !e.ctrl && !e.alt;
        if (e.isKey(term::KeyUp) || e.isChar('k')) move_key(-1);
        else if (e.isKey(term::KeyDown) || e.isChar('j')) move_key(1);
        else if (e.isKey(term::KeyPageUp)) move_key(-std::max(1, key_rows - 1));
        else if (e.isKey(term::KeyPageDown)) move_key(std::max(1, key_rows - 1));
        else if (e.isKey(term::KeyHome)) move_key(-(int) krows.size());
        else if (e.isKey(term::KeyEnd)) move_key((int) krows.size());
        else if (e.isKey(term::KeyLeft)) app.focus(sections);
        else if (e.isKey(term::KeyRight)) app.focus(explain);
        else if (e.isKey(term::KeyEnter) || e.isChar(' ')) activate();
        else if (e.isKey(term::KeyEscape)) { if (searching) clear_search(); else app.focus(sections); }
        else if (plain && (k == '+' || k == '=')) step(1);
        else if (plain && k == '-') step(-1);
        else if (plain && k == 'd') use_default();
        else if (plain && k == 'u') undo();
        else if (e.isKey(term::KeyDelete) || e.isKey(term::KeyBackspace)) {
            const inix::Param * p = current();
            if (p && p->isSecret()) remove_secret(p->key());
            else if (p) say("Del removes a secret. For " + p->label() + ", d puts the default back.", ui::Tone::Normal);
        } else if (plain && k >= '0' && k <= '9' && current() && is_number(*current())) {
            const std::string why = locked(*current());
            if (!why.empty()) say(why, ui::Tone::Warn);
            else begin_number(std::string(1, (char) k));
        } else return common_key(e);
        return true;
    }

    bool explain_event(const Event & e) {
        if (e.type == EventType::Mouse) {
            settle();
            if (is_wheel(e)) about_top += e.button == MouseButton::WheelUp ? -2 : 2;
            return true;
        }
        if (e.type != EventType::Key) return false;
        const bool plain = !e.ctrl && !e.alt;
        if (e.isKey(term::KeyUp) || e.isChar('k')) --about_top;
        else if (e.isKey(term::KeyDown) || e.isChar('j')) ++about_top;
        else if (e.isKey(term::KeyPageUp)) about_top -= about_rows;
        else if (e.isKey(term::KeyPageDown) || e.isChar(' ')) about_top += about_rows;
        else if (e.isKey(term::KeyHome)) about_top = 0;
        else if (e.isKey(term::KeyEnd)) about_top = about_total;
        else if (e.isKey(term::KeyLeft) || e.isKey(term::KeyEscape)) app.focus(keys);
        else if (e.isKey(term::KeyEnter) && !about_section) { app.focus(keys); activate(); }
        else if (plain && e.key == 'd' && !about_section) use_default();
        else if (plain && e.key == 'u' && !about_section) undo();
        else return common_key(e);
        return true;
    }

    bool footer_event(const Event & e) {
        if (!is_click(e)) return true;
        for (const auto & h : hint_spots)
            if (h.first.contains(e.x, e.y) && !h.second.empty()) { run(h.second); break; }
        return true;
    }

    // ---------------------------------------------------------- drawing ----

    void draw_header(ui::Painter & p, const Theme & t) {
        if (small_) {
            p.fill(t.background);
            p.text(rect(0, p.height() / 2, p.width(), 1), "Please make the window larger.", t.warn, gfx::Align::Center, ui::Bold);
            return;
        }
        const Rgb bg = gfx::lerp(t.panel, t.text, 0.10);
        p.fill(bg);
        int x = p.text(0, 0, " easyai-config ", t.accentText, t.accent, ui::Bold);
        // right: what state the work is in
        std::vector<std::pair<std::string, Rgb>> parts;
        if (!m.writable) parts.push_back({"read-only", t.warn});
        if (!m.edits.empty()) parts.push_back({plural(m.edits.size(), "change", "changes") + " not saved", t.warn});
        const std::size_t wrong = m.faults.size() + m.loose.size();
        if (wrong) parts.push_back({plural(wrong, "problem", "problems") + " to fix before saving", t.bad});
        if (m.edits.empty() && !m.problems.empty()) parts.push_back({plural(m.problems.size(), "problem", "problems") + " in the file (p)", t.warn});
        if (parts.empty()) parts.push_back({"no changes", t.dim});
        int right = p.width() - 1;
        for (std::size_t i = parts.size(); i-- > 0;) {
            const int w = cols(parts[i].first);
            if (right - w < x + 12) break;
            p.text(right - w, 0, parts[i].first, parts[i].second, ui::Bold);
            right -= w + 3;
            if (i > 0 && right > x + 12) p.text(right + 1, 0, "·", t.dim);
        }
        const int room = right - x - 1;
        if (room > 8) p.text(x + 1, 0, fit_end(m.path, room), t.text);
    }

    std::vector<Hint> hints() const {
        std::vector<Hint> h;
        const ui::Widget * f = app.focused();
        if (!edit_key.empty()) {
            h.push_back({"Enter", "keep", "commit"});
            h.push_back({"Esc", "cancel", "cancel"});
            h.push_back({"↑↓", "one step", ""});
            h.push_back({"PgUp PgDn", "ten steps", ""});
            return h;
        }
        if (typing) {
            h.push_back({"Enter", "go to the results", "found"});
            h.push_back({"Esc", "clear the search", "clear"});
            h.push_back({"↑↓", "move", ""});
            return h;
        }
        if (f == &sections) {
            h.push_back({"Enter", "open", "open"});
            h.push_back({"a", "add", "add"});
            if (m.part_of_section.count(section)) h.push_back({"x", "remove", "remove"});
        } else if (f == &explain) {
            h.push_back({"↑↓", "scroll", ""});
            h.push_back({"Esc", "back", "back"});
        } else {
            const inix::Param * p = current();
            if (ksel >= 0 && krows[(std::size_t) ksel].kind == KeyRow::Fold) h.push_back({"Enter", "show or hide", "activate"});
            else if (p && is_switch(*p)) h.push_back({"Space", "switch", "activate"});
            else if (p && is_pick(*p)) h.push_back({"Enter", "choose", "activate"});
            else if (p && is_number(*p)) { h.push_back({"Enter", "type", "activate"}); h.push_back({"+", "up", "up"}); h.push_back({"-", "down", "down"}); }
            else if (p && p->isSecret()) h.push_back({"Enter", "new secret", "activate"});
            else if (p) h.push_back({"Enter", "edit", "activate"});
            if (p && m.edited(p->key())) h.push_back({"u", "undo", "undo"});
            else if (p && !p->isSecret() && (m.differs(p->key()) || m.broken(p->key()))) h.push_back({"d", "default", "default"});
            if (p && m.part_of_key.count(p->key())) h.push_back({"x", "remove", "remove"});
            if (searching) h.push_back({"Esc", "end search", "clear"});
        }
        if (!m.edits.empty()) h.push_back({"s", "save", "save"});
        h.push_back({"/", "search", "search"});
        h.push_back({"?", "help", "help"});
        h.push_back({"q", "quit", "quit"});
        return h;
    }

    void draw_footer(ui::Painter & p, const Theme & t) {
        const Rgb bg = gfx::lerp(t.panel, t.text, 0.10);
        p.fill(bg);
        hint_spots.clear();
        if (app.noticeActive()) {
            const ui::Tone tone = app.noticeTone();
            const Rgb c = tone == ui::Tone::Good ? t.good : tone == ui::Tone::Warn ? t.warn : tone == ui::Tone::Bad ? t.bad : t.text;
            p.text(1, 0, fit(app.notice(), p.width() - 2), c, ui::Bold);
            app.noticeShown();
            return;
        }
        if (app.popupOpen()) return;                  // a dialog says its own keys
        int x = 1;
        for (const auto & h : hints()) {
            const int w = cols(h.keys) + 1 + cols(h.label);
            if (x + w > p.width() - 1) break;
            const int kx = p.text(x, 0, h.keys, t.accent, ui::Bold);
            p.text(kx + 1, 0, h.label, t.text);
            hint_spots.push_back({rect(x, 0, w, 1), h.action});
            x += w + 3;
        }
    }

    void draw_sections(ui::Painter & p, const Theme & t, bool focused) {
        const Rect in = draw_frame(p, t, focused, "Sections", focused ? t.focus : t.border);
        sec_rows = std::max(1, in.height);
        const int at = section_index();
        if (at >= 0) {
            if (at >= sec_top + sec_rows) sec_top = at - sec_rows + 1;
            if (at < sec_top) sec_top = at > 0 && srows[(std::size_t) at - 1].head ? at - 1 : at;
        }
        sec_top = std::max(0, std::min(sec_top, std::max(0, (int) srows.size() - sec_rows)));
        for (int r = 0; r < in.height; ++r) {
            const int i = sec_top + r;
            if (i >= (int) srows.size()) break;
            const SecRow & row = srows[(std::size_t) i];
            const int y = in.y + r;
            if (row.head) {
                const int nx = p.text(in.x + 1, y, fit(row.text, in.width - 2), t.dim, ui::Bold);
                if (nx + 1 < in.x + in.width - 1) p.hline(nx + 1, y, in.x + in.width - 1 - (nx + 1), t.border);
                continue;
            }
            const bool on = row.id == section;
            if (on) p.fill(rect(in.x, y, in.width, 1), focused ? t.focus : gfx::lerp(t.panel, t.accent, 0.5));
            const std::size_t n = m.edits_in(row.id);
            const int bad = m.trouble_in(row.id);
            std::string marks;
            if (n) marks += "*" + std::to_string(n);
            const int mark_w = cols(marks) + (bad ? 2 : 0) + (marks.empty() && !bad ? 0 : 1);
            p.text(in.x + 2, y, fit(row.text, in.width - 3 - mark_w), on ? t.accentText : t.text, on ? ui::Bold : ui::Plain);
            int x = in.x + in.width - 1;
            if (bad) { p.text(x - 1, y, "!", on ? t.accentText : bad == 2 ? t.bad : t.warn, ui::Bold); x -= 2; }
            if (n) p.text(x - cols(marks), y, marks, on ? t.accentText : t.warn, ui::Bold);
        }
        if (sec_top + sec_rows < (int) srows.size()) draw_foot(p, t, "↓ more");
    }

    void draw_key_row(ui::Painter & p, const Theme & t, bool focused, int x0, int y, int w, const KeyRow & row, bool on) {
        if (row.kind == KeyRow::Head) {
            const int nx = p.text(x0 + 1, y, fit(row.text, w - 2), t.dim, ui::Bold);
            if (nx + 1 < x0 + w - 1) p.hline(nx + 1, y, x0 + w - 1 - (nx + 1), t.border);
            return;
        }
        if (row.kind == KeyRow::Empty) { p.text(x0 + 2, y, fit(row.text, w - 3), t.dim, ui::Italic); return; }
        if (row.kind == KeyRow::Fault) {
            p.text(x0 + 3, y, fit("└ " + row.text, w - 4), row.bad ? t.bad : t.warn);
            return;
        }
        const Rgb hi = focused ? t.focus : gfx::lerp(t.panel, t.accent, 0.5);
        if (on) p.fill(rect(x0, y, w, 1), hi);
        if (row.kind == KeyRow::Fold) {
            p.text(x0 + 2, y, fit(row.text, w - 3), on ? t.accentText : t.dim, ui::Bold);
            return;
        }
        const inix::Param * param = m.schema().find(row.key);
        if (!param) return;
        const inix::Param & q = *param;
        const Info & i = m.info_for(row.key);
        const std::string v = m.value(row.key);
        const bool edited = m.edited(row.key), differs = m.differs(row.key);
        std::string why;
        const int bad = m.trouble(row.key, why) | (row.key == edit_key && !edit_error.empty() ? 2 : 0);

        // marks, then the label
        if (bad) p.text(x0, y, "!", on ? t.accentText : bad >= 2 ? t.bad : t.warn, ui::Bold);
        else if (edited) p.text(x0, y, "*", on ? t.accentText : t.warn, ui::Bold);
        const int lw = std::max(8, std::min(label_w, w - 6 - kValueColumns));
        p.text(x0 + 2, y, fit_mid(q.label(), lw), on ? t.accentText : t.text, edited ? ui::Bold : ui::Plain);
        if (differs && w > 20) p.text(x0 + w - 1, y, "≠", on ? t.accentText : t.accent);

        // the value, as its type shows it
        const int vx = x0 + 2 + lw + 2, vw = x0 + w - 2 - vx;
        if (vw <= 0) return;
        if (row.key == edit_key) {
            ui::Painter field = p.sub(rect(vx, y, vw, 1));
            number_.draw(field, t, true);
            return;
        }
        const Rgb plain = on ? t.accentText : differs ? t.accent : t.text;
        const Rgb faint = on ? t.accentText : t.dim;
        if (q.isSecret()) {
            if (edited) p.text(vx, y, fit(v.empty() ? "removed" : "a new secret", vw), on ? t.accentText : t.warn, ui::Bold);
            else p.text(vx, y, v.empty() ? "not set" : "set  ••••••••", v.empty() ? faint : plain);
        } else if (v.empty()) {
            p.text(vx, y, fit(unset_text(i), vw), faint, ui::Italic);
        } else if (is_switch(q)) {
            const bool is_on = v == "on";
            const int nx = p.text(vx, y, is_on ? "[x]" : "[ ]", on ? t.accentText : is_on ? t.good : t.dim, ui::Bold);
            p.text(nx + 1, y, is_on ? "on" : "off", on ? t.accentText : is_on ? t.text : t.dim);
        } else if (is_pick(q)) {
            const int nx = p.text(vx, y, fit(show(q, v), vw - 2), plain);
            p.text(nx + 1, y, "▾", faint);
        } else {
            p.text(vx, y, fit(show(q, v), vw), plain);
        }
    }

    void draw_keys(ui::Painter & p, const Theme & t, bool focused) {
        const inix::SectionInfo * s = section_info(section);
        std::string title = searching ? "Search" : s ? (s->title.empty() ? s->id : s->title) : "Settings";
        const Rect in = draw_frame(p, t, focused, title, focused ? t.focus : t.border, !searching && s ? "[" + s->id + "]" : "");
        int y = in.y;
        if (searching) {
            std::size_t found = 0;
            for (const auto & r : krows) found += r.kind == KeyRow::Key;
            const std::string count = query.empty() ? "" : plural(found, "found", "found");
            const int nx = p.text(in.x + 1, y, "Find:", typing ? t.accent : t.dim, ui::Bold);
            const int fw = in.width - (nx - in.x) - 2 - (count.empty() ? 0 : cols(count) + 2);
            if (fw > 4) {
                ui::Painter field = p.sub(rect(nx + 1, y, fw, 1));
                search_.draw(field, t, typing && focused);
            }
            if (!count.empty()) p.text(in.x + in.width - cols(count) - 1, y, count, found ? t.dim : t.warn);
            ++y;
        }
        key_list_y = y;
        key_rows = std::max(1, in.y + in.height - y);

        // the cursor in view, with the heading above it and the reason under it when they fit
        if (ksel >= 0) {
            const int last = ksel + (ksel + 1 < (int) krows.size() && krows[(std::size_t) ksel + 1].kind == KeyRow::Fault ? 1 : 0);
            if (last >= key_top + key_rows) key_top = last - key_rows + 1;
            if (ksel < key_top) key_top = ksel > 0 && krows[(std::size_t) ksel - 1].kind == KeyRow::Head ? ksel - 1 : ksel;
        }
        key_top = std::max(0, std::min(key_top, std::max(0, (int) krows.size() - key_rows)));
        for (int r = 0; r < key_rows; ++r) {
            const int i = key_top + r;
            if (i >= (int) krows.size()) break;
            draw_key_row(p, t, focused, in.x, y + r, in.width, krows[(std::size_t) i], i == ksel);
        }
        std::string foot = "* changed  ≠ not the default  ! problem";
        if (in.width < cols(foot) + 14) foot = "* changed  ≠ not default";
        if (key_top + key_rows < (int) krows.size()) foot += "  ↓ more";
        draw_foot(p, t, foot);
    }

    // "Speculative decoding is Second model or EAGLE-3 head" for a `when` condition.
    std::string condition_words(const std::string & text) const {
        inix::Condition c;
        if (!inix::Condition::parse(text, c)) return text;
        const inix::Param * q = m.schema().find(c.key);
        if (!q) return text;
        std::string values;
        std::size_t a = 0;
        while (a <= c.value.size()) {
            const std::size_t bar = c.value.find('|', a);
            const std::string one = c.value.substr(a, bar == std::string::npos ? std::string::npos : bar - a);
            const std::string name = show(*q, one);
            values += (values.empty() ? "" : " or ") + (name.empty() ? std::string("empty") : name);
            if (bar == std::string::npos) break;
            a = bar + 1;
        }
        return q->label() + " is " + (c.op == '!' ? "not " : c.op == '<' ? "below " : c.op == '>' ? "above " : "") + values;
    }

    void explain_key(Lines & l, const inix::Param & p) const {
        const std::string key = p.key();
        const Info & i = m.info_for(key);
        const std::string now = m.value(key), was = Model::in(m.saved, key);
        const bool edited = m.edited(key), sw = is_switch(p);

        std::string why;
        if (key == edit_key && !edit_error.empty()) l.fact("Problem", edit_error, Ink::Bad, Ink::Bad);
        else if (const int level = m.trouble(key, why)) l.fact("Problem", why, level == 2 ? Ink::Bad : Ink::Warn, level == 2 ? Ink::Bad : Ink::Warn);
        l.blank();
        l.para(p.help().empty() ? p.label() + "." : p.help());
        l.blank();

        // now
        std::string value;
        if (p.isSecret()) value = edited ? (now.empty() ? "will be removed when you save" : "a new secret, not saved yet") : now.empty() ? "not set" : "set (never shown)";
        else value = show_or_unset(p, i, now) + (edited ? "  — not saved yet; the file has " + show_or_unset(p, i, was) : "");
        l.fact("Now", value, edited ? Ink::Warn : m.differs(key) ? Ink::Accent : Ink::Text);
        l.fact("Allowed", allowed_text(p, i));
        if (is_number(p) && i.step > 0) l.fact("Step", num_text(i.step) + (p.unit().empty() ? "" : " " + p.unit()) + " with + and -");

        // what lower and higher do; for a switch, off and on
        if (sw) {
            const bool on = now == "on", off = now == "off";
            if (!i.higher.empty()) l.fact(on ? "● On" : "○ On", i.higher, Ink::Text, on ? Ink::Good : Ink::Dim);
            if (!i.lower.empty())  l.fact(off ? "● Off" : "○ Off", i.lower, Ink::Text, off ? Ink::Good : Ink::Dim);
        } else {
            if (!i.higher.empty()) l.fact("↑ Higher", i.higher);
            if (!i.lower.empty())  l.fact("↓ Lower", i.lower);
        }

        // every allowed option with what it means, the one in use marked
        if (!p.options().empty()) {
            l.blank();
            l.para(p.isList() ? "Options (any of them)" : "Options", Ink::Dim);
            for (const auto & o : p.options()) {
                const bool on = o.value == now;
                std::string text = o.label;
                if (lower(o.label) != lower(o.value)) text += " (" + o.value + ")";
                if (!o.help.empty()) text += "  " + o.help;
                l.add(on ? "●" : "○", text, 2, on ? Ink::Text : Ink::Dim, on ? Ink::Good : Ink::Dim, cols(o.label));
            }
            if (may_be_unset(p) && !p.isList())
                l.add(now.empty() ? "●" : "○", "Not set  Leaves the value empty" + (i.placeholder.empty() ? std::string(".") : ": " + i.placeholder + "."), 2,
                      now.empty() ? Ink::Text : Ink::Dim, now.empty() ? Ink::Good : Ink::Dim, 7);
            l.blank();
        }
        if (!i.suggest.empty()) {
            std::string s;
            for (const auto & x : i.suggest) s += (s.empty() ? "" : ", ") + x;
            l.fact("Often", s);
        }

        if (!p.isSecret())
            l.fact("Default", (p.def().empty() ? std::string("not set") + (i.placeholder.empty() ? "" : " (" + i.placeholder + ")") : show(p, p.def())) +
                                  (now == p.def() ? "  — in use" : ""));
        if (!i.when.empty()) {
            std::string all;
            for (const auto & w : i.when) all += (all.empty() ? "" : ", and ") + condition_words(w);
            l.fact("Only when", all);
        }
        l.fact("Applies", p.isRestart() ? "after the server restarts" : "the next time the server starts and reads the file");
        if (!p.env().empty()) l.fact("Variable", p.env() + " wins over the file");
        const auto line = m.line_of.find(key);
        l.fact("In file", line != m.line_of.end() ? "line " + std::to_string(line->second) : "not written; the default is used");
        const auto part = m.part_of_key.find(key);
        if (part != m.part_of_key.end()) l.fact("Remove", std::string("x removes this ") + kind_words(part->second.kind));
    }

    void explain_section(Lines & l, const inix::SectionInfo & s) const {
        if (!s.about.empty()) { l.para(s.about); l.blank(); }
        if (!s.group.empty()) l.fact("Group", s.group);
        std::size_t total = 0, changed = 0, hidden = 0;
        const inix::Values now = m.merged();
        for (const auto & p : m.schema().params()) {
            if (inix::Document::sectionOf(p.key()) != s.id) continue;
            ++total;
            changed += m.differs(p.key());
            hidden += !m.schema().active(p, now);
        }
        l.fact("Settings", std::to_string(total) + (changed ? ", " + std::to_string(changed) + " not at the default" : ", all at the default") +
                               (hidden ? ", " + std::to_string(hidden) + " hidden until another setting calls for them" : ""));
        const std::size_t n = m.edits_in(s.id);
        if (n) l.fact("Not saved", plural(n, "change", "changes"), Ink::Warn, Ink::Warn);
        const auto part = m.part_of_section.find(s.id);
        if (part != m.part_of_section.end()) l.fact("Remove", std::string("x removes this ") + kind_words(part->second.kind));
        bool any = false;
        for (const auto & pr : m.problems) {
            if (pr.key.empty() || inix::Document::sectionOf(pr.key) != s.id) continue;
            if (!any) { l.blank(); l.para("Problems in the file", Ink::Dim); }
            any = true;
            const bool err = pr.level == inix::Problem::Error;
            l.add(pr.line ? "line " + std::to_string(pr.line) : "", pr.message, 10, err ? Ink::Bad : Ink::Warn, Ink::Dim);
        }
    }

    void draw_explain(ui::Painter & p, const Theme & t, bool focused) {
        const ui::Widget * f = app.focused();
        if (f == &sections) about_section = true;
        else if (f == &keys) about_section = false;
        const inix::Param * param = about_section ? nullptr : current();
        const bool fold = !about_section && ksel >= 0 && krows[(std::size_t) ksel].kind == KeyRow::Fold;
        const inix::SectionInfo * sec = section_info(section);
        std::string title = "Advanced settings", where;
        if (param) {
            title = param->label();
            where = "[" + inix::Document::sectionOf(param->key()) + "] " + inix::Document::nameOf(param->key());
        } else if (!fold && sec) {
            title = sec->title.empty() ? sec->id : sec->title;
            where = "[" + sec->id + "]";
        }
        const Rect in = draw_frame(p, t, focused, title, focused ? t.focus : t.border, where);
        Lines l(in.width - 2);
        std::string what;
        if (param) { explain_key(l, *param); what = param->key(); }
        else if (fold) {
            l.para("Settings most installations never touch. Enter or v shows and hides them; a search finds them either way. "
                   "They stay open while one of them holds a change or a problem.");
            what = kFoldId;
        } else if (sec) { explain_section(l, *sec); what = "[" + sec->id + "]"; }
        if (what != about_what) { about_what = what; about_top = 0; }
        about_rows = std::max(1, in.height);
        about_total = (int) l.v.size();
        about_top = std::max(0, std::min(about_top, std::max(0, about_total - about_rows)));
        draw_lines(p, rect(in.x + 1, in.y, in.width - 2, in.height), l.v, about_top, t);
        if (about_total > about_rows)
            draw_foot(p, t, about_top + about_rows < about_total ? (focused ? "↓ more" : "Tab, then ↓ for more") : "the end");
    }
};

// ------------------------------------------------------------------ Tui ----

Tui::Tui(gfx::ui::App & app, const std::string & path) : impl_(new Impl(app, path)) {}
Tui::~Tui() {}
bool Tui::ready() const { return impl_->ready; }
const std::string & Tui::error() const { return impl_->error; }
bool Tui::read_only() const { return !impl_->m.writable; }
std::size_t Tui::pending() const { return impl_->m.edits.size(); }

int run_tui(const std::string & path) {
    if (!::isatty(STDIN_FILENO) || !::isatty(STDOUT_FILENO)) {
        std::fprintf(stderr, "easyai-config: the full-screen configurator needs a terminal; from a script use the commands (easyai-config help).\n");
        return 2;
    }
    ui::App app(config_theme());
    Tui tui(app, path);
    if (!tui.ready()) {
        std::fprintf(stderr, "easyai-config: %s\n", tui.error().c_str());
        return 2;
    }
    // 24-bit colours only where the terminal says it has them; the 256-colour palette looks right everywhere.
    const char * colours = std::getenv("COLORTERM");
    const bool full = colours && (std::strcmp(colours, "truecolor") == 0 || std::strcmp(colours, "24bit") == 0);
    app.setColorMode(full ? gfx::ColorMode::TrueColor : gfx::ColorMode::Palette256);
    {
        term::Session session(true);
        // Ctrl+C as a key, not a signal: leaving asks first when changes are not saved.
        termios raw;
        if (::tcgetattr(STDIN_FILENO, &raw) == 0) {
            raw.c_lflag &= static_cast<tcflag_t>(~ISIG);
            ::tcsetattr(STDIN_FILENO, TCSANOW, &raw);
        }
        session.enableMouse(true);
        const int wait_ms = 250;
        std::string out;
        while (!app.quitting() && !term::Session::interrupted()) {
            out.clear();
            app.frame(out);
            session.write(out);
            Event e;
            if (session.readEvent(e, wait_ms)) {
                app.dispatch(e);
                while (session.readEvent(e, 0)) app.dispatch(e);
            }
        }
    }
    return 0;
}

}  // namespace easyai_config
