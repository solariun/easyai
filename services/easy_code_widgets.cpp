// easy-code — custom Graphicx widgets and the markdown / diff renderers.
// See easy_code_widgets.hpp and spec.md "easy-code — Graphicx UI".
#include "easy_code_widgets.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>

namespace easy_code {

using gfx::Rect;
using gfx::Rgb;
using gfx::rect;
using gfx::ui::Event;
using gfx::ui::Painter;
using gfx::ui::RichLine;
using gfx::ui::RichSpan;
namespace term = gfx::terminal;

namespace {

const int kTabWidth          = 4;
const int kMinWrapWidth      = 4;
const int kDiffContext       = 2;
const int kDiffMaxLines      = 400;
const long kDiffMaxCells     = 160000;
const int kDialogMaxWidth    = 96;
const int kDialogMargin      = 2;
const int kPickerMaxWidth    = 84;
const int kWheelStep         = 3;
const int kMinTableColumn    = 3;

bool is_text_key(const Event & e) {
    if (e.type != term::EventType::Key || e.ctrl || e.alt) return false;
    if (e.key < 32 || e.key == term::KeyBackspace) return false;
    if (e.key >= term::KeyUp && e.key <= term::KeyF12) return false;
    return true;
}

std::string utf8_of(int cp) {
    std::string s;
    gfx::ui::appendUtf8(s, static_cast<std::uint32_t>(cp));
    return s;
}

size_t prev_cp(const std::string & s, size_t pos) {
    if (pos == 0) return 0;
    --pos;
    while (pos > 0 && (static_cast<unsigned char>(s[pos]) & 0xC0) == 0x80) --pos;
    return pos;
}

size_t next_cp(const std::string & s, size_t pos) {
    if (pos >= s.size()) return s.size();
    ++pos;
    while (pos < s.size() && (static_cast<unsigned char>(s[pos]) & 0xC0) == 0x80) ++pos;
    return pos;
}

bool word_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || (static_cast<unsigned char>(c) & 0x80);
}

void pop_backspace(std::string & s) { s.erase(prev_cp(s, s.size())); }

std::string hex6(Rgb c) {
    char b[8];
    std::snprintf(b, sizeof b, "%02x%02x%02x", c.r, c.g, c.b);
    return b;
}

std::vector<std::string> split_lines(const std::string & s) {
    std::vector<std::string> v;
    if (s.empty()) return v;
    size_t st = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == '\n') {
            std::string l = s.substr(st, i - st);
            if (!l.empty() && l.back() == '\r') l.pop_back();
            v.push_back(l);
            st = i + 1;
        }
    }
    if (!v.empty() && v.back().empty() && !s.empty() && s.back() == '\n') v.pop_back();
    return v;
}

RichLine truncate_line(const RichLine & line, int width) {
    RichLine out;
    if (gfx::ui::richColumns(line) <= width) return line;
    int left = std::max(0, width - 1);
    for (size_t i = 0; i < line.size() && left > 0; ++i) {
        RichSpan s = line[i];
        std::string kept;
        size_t pos = 0;
        while (pos < s.text.size() && left > 0) {
            size_t n = next_cp(s.text, pos);
            kept.append(s.text, pos, n - pos);
            pos = n;
            --left;
        }
        s.text = kept;
        out.push_back(s);
    }
    RichSpan dots;
    dots.text = "…";
    dots.style = gfx::ui::richStyle(gfx::ui::RichColor::Dim);
    out.push_back(dots);
    return out;
}

void pad_line(RichLine & line, int width) {
    int have = gfx::ui::richColumns(line);
    if (have >= width) return;
    RichSpan s;
    s.text.assign(static_cast<size_t>(width - have), ' ');
    s.style = gfx::ui::richStyle();
    line.push_back(s);
}

void append_line(RichLine & dst, const RichLine & src) { dst.insert(dst.end(), src.begin(), src.end()); }

RichLine rich_of(const std::string & markup) { return gfx::ui::parseRich(markup); }

// Rounded panel for a dialog: border, title, background.
void dialog_frame(Painter & p, const gfx::Theme & t, const std::string & title, Rgb border) {
    p.panel(p.bounds(), border, t.panel, gfx::ui::Border::Rounded);
    if (!title.empty() && p.width() > 6)
        p.text(2, 0, " " + gfx::ui::truncate(title, p.width() - 6) + " ", border, gfx::ui::Bold);
}

}  // namespace

// ------------------------------------------------------------------ themes --

std::string fg_tag(Rgb c) { return "[#" + hex6(c) + "]"; }
std::string bg_tag(Rgb c) { return "[on #" + hex6(c) + "]"; }

std::vector<std::string> theme_names() {
    std::vector<std::string> v;
    v.push_back("opencode");
    v.push_back("opencode-light");
    std::vector<std::string> g = gfx::themeNames();
    v.insert(v.end(), g.begin(), g.end());
    return v;
}

bool make_theme(const std::string & name, gfx::Theme & t, Palette & pal) {
    if (name == "opencode" || name.empty()) {
        t.name = "opencode";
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
        t.colormap   = gfx::Colormap::Inferno;
        pal.element   = gfx::hex(0x1e1e1e);
        pal.secondary = gfx::hex(0x5c9cf5);
        pal.add_bg    = gfx::hex(0x20303b);
        pal.rem_bg    = gfx::hex(0x37222c);
        pal.add_fg    = gfx::hex(0x7fd88f);
        pal.rem_fg    = gfx::hex(0xe06c75);
        return true;
    }
    if (name == "opencode-light") {
        t.name = "opencode-light";
        t.background = gfx::hex(0xffffff);
        t.panel      = gfx::hex(0xfafafa);
        t.text       = gfx::hex(0x1a1a1a);
        t.dim        = gfx::hex(0x8a8a8a);
        t.accent     = gfx::hex(0x3b7dd8);
        t.accentText = gfx::hex(0xffffff);
        t.border     = gfx::hex(0xb8b8b8);
        t.focus      = gfx::hex(0xd68c27);
        t.good       = gfx::hex(0x3d9a57);
        t.warn       = gfx::hex(0xd68c27);
        t.bad        = gfx::hex(0xd1383d);
        t.colormap   = gfx::Colormap::Viridis;
        pal.element   = gfx::hex(0xf0f0f0);
        pal.secondary = gfx::hex(0x7b5bb6);
        pal.add_bg    = gfx::hex(0xd5e5d5);
        pal.rem_bg    = gfx::hex(0xf7d8db);
        pal.add_fg    = gfx::hex(0x3d9a57);
        pal.rem_fg    = gfx::hex(0xd1383d);
        return true;
    }
    std::vector<std::string> g = gfx::themeNames();
    if (std::find(g.begin(), g.end(), name) == g.end()) return false;
    t = gfx::theme(name);
    pal.element   = gfx::lerp(t.background, t.text, 0.08);
    pal.secondary = t.focus;
    pal.add_bg    = gfx::lerp(t.background, t.good, 0.18);
    pal.rem_bg    = gfx::lerp(t.background, t.bad, 0.18);
    pal.add_fg    = t.good;
    pal.rem_fg    = t.bad;
    return true;
}

// ------------------------------------------------------------------- text --

std::string plain_text(const std::string & text) {
    std::string out;
    out.reserve(text.size());
    int col = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        if (c == '\t') {
            int n = kTabWidth - col % kTabWidth;
            out.append(static_cast<size_t>(n), ' ');
            col += n;
        } else if (c == '\n') {
            out += c;
            col = 0;
        } else if (c == '\r') {
            continue;
        } else {
            out += c;
            if ((static_cast<unsigned char>(c) & 0xC0) != 0x80) ++col;
        }
    }
    return gfx::ui::sanitize(out, true);
}

int fuzzy_score(const std::string & pat, const std::string & s) {
    if (pat.empty()) return 0;
    int score = 0, streak = 0;
    size_t si = 0;
    for (size_t pi = 0; pi < pat.size(); ++pi) {
        char pl = static_cast<char>(std::tolower(static_cast<unsigned char>(pat[pi])));
        bool found = false;
        while (si < s.size()) {
            char sl = static_cast<char>(std::tolower(static_cast<unsigned char>(s[si])));
            if (sl == pl) {
                bool word_start = si == 0 || s[si - 1] == '/' || s[si - 1] == '_' || s[si - 1] == '-' ||
                                  s[si - 1] == ' ' || s[si - 1] == '.';
                score += 1 + streak * 2 + (word_start ? 4 : 0);
                ++streak;
                ++si;
                found = true;
                break;
            }
            streak = 0;
            ++si;
        }
        if (!found) return -1;
    }
    return score * 100 - static_cast<int>(std::min<size_t>(s.size(), 99));
}

void add_wrapped(ChatRows & out, const std::string & markup, int width, int indent, const std::string & first,
                 const std::string & next, bool fill, Rgb bg) {
    // wrapRich drops leading blanks; keep them as a hanging indent so code keeps its shape.
    const size_t lead = std::min(markup.find_first_not_of(' '), markup.size());
    const std::string hang(lead, ' ');
    const std::string first_p = first + hang, next_p = next + hang;
    const int pw = std::max(gfx::ui::richColumns(first_p), gfx::ui::richColumns(next_p));
    const int avail = std::max(kMinWrapWidth, width - pw);
    std::vector<RichLine> lines = gfx::ui::wrapRich(markup.substr(lead), avail);
    if (lines.empty()) lines.push_back(RichLine());
    RichLine fp = rich_of(first_p), np = rich_of(next_p);
    for (size_t i = 0; i < lines.size(); ++i) {
        ChatRow r;
        r.line = i == 0 ? fp : np;
        pad_line(r.line, i == 0 ? gfx::ui::richColumns(fp) : gfx::ui::richColumns(np));
        append_line(r.line, lines[i]);
        r.indent = indent;
        r.fill = fill;
        r.bg = bg;
        out.push_back(r);
    }
}

void add_blank(ChatRows & out, bool fill, Rgb bg, int indent) {
    ChatRow r;
    r.fill = fill;
    r.bg = bg;
    r.indent = indent;
    out.push_back(r);
}

// --------------------------------------------------------------- markdown --

namespace {

// Finds the closing delimiter `d` after `from`; -1 when none.
long find_close(const std::string & s, size_t from, const std::string & d) {
    size_t k = s.find(d, from);
    if (k == std::string::npos || k == from) return -1;
    return static_cast<long>(k);
}

}  // namespace

std::string inline_markdown(const std::string & s, const Palette & pal) {
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        char c = s[i];
        if (c == '`') {
            size_t ticks = 1;
            while (i + ticks < s.size() && s[i + ticks] == '`') ++ticks;
            std::string d(ticks, '`');
            size_t k = s.find(d, i + ticks);
            if (k != std::string::npos) {
                std::string code = s.substr(i + ticks, k - i - ticks);
                out += fg_tag(pal.secondary) + gfx::ui::escapeRich(code) + "[/]";
                i = k + ticks;
                continue;
            }
            out += d;
            i += ticks;
            continue;
        }
        if ((c == '*' || c == '_') && i + 1 < s.size() && s[i + 1] == c) {
            std::string d(2, c);
            long k = find_close(s, i + 2, d);
            if (k > 0 && s[i + 2] != ' ') {
                out += "[b]" + inline_markdown(s.substr(i + 2, static_cast<size_t>(k) - i - 2), pal) + "[/b]";
                i = static_cast<size_t>(k) + 2;
                continue;
            }
        }
        if (c == '~' && i + 1 < s.size() && s[i + 1] == '~') {
            long k = find_close(s, i + 2, "~~");
            if (k > 0) {
                out += "[s]" + inline_markdown(s.substr(i + 2, static_cast<size_t>(k) - i - 2), pal) + "[/s]";
                i = static_cast<size_t>(k) + 2;
                continue;
            }
        }
        if (c == '*' || c == '_') {
            bool boundary = i == 0 || !word_char(s[i - 1]);
            if ((c == '*' || boundary) && i + 1 < s.size() && s[i + 1] != ' ' && s[i + 1] != c) {
                long k = find_close(s, i + 1, std::string(1, c));
                bool ok = k > 0 && s[static_cast<size_t>(k) - 1] != ' ';
                if (ok && c == '_') ok = static_cast<size_t>(k) + 1 >= s.size() || !word_char(s[static_cast<size_t>(k) + 1]);
                if (ok) {
                    out += "[i]" + inline_markdown(s.substr(i + 1, static_cast<size_t>(k) - i - 1), pal) + "[/i]";
                    i = static_cast<size_t>(k) + 1;
                    continue;
                }
            }
        }
        if (c == '[') {
            size_t close = s.find(']', i + 1);
            if (close != std::string::npos && close + 1 < s.size() && s[close + 1] == '(') {
                size_t paren = s.find(')', close + 2);
                if (paren != std::string::npos) {
                    std::string label = s.substr(i + 1, close - i - 1);
                    std::string url = s.substr(close + 2, paren - close - 2);
                    out += fg_tag(pal.secondary) + "[u]" + inline_markdown(label, pal) + "[/u][/]";
                    if (!url.empty() && url != label) out += " [dim](" + gfx::ui::escapeRich(url) + ")[/dim]";
                    i = paren + 1;
                    continue;
                }
            }
            out += "[[";
            ++i;
            continue;
        }
        out += c;
        ++i;
    }
    return out;
}

namespace {

bool is_table_line(const std::string & l) {
    size_t a = l.find_first_not_of(' ');
    return a != std::string::npos && l[a] == '|';
}

std::vector<std::string> table_cells(const std::string & l) {
    std::vector<std::string> cells;
    std::string t = l;
    size_t a = t.find_first_not_of(' ');
    size_t b = t.find_last_not_of(' ');
    if (a == std::string::npos) return cells;
    t = t.substr(a, b - a + 1);
    if (!t.empty() && t[0] == '|') t.erase(0, 1);
    if (!t.empty() && t.back() == '|') t.pop_back();
    std::string cur;
    for (size_t i = 0; i < t.size(); ++i) {
        if (t[i] == '\\' && i + 1 < t.size() && t[i + 1] == '|') {
            cur += '|';
            ++i;
        } else if (t[i] == '|') {
            cells.push_back(cur);
            cur.clear();
        } else {
            cur += t[i];
        }
    }
    cells.push_back(cur);
    for (size_t i = 0; i < cells.size(); ++i) {
        size_t x = cells[i].find_first_not_of(' ');
        size_t y = cells[i].find_last_not_of(' ');
        cells[i] = x == std::string::npos ? std::string() : cells[i].substr(x, y - x + 1);
    }
    return cells;
}

bool is_separator_row(const std::vector<std::string> & cells) {
    if (cells.empty()) return false;
    for (size_t i = 0; i < cells.size(); ++i) {
        if (cells[i].empty()) return false;
        for (size_t k = 0; k < cells[i].size(); ++k)
            if (cells[i][k] != '-' && cells[i][k] != ':' && cells[i][k] != ' ') return false;
    }
    return true;
}

void add_table(ChatRows & out, const std::vector<std::string> & lines, int width, int indent, const Palette & pal,
               const gfx::Theme & t) {
    std::vector<std::vector<RichLine>> rows;
    size_t ncol = 0;
    for (size_t i = 0; i < lines.size(); ++i) {
        std::vector<std::string> cells = table_cells(lines[i]);
        if (is_separator_row(cells)) continue;
        std::vector<RichLine> r;
        for (size_t k = 0; k < cells.size(); ++k) r.push_back(rich_of(inline_markdown(cells[k], pal)));
        ncol = std::max(ncol, r.size());
        rows.push_back(r);
    }
    if (rows.empty() || ncol == 0) return;
    std::vector<int> w(ncol, 0);
    for (size_t i = 0; i < rows.size(); ++i)
        for (size_t k = 0; k < rows[i].size(); ++k) w[k] = std::max(w[k], gfx::ui::richColumns(rows[i][k]));
    const int sep = 3;
    for (;;) {
        int total = sep * static_cast<int>(ncol - 1);
        for (size_t k = 0; k < ncol; ++k) total += w[k];
        if (total <= width) break;
        size_t widest = 0;
        for (size_t k = 1; k < ncol; ++k)
            if (w[k] > w[widest]) widest = k;
        if (w[widest] <= kMinTableColumn) break;
        --w[widest];
    }
    RichSpan bar;
    bar.text = " │ ";
    bar.style = gfx::ui::richStyle(t.border);
    for (size_t i = 0; i < rows.size(); ++i) {
        ChatRow row;
        row.indent = indent;
        for (size_t k = 0; k < ncol; ++k) {
            RichLine cell = k < rows[i].size() ? truncate_line(rows[i][k], w[k]) : RichLine();
            if (i == 0)
                for (size_t s = 0; s < cell.size(); ++s) cell[s].style.attrs |= gfx::ui::Bold;
            if (k + 1 < ncol) pad_line(cell, w[k]);
            append_line(row.line, cell);
            if (k + 1 < ncol) row.line.push_back(bar);
        }
        out.push_back(row);
        if (i == 0) {
            ChatRow rule;
            rule.indent = indent;
            std::string s;
            for (size_t k = 0; k < ncol; ++k) {
                for (int n = 0; n < w[k]; ++n) s += "─";
                if (k + 1 < ncol) s += "─┼─";
            }
            RichSpan sp;
            sp.text = s;
            sp.style = gfx::ui::richStyle(t.border);
            rule.line.push_back(sp);
            out.push_back(rule);
        }
    }
}

int list_marker(const std::string & l, size_t & body_at, bool & ordered) {
    size_t a = l.find_first_not_of(' ');
    if (a == std::string::npos) return -1;
    if ((l[a] == '-' || l[a] == '*' || l[a] == '+') && a + 1 < l.size() && l[a + 1] == ' ') {
        body_at = a + 2;
        ordered = false;
        return static_cast<int>(a);
    }
    size_t d = a;
    while (d < l.size() && std::isdigit(static_cast<unsigned char>(l[d]))) ++d;
    if (d > a && d + 1 < l.size() && (l[d] == '.' || l[d] == ')') && l[d + 1] == ' ') {
        body_at = d + 2;
        ordered = true;
        return static_cast<int>(a);
    }
    return -1;
}

}  // namespace

void add_markdown(ChatRows & out, const std::string & md, int width, int indent, const Palette & pal,
                  const gfx::Theme & t) {
    std::vector<std::string> lines = split_lines(plain_text(md));
    bool in_code = false;
    std::string para;
    auto flush = [&]() {
        if (para.empty()) return;
        add_wrapped(out, inline_markdown(para, pal), width, indent);
        para.clear();
    };
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string & l = lines[i];
        size_t a = l.find_first_not_of(' ');
        std::string trimmed = a == std::string::npos ? std::string() : l.substr(a);
        if (trimmed.compare(0, 3, "```") == 0 || trimmed.compare(0, 3, "~~~") == 0) {
            flush();
            in_code = !in_code;
            if (in_code) {
                std::string lang = trimmed.substr(3);
                ChatRow r;
                r.indent = indent;
                r.fill = true;
                r.bg = pal.element;
                if (!lang.empty()) r.line = rich_of(" [dim]" + gfx::ui::escapeRich(lang) + "[/dim]");
                out.push_back(r);
            } else {
                add_blank(out, true, pal.element, indent);
            }
            continue;
        }
        if (in_code) {
            add_wrapped(out, gfx::ui::escapeRich(l), width - 1, indent, " ", " ", true, pal.element);
            continue;
        }
        if (trimmed.empty()) {
            flush();
            if (!out.empty() && !out.back().line.empty()) add_blank(out, false, t.background, indent);
            continue;
        }
        if (is_table_line(l)) {
            flush();
            std::vector<std::string> tl;
            while (i < lines.size() && is_table_line(lines[i])) tl.push_back(lines[i++]);
            --i;
            add_table(out, tl, width, indent, pal, t);
            continue;
        }
        if (trimmed[0] == '#') {
            size_t h = trimmed.find_first_not_of('#');
            if (h != std::string::npos && h <= 6 && trimmed[h] == ' ') {
                flush();
                std::string title = inline_markdown(trimmed.substr(h + 1), pal);
                add_wrapped(out, (h <= 2 ? "[b][accent]" : "[b]") + title + (h <= 2 ? "[/accent][/b]" : "[/b]"), width,
                            indent);
                continue;
            }
        }
        if (trimmed == "---" || trimmed == "***" || trimmed == "___") {
            flush();
            std::string s;
            for (int n = 0; n < width; ++n) s += "─";
            add_wrapped(out, fg_tag(t.border) + s + "[/]", width, indent);
            continue;
        }
        if (trimmed[0] == '>') {
            flush();
            std::string body = trimmed.size() > 1 && trimmed[1] == ' ' ? trimmed.substr(2) : trimmed.substr(1);
            add_wrapped(out, "[i]" + inline_markdown(body, pal) + "[/i]", width, indent, "[dim]│ [/dim]",
                        "[dim]│ [/dim]");
            continue;
        }
        size_t body_at = 0;
        bool ordered = false;
        int lead = list_marker(l, body_at, ordered);
        if (lead >= 0) {
            flush();
            std::string mark = ordered ? l.substr(static_cast<size_t>(lead), body_at - static_cast<size_t>(lead) - 1)
                                       : std::string("•");
            std::string pad(static_cast<size_t>(lead), ' ');
            std::string body = l.substr(body_at);
            std::string box;
            if (body.compare(0, 4, "[ ] ") == 0) { box = "☐ "; body.erase(0, 4); }
            else if (body.compare(0, 4, "[x] ") == 0 || body.compare(0, 4, "[X] ") == 0) { box = "☑ "; body.erase(0, 4); }
            std::string first = pad + "[dim]" + mark + "[/dim] " + box;
            std::string next(static_cast<size_t>(gfx::ui::richColumns(first)), ' ');
            add_wrapped(out, inline_markdown(body, pal), width, indent, first, next);
            continue;
        }
        if (!para.empty()) para += ' ';
        para += trimmed;
    }
    flush();
    while (!out.empty() && out.back().line.empty() && !out.back().fill) out.pop_back();
}

// ------------------------------------------------------------------- diff --

namespace {

struct DiffRow {
    char tag;
    std::string text;
    int ln_old, ln_new;
};

std::vector<DiffRow> diff_lines(const std::string & a, const std::string & b) {
    std::vector<std::string> A = split_lines(a), B = split_lines(b);
    std::vector<DiffRow> out;
    const size_t n = A.size(), m = B.size();
    if (n > static_cast<size_t>(kDiffMaxLines) || m > static_cast<size_t>(kDiffMaxLines) ||
        static_cast<long>(n * m) > kDiffMaxCells) {
        int lo = 1, ln = 1;
        for (size_t i = 0; i < n; ++i) { DiffRow r = {'-', A[i], lo++, 0}; out.push_back(r); }
        for (size_t i = 0; i < m; ++i) { DiffRow r = {'+', B[i], 0, ln++}; out.push_back(r); }
        return out;
    }
    std::vector<std::vector<int>> dp(n + 1, std::vector<int>(m + 1, 0));
    for (size_t i = n; i-- > 0;)
        for (size_t j = m; j-- > 0;)
            dp[i][j] = A[i] == B[j] ? dp[i + 1][j + 1] + 1 : std::max(dp[i + 1][j], dp[i][j + 1]);
    size_t i = 0, j = 0;
    int lo = 1, ln = 1;
    while (i < n && j < m) {
        if (A[i] == B[j]) { DiffRow r = {' ', A[i], lo++, ln++}; out.push_back(r); ++i; ++j; }
        else if (dp[i + 1][j] >= dp[i][j + 1]) { DiffRow r = {'-', A[i], lo++, 0}; out.push_back(r); ++i; }
        else { DiffRow r = {'+', B[j], 0, ln++}; out.push_back(r); ++j; }
    }
    while (i < n) { DiffRow r = {'-', A[i], lo++, 0}; out.push_back(r); ++i; }
    while (j < m) { DiffRow r = {'+', B[j], 0, ln++}; out.push_back(r); ++j; }
    return out;
}

}  // namespace

void add_diff(ChatRows & out, const std::string & old_text, const std::string & new_text, int width, int indent,
              const Palette & pal, const gfx::Theme & t, int max_rows, int first_line) {
    std::vector<DiffRow> d = diff_lines(plain_text(old_text), plain_text(new_text));
    std::vector<char> keep(d.size(), 0);
    for (size_t i = 0; i < d.size(); ++i)
        if (d[i].tag != ' ')
            for (int k = -kDiffContext; k <= kDiffContext; ++k) {
                long j = static_cast<long>(i) + k;
                if (j >= 0 && j < static_cast<long>(d.size())) keep[static_cast<size_t>(j)] = 1;
            }
    int shown = 0, hidden = 0;
    bool gap = false;
    for (size_t i = 0; i < d.size(); ++i) {
        if (!keep[i]) { gap = true; continue; }
        if (max_rows > 0 && shown >= max_rows) { ++hidden; continue; }
        if (gap && shown > 0) {
            add_wrapped(out, "[dim]   ⋯[/dim]", width, indent);
            ++shown;
        }
        gap = false;
        const DiffRow & r = d[i];
        Rgb bg = r.tag == '+' ? pal.add_bg : r.tag == '-' ? pal.rem_bg : t.background;
        Rgb sign = r.tag == '+' ? pal.add_fg : r.tag == '-' ? pal.rem_fg : t.dim;
        int ln = (r.tag == '-' ? r.ln_old : r.ln_new) + first_line - 1;
        char nb[16];
        std::snprintf(nb, sizeof nb, "%4d ", ln);
        std::string gutter = "[dim]" + std::string(nb) + "[/dim]" + fg_tag(sign) + (r.tag == ' ' ? std::string(" ") : std::string(1, r.tag)) + "[/] ";
        std::string blank(static_cast<size_t>(gfx::ui::richColumns(gutter)), ' ');
        add_wrapped(out, gfx::ui::escapeRich(r.text), width, indent, gutter, blank, r.tag != ' ', bg);
        ++shown;
    }
    if (hidden > 0)
        add_wrapped(out, "[dim]… +" + std::to_string(hidden) + " lines (ctrl+o to expand)[/dim]", width, indent);
    if (d.empty() || (shown == 0 && hidden == 0)) add_wrapped(out, "[dim](no changes)[/dim]", width, indent);
}

// --------------------------------------------------------------- ChatView --

ChatView::ChatView() : top_(0), follow_(true) {}

int ChatView::content_width() const {
    return std::max(1, bounds.width - 1);
}

void ChatView::set_rows(ChatRows rows) {
    rows_.swap(rows);
    clamp();
}

void ChatView::clamp() {
    const int h = std::max(1, bounds.height);
    const int max_top = std::max(0, static_cast<int>(rows_.size()) - h);
    if (follow_ || top_ > max_top) top_ = max_top;
    if (top_ < 0) top_ = 0;
    if (max_top > 0 && top_ >= max_top) follow_ = true;
}

void ChatView::scroll_by(int delta) {
    const int h = std::max(1, bounds.height);
    const int max_top = std::max(0, static_cast<int>(rows_.size()) - h);
    if (follow_) top_ = max_top;
    top_ = std::max(0, std::min(max_top, top_ + delta));
    follow_ = top_ >= max_top;
}

void ChatView::page(int direction) { scroll_by(direction * std::max(1, bounds.height - 2)); }

void ChatView::to_top() {
    follow_ = false;
    top_ = 0;
}

void ChatView::follow() {
    follow_ = true;
    clamp();
}

void ChatView::draw(Painter & p, const gfx::Theme & t, bool) {
    clamp();
    const int h = p.height();
    const int n = static_cast<int>(rows_.size());
    const bool bar = n > h;
    const int w = p.width() - 1;
    for (int y = 0; y < h && top_ + y < n; ++y) {
        const ChatRow & r = rows_[static_cast<size_t>(top_ + y)];
        if (r.fill && w > r.indent) p.fill(rect(r.indent, y, w - r.indent, 1), r.bg);
        gfx::ui::drawRichLine(p, r.indent, y, r.line, t, t.text);
    }
    if (bar && h > 0) {
        int thumb = std::max(1, h * h / n);
        int pos = n > h ? (h - thumb) * top_ / (n - h) : 0;
        for (int y = 0; y < h; ++y) {
            bool on = y >= pos && y < pos + thumb;
            p.put(p.width() - 1, y, on ? 0x2503 : 0x2502, on ? t.dim : t.border);
        }
    }
}

bool ChatView::handle(const Event & e) {
    if (e.type == term::EventType::Mouse) {
        if (e.button == term::MouseButton::WheelUp) { scroll_by(-kWheelStep); return true; }
        if (e.button == term::MouseButton::WheelDown) { scroll_by(kWheelStep); return true; }
        return false;
    }
    if (e.type != term::EventType::Key) return false;
    if (e.key == term::KeyPageUp) { page(-1); return true; }
    if (e.key == term::KeyPageDown) { page(1); return true; }
    return false;
}

// --------------------------------------------------------------- PromptBox --

PromptBox::PromptBox() : cursor(0), marker("> "), max_rows(8), background(gfx::rgb(0, 0, 0)), scroll_(0) {}

int PromptBox::text_width(int width) const {
    return std::max(kMinWrapWidth, width - 2 - gfx::ui::richColumns(marker) - 1);
}

std::vector<PromptBox::Span> PromptBox::layout(int width) const {
    const int tw = text_width(width);
    std::vector<Span> v;
    size_t st = 0;
    for (size_t i = 0; i <= text.size(); ++i) {
        if (i == text.size() || text[i] == '\n') {
            size_t b = st;
            int col = 0;
            size_t k = st;
            while (k < i) {
                size_t nk = next_cp(text, k);
                if (col == tw) {
                    Span s = {b, k};
                    v.push_back(s);
                    b = k;
                    col = 0;
                }
                k = nk;
                ++col;
            }
            Span s = {b, i};
            v.push_back(s);
            st = i + 1;
        }
    }
    return v;
}

int PromptBox::rows_for(int width) const {
    return std::max(1, std::min(max_rows, static_cast<int>(layout(width).size())));
}

gfx::ui::Extent PromptBox::preferredSize(int availableWidth, int) const {
    return gfx::ui::extent(availableWidth, rows_for(availableWidth) + 2);
}

void PromptBox::draw(Painter & p, const gfx::Theme & t, bool focused) {
    p.box(p.bounds(), focused ? t.dim : t.border, gfx::ui::Border::Rounded);
    const int mw = gfx::ui::richColumns(marker);
    const int x0 = 2 + mw;
    gfx::ui::drawRich(p, 2, 1, marker, t, t.dim);
    std::vector<Span> spans = layout(p.width());
    const int rows = std::max(1, p.height() - 2);
    size_t cur_line = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        bool last = i + 1 == spans.size();
        bool newline_end = spans[i].end < text.size() && text[spans[i].end] == '\n';
        if (cursor >= spans[i].begin && (cursor < spans[i].end || (cursor == spans[i].end && (last || newline_end)))) {
            cur_line = i;
            break;
        }
    }
    if (static_cast<int>(cur_line) < scroll_) scroll_ = static_cast<int>(cur_line);
    if (static_cast<int>(cur_line) >= scroll_ + rows) scroll_ = static_cast<int>(cur_line) - rows + 1;
    scroll_ = std::max(0, std::min(scroll_, std::max(0, static_cast<int>(spans.size()) - rows)));
    if (text.empty()) {
        p.text(x0, 1, gfx::ui::truncate(placeholder, std::max(0, p.width() - x0 - 1)), t.dim);
    } else {
        for (int y = 0; y < rows && scroll_ + y < static_cast<int>(spans.size()); ++y) {
            const Span & s = spans[static_cast<size_t>(scroll_ + y)];
            p.text(x0, 1 + y, text.substr(s.begin, s.end - s.begin), t.text);
        }
    }
    if (focused && app()) {
        const Span & s = spans[cur_line];
        int col = gfx::ui::columns(text.substr(s.begin, cursor - s.begin));
        app()->setCursor(p.area().x + x0 + col, p.area().y + 1 + static_cast<int>(cur_line) - scroll_);
    }
    if (scroll_ > 0) p.text(p.width() - 3, 0, "▲", t.dim);
    if (scroll_ + rows < static_cast<int>(spans.size())) p.text(p.width() - 3, p.height() - 1, "▼", t.dim);
}

void PromptBox::changed() {
    if (on_change) on_change();
}

void PromptBox::insert(const std::string & s) {
    std::string clean;
    clean.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (c == '\r') {
            if (i + 1 < s.size() && s[i + 1] == '\n') continue;
            c = '\n';
        }
        if (c == '\t') { clean += "    "; continue; }
        if (static_cast<unsigned char>(c) < 32 && c != '\n') continue;
        clean += c;
    }
    clean = gfx::ui::sanitize(clean, true);
    text.insert(cursor, clean);
    cursor += clean.size();
    changed();
}

void PromptBox::set_text(const std::string & s) {
    text = s;
    cursor = text.size();
    scroll_ = 0;
    changed();
}

void PromptBox::clear() { set_text(std::string()); }

void PromptBox::move_left() { cursor = prev_cp(text, cursor); }
void PromptBox::move_right() { cursor = next_cp(text, cursor); }

bool PromptBox::move_vertical(int direction) {
    std::vector<Span> spans = layout(bounds.width);
    size_t cur = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        bool last = i + 1 == spans.size();
        bool nl = spans[i].end < text.size() && text[spans[i].end] == '\n';
        if (cursor >= spans[i].begin && (cursor < spans[i].end || (cursor == spans[i].end && (last || nl)))) {
            cur = i;
            break;
        }
    }
    long target = static_cast<long>(cur) + direction;
    if (target < 0 || target >= static_cast<long>(spans.size())) return false;
    int col = gfx::ui::columns(text.substr(spans[cur].begin, cursor - spans[cur].begin));
    const Span & s = spans[static_cast<size_t>(target)];
    size_t pos = s.begin;
    for (int c = 0; c < col && pos < s.end; ++c) pos = next_cp(text, pos);
    cursor = pos;
    return true;
}

bool PromptBox::handle(const Event & e) {
    if (e.type == term::EventType::Mouse) return e.button == term::MouseButton::Left;
    if (e.type != term::EventType::Key) return false;
    const int k = e.key;
    if (k == term::KeyEnter) {
        if (e.shift || e.alt || e.ctrl) { insert("\n"); return true; }
        if (cursor > 0 && text[cursor - 1] == '\\') {
            text.erase(cursor - 1, 1);
            --cursor;
            insert("\n");
            return true;
        }
        if (on_submit) on_submit();
        return true;
    }
    if (k == term::KeyBackspace) {
        if (cursor == 0) return true;
        size_t from = prev_cp(text, cursor);
        if (e.alt || e.ctrl) {
            while (from > 0 && !word_char(text[from])) from = prev_cp(text, from);
            while (from > 0 && word_char(text[prev_cp(text, from)])) from = prev_cp(text, from);
        }
        text.erase(from, cursor - from);
        cursor = from;
        changed();
        return true;
    }
    if (k == term::KeyDelete || (e.ctrl && k == 'd' && !text.empty())) {
        if (cursor < text.size()) {
            text.erase(cursor, next_cp(text, cursor) - cursor);
            changed();
        }
        return true;
    }
    if (k == term::KeyLeft) {
        move_left();
        if (e.ctrl || e.alt) {
            while (cursor > 0 && !word_char(text[cursor])) move_left();
            while (cursor > 0 && word_char(text[prev_cp(text, cursor)])) move_left();
        }
        return true;
    }
    if (k == term::KeyRight) {
        move_right();
        if (e.ctrl || e.alt) {
            while (cursor < text.size() && word_char(text[cursor])) move_right();
        }
        return true;
    }
    if (e.alt && (k == 'b' || k == 'f')) {
        Event w = e;
        w.alt = false;
        w.ctrl = true;
        w.key = k == 'b' ? term::KeyLeft : term::KeyRight;
        return handle(w);
    }
    if (k == term::KeyHome || (e.ctrl && k == 'a')) {
        while (cursor > 0 && text[cursor - 1] != '\n') --cursor;
        return true;
    }
    if (k == term::KeyEnd || (e.ctrl && k == 'e')) {
        while (cursor < text.size() && text[cursor] != '\n') ++cursor;
        return true;
    }
    if (e.ctrl && k == 'k') {
        size_t end = cursor;
        while (end < text.size() && text[end] != '\n') ++end;
        if (end == cursor && end < text.size()) ++end;
        text.erase(cursor, end - cursor);
        changed();
        return true;
    }
    if (e.ctrl && k == 'u') {
        size_t b = cursor;
        while (b > 0 && text[b - 1] != '\n') --b;
        text.erase(b, cursor - b);
        cursor = b;
        changed();
        return true;
    }
    if (e.ctrl && k == 'w') {
        Event w = e;
        w.ctrl = false;
        w.alt = true;
        w.key = term::KeyBackspace;
        return handle(w);
    }
    if (k == term::KeyUp || k == term::KeyDown) {
        int dir = k == term::KeyUp ? -1 : 1;
        if (move_vertical(dir)) return true;
        if (on_history && on_history(dir)) return true;
        return true;
    }
    if (is_text_key(e)) {
        insert(utf8_of(k));
        return true;
    }
    return false;
}

// ------------------------------------------------------------------ TabBar --

TabBar::TabBar() : selected(0) {}

void TabBar::draw(Painter & p, const gfx::Theme & t, bool) {
    p.fill(t.panel);
    int x = 1;
    if (!brand.empty()) x += gfx::ui::drawRich(p, x, 0, brand, t, t.text) + 2;
    spans_.clear();
    for (size_t i = 0; i < tabs.size(); ++i) {
        std::string label = " " + tabs[i] + " ";
        int w = gfx::ui::columns(label);
        bool sel = static_cast<int>(i) == selected;
        if (sel) p.text(x, 0, label, t.accentText, t.accent, gfx::ui::Bold);
        else p.text(x, 0, label, t.dim);
        spans_.push_back(std::make_pair(x, w));
        x += w + 1;
    }
    if (!right.empty()) {
        int rw = gfx::ui::richColumns(right);
        int rx = p.width() - rw - 1;
        if (rx > x) gfx::ui::drawRich(p, rx, 0, right, t, t.dim);
    }
}

bool TabBar::handle(const Event & e) {
    if (e.type != term::EventType::Mouse || e.action != term::MouseAction::Press ||
        e.button != term::MouseButton::Left)
        return false;
    for (size_t i = 0; i < spans_.size(); ++i) {
        if (e.x >= spans_[i].first && e.x < spans_[i].first + spans_[i].second) {
            if (on_pick) on_pick(static_cast<int>(i));
            return true;
        }
    }
    return false;
}

// ------------------------------------------------------------ ChoiceDialog --

ChoiceDialog::ChoiceDialog() : selected(0), accent(gfx::rgb(255, 255, 255)), body_rows_(0), scroll_(0) {}

void ChoiceDialog::place(const Rect & screen) {
    const int w = std::max(20, std::min(kDialogMaxWidth, screen.width - 2 * kDialogMargin));
    rows_.clear();
    if (body) body(rows_, w - 4);
    const int fixed_rows = 2 + 1 + 1 + 1 + static_cast<int>(choices.size()) + 1 + 1;
    const int room = std::max(1, screen.height - 2 * kDialogMargin - fixed_rows);
    body_rows_ = std::min(static_cast<int>(rows_.size()), room);
    scroll_ = 0;
    const int h = fixed_rows + body_rows_;
    bounds = gfx::ui::centered(screen, w, std::min(h, screen.height));
}

void ChoiceDialog::close(int index) {
    std::function<void(int)> cb = on_close;
    if (app()) app()->closePopup(*this);
    if (cb) cb(index);
}

void ChoiceDialog::draw(Painter & p, const gfx::Theme & t, bool) {
    dialog_frame(p, t, title, accent);
    int y = 2;
    for (int i = 0; i < body_rows_ && scroll_ + i < static_cast<int>(rows_.size()); ++i) {
        const ChatRow & r = rows_[static_cast<size_t>(scroll_ + i)];
        if (r.fill) p.fill(rect(2 + r.indent, y, p.width() - 4 - r.indent, 1), r.bg);
        gfx::ui::drawRichLine(p, 2 + r.indent, y, r.line, t, t.text);
        ++y;
    }
    if (static_cast<int>(rows_.size()) > body_rows_)
        p.text(p.width() - 12, 1, scroll_ > 0 ? "PgUp ▲" : "PgDn ▼", t.dim);
    ++y;
    p.text(2, y++, gfx::ui::truncate(question, p.width() - 4), t.text, gfx::ui::Bold);
    for (size_t i = 0; i < choices.size(); ++i) {
        bool sel = static_cast<int>(i) == selected;
        std::string line = (sel ? "❯ " : "  ") + std::to_string(i + 1) + ". " + choices[i];
        p.text(2, y++, gfx::ui::truncate(line, p.width() - 4), sel ? accent : t.text, sel ? gfx::ui::Bold : 0);
    }
    ++y;
    p.text(2, y, "Enter to select · ↑↓ to move · Esc to cancel", t.dim);
}

bool ChoiceDialog::handle(const Event & e) {
    const int n = static_cast<int>(choices.size());
    if (e.type == term::EventType::Mouse) {
        if (e.action == term::MouseAction::Press && e.button == term::MouseButton::Left) {
            int first = 2 + body_rows_ + 2;
            int idx = e.y - first;
            if (idx >= 0 && idx < n) close(idx);
        } else if (e.button == term::MouseButton::WheelUp) {
            scroll_ = std::max(0, scroll_ - kWheelStep);
        } else if (e.button == term::MouseButton::WheelDown) {
            scroll_ = std::max(0, std::min(static_cast<int>(rows_.size()) - body_rows_, scroll_ + kWheelStep));
        }
        return true;
    }
    if (e.type != term::EventType::Key) return true;
    if (e.key == term::KeyUp || e.key == term::KeyBackTab) selected = (selected + n - 1) % std::max(1, n);
    else if (e.key == term::KeyDown || e.key == term::KeyTab) selected = (selected + 1) % std::max(1, n);
    else if (e.key == term::KeyPageUp) scroll_ = std::max(0, scroll_ - std::max(1, body_rows_ - 1));
    else if (e.key == term::KeyPageDown)
        scroll_ = std::max(0, std::min(static_cast<int>(rows_.size()) - body_rows_, scroll_ + std::max(1, body_rows_ - 1)));
    else if (e.key == term::KeyEnter) close(selected);
    else if (e.key == term::KeyEscape || (e.ctrl && e.key == 'c')) close(-1);
    else if (e.key >= '1' && e.key < '1' + n && !e.ctrl && !e.alt) close(e.key - '1');
    return true;
}

// ---------------------------------------------------------- QuestionDialog --

QuestionDialog::QuestionDialog() : index_(0), selected_(0), typing_(false) {}

void QuestionDialog::start(const std::vector<Question> & qs) {
    qs_ = qs;
    answers_.assign(qs_.size(), std::vector<std::string>());
    checked_.clear();
    for (size_t i = 0; i < qs_.size(); ++i) checked_.push_back(std::vector<bool>(qs_[i].options.size(), false));
    index_ = 0;
    selected_ = 0;
    typing_ = false;
    typed_.clear();
}

int QuestionDialog::option_count() const {
    if (index_ >= qs_.size()) return 0;
    return static_cast<int>(qs_[index_].options.size()) + (qs_[index_].custom ? 1 : 0);
}

void QuestionDialog::place(const Rect & screen) {
    const int w = std::max(24, std::min(kDialogMaxWidth, screen.width - 2 * kDialogMargin));
    int h = 0;
    for (size_t i = 0; i < qs_.size(); ++i) {
        int qh = static_cast<int>(gfx::ui::wrap(qs_[i].text, w - 4).size());
        for (size_t k = 0; k < qs_[i].options.size(); ++k) qh += qs_[i].options[k].second.empty() ? 1 : 2;
        qh += qs_[i].custom ? 1 : 0;
        h = std::max(h, qh);
    }
    h += 2 + 2 + 2 + 1;
    bounds = gfx::ui::centered(screen, w, std::min(h, screen.height));
}

void QuestionDialog::cancel() {
    std::function<void(bool, const std::vector<std::vector<std::string>> &)> cb = on_close;
    if (app()) app()->closePopup(*this);
    if (cb) cb(false, answers_);
}

void QuestionDialog::commit_current() {
    if (index_ + 1 < qs_.size()) {
        ++index_;
        selected_ = 0;
        typing_ = false;
        typed_.clear();
        return;
    }
    std::function<void(bool, const std::vector<std::vector<std::string>> &)> cb = on_close;
    std::vector<std::vector<std::string>> answers = answers_;
    if (app()) app()->closePopup(*this);
    if (cb) cb(true, answers);
}

void QuestionDialog::draw(Painter & p, const gfx::Theme & t, bool) {
    if (index_ >= qs_.size()) return;
    const Question & q = qs_[index_];
    std::string title = "Question " + std::to_string(index_ + 1) + " of " + std::to_string(qs_.size());
    if (!q.header.empty()) title += " · " + q.header;
    dialog_frame(p, t, title, t.accent);
    int y = 2;
    std::vector<std::string> lines = gfx::ui::wrap(q.text, p.width() - 4);
    for (size_t i = 0; i < lines.size(); ++i) p.text(2, y++, lines[i], t.text, gfx::ui::Bold);
    ++y;
    const int n = option_count();
    for (int i = 0; i < n && y < p.height() - 2; ++i) {
        bool sel = i == selected_;
        bool custom_row = i == static_cast<int>(q.options.size());
        std::string label = custom_row ? (typing_ ? typed_ : std::string("Type something…")) : q.options[static_cast<size_t>(i)].first;
        std::string box;
        if (q.multiple && !custom_row) box = checked_[index_][static_cast<size_t>(i)] ? "[✓] " : "[ ] ";
        std::string line = (sel ? "❯ " : "  ") + std::to_string(i + 1) + ". " + box + label;
        Rgb c = sel ? t.accent : (custom_row && !typing_ ? t.dim : t.text);
        int w = p.text(2, y, gfx::ui::truncate(line, p.width() - 4), c, sel ? gfx::ui::Bold : 0);
        if (custom_row && typing_ && sel && app()) app()->setCursor(p.area().x + 2 + w, p.area().y + y);
        ++y;
        if (!custom_row && !q.options[static_cast<size_t>(i)].second.empty() && y < p.height() - 2)
            p.text(7, y++, gfx::ui::truncate(q.options[static_cast<size_t>(i)].second, p.width() - 9), t.dim);
    }
    std::string hint = typing_ ? "Enter to confirm · Esc to stop typing"
                     : q.multiple ? "Space to toggle · Enter to confirm · ←→ questions · Esc to dismiss"
                                  : "Enter to select · ←→ questions · Esc to dismiss";
    p.text(2, p.height() - 2, gfx::ui::truncate(hint, p.width() - 4), t.dim);
}

bool QuestionDialog::handle(const Event & e) {
    if (index_ >= qs_.size()) return true;
    const Question & q = qs_[index_];
    const int n = option_count();
    if (e.type != term::EventType::Key) return true;
    if (typing_) {
        if (e.key == term::KeyEscape) typing_ = false;
        else if (e.key == term::KeyEnter) {
            if (!typed_.empty()) {
                answers_[index_].assign(1, typed_);
                commit_current();
            }
        } else if (e.key == term::KeyBackspace) {
            if (!typed_.empty()) pop_backspace(typed_);
        } else if (is_text_key(e)) {
            typed_ += utf8_of(e.key);
        }
        return true;
    }
    if (e.key == term::KeyUp) selected_ = (selected_ + n - 1) % std::max(1, n);
    else if (e.key == term::KeyDown || e.key == term::KeyTab) selected_ = (selected_ + 1) % std::max(1, n);
    else if (e.key == term::KeyLeft && index_ > 0) { --index_; selected_ = 0; }
    else if (e.key == term::KeyRight && index_ + 1 < qs_.size()) { ++index_; selected_ = 0; }
    else if (e.key == term::KeyEscape || (e.ctrl && e.key == 'c')) cancel();
    else if (e.key == ' ' && q.multiple && selected_ < static_cast<int>(q.options.size())) {
        std::vector<bool> & c = checked_[index_];
        c[static_cast<size_t>(selected_)] = !c[static_cast<size_t>(selected_)];
    } else if (e.key == term::KeyEnter || (e.key >= '1' && e.key < '1' + n && !e.ctrl && !e.alt)) {
        if (e.key != term::KeyEnter) selected_ = e.key - '1';
        if (selected_ == static_cast<int>(q.options.size())) {
            typing_ = true;
            return true;
        }
        std::vector<std::string> pick;
        if (q.multiple) {
            for (size_t i = 0; i < q.options.size(); ++i)
                if (checked_[index_][i]) pick.push_back(q.options[i].first);
        }
        if (pick.empty()) pick.push_back(q.options[static_cast<size_t>(selected_)].first);
        answers_[index_] = pick;
        commit_current();
    }
    return true;
}

// ------------------------------------------------------------ PickerDialog --

PickerDialog::PickerDialog() : selected_(0), top_(0) {}

void PickerDialog::start(int initial) {
    filter_.clear();
    refilter();
    selected_ = 0;
    for (size_t i = 0; i < shown_.size(); ++i)
        if (shown_[i] == initial) selected_ = static_cast<int>(i);
    top_ = 0;
}

void PickerDialog::refilter() {
    std::vector<std::pair<int, int>> scored;
    for (size_t i = 0; i < items.size(); ++i) {
        int s = fuzzy_score(filter_, items[i].first + " " + items[i].second);
        if (s >= 0) scored.push_back(std::make_pair(filter_.empty() ? -static_cast<int>(i) : s, static_cast<int>(i)));
    }
    std::stable_sort(scored.begin(), scored.end(),
                     [](const std::pair<int, int> & a, const std::pair<int, int> & b) { return a.first > b.first; });
    shown_.clear();
    for (size_t i = 0; i < scored.size(); ++i) shown_.push_back(scored[i].second);
    selected_ = 0;
    top_ = 0;
}

void PickerDialog::place(const Rect & screen) {
    const int w = std::max(24, std::min(kPickerMaxWidth, screen.width - 2 * kDialogMargin));
    const int h = std::min(screen.height - 2, static_cast<int>(items.size()) + 6);
    bounds = gfx::ui::centered(screen, w, std::max(7, h));
}

void PickerDialog::draw(Painter & p, const gfx::Theme & t, bool) {
    dialog_frame(p, t, title, t.accent);
    int w = p.text(2, 1, "> ", t.dim);
    int fw = p.text(2 + w, 1, filter_.empty() ? std::string() : filter_, t.text);
    if (filter_.empty()) p.text(2 + w, 1, "type to filter", t.dim);
    if (app()) app()->setCursor(p.area().x + 2 + w + fw, p.area().y + 1);
    const int list_h = p.height() - 4;
    if (selected_ < top_) top_ = selected_;
    if (selected_ >= top_ + list_h) top_ = selected_ - list_h + 1;
    for (int i = 0; i < list_h && top_ + i < static_cast<int>(shown_.size()); ++i) {
        const int idx = shown_[static_cast<size_t>(top_ + i)];
        const bool sel = top_ + i == selected_;
        const int y = 3 + i;
        if (sel) p.fill(rect(1, y, p.width() - 2, 1), t.accent);
        Rgb fgc = sel ? t.accentText : t.text;
        int lw = p.text(2, y, gfx::ui::truncate(items[static_cast<size_t>(idx)].first, p.width() - 4), fgc,
                        sel ? gfx::ui::Bold : 0);
        const std::string & d = items[static_cast<size_t>(idx)].second;
        int room = p.width() - 4 - lw - 2;
        if (!d.empty() && room > 4) {
            std::string dd = gfx::ui::truncate(d, room);
            p.text(p.width() - 2 - gfx::ui::columns(dd), y, dd, sel ? t.accentText : t.dim);
        }
    }
    if (shown_.empty()) p.text(2, 3, "no match", t.dim);
}

bool PickerDialog::handle(const Event & e) {
    if (e.type == term::EventType::Mouse) {
        if (e.action == term::MouseAction::Press && e.button == term::MouseButton::Left) {
            int row = e.y - 3 + top_;
            if (row >= 0 && row < static_cast<int>(shown_.size())) {
                std::function<void(int)> cb = on_pick;
                int idx = shown_[static_cast<size_t>(row)];
                if (app()) app()->closePopup(*this);
                if (cb) cb(idx);
            }
        } else if (e.button == term::MouseButton::WheelUp) {
            selected_ = std::max(0, selected_ - 1);
        } else if (e.button == term::MouseButton::WheelDown) {
            selected_ = std::min(static_cast<int>(shown_.size()) - 1, selected_ + 1);
        }
        return true;
    }
    if (e.type != term::EventType::Key) return true;
    const int n = static_cast<int>(shown_.size());
    const int page = std::max(1, bounds.height - 5);
    if (e.key == term::KeyUp) selected_ = std::max(0, selected_ - 1);
    else if (e.key == term::KeyDown || e.key == term::KeyTab) selected_ = std::min(n - 1, selected_ + 1);
    else if (e.key == term::KeyPageUp) selected_ = std::max(0, selected_ - page);
    else if (e.key == term::KeyPageDown) selected_ = std::min(n - 1, selected_ + page);
    else if (e.key == term::KeyEscape || (e.ctrl && e.key == 'c')) {
        std::function<void(int)> cb = on_pick;
        if (app()) app()->closePopup(*this);
        if (cb) cb(-1);
    } else if (e.key == term::KeyEnter) {
        std::function<void(int)> cb = on_pick;
        int idx = n > 0 && selected_ >= 0 ? shown_[static_cast<size_t>(selected_)] : -1;
        if (idx < 0) return true;
        if (app()) app()->closePopup(*this);
        if (cb) cb(idx);
    } else if (e.key == term::KeyBackspace) {
        if (!filter_.empty()) {
            pop_backspace(filter_);
            refilter();
        }
    } else if (is_text_key(e)) {
        filter_ += utf8_of(e.key);
        refilter();
    }
    if (selected_ < 0) selected_ = 0;
    return true;
}

// -------------------------------------------------------------- TextDialog --

TextDialog::TextDialog() : masked(false) {}

void TextDialog::place(const Rect & screen) {
    const int w = std::max(24, std::min(kPickerMaxWidth, screen.width - 2 * kDialogMargin));
    bounds = gfx::ui::centered(screen, w, hint.empty() ? 7 : 8);
}

void TextDialog::draw(Painter & p, const gfx::Theme & t, bool) {
    dialog_frame(p, t, title, t.accent);
    p.text(2, 2, gfx::ui::truncate(label, p.width() - 4), t.text, gfx::ui::Bold);
    const int fw = p.width() - 4;
    p.fill(rect(2, 3, fw, 1), t.background);
    std::string shown = masked ? std::string() : value;
    if (masked)
        for (int i = 0; i < gfx::ui::columns(value); ++i) shown += "•";
    int over = gfx::ui::columns(shown) - (fw - 1);
    if (over > 0) {
        size_t pos = 0;
        for (int i = 0; i < over; ++i) pos = next_cp(shown, pos);
        shown = shown.substr(pos);
    }
    int w = p.text(2, 3, shown, t.text);
    if (app()) app()->setCursor(p.area().x + 2 + w, p.area().y + 3);
    if (!hint.empty()) p.text(2, 5, gfx::ui::truncate(hint, p.width() - 4), t.dim);
    p.text(2, p.height() - 2, "Enter to confirm · Esc to cancel", t.dim);
}

bool TextDialog::handle(const Event & e) {
    if (e.type != term::EventType::Key) return true;
    if (e.key == term::KeyEnter || e.key == term::KeyEscape || (e.ctrl && e.key == 'c')) {
        bool ok = e.key == term::KeyEnter;
        std::function<void(bool, const std::string &)> cb = on_close;
        std::string v = value;
        if (app()) app()->closePopup(*this);
        if (cb) cb(ok, v);
    } else if (e.key == term::KeyBackspace) {
        if (!value.empty()) pop_backspace(value);
    } else if (e.ctrl && e.key == 'u') {
        value.clear();
    } else if (is_text_key(e)) {
        value += utf8_of(e.key);
    }
    return true;
}

}  // namespace easy_code
