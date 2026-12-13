// easy-code — Graphicx widgets the stock toolkit does not have: the
// conversation view, the multi-line prompt, the modal choice / question /
// picker dialogs, the page tab bar, plus the markdown and diff renderers
// that turn model output into Graphicx rich-text rows.
#pragma once

#include <graphicx/tui.h>

#include <functional>
#include <string>
#include <vector>

namespace easy_code {

// Colours beyond gfx::Theme (message panels, diffs, tool names).
struct Palette {
    gfx::Rgb element;     // user message / prompt / code background
    gfx::Rgb secondary;   // tool names, links, file paths
    gfx::Rgb add_bg, rem_bg;
    gfx::Rgb add_fg, rem_fg;
};

bool make_theme(const std::string & name, gfx::Theme & theme, Palette & pal);
std::vector<std::string> theme_names();

std::string fg_tag(gfx::Rgb c);   // "[#rrggbb]"
std::string bg_tag(gfx::Rgb c);   // "[on #rrggbb]"

// One rendered row of the conversation: rich text at `indent`, optionally
// on a background that fills the row from `indent` to the right edge.
struct ChatRow {
    gfx::ui::RichLine line;
    int      indent = 0;
    bool     fill   = false;
    gfx::Rgb bg     = gfx::rgb(0, 0, 0);
};
typedef std::vector<ChatRow> ChatRows;

// Word-wraps `markup` into rows `width` columns wide (indent excluded).
// `first` / `next` are markup prefixes for the first / following rows
// (hanging indents, gutters); their width is taken from `width`.
void add_wrapped(ChatRows & out, const std::string & markup, int width, int indent,
                 const std::string & first = std::string(),
                 const std::string & next  = std::string(),
                 bool fill = false, gfx::Rgb bg = gfx::rgb(0, 0, 0));
void add_blank(ChatRows & out, bool fill = false, gfx::Rgb bg = gfx::rgb(0, 0, 0), int indent = 0);

std::string inline_markdown(const std::string & text, const Palette & pal);
void add_markdown(ChatRows & out, const std::string & md, int width, int indent,
                  const Palette & pal, const gfx::Theme & theme);
void add_diff(ChatRows & out, const std::string & old_text, const std::string & new_text,
              int width, int indent, const Palette & pal, const gfx::Theme & theme,
              int max_rows, int first_line = 1);

std::string plain_text(const std::string & text);   // sanitized, tabs expanded
int fuzzy_score(const std::string & pattern, const std::string & text);

// ---------------------------------------------------------------- ChatView --

class ChatView : public gfx::ui::Widget {
public:
    ChatView();
    void set_rows(ChatRows rows);
    const ChatRows & rows() const { return rows_; }
    void scroll_by(int delta);
    void page(int direction);
    void to_top();
    void follow();
    bool following() const { return follow_; }
    int  content_width() const;   // columns available to rows (scroll bar excluded)
    bool focusable() const { return true; }
    bool focusOnClick() const { return false; }
    void draw(gfx::ui::Painter & p, const gfx::Theme & t, bool focused);
    bool handle(const gfx::ui::Event & e);
private:
    void clamp();
    ChatRows rows_;
    int  top_;
    bool follow_;
};

// --------------------------------------------------------------- PromptBox --

class PromptBox : public gfx::ui::Widget {
public:
    PromptBox();
    std::string text;
    size_t      cursor;          // byte offset into text
    std::string placeholder;
    std::string marker;          // markup drawn before the first row ("> ")
    int         max_rows;
    gfx::Rgb    background;
    std::function<void()>             on_submit;
    std::function<void()>             on_change;
    std::function<bool(int)>          on_history;   // -1 older / +1 newer; true = handled

    void insert(const std::string & s);
    void set_text(const std::string & s);
    void clear();
    int  rows_for(int width) const;
    gfx::ui::Extent preferredSize(int availableWidth, int availableHeight) const;
    bool focusable() const { return true; }
    void draw(gfx::ui::Painter & p, const gfx::Theme & t, bool focused);
    bool handle(const gfx::ui::Event & e);
private:
    struct Span { size_t begin, end; };
    std::vector<Span> layout(int width) const;
    int  text_width(int width) const;
    void changed();
    void move_left();
    void move_right();
    bool move_vertical(int direction);
    int  scroll_;
};

// ----------------------------------------------------------------- TabBar --

class TabBar : public gfx::ui::Widget {
public:
    TabBar();
    std::string brand;                    // markup at the left
    std::vector<std::string> tabs;        // "Chat (F1)" ...
    std::string right;                    // markup at the right
    int selected;
    std::function<void(int)> on_pick;
    gfx::ui::Extent preferredSize(int availableWidth, int) const { return gfx::ui::extent(availableWidth, 1); }
    void draw(gfx::ui::Painter & p, const gfx::Theme & t, bool focused);
    bool handle(const gfx::ui::Event & e);
private:
    std::vector<std::pair<int, int>> spans_;   // x, width per tab
};

// ------------------------------------------------------------- ChoiceDialog --
// Modal: a title, a body (rows built for the dialog's width) and numbered
// choices. Enter / digit picks, Esc returns -1.

class ChoiceDialog : public gfx::ui::Widget {
public:
    ChoiceDialog();
    std::string title;
    std::string question;
    std::vector<std::string> choices;
    int  selected;
    gfx::Rgb accent;
    std::function<void(ChatRows &, int width)> body;
    std::function<void(int)> on_close;
    void place(const gfx::Rect & screen);
    bool focusable() const { return true; }
    void draw(gfx::ui::Painter & p, const gfx::Theme & t, bool focused);
    bool handle(const gfx::ui::Event & e);
private:
    void close(int index);
    ChatRows rows_;
    int body_rows_;
    int scroll_;
};

// ----------------------------------------------------------- QuestionDialog --

struct Question {
    std::string text;
    std::string header;
    bool multiple = false;
    bool custom   = true;
    std::vector<std::pair<std::string, std::string>> options;   // label, description
};

class QuestionDialog : public gfx::ui::Widget {
public:
    QuestionDialog();
    void start(const std::vector<Question> & qs);
    std::function<void(bool ok, const std::vector<std::vector<std::string>> & answers)> on_close;
    void place(const gfx::Rect & screen);
    bool focusable() const { return true; }
    void draw(gfx::ui::Painter & p, const gfx::Theme & t, bool focused);
    bool handle(const gfx::ui::Event & e);
    void cancel();
private:
    int  option_count() const;
    void commit_current();
    std::vector<Question> qs_;
    std::vector<std::vector<std::string>> answers_;
    std::vector<std::vector<bool>> checked_;
    size_t index_;
    int    selected_;
    bool   typing_;
    std::string typed_;
};

// ------------------------------------------------------------- PickerDialog --

class PickerDialog : public gfx::ui::Widget {
public:
    PickerDialog();
    std::string title;
    std::vector<std::pair<std::string, std::string>> items;   // label, detail
    std::function<void(int)> on_pick;   // index into items; -1 = cancelled
    void start(int initial = 0);
    void place(const gfx::Rect & screen);
    bool focusable() const { return true; }
    void draw(gfx::ui::Painter & p, const gfx::Theme & t, bool focused);
    bool handle(const gfx::ui::Event & e);
private:
    void refilter();
    std::string filter_;
    std::vector<int> shown_;
    int selected_;
    int top_;
};

// ------------------------------------------------------------- TextDialog --
// Modal single-line input (masked for passwords). Enter = ok, Esc = cancel.

class TextDialog : public gfx::ui::Widget {
public:
    TextDialog();
    std::string title, label, value, hint;
    bool masked;
    std::function<void(bool ok, const std::string & value)> on_close;
    void place(const gfx::Rect & screen);
    bool focusable() const { return true; }
    void draw(gfx::ui::Painter & p, const gfx::Theme & t, bool focused);
    bool handle(const gfx::ui::Event & e);
};

}  // namespace easy_code
