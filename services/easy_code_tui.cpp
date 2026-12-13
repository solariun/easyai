// easy-code — the full-screen application on Graphicx.
//
// Threads: the interface thread owns every widget and the conversation
// model; the worker thread runs one model turn (Client::chat) at a time.
// The worker never touches the model: it posts closures to a queue and
// wakes the interface through a pipe. A tool call that needs the user's
// permission (or the question tool) blocks the worker on a condition
// variable until the interface answers. See spec.md "easy-code".
#include "easy_code_tui.hpp"

#include "easyai/client.hpp"
#include "easyai/config.hpp"
#include "easyai/plan.hpp"
#include "easyai/tool.hpp"
#include "easyai/tui.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <unordered_map>

#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <termios.h>
#include <unistd.h>

namespace easy_code {

namespace stdfs = std::filesystem;
namespace term  = gfx::terminal;
using gfx::Rgb;
using gfx::ui::Event;

namespace {

// ----------------------------------------------------------- constants --

const int    kSpinIntervalMs     = 100;
const int    kNoticeIntervalMs   = 250;
const int    kModelsIntervalMs   = 1000;
const int    kEscapeWaitMs       = 30;
const int    kQuitWindowMs       = 2000;
const int    kBashCollapseLines  = 10;
const int    kResultCollapse     = 3;
const int    kWriteCollapseLines = 8;
const int    kDiffCollapseRows   = 24;
const int    kDialogPreviewRows  = 400;
const size_t kShellOutputCap     = 16 * 1024;
const size_t kFileScanCap        = 5000;
const size_t kHistoryMax         = 500;
const int    kCompletionRows     = 8;
const size_t kPreviewFileMax     = 1024 * 1024;
const size_t kPasteMax           = 4 * 1024 * 1024;
const size_t kReadChunk          = 4096;
const double kNoticeSeconds      = 4;
const double kLongNoticeSeconds  = 7;
const int    kPromptMaxRows      = 8;
const int    kLayoutPasses       = 2;
const int    kSizeKey            = 100000;

const char * const kSpinFrames[] = {"·", "✢", "✳", "✶", "✻", "✽", "✻", "✶", "✳", "✢"};
const int kSpinFrameCount = 10;
const char * const kToolSpin[] = {"◐", "◓", "◑", "◒"};
const int kToolSpinCount = 4;

long long now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

std::string trim(const std::string & s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return std::string();
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::string first_line(const std::string & s) {
    size_t e = s.find('\n');
    return e == std::string::npos ? s : s.substr(0, e);
}

int count_lines(const std::string & s) {
    if (s.empty()) return 0;
    int n = 1;
    for (size_t i = 0; i < s.size(); ++i)
        if (s[i] == '\n' && i + 1 < s.size()) ++n;
    return n;
}

std::string esc(const std::string & s) { return gfx::ui::escapeRich(plain_text(s)); }

// A command a "don't ask again" answer may cover: one program, no chaining,
// substitution, redirection or second line ("ls && rm -rf ~" never matches
// an allowed "ls").
bool simple_command(const std::string & cmd) {
    return cmd.find_first_of(";&|`$<>\n\\") == std::string::npos;
}

std::string command_word(const std::string & cmd) {
    std::string c = trim(cmd);
    return c.substr(0, c.find_first_of(" \t"));
}

std::string arg_s(const std::string & json, const char * key) {
    std::string v;
    easyai::args::get_string(json, key, v);
    return v;
}

std::string home_dir() {
    const char * h = std::getenv("HOME");
    return h ? std::string(h) : std::string();
}

std::string abbreviate_home(const std::string & p) {
    std::string h = home_dir();
    if (!h.empty() && p.compare(0, h.size(), h) == 0 && (p.size() == h.size() || p[h.size()] == '/'))
        return "~" + p.substr(h.size());
    return p;
}

std::string fmt_count(long long v) {
    char b[32];
    if (v >= 1000000) std::snprintf(b, sizeof b, "%.1fM", v / 1e6);
    else if (v >= 1000) std::snprintf(b, sizeof b, "%.1fk", v / 1e3);
    else std::snprintf(b, sizeof b, "%lld", v);
    return b;
}

std::string fmt_secs(long long ms) {
    long long s = ms / 1000;
    char b[32];
    if (s >= 3600) std::snprintf(b, sizeof b, "%lldh %lldm", s / 3600, (s % 3600) / 60);
    else if (s >= 60) std::snprintf(b, sizeof b, "%lldm %llds", s / 60, s % 60);
    else std::snprintf(b, sizeof b, "%llds", s);
    return b;
}

bool read_file(const std::string & path, std::string & out, size_t cap) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    if (out.size() > cap) out.resize(cap);
    return true;
}

std::string tool_file(const std::string & work_dir, const std::string & args) {
    std::string rel = arg_s(args, "path");
    if (rel.empty()) rel = arg_s(args, "filePath");
    while (!rel.empty() && rel[0] == '/') rel.erase(0, 1);
    return work_dir + "/" + rel;
}

int line_of(const std::string & text, const std::string & needle) {
    const size_t at = needle.empty() ? std::string::npos : text.find(needle);
    if (at == std::string::npos) return 1;
    return 1 + static_cast<int>(std::count(text.begin(), text.begin() + static_cast<long>(at), '\n'));
}

bool write_file_atomic(const std::string & path, const std::string & data, mode_t mode, std::string & err) {
    stdfs::path p(path);
    std::error_code ec;
    if (p.has_parent_path()) stdfs::create_directories(p.parent_path(), ec);
    std::string tmp = path + ".tmp." + std::to_string(::getpid());
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, mode);
    if (fd < 0) { err = tmp + ": " + std::strerror(errno); return false; }
    size_t off = 0;
    while (off < data.size()) {
        ssize_t n = ::write(fd, data.data() + off, data.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            err = std::strerror(errno);
            ::close(fd);
            ::unlink(tmp.c_str());
            return false;
        }
        off += static_cast<size_t>(n);
    }
    ::fchmod(fd, mode);
    ::close(fd);
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        err = path + ": " + std::strerror(errno);
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

// Sets / removes `key = value` lines in one INI section, keeping every other
// line (comments included). An empty value removes the key.
bool ini_write_keys(const std::string & path, const std::string & section,
                    const std::vector<std::pair<std::string, std::string>> & kv, std::string & err) {
    std::string body;
    read_file(path, body, static_cast<size_t>(-1));
    std::vector<std::string> lines;
    {
        std::istringstream ss(body);
        std::string l;
        while (std::getline(ss, l)) lines.push_back(l);
    }
    auto key_of = [](const std::string & l) -> std::string {
        std::string t = trim(l);
        if (t.empty() || t[0] == '#' || t[0] == ';' || t[0] == '[') return std::string();
        size_t eq = t.find('=');
        return eq == std::string::npos ? std::string() : trim(t.substr(0, eq));
    };
    long sec_begin = -1, sec_end = static_cast<long>(lines.size());
    for (size_t i = 0; i < lines.size(); ++i) {
        std::string t = trim(lines[i]);
        if (t.size() > 2 && t[0] == '[' && t.back() == ']') {
            if (sec_begin >= 0) { sec_end = static_cast<long>(i); break; }
            if (trim(t.substr(1, t.size() - 2)) == section) sec_begin = static_cast<long>(i);
        }
    }
    if (sec_begin < 0) {
        if (!lines.empty() && !trim(lines.back()).empty()) lines.push_back(std::string());
        lines.push_back("[" + section + "]");
        sec_begin = static_cast<long>(lines.size()) - 1;
        sec_end = static_cast<long>(lines.size());
    }
    for (size_t k = 0; k < kv.size(); ++k) {
        bool done = false;
        for (long i = sec_end - 1; i > sec_begin; --i) {
            if (key_of(lines[static_cast<size_t>(i)]) != kv[k].first) continue;
            if (kv[k].second.empty()) {
                lines.erase(lines.begin() + i);
                --sec_end;
            } else {
                lines[static_cast<size_t>(i)] = kv[k].first + " = " + kv[k].second;
            }
            done = true;
            break;
        }
        if (!done && !kv[k].second.empty()) {
            long at = sec_end;
            while (at - 1 > sec_begin && trim(lines[static_cast<size_t>(at - 1)]).empty()) --at;
            lines.insert(lines.begin() + at, kv[k].first + " = " + kv[k].second);
            ++sec_end;
        }
    }
    std::string out;
    for (size_t i = 0; i < lines.size(); ++i) out += lines[i] + "\n";
    return write_file_atomic(path, out, S_IRUSR | S_IWUSR, err);
}

std::vector<std::string> scan_files(const std::string & root, size_t cap) {
    static const char * const kSkip[] = {".git", "node_modules", "build", "dist", ".cache", "target",
                                         "__pycache__", ".venv", "venv", ".idea", ".vscode"};
    std::vector<std::string> out;
    std::error_code ec;
    stdfs::recursive_directory_iterator it(root, stdfs::directory_options::skip_permission_denied, ec);
    if (ec) return out;
    const stdfs::recursive_directory_iterator end;
    while (it != end) {
        std::error_code q;
        std::string base = it->path().filename().string();
        bool skip = false;
        for (size_t i = 0; i < sizeof kSkip / sizeof kSkip[0]; ++i)
            if (base == kSkip[i]) skip = true;
        if (skip && it->is_directory(q)) {
            it.disable_recursion_pending();
        } else if (!skip && it->is_regular_file(q)) {
            std::string rel = stdfs::relative(it->path(), root, q).generic_string();
            if (!q && !rel.empty()) out.push_back(rel);
            if (out.size() >= cap) break;
        }
        it.increment(q);
        if (q) break;
    }
    std::sort(out.begin(), out.end());
    return out;
}

// --------------------------------------------------------------- signals --

int g_wake_fd[2] = {-1, -1};
volatile std::sig_atomic_t g_resized   = 0;
volatile std::sig_atomic_t g_terminate = 0;

void wake_write() {
    if (g_wake_fd[1] >= 0) {
        char c = 1;
        ssize_t n = ::write(g_wake_fd[1], &c, 1);
        (void)n;
    }
}

void on_winch(int) {
    g_resized = 1;
    wake_write();
}

void on_terminate(int) {
    g_terminate = 1;
    wake_write();
}

// ------------------------------------------------------------- model --

enum class Mode { Ask = 0, Edits, Plan, Auto };

Mode mode_of(const std::string & s) {
    if (s == "edits" || s == "accept-edits" || s == "acceptEdits") return Mode::Edits;
    if (s == "plan") return Mode::Plan;
    if (s == "auto" || s == "bypass") return Mode::Auto;
    return Mode::Ask;
}

const char * mode_name(Mode m) {
    switch (m) {
        case Mode::Edits: return "edits";
        case Mode::Plan:  return "plan";
        case Mode::Auto:  return "auto";
        default:          return "ask";
    }
}

enum class ToolClass { Safe, Edit, Shell, External };
enum class ToolState { Running, Done, Error, Denied };

struct ToolCell {
    int id = 0;
    std::string name;
    std::string args;
    std::string result;
    ToolState state = ToolState::Running;
    long long t0 = 0, t1 = 0;
    int first_line = 1;
    std::vector<easyai::PlanItem> plan;
};

enum class PartKind { Text, Reasoning, Tool };

struct Part {
    PartKind kind = PartKind::Text;
    std::string text;
    ToolCell tool;
    long long t0 = 0, t1 = 0;
};

struct Message {
    enum Role { User, Assistant, Info, Error, Shell };
    Role role = Info;
    std::vector<Part> parts;
    bool done = false;
    bool interrupted = false;
    bool queued = false;
    std::string error;
    int rev = 0;
    // render cache
    int cache_rev = -1, cache_width = -1, cache_gen = -1, cache_spin = -1;
    ChatRows cache;
};

struct Decision {
    std::mutex m;
    std::condition_variable cv;
    bool done = false;
    int answer = -1;
    std::vector<std::vector<std::string>> answers;
};

struct Command {
    const char * name;
    const char * help;
};

const Command kCommands[] = {
    {"/help", "keys, commands and modes"},
    {"/clear", "start a new conversation"},
    {"/new", "start a new conversation"},
    {"/reset", "start a new conversation"},
    {"/compact", "summarize the conversation to free context"},
    {"/compress", "summarize the conversation to free context"},
    {"/plan", "show the todo list"},
    {"/todos", "show the todo list"},
    {"/tools", "list the tools the assistant can use"},
    {"/model", "choose the model"},
    {"/models", "choose the model"},
    {"/manager", "open the Models page"},
    {"/status", "server status"},
    {"/settings", "open Settings"},
    {"/config", "open Settings"},
    {"/theme", "choose the colours"},
    {"/permissions", "what easy-code may do without asking"},
    {"/mode", "set the mode: ask, edits, plan or auto"},
    {"/init", "write AGENTS.md for this folder"},
    {"/memory", "edit AGENTS.md in your editor"},
    {"/editor", "write the prompt in your editor"},
    {"/export", "save the conversation as markdown"},
    {"/exit", "quit"},
    {"/quit", "quit"},
};

enum Page { PageChat = 0, PageModels, PageSettings, PageHelp, PageSetup };

const char * const kInitPrompt =
    "Please analyze this folder and create an AGENTS.md file in its root with the "
    "instructions a coding assistant needs to work here: what the project is, how to "
    "build, run and test it, the code layout, and the conventions the code follows. "
    "Keep it short and concrete. If an AGENTS.md already exists, improve it instead.";

// ----------------------------------------------------------------- app --

class EasyApp {
public:
    EasyApp(easyai::Client & cli, easyai::Plan & plan, const AppConfig & cfg, const AppHooks & hooks);
    ~EasyApp();
    int run();

private:
    // threading
    void post(std::function<void()> fn);
    void drain_posted();
    // setup
    void build_ui();
    void apply_theme(const std::string & name);
    void install_callbacks();
    void wrap_tools();
    void load_settings_from_ini();
    // pages
    void show_page(int page);
    void build_help();
    std::string save_path() const;
    void build_settings();
    void build_setup();
    void save_settings();
    void save_setup();
    void test_connection(const std::string & url, const std::string & key);
    // conversation
    Message & current_assistant();
    void add_info(const std::string & text, Message::Role role = Message::Info);
    void render_message(Message & m, int width, ChatRows & out);
    void render_tool(const ToolCell & tc, int width, ChatRows & out);
    void refresh_chat();
    void update_status();
    void seed_from_history();
    // turns
    void submit();
    void start_turn(const std::string & prompt, const std::string & shown);
    void start_compress();
    void finish_worker();
    void interrupt();
    void run_shell(const std::string & cmd);
    void remember(const std::string & text);
    // permission / question (worker thread)
    ToolClass classify(const std::string & name, const std::string & args) const;
    std::string gate(const std::string & name, const std::string & args, int cell_id);
    int ask_user(int cell_id, const std::string & name, const std::string & args, ToolClass cls);
    bool ask_questions(const std::vector<easyai::tui::QuestionItem> & items,
                       std::vector<std::vector<std::string>> & answers);
    void open_permission(std::shared_ptr<Decision> d, const std::string & name, const std::string & args, ToolClass cls);
    void resolve_pending(int answer);
    void close_dialogs();
    void permission_body(ChatRows & out, int width, const std::string & name, const std::string & args, ToolClass cls);
    // commands
    void run_command(const std::string & line);
    void open_model_picker();
    void open_theme_picker();
    void open_permissions();
    void open_palette();
    void set_mode(Mode m, bool announce = true);
    void clear_conversation();
    void export_transcript(const std::string & path);
    bool edit_in_editor(std::string & text, const std::string & suffix);
    std::string plan_markdown(const std::vector<easyai::PlanItem> & items) const;
    // input
    bool filter(const Event & e);
    void handle_input(const std::string & bytes);
    void on_prompt_changed();
    void accept_completion(bool submit_after);
    void draw_overlay(gfx::ui::Painter & p);
    void suspend_terminal();
    void resume_terminal();
    void quit_app();

    easyai::Client & cli_;
    easyai::Plan & plan_;
    AppConfig cfg_;
    AppHooks hooks_;

    gfx::ui::App app_;
    Palette pal_;
    std::string theme_name_;
    termios saved_termios_;
    bool have_termios_ = false;

    TabBar tabs_;
    ChatView chat_;
    gfx::ui::RichLabel activity_;
    PromptBox prompt_;
    gfx::ui::RichLabel status_;
    ChatView help_;
    gfx::ui::Form settings_;
    gfx::ui::Form setup_;
    ChoiceDialog choice_;
    QuestionDialog question_;
    PickerDialog picker_;
    TextDialog text_dialog_;
    std::unique_ptr<ModelsPage> models_;
    int page_ = PageChat;
    int help_width_ = -1;

    // conversation (interface thread only)
    std::vector<Message> msgs_;
    std::deque<std::string> queued_;
    std::vector<std::string> shell_attachments_;
    std::vector<std::string> history_;
    long history_pos_ = -1;
    std::string history_draft_;
    int render_gen_ = 0;
    bool show_reasoning_;
    bool expand_tools_ = false;
    bool chat_dirty_ = true;
    unsigned spin_ = 0;

    // turn state (interface thread)
    bool busy_ = false;
    bool compacting_ = false;
    std::string spin_label_;
    int thinking_pct_ = -1;
    long long turn_t0_ = 0;
    long long turn_tokens_ = 0;
    int ctx_pct_ = -1, ctx_used_ = -1, ctx_total_ = -1;
    long long last_tok_ = -1;
    double last_secs_ = -1, last_tps_ = -1;
    long long ctrl_c_at_ = 0;

    // completion
    std::vector<std::pair<std::string, std::string>> comp_items_;
    int comp_sel_ = 0;
    char comp_kind_ = 0;
    size_t comp_from_ = 0;
    std::vector<std::string> file_index_;
    bool files_scanned_ = false;

    // worker
    std::thread worker_;
    std::thread shell_thread_;
    std::atomic<bool> worker_live_{false};
    std::atomic<bool> shell_live_{false};
    std::atomic<int> mode_{0};
    std::atomic<int> next_tool_id_{1};
    std::atomic<bool> quitting_{false};
    std::mutex rules_mu_;
    std::set<std::string> allowed_prefixes_;
    std::set<std::string> allowed_tools_;
    std::mutex post_mu_;
    std::vector<std::function<void()>> posted_;
    std::shared_ptr<Decision> pending_;
    bool pending_is_question_ = false;
    std::thread side_thread_;

    // settings form values
    std::string set_url_, set_key_, set_model_, set_temperature_, set_max_tokens_;
    int set_mode_ = 0, set_theme_ = 0;
    bool set_show_reasoning_ = true, set_continue_ = false, set_chat_only_ = false;
    std::vector<std::string> theme_list_;
    std::vector<std::string> mode_list_;

    // input
    std::string pending_input_;
};

EasyApp::EasyApp(easyai::Client & cli, easyai::Plan & plan, const AppConfig & cfg, const AppHooks & hooks)
    : cli_(cli), plan_(plan), cfg_(cfg), hooks_(hooks), show_reasoning_(cfg.show_reasoning) {
    std::memset(&saved_termios_, 0, sizeof saved_termios_);
    mode_.store(static_cast<int>(mode_of(cfg_.permission_mode)));
    if (cfg_.work_dir.empty() && mode_of(cfg_.permission_mode) != Mode::Ask) mode_.store(static_cast<int>(Mode::Ask));
    theme_list_ = theme_names();
    mode_list_.push_back("ask before changes");
    mode_list_.push_back("accept edits");
    mode_list_.push_back("plan (read-only)");
    mode_list_.push_back("auto (never ask)");
}

EasyApp::~EasyApp() {
    if (worker_.joinable()) worker_.join();
    if (shell_thread_.joinable()) shell_thread_.join();
    if (side_thread_.joinable()) side_thread_.join();
    easyai::tui::set_question_asker(easyai::tui::QuestionAsker());
}

// ------------------------------------------------------------ threading --

void EasyApp::post(std::function<void()> fn) {
    {
        std::lock_guard<std::mutex> lk(post_mu_);
        posted_.push_back(std::move(fn));
    }
    wake_write();
}

void EasyApp::drain_posted() {
    std::vector<std::function<void()>> fns;
    {
        std::lock_guard<std::mutex> lk(post_mu_);
        fns.swap(posted_);
    }
    for (size_t i = 0; i < fns.size(); ++i) fns[i]();
    if (!fns.empty()) chat_dirty_ = true;
}

// ---------------------------------------------------------------- setup --

void EasyApp::apply_theme(const std::string & name) {
    gfx::Theme t;
    Palette p;
    if (!make_theme(name, t, p)) {
        make_theme("opencode", t, p);
        theme_name_ = "opencode";
    } else {
        theme_name_ = t.name.empty() ? name : name;
    }
    pal_ = p;
    app_.setTheme(t);
    prompt_.background = p.element;
    if (models_) models_->set_palette(p);
    ++render_gen_;
    chat_dirty_ = true;
    build_help();
    app_.invalidate();
}

void EasyApp::build_ui() {
    app_.autoFocus = false;
    tabs_.brand = "[b][accent]easy-code[/accent][/b]";
    tabs_.tabs.push_back("Chat");
    tabs_.tabs.push_back("Models F3");
    tabs_.tabs.push_back("Settings F2");
    tabs_.tabs.push_back("Help F1");
    tabs_.on_pick = [this](int i) { show_page(i); };

    prompt_.max_rows = kPromptMaxRows;
    prompt_.placeholder = cfg_.work_dir.empty() ? "Ask anything…  (/ for commands)"
                                                : "Ask for a change, a fix, an explanation…  (/ commands · @ files · ! shell)";
    prompt_.on_submit = [this]() { submit(); };
    prompt_.on_change = [this]() { on_prompt_changed(); };
    prompt_.on_history = [this](int dir) -> bool {
        if (history_.empty()) return false;
        if (history_pos_ < 0) {
            if (dir > 0) return false;
            history_draft_ = prompt_.text;
            history_pos_ = static_cast<long>(history_.size());
        }
        long next = history_pos_ + dir;
        if (next < 0) return true;
        if (next >= static_cast<long>(history_.size())) {
            history_pos_ = -1;
            prompt_.set_text(history_draft_);
            return true;
        }
        history_pos_ = next;
        prompt_.set_text(history_[static_cast<size_t>(next)]);
        return true;
    };

    models_.reset(new ModelsPage(
        app_, [this](std::function<void()> fn) { post(fn); },
        [this]() { return hooks_.side_client(cfg_.url, cfg_.api_key); }, cfg_.webui_password));
    models_->notify = [this](const std::string & text, gfx::ui::Tone tone) { app_.notify(text, kNoticeSeconds, tone); };
    models_->on_model_switched = [this](const std::string & id) {
        add_info("The server now runs " + id);
    };

    build_settings();
    build_setup();

    app_.add(tabs_);
    app_.add(chat_);
    app_.add(activity_);
    app_.add(prompt_);
    app_.add(status_);
    app_.add(help_);
    app_.add(settings_);
    app_.add(setup_);

    gfx::ui::Layout chat_page = gfx::ui::column();
    chat_page.padding(0, 1, 0, 1);
    chat_page.add(chat_, gfx::ui::flex());
    chat_page.add(gfx::ui::Layout(activity_).showIf([this]() { return busy_; }), gfx::ui::fixed(1));
    chat_page.add(prompt_, gfx::ui::fit());
    chat_page.add(status_, gfx::ui::fixed(1));

    gfx::ui::Layout settings_page = gfx::ui::column();
    settings_page.padding(1, 2, 1, 2);
    settings_page.add(settings_, gfx::ui::flex());

    gfx::ui::Layout help_page = gfx::ui::column();
    help_page.padding(1, 2, 0, 2);
    help_page.add(help_, gfx::ui::flex());

    gfx::ui::Layout setup_page = gfx::ui::column();
    setup_page.padding(1, 4, 1, 4);
    setup_page.add(setup_, gfx::ui::flex());

    gfx::ui::Layout pages = gfx::ui::stack();
    pages.page([this]() { return page_; });
    pages.add(chat_page);
    pages.add(models_->layout());
    pages.add(settings_page);
    pages.add(help_page);
    pages.add(setup_page);

    gfx::ui::Layout root = gfx::ui::column();
    root.add(tabs_, gfx::ui::fixed(1));
    root.add(pages, gfx::ui::flex());
    app_.setLayout(root);

    app_.eventFilter = [this](const Event & e) { return filter(e); };
    app_.onDrawOverlay = [this](gfx::ui::Painter & p) { draw_overlay(p); };
    apply_theme(cfg_.theme);
}

void EasyApp::install_callbacks() {
    cli_.on_token([this](const std::string & piece) {
        if (piece.empty()) return;
        post([this, piece]() {
            Message & m = current_assistant();
            for (size_t i = 0; i < m.parts.size(); ++i)
                if (m.parts[i].kind == PartKind::Reasoning && m.parts[i].t1 == 0) m.parts[i].t1 = now_ms();
            if (m.parts.empty() || m.parts.back().kind != PartKind::Text) {
                Part p;
                p.kind = PartKind::Text;
                p.t0 = now_ms();
                m.parts.push_back(p);
            }
            m.parts.back().text += piece;
            ++m.rev;
            spin_label_ = "Responding";
            thinking_pct_ = -1;
            ++turn_tokens_;
        });
    });
    cli_.on_reason([this](const std::string & piece) {
        if (piece.empty()) return;
        post([this, piece]() {
            Message & m = current_assistant();
            bool open = !m.parts.empty() && m.parts.back().kind == PartKind::Reasoning && m.parts.back().t1 == 0;
            if (!open) {
                Part p;
                p.kind = PartKind::Reasoning;
                p.t0 = now_ms();
                m.parts.push_back(p);
            }
            m.parts.back().text += piece;
            ++m.rev;
            spin_label_ = "Thinking";
            thinking_pct_ = -1;
            ++turn_tokens_;
        });
    });
    cli_.on_prompt_progress([this](int processed, int total, int, double) {
        int pct = total > 0 ? static_cast<int>(processed * 100.0 / total) : -1;
        post([this, pct]() {
            spin_label_ = "Reading the conversation";
            thinking_pct_ = pct;
        });
    });
    cli_.on_tool([this](const easyai::ToolCall &, const easyai::ToolResult &) {
        int pct = cli_.last_ctx_pct(), used = cli_.last_ctx_used(), total = cli_.last_n_ctx();
        post([this, pct, used, total]() {
            ctx_pct_ = pct;
            ctx_used_ = used;
            ctx_total_ = total;
        });
        if (hooks_.save_session) {
            std::string err;
            hooks_.save_session(&err);
        }
    });
    easyai::tui::set_question_asker([this](const std::vector<easyai::tui::QuestionItem> & items,
                                           std::vector<std::vector<std::string>> & answers) {
        return ask_questions(items, answers);
    });
}

void EasyApp::wrap_tools() {
    std::vector<easyai::Tool> wrapped = cli_.tools();
    for (size_t i = 0; i < wrapped.size(); ++i) {
        easyai::ToolHandler orig = wrapped[i].handler;
        std::string tname = wrapped[i].name;
        wrapped[i].handler = [this, orig, tname](const easyai::ToolCall & c) -> easyai::ToolResult {
            const int id = next_tool_id_.fetch_add(1);
            const std::string args = c.arguments_json;
            const std::string canon = easyai::canonical_tool_name(tname);
            // The edit replaces the text, so its line number is taken before it runs.
            int first_line = 1;
            if (canon == "edit_file" || (canon == "fs" && arg_s(args, "action") == "edit")) {
                std::string text;
                if (read_file(tool_file(cfg_.work_dir, args), text, kPreviewFileMax))
                    first_line = line_of(text, arg_s(args, "oldString"));
            }
            post([this, id, tname, args, canon, first_line]() {
                Message & m = current_assistant();
                for (size_t k = 0; k < m.parts.size(); ++k)
                    if (m.parts[k].kind == PartKind::Reasoning && m.parts[k].t1 == 0) m.parts[k].t1 = now_ms();
                Part p;
                p.kind = PartKind::Tool;
                p.tool.id = id;
                p.tool.name = tname;
                p.tool.args = args;
                p.tool.first_line = first_line;
                p.tool.t0 = now_ms();
                m.parts.push_back(p);
                ++m.rev;
                spin_label_ = canon == "bash" ? "Running a command" : canon == "evaluate" ? "Running Python"
                            : canon == "read_file" ? "Reading" : canon == "edit_file" ? "Editing"
                            : canon == "write_file" ? "Writing" : canon == "glob_file" ? "Finding files"
                            : canon == "grep_file" ? "Searching" : canon == "fetch_web" ? "Fetching"
                            : canon == "search_web" ? "Searching the web" : canon == "question" ? "Waiting for your answer"
                            : canon == "plan" ? "Updating todos" : "Running " + canon;
            });
            easyai::ToolResult r;
            std::string refusal = gate(tname, args, id);
            bool denied = !refusal.empty();
            if (denied) r = easyai::ToolResult::error(refusal);
            else r = orig ? orig(c) : easyai::ToolResult::error("tool has no handler");
            std::vector<easyai::PlanItem> plan_items;
            if (canon == "plan") plan_items = plan_.items();
            const ToolState st = denied ? ToolState::Denied : r.is_error ? ToolState::Error : ToolState::Done;
            const std::string content = r.content;
            post([this, id, st, content, plan_items]() {
                Message & m = current_assistant();
                for (size_t k = m.parts.size(); k-- > 0;) {
                    if (m.parts[k].kind == PartKind::Tool && m.parts[k].tool.id == id) {
                        m.parts[k].tool.state = st;
                        m.parts[k].tool.result = content;
                        m.parts[k].tool.t1 = now_ms();
                        m.parts[k].tool.plan = plan_items;
                        break;
                    }
                }
                ++m.rev;
                spin_label_ = "Thinking";
            });
            return r;
        };
    }
    cli_.clear_tools();
    for (size_t i = 0; i < wrapped.size(); ++i) cli_.add_tool(wrapped[i]);
}

// ----------------------------------------------------------- permission --

ToolClass EasyApp::classify(const std::string & name, const std::string & args) const {
    if (cfg_.external_tools.count(name)) return ToolClass::External;
    const std::string n = easyai::canonical_tool_name(name);
    if (n == "bash" || n == "evaluate" || n == "python3") return ToolClass::Shell;
    if (n == "write_file" || n == "append_file" || n == "edit_file") return ToolClass::Edit;
    if (n == "fs") {
        std::string a = arg_s(args, "action");
        if (a == "write" || a == "append" || a == "edit" || a == "ops") return ToolClass::Edit;
    }
    return ToolClass::Safe;
}

// Worker thread. Returns an empty string to run the tool, or the error text.
std::string EasyApp::gate(const std::string & name, const std::string & args, int cell_id) {
    const ToolClass cls = classify(name, args);
    if (cls == ToolClass::Safe) return std::string();
    const Mode mode = static_cast<Mode>(mode_.load());
    if (mode == Mode::Plan)
        return "ERROR: plan mode is on — this session is read-only; describe the plan instead";
    if (mode == Mode::Auto) return std::string();
    if (mode == Mode::Edits && cls == ToolClass::Edit) return std::string();
    {
        std::lock_guard<std::mutex> lk(rules_mu_);
        if (cls == ToolClass::External && allowed_tools_.count(name)) return std::string();
        if (cls == ToolClass::Shell) {
            const std::string canon = easyai::canonical_tool_name(name);
            if (canon == "bash") {
                std::string cmd = arg_s(args, "command");
                std::string word = command_word(cmd);
                if (!word.empty() && simple_command(cmd) && allowed_prefixes_.count("bash:" + word)) return std::string();
            } else if (allowed_prefixes_.count(canon + ":")) {
                return std::string();
            }
        }
    }
    if (quitting_.load()) return "ERROR: the user declined this action (easy-code is closing)";
    int answer = ask_user(cell_id, name, args, cls);
    if (answer == 0) return std::string();
    if (answer == 1) {
        if (cls == ToolClass::Edit) {
            post([this]() { set_mode(Mode::Edits); });
            mode_.store(static_cast<int>(Mode::Edits));
        } else {
            std::lock_guard<std::mutex> lk(rules_mu_);
            if (cls == ToolClass::External) {
                allowed_tools_.insert(name);
            } else {
                const std::string canon = easyai::canonical_tool_name(name);
                allowed_prefixes_.insert(canon == "bash" ? "bash:" + command_word(arg_s(args, "command")) : canon + ":");
            }
        }
        return std::string();
    }
    cli_.request_cancel();
    return "ERROR: the user declined this action. Stop and wait for the user to say what to do instead.";
}

int EasyApp::ask_user(int, const std::string & name, const std::string & args, ToolClass cls) {
    std::shared_ptr<Decision> d = std::make_shared<Decision>();
    post([this, d, name, args, cls]() { open_permission(d, name, args, cls); });
    std::unique_lock<std::mutex> lk(d->m);
    d->cv.wait(lk, [&d]() { return d->done; });
    return d->answer;
}

bool EasyApp::ask_questions(const std::vector<easyai::tui::QuestionItem> & items,
                            std::vector<std::vector<std::string>> & answers) {
    if (quitting_.load()) return false;
    std::shared_ptr<Decision> d = std::make_shared<Decision>();
    std::vector<Question> qs;
    for (size_t i = 0; i < items.size(); ++i) {
        Question q;
        q.text = items[i].question;
        q.header = items[i].header;
        q.multiple = items[i].multiple;
        q.custom = items[i].custom;
        for (size_t k = 0; k < items[i].options.size(); ++k)
            q.options.push_back(std::make_pair(items[i].options[k].label, items[i].options[k].description));
        if (q.options.empty()) q.custom = true;
        qs.push_back(q);
    }
    post([this, d, qs]() {
        resolve_pending(-1);
        close_dialogs();
        pending_ = d;
        pending_is_question_ = true;
        question_.start(qs);
        question_.on_close = [this](bool ok, const std::vector<std::vector<std::string>> & a) {
            std::shared_ptr<Decision> p = pending_;
            pending_.reset();
            if (!p) return;
            std::lock_guard<std::mutex> lk(p->m);
            p->answers = a;
            p->answer = ok ? 0 : -1;
            p->done = true;
            p->cv.notify_all();
        };
        show_page(PageChat);
        question_.place(app_.screen());
        app_.openPopup(question_, true);
        app_.focus(question_);
    });
    std::unique_lock<std::mutex> lk(d->m);
    d->cv.wait(lk, [&d]() { return d->done; });
    if (d->answer != 0) return false;
    answers = d->answers;
    return true;
}

void EasyApp::resolve_pending(int answer) {
    std::shared_ptr<Decision> p = pending_;
    if (!p) return;
    pending_.reset();
    if (pending_is_question_) app_.closePopup(question_);
    else app_.closePopup(choice_);
    std::lock_guard<std::mutex> lk(p->m);
    p->answer = answer;
    p->done = true;
    p->cv.notify_all();
}

void EasyApp::close_dialogs() {
    app_.closePopup(choice_);
    app_.closePopup(question_);
    app_.closePopup(picker_);
    app_.closePopup(text_dialog_);
}

void EasyApp::permission_body(ChatRows & out, int width, const std::string & name, const std::string & args,
                              ToolClass cls) {
    const gfx::Theme & t = app_.theme();
    const std::string n = easyai::canonical_tool_name(name);
    if (cls == ToolClass::Shell) {
        std::string cmd = n == "bash" ? arg_s(args, "command") : arg_s(args, "code");
        std::string desc = arg_s(args, "description");
        std::vector<std::string> lines;
        std::istringstream ss(plain_text(cmd));
        std::string l;
        while (std::getline(ss, l)) lines.push_back(l);
        for (size_t i = 0; i < lines.size(); ++i)
            add_wrapped(out, gfx::ui::escapeRich(lines[i]), width - 2, 0, " ", " ", true, pal_.element);
        if (!desc.empty()) {
            add_blank(out);
            add_wrapped(out, "[dim]" + esc(desc) + "[/dim]", width, 0);
        }
        add_blank(out);
        add_wrapped(out, "[dim]Runs in " + esc(abbreviate_home(cfg_.work_dir)) + "[/dim]", width, 0);
        return;
    }
    if (cls == ToolClass::Edit) {
        std::string path = arg_s(args, "path");
        if (path.empty()) path = arg_s(args, "filePath");
        std::string action = n == "fs" ? arg_s(args, "action") : n;
        std::string rel = path;
        while (!rel.empty() && rel[0] == '/') rel.erase(0, 1);
        std::string old_text;
        bool exists = read_file(tool_file(cfg_.work_dir, args), old_text, kPreviewFileMax);
        add_wrapped(out, "[b]" + esc(rel.empty() ? path : rel) + "[/b]" + (exists ? "" : " [dim](new file)[/dim]"), width, 0);
        add_blank(out);
        if (action == "edit_file" || action == "edit") {
            const std::string olds = arg_s(args, "oldString");
            add_diff(out, olds, arg_s(args, "newString"), width, 0, pal_, t, kDialogPreviewRows, line_of(old_text, olds));
        } else if (action == "append_file" || action == "append") {
            add_diff(out, std::string(), arg_s(args, "content"), width, 0, pal_, t, kDialogPreviewRows);
        } else if (action == "write_file" || action == "write") {
            add_diff(out, old_text, arg_s(args, "content"), width, 0, pal_, t, kDialogPreviewRows);
        } else {
            add_wrapped(out, esc(args), width, 0);
        }
        return;
    }
    add_wrapped(out, "[b]" + esc(name) + "[/b] [dim](a tool from your external tools folder)[/dim]", width, 0);
    add_blank(out);
    nlohmann::json j = nlohmann::json::parse(args, nullptr, false);
    add_wrapped(out, esc(j.is_discarded() ? args : j.dump(2)), width, 0);
}

void EasyApp::open_permission(std::shared_ptr<Decision> d, const std::string & name, const std::string & args,
                              ToolClass cls) {
    resolve_pending(-1);
    close_dialogs();
    pending_ = d;
    pending_is_question_ = false;
    const std::string n = easyai::canonical_tool_name(name);
    const gfx::Theme & t = app_.theme();
    choice_.choices.clear();
    choice_.selected = 0;
    choice_.accent = t.warn;
    choice_.choices.push_back("Yes");
    if (cls == ToolClass::Shell) {
        std::string word = command_word(arg_s(args, "command"));
        choice_.title = n == "bash" ? "Run a command" : "Run Python code";
        choice_.question = n == "bash" ? "Do you want to run this command?" : "Do you want to run this code?";
        if (n == "bash" && !word.empty())
            choice_.choices.push_back("Yes, and don't ask again for simple `" + word + "` commands this session");
        else
            choice_.choices.push_back("Yes, and don't ask again for Python this session");
    } else if (cls == ToolClass::Edit) {
        std::string a = n == "fs" ? arg_s(args, "action") : n;
        choice_.title = a.find("edit") != std::string::npos ? "Edit a file" : "Write a file";
        choice_.question = "Do you want to make this change?";
        choice_.choices.push_back("Yes, and allow all file changes this session (shift+tab)");
    } else {
        choice_.title = "Use " + name;
        choice_.question = "Do you want to let the assistant use this tool?";
        choice_.choices.push_back("Yes, and don't ask again for " + name + " this session");
    }
    choice_.choices.push_back("No, and tell easy-code what to do instead (esc)");
    choice_.body = [this, name, args, cls](ChatRows & out, int width) { permission_body(out, width, name, args, cls); };
    choice_.on_close = [this](int idx) {
        std::shared_ptr<Decision> p = pending_;
        pending_.reset();
        if (!p) return;
        int answer = idx == 0 ? 0 : idx == 1 ? 1 : -1;
        {
            std::lock_guard<std::mutex> lk(p->m);
            p->answer = answer;
            p->done = true;
            p->cv.notify_all();
        }
        if (answer < 0) {
            spin_label_ = "Stopping";
            app_.focus(prompt_);
        }
    };
    show_page(PageChat);
    choice_.place(app_.screen());
    app_.openPopup(choice_, true);
    app_.focus(choice_);
}

void EasyApp::set_mode(Mode m, bool announce) {
    if (cfg_.work_dir.empty() && m != Mode::Ask) {
        app_.notify("Chat-only session: there are no file or command tools to allow", kNoticeSeconds, gfx::ui::Tone::Warn);
        return;
    }
    mode_.store(static_cast<int>(m));
    if (announce) {
        const char * what = m == Mode::Ask ? "Ask before changing files or running commands"
                          : m == Mode::Edits ? "File changes are accepted; commands still ask"
                          : m == Mode::Plan ? "Plan mode: read-only, nothing is changed"
                                            : "Auto: everything runs without asking";
        app_.notify(what, kNoticeSeconds, m == Mode::Auto ? gfx::ui::Tone::Warn : gfx::ui::Tone::Normal);
    }
}

// -------------------------------------------------------- conversation --

Message & EasyApp::current_assistant() {
    for (size_t i = msgs_.size(); i-- > 0;) {
        if (msgs_[i].role == Message::Assistant && !msgs_[i].done) return msgs_[i];
        if (msgs_[i].role == Message::User && !msgs_[i].queued) break;
    }
    size_t pos = msgs_.size();
    while (pos > 0 && msgs_[pos - 1].role == Message::User && msgs_[pos - 1].queued) --pos;
    Message m;
    m.role = Message::Assistant;
    msgs_.insert(msgs_.begin() + static_cast<long>(pos), m);
    return msgs_[pos];
}

void EasyApp::add_info(const std::string & text, Message::Role role) {
    Message m;
    m.role = role;
    Part p;
    p.text = text;
    m.parts.push_back(p);
    m.done = true;
    msgs_.push_back(m);
    chat_dirty_ = true;
    chat_.follow();
}

namespace {

std::string tool_path(const std::string & args) {
    std::string p = arg_s(args, "path");
    if (p.empty()) p = arg_s(args, "filePath");
    return p.empty() ? std::string(".") : p;
}

void add_collapsed(ChatRows & out, const std::string & text, int width, int max_lines, bool expanded,
                   const std::string & color_tag, bool continued = false) {
    std::vector<std::string> lines;
    std::istringstream ss(plain_text(text));
    std::string l;
    while (std::getline(ss, l)) lines.push_back(l);
    while (!lines.empty() && trim(lines.back()).empty()) lines.pop_back();
    size_t shown = expanded ? lines.size() : std::min(lines.size(), static_cast<size_t>(max_lines));
    for (size_t i = 0; i < shown; ++i) {
        add_wrapped(out, color_tag + gfx::ui::escapeRich(lines[i]) + "[/]", width - 5, 0,
                    i == 0 && !continued ? "  [dim]⎿[/dim]  " : "     ", "     ");
    }
    if (shown < lines.size())
        add_wrapped(out, "[dim]… +" + std::to_string(lines.size() - shown) + " lines (ctrl+o to expand)[/dim]",
                    width - 5, 0, shown == 0 && !continued ? "  [dim]⎿[/dim]  " : "     ");
}

void add_result(ChatRows & out, const std::string & markup, int width) {
    add_wrapped(out, markup, width - 5, 0, "  [dim]⎿[/dim]  ", "     ");
}

}  // namespace

void EasyApp::render_tool(const ToolCell & tc, int width, ChatRows & out) {
    const gfx::Theme & t = app_.theme();
    std::string n = easyai::canonical_tool_name(tc.name);
    const std::string & a = tc.args;
    if (n == "fs") {
        std::string act = arg_s(a, "action");
        if (!act.empty()) n = act + "_file";
    }
    std::string label, detail;
    if (n == "bash") { label = "Bash"; detail = first_line(arg_s(a, "command")); }
    else if (n == "evaluate" || n == "python3") { label = "Python"; detail = first_line(arg_s(a, "code")); }
    else if (n == "read_file") { label = "Read"; detail = tool_path(a); }
    else if (n == "write_file") { label = "Write"; detail = tool_path(a); }
    else if (n == "append_file") { label = "Append"; detail = tool_path(a); }
    else if (n == "edit_file") { label = "Update"; detail = tool_path(a); }
    else if (n == "list_file") { label = "List"; detail = tool_path(a); }
    else if (n == "glob_file" || n == "grep_file") {
        label = "Search";
        detail = "pattern: \"" + arg_s(a, "pattern") + "\"";
        std::string where = arg_s(a, "path");
        if (!where.empty()) detail += ", path: \"" + where + "\"";
    } else if (n == "fetch_web" || (n == "web" && arg_s(a, "action") == "fetch")) { label = "Fetch"; detail = arg_s(a, "url"); }
    else if (n == "search_web" || n == "web") { label = "Web Search"; detail = "\"" + arg_s(a, "query") + "\""; }
    else if (n == "plan") { label = "Update Todos"; }
    else if (n == "question") { label = "Questions"; }
    else if (n == "datetime") { label = "Date and time"; }
    else if (n == "tool_lookup") { label = "Tool lookup"; detail = arg_s(a, "name"); if (detail.empty()) detail = arg_s(a, "query"); }
    else if (n.find("knowledge") != std::string::npos) {
        label = "Memory";
        std::string act = arg_s(a, "action");
        if (act.empty()) act = n.substr(0, n.find('_'));
        std::string q = arg_s(a, "query");
        if (q.empty()) q = arg_s(a, "title");
        detail = act + (q.empty() ? "" : " \"" + q + "\"");
    } else {
        label = tc.name;
        static const char * const keys[] = {"action", "url", "query", "name", "id", "text", "title", "path"};
        for (size_t i = 0; i < sizeof keys / sizeof keys[0]; ++i) {
            std::string v = arg_s(a, keys[i]);
            if (!v.empty()) {
                if (!detail.empty()) detail += ", ";
                detail += std::string(keys[i]) + ": " + first_line(v);
                if (detail.size() > 60) break;
            }
        }
    }
    std::string bullet;
    switch (tc.state) {
        case ToolState::Running: bullet = fg_tag(t.dim) + kToolSpin[spin_ % kToolSpinCount] + "[/]"; break;
        case ToolState::Done:    bullet = "[good]●[/good]"; break;
        default:                 bullet = "[bad]●[/bad]"; break;
    }
    std::string head = "[b]" + esc(label) + "[/b]";
    if (!detail.empty()) head += "(" + esc(detail) + ")";
    add_wrapped(out, head, width - 2, 0, bullet + " ", "  ");

    if (tc.state == ToolState::Running) {
        if (n == "question") add_result(out, "[dim]Waiting for your answer…[/dim]", width);
        return;
    }
    if (tc.state == ToolState::Denied) {
        std::string why = tc.result.find("plan mode") != std::string::npos ? "Not allowed in plan mode"
                                                                            : "You said no";
        add_result(out, "[bad]" + why + "[/bad]", width);
        return;
    }
    if (tc.state == ToolState::Error) {
        std::string r = tc.result;
        if (r.compare(0, 7, "ERROR: ") == 0) r.erase(0, 7);
        add_collapsed(out, r, width, expand_tools_ ? 1000 : kResultCollapse, expand_tools_, "[bad]");
        return;
    }
    const std::string & r = tc.result;
    if (n == "bash" || n == "evaluate" || n == "python3") {
        if (trim(r).empty()) add_result(out, "[dim](no output)[/dim]", width);
        else add_collapsed(out, r, width, kBashCollapseLines, expand_tools_, "[dim]");
    } else if (n == "read_file") {
        add_result(out, "[dim]Read " + std::to_string(count_lines(r)) + " lines[/dim]", width);
    } else if (n == "write_file" || n == "append_file") {
        std::string content = arg_s(a, "content");
        add_result(out, "[dim]" + std::string(n == "write_file" ? "Wrote " : "Appended ") +
                            std::to_string(count_lines(content)) + " lines to [/dim][b]" + esc(tool_path(a)) + "[/b]",
                   width);
        add_collapsed(out, content, width, kWriteCollapseLines, expand_tools_, "[dim]", true);
    } else if (n == "edit_file") {
        std::string olds = arg_s(a, "oldString"), news = arg_s(a, "newString");
        add_result(out, "[dim]Updated [/dim][b]" + esc(tool_path(a)) + "[/b]", width);
        if (!olds.empty() || !news.empty())
            add_diff(out, olds, news, width - 5, 5, pal_, t, expand_tools_ ? 0 : kDiffCollapseRows, tc.first_line);
    } else if (n == "glob_file") {
        int c = r == "No files found" ? 0 : count_lines(r);
        add_result(out, "[dim]Found " + std::to_string(c) + (c == 1 ? " file" : " files") + "[/dim]", width);
        if (expand_tools_) add_collapsed(out, r, width, 1000, true, "[dim]");
    } else if (n == "grep_file") {
        add_result(out, "[dim]" + esc(first_line(r)) + "[/dim]", width);
        if (expand_tools_) add_collapsed(out, r, width, 1000, true, "[dim]");
    } else if (n == "list_file") {
        add_result(out, "[dim]Listed " + std::to_string(count_lines(r)) + " entries[/dim]", width);
        if (expand_tools_) add_collapsed(out, r, width, 1000, true, "[dim]");
    } else if (n == "search_web" || (n == "web" && arg_s(a, "action") != "fetch")) {
        int c = 0;
        std::istringstream ss(r);
        std::string l;
        while (std::getline(ss, l))
            if (!l.empty() && l[0] >= '0' && l[0] <= '9') ++c;
        add_result(out, "[dim]Found " + std::to_string(c) + " results[/dim]", width);
    } else if (n == "fetch_web" || n == "web") {
        add_result(out, "[dim]Received " + fmt_count(static_cast<long long>(r.size())) + " characters[/dim]", width);
    } else if (n == "plan") {
        bool any = false;
        for (size_t i = 0; i < tc.plan.size(); ++i) {
            const easyai::PlanItem & it = tc.plan[i];
            if (it.status == "deleted") continue;
            std::string box = it.status == "done" ? "[good]☒[/good] [dim][s]" : it.status == "working" ? "[accent]◼[/accent] [b]"
                            : it.status == "error" ? "[bad]✗[/bad] " : "☐ ";
            std::string close = it.status == "done" ? "[/s][/dim]" : it.status == "working" ? "[/b]" : "";
            add_wrapped(out, box + esc(it.text) + close, width - 5, 0, any ? "     " : "  [dim]⎿[/dim]  ", "       ");
            any = true;
        }
        if (!any) add_result(out, "[dim]" + esc(first_line(r)) + "[/dim]", width);
    } else if (n == "question") {
        add_collapsed(out, r, width, 1000, true, "[text]");
    } else {
        if (trim(r).empty()) add_result(out, "[dim](done)[/dim]", width);
        else add_collapsed(out, r, width, expand_tools_ ? 1000 : 1, expand_tools_, "[dim]");
    }
}

void EasyApp::render_message(Message & m, int width, ChatRows & out) {
    const gfx::Theme & t = app_.theme();
    switch (m.role) {
        case Message::User: {
            std::string text = m.parts.empty() ? std::string() : m.parts[0].text;
            add_wrapped(out, esc(text) + (m.queued ? " [dim](queued)[/dim]" : ""), width - 3, 0, "[dim]>[/dim] ", "  ",
                        true, pal_.element);
            return;
        }
        case Message::Info: {
            std::string text = m.parts.empty() ? std::string() : m.parts[0].text;
            ChatRows tmp;
            add_markdown(tmp, text, width - 2, 2, pal_, t);
            for (size_t i = 0; i < tmp.size(); ++i) out.push_back(tmp[i]);
            return;
        }
        case Message::Error: {
            std::string text = m.parts.empty() ? std::string() : m.parts[0].text;
            add_wrapped(out, "[bad]" + esc(text) + "[/bad]", width - 2, 0, "[bad]●[/bad] ", "  ");
            return;
        }
        case Message::Shell: {
            std::string cmd = m.parts.empty() ? std::string() : m.parts[0].text;
            add_wrapped(out, esc(cmd), width - 3, 0, "[accent]![/accent] ", "  ", true, pal_.element);
            if (m.parts.size() > 1) {
                if (trim(m.parts[1].text).empty()) add_result(out, "[dim](no output)[/dim]", width);
                else add_collapsed(out, m.parts[1].text, width, kBashCollapseLines, expand_tools_, "[dim]");
            } else {
                add_result(out, "[dim]Running…[/dim]", width);
            }
            return;
        }
        case Message::Assistant: break;
    }
    bool first_block = true;
    for (size_t i = 0; i < m.parts.size(); ++i) {
        Part & p = m.parts[i];
        if (!first_block) add_blank(out);
        first_block = false;
        if (p.kind == PartKind::Text) {
            ChatRows tmp;
            add_markdown(tmp, p.text, width - 2, 2, pal_, t);
            if (tmp.empty()) continue;
            gfx::ui::RichLine bullet = gfx::ui::parseRich("● ");
            tmp[0].line.insert(tmp[0].line.begin(), bullet.begin(), bullet.end());
            tmp[0].indent = 0;
            for (size_t k = 0; k < tmp.size(); ++k) out.push_back(tmp[k]);
        } else if (p.kind == PartKind::Reasoning) {
            bool open = p.t1 == 0 && !m.done;
            long long ms = (p.t1 ? p.t1 : now_ms()) - p.t0;
            std::string head = open ? "Thinking…" : "Thought for " + fmt_secs(ms);
            if (!show_reasoning_) head += " [dim](ctrl+r to show)[/dim]";
            add_wrapped(out, "[dim][i]" + head + "[/i][/dim]", width - 2, 0, "[dim]✻[/dim] ", "  ");
            if (show_reasoning_) {
                std::string body = trim(p.text);
                std::vector<std::string> lines;
                std::istringstream ss(plain_text(body));
                std::string l;
                while (std::getline(ss, l)) lines.push_back(l);
                for (size_t k = 0; k < lines.size(); ++k)
                    add_wrapped(out, "[dim][i]" + gfx::ui::escapeRich(lines[k]) + "[/i][/dim]", width - 4, 0, "    ", "    ");
            }
        } else {
            render_tool(p.tool, width, out);
        }
    }
    if (m.parts.empty() && !m.done) {
        add_wrapped(out, "[dim]…[/dim]", width - 2, 0, "  ");
    }
    if (m.interrupted) add_result(out, "[warn]Interrupted · tell easy-code what to do instead[/warn]", width);
    if (!m.error.empty()) add_result(out, "[bad]" + esc(m.error) + "[/bad]", width);
}

void EasyApp::refresh_chat() {
    const int width = chat_.content_width() - 1;
    if (width < 8) return;
    ChatRows all;
    if (msgs_.empty()) {
        add_blank(all);
        add_wrapped(all, "[b][accent]✻ Welcome to easy-code[/accent][/b]", width - 1, 1);
        add_blank(all);
        if (cfg_.work_dir.empty()) {
            add_wrapped(all, "Ask anything. This session has no access to your files.", width - 3, 3);
        } else {
            add_wrapped(all, "Working in [b]" + esc(abbreviate_home(cfg_.work_dir)) + "[/b]", width - 3, 3);
            add_blank(all);
            add_wrapped(all, "Tell me what you want in plain words — I can read and change the files here and "
                             "run commands. I ask before changing anything.", width - 3, 3);
        }
        add_blank(all);
        add_wrapped(all, "[dim]Try:[/dim]", width - 3, 3);
        static const char * const kTips[] = {"explain what this folder contains", "find and fix the failing test",
                                             "/init to describe this project in AGENTS.md", "/help for keys and commands"};
        for (size_t i = 0; i < sizeof kTips / sizeof kTips[0]; ++i)
            add_wrapped(all, "[dim]•[/dim] " + esc(kTips[i]), width - 5, 5);
        chat_.set_rows(all);
        return;
    }
    for (size_t i = 0; i < msgs_.size(); ++i) {
        Message & m = msgs_[i];
        bool animated = false;
        if (!m.done && m.role == Message::Assistant) animated = true;
        if (m.role == Message::Assistant)
            for (size_t k = 0; k < m.parts.size(); ++k)
                if (m.parts[k].kind == PartKind::Tool && m.parts[k].tool.state == ToolState::Running) animated = true;
        int spin = animated ? static_cast<int>(spin_) : -1;
        if (m.cache_rev != m.rev || m.cache_width != width || m.cache_gen != render_gen_ || m.cache_spin != spin) {
            m.cache.clear();
            render_message(m, width, m.cache);
            m.cache_rev = m.rev;
            m.cache_width = width;
            m.cache_gen = render_gen_;
            m.cache_spin = spin;
        }
        if (!all.empty()) add_blank(all);
        all.insert(all.end(), m.cache.begin(), m.cache.end());
    }
    add_blank(all);
    chat_.set_rows(all);
}

void EasyApp::update_status() {
    const gfx::Theme & t = app_.theme();
    Mode m = static_cast<Mode>(mode_.load());
    std::string left;
    if (cfg_.work_dir.empty()) left = "[dim]chat only[/dim]";
    else if (m == Mode::Ask) left = "[dim]? ask before changes · shift+tab to change[/dim]";
    else if (m == Mode::Edits) left = fg_tag(pal_.secondary) + "⏵⏵ accept edits on[/] [dim](shift+tab to cycle)[/dim]";
    else if (m == Mode::Plan) left = fg_tag(t.good) + "⏸ plan mode on[/] [dim](shift+tab to cycle)[/dim]";
    else left = "[warn]⏵⏵⏵ auto: never asks[/warn]";
    std::vector<std::string> parts;
    parts.push_back(esc(cfg_.model));
    if (ctx_pct_ >= 0) parts.push_back("ctx " + std::to_string(ctx_pct_) + "%");
    if (last_tok_ > 0) {
        std::string st = fmt_count(last_tok_) + " tok";
        if (last_tps_ > 0) {
            char b[32];
            std::snprintf(b, sizeof b, " %.1f/s", last_tps_);
            st += b;
        }
        parts.push_back(st);
    }
    if (!cfg_.work_dir.empty()) parts.push_back(esc(abbreviate_home(cfg_.work_dir)));
    const int width = std::max(0, status_.bounds.width);
    const int room = width - gfx::ui::richColumns(left) - 4;
    std::string right;
    // Least important last: drop the folder, then the stats, until it fits.
    while (!parts.empty()) {
        std::string joined;
        for (size_t i = 0; i < parts.size(); ++i) joined += (i ? " · " : "") + parts[i];
        if (gfx::ui::richColumns(joined) <= room || parts.size() == 1) {
            right = "[dim]" + gfx::ui::truncate(joined, std::max(0, room)) + "[/dim]";
            break;
        }
        parts.pop_back();
    }
    int gap = width - gfx::ui::richColumns(left) - gfx::ui::richColumns(right) - 2;
    status_.text = " " + left + (gap > 0 ? std::string(static_cast<size_t>(gap), ' ') + right : std::string());

    if (busy_) {
        long long ms = now_ms() - turn_t0_;
        std::string label = spin_label_.empty() ? "Working" : spin_label_;
        std::string a = fg_tag(t.accent) + kSpinFrames[spin_ % kSpinFrameCount] + " " + esc(label) + "…[/]";
        std::string meta = "[dim] (" + fmt_secs(ms);
        if (thinking_pct_ >= 0) meta += " · " + std::to_string(thinking_pct_) + "%";
        if (turn_tokens_ > 0) meta += " · ↓ " + fmt_count(turn_tokens_) + " tokens";
        meta += compacting_ ? ")" : " · esc to interrupt)";
        if (!queued_.empty()) meta += " · " + std::to_string(queued_.size()) + " queued";
        activity_.text = a + meta + "[/dim]";
    }
    tabs_.selected = page_ == PageSetup ? -1 : page_;
    tabs_.right = cfg_.url.empty() ? "[dim]not connected[/dim]" : "[dim]" + esc(cfg_.version) + "[/dim]";
}

void EasyApp::seed_from_history() {
    const std::string raw = cli_.dump_history();
    if (raw.size() <= 2) return;
    nlohmann::json arr = nlohmann::json::parse(raw, nullptr, false);
    if (arr.is_discarded() || !arr.is_array()) return;
    auto s_of = [](const nlohmann::json & j, const char * k) -> std::string {
        nlohmann::json::const_iterator it = j.find(k);
        return it != j.end() && it->is_string() ? it->get<std::string>() : std::string();
    };
    std::unordered_map<std::string, std::pair<size_t, size_t>> open_calls;
    long cur = -1;
    for (nlohmann::json::const_iterator jt = arr.begin(); jt != arr.end(); ++jt) {
        const nlohmann::json & jm = *jt;
        if (!jm.is_object()) continue;
        const std::string role = s_of(jm, "role");
        if (role == "user") {
            cur = -1;
            Message m;
            m.role = Message::User;
            m.done = true;
            Part p;
            p.text = s_of(jm, "content");
            m.parts.push_back(p);
            msgs_.push_back(m);
        } else if (role == "assistant") {
            std::string content = s_of(jm, "content");
            nlohmann::json::const_iterator tcs = jm.find("tool_calls");
            bool has_calls = tcs != jm.end() && tcs->is_array() && !tcs->empty();
            if (content.empty() && !has_calls) continue;
            if (cur < 0) {
                Message m;
                m.role = Message::Assistant;
                m.done = true;
                msgs_.push_back(m);
                cur = static_cast<long>(msgs_.size()) - 1;
            }
            Message & m = msgs_[static_cast<size_t>(cur)];
            if (!content.empty()) {
                Part p;
                p.text = content;
                m.parts.push_back(p);
            }
            if (has_calls) {
                for (nlohmann::json::const_iterator tc = tcs->begin(); tc != tcs->end(); ++tc) {
                    if (!tc->is_object()) continue;
                    nlohmann::json::const_iterator fn = tc->find("function");
                    if (fn == tc->end() || !fn->is_object()) continue;
                    Part p;
                    p.kind = PartKind::Tool;
                    p.tool.name = s_of(*fn, "name");
                    p.tool.args = s_of(*fn, "arguments");
                    p.tool.state = ToolState::Done;
                    m.parts.push_back(p);
                    std::string id = s_of(*tc, "id");
                    if (!id.empty()) open_calls[id] = std::make_pair(static_cast<size_t>(cur), m.parts.size() - 1);
                }
            }
        } else if (role == "tool") {
            std::unordered_map<std::string, std::pair<size_t, size_t>>::iterator it =
                open_calls.find(s_of(jm, "tool_call_id"));
            if (it == open_calls.end()) continue;
            Part & p = msgs_[it->second.first].parts[it->second.second];
            std::string content = s_of(jm, "content");
            if (content.compare(0, 7, "ERROR: ") == 0) p.tool.state = ToolState::Error;
            p.tool.result = content;
            open_calls.erase(it);
        }
    }
    if (msgs_.empty()) return;
    add_info("[dim]── Resumed " +
             esc(cfg_.session_path.empty() ? std::string("session") : stdfs::path(cfg_.session_path).filename().string()) +
             " ──[/dim]");
}

// ---------------------------------------------------------------- turns --

void EasyApp::finish_worker() {
    if (worker_.joinable() && !worker_live_.load()) worker_.join();
}

void EasyApp::start_turn(const std::string & prompt, const std::string & shown) {
    finish_worker();
    if (worker_.joinable()) return;
    Message u;
    u.role = Message::User;
    u.done = true;
    Part p;
    p.text = shown;
    u.parts.push_back(p);
    msgs_.push_back(u);
    busy_ = true;
    spin_label_ = "Thinking";
    thinking_pct_ = -1;
    turn_t0_ = now_ms();
    turn_tokens_ = 0;
    chat_.follow();
    chat_dirty_ = true;
    cli_.clear_cancel();
    worker_live_.store(true);
    worker_ = std::thread([this, prompt]() {
        std::string answer = cli_.chat(prompt);
        std::string err = cli_.last_error();
        bool ctx_full = cli_.last_was_ctx_full();
        bool incomplete = cli_.last_turn_was_incomplete();
        bool cancelled = cli_.cancel_requested();
        int pct = cli_.last_ctx_pct(), used = cli_.last_ctx_used(), total = cli_.last_n_ctx();
        int ptok = cli_.last_predicted_n();
        double pms = cli_.last_predicted_ms();
        std::string save_err;
        bool saved = !hooks_.save_session || hooks_.save_session(&save_err);
        post([=]() {
            Message & m = current_assistant();
            for (size_t i = 0; i < m.parts.size(); ++i)
                if (m.parts[i].kind == PartKind::Reasoning && m.parts[i].t1 == 0) m.parts[i].t1 = now_ms();
            m.done = true;
            m.interrupted = cancelled;
            if (ctx_full) m.error = "The conversation is too long for the model. Use /compact to summarize it, or /clear to start over.";
            else if (answer.empty() && !err.empty() && !cancelled) m.error = err;
            else if ((answer.empty() || incomplete) && !cancelled && m.parts.empty())
                m.error = "The model returned nothing. Try again or rephrase.";
            ++m.rev;
            busy_ = false;
            spin_label_.clear();
            thinking_pct_ = -1;
            ctx_pct_ = pct;
            ctx_used_ = used;
            ctx_total_ = total;
            last_tok_ = ptok >= 0 ? ptok : turn_tokens_ > 0 ? turn_tokens_ : -1;
            last_secs_ = (now_ms() - turn_t0_) / 1000.0;
            last_tps_ = ptok > 0 && pms > 1.0 ? ptok * 1000.0 / pms
                      : last_tok_ > 0 && last_secs_ > 0.05 ? last_tok_ / last_secs_ : -1.0;
            if (!saved) app_.notify("Could not save the session: " + save_err, kLongNoticeSeconds, gfx::ui::Tone::Warn);
            worker_live_.store(false);
            finish_worker();
            if (cancelled) {
                for (size_t i = 0; i < msgs_.size(); ++i) msgs_[i].queued = false;
                if (!queued_.empty()) {
                    msgs_.erase(std::remove_if(msgs_.begin(), msgs_.end(),
                                               [](const Message & x) { return x.role == Message::User && x.queued; }),
                                msgs_.end());
                    prompt_.set_text(queued_.front());
                    queued_.clear();
                }
            } else if (!queued_.empty()) {
                std::string next = queued_.front();
                queued_.pop_front();
                for (size_t i = 0; i < msgs_.size(); ++i) {
                    if (msgs_[i].role == Message::User && msgs_[i].queued) {
                        msgs_.erase(msgs_.begin() + static_cast<long>(i));
                        break;
                    }
                }
                start_turn(next, next);
            }
        });
        wake_write();
    });
}

void EasyApp::start_compress() {
    if (!hooks_.compress) return;
    finish_worker();
    if (busy_ || worker_.joinable()) {
        app_.notify("Wait for the current answer to finish", kNoticeSeconds, gfx::ui::Tone::Warn);
        return;
    }
    busy_ = true;
    compacting_ = true;
    spin_label_ = "Summarizing the conversation";
    turn_t0_ = now_ms();
    turn_tokens_ = 0;
    worker_live_.store(true);
    worker_ = std::thread([this]() {
        std::string err;
        bool ok = hooks_.compress(&err);
        if (hooks_.save_session) {
            std::string serr;
            hooks_.save_session(&serr);
        }
        post([this, ok, err]() {
            busy_ = false;
            compacting_ = false;
            spin_label_.clear();
            if (ok) add_info("[dim]── Conversation summarized ──[/dim]");
            else app_.notify("Could not summarize: " + (err.empty() ? std::string("see the log") : err),
                             kLongNoticeSeconds, gfx::ui::Tone::Bad);
            worker_live_.store(false);
            finish_worker();
        });
    });
}

void EasyApp::interrupt() {
    if (!busy_) return;
    cli_.request_cancel();
    resolve_pending(-1);
    spin_label_ = "Stopping";
}

void EasyApp::run_shell(const std::string & cmd) {
    if (cfg_.work_dir.empty()) {
        app_.notify("Chat-only session: commands are off", kNoticeSeconds, gfx::ui::Tone::Warn);
        return;
    }
    if (shell_live_.load()) {
        app_.notify("A command is still running", kNoticeSeconds, gfx::ui::Tone::Warn);
        return;
    }
    if (shell_thread_.joinable()) shell_thread_.join();
    Message m;
    m.role = Message::Shell;
    Part p;
    p.text = cmd;
    m.parts.push_back(p);
    msgs_.push_back(m);
    const size_t index = msgs_.size() - 1;
    chat_.follow();
    shell_live_.store(true);
    const std::string dir = cfg_.work_dir;
    shell_thread_ = std::thread([this, cmd, dir, index]() {
        const char * sh = std::getenv("SHELL");
        std::string shell = sh && *sh ? sh : "/bin/sh";
        std::string full = "cd '" + dir + "' && " + cmd + " 2>&1 </dev/null";
        std::string out;
        int pipefd[2];
        if (::pipe(pipefd) == 0) {
            pid_t pid = ::fork();
            if (pid == 0) {
                ::dup2(pipefd[1], 1);
                ::dup2(pipefd[1], 2);
                ::close(pipefd[0]);
                ::close(pipefd[1]);
                ::execl(shell.c_str(), shell.c_str(), "-c", full.c_str(), static_cast<char *>(nullptr));
                ::_exit(127);
            }
            ::close(pipefd[1]);
            char buf[kReadChunk];
            for (;;) {
                ssize_t n = ::read(pipefd[0], buf, sizeof buf);
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) break;
                if (out.size() < kShellOutputCap * 4) out.append(buf, static_cast<size_t>(n));
            }
            ::close(pipefd[0]);
            int status = 0;
            if (pid > 0) ::waitpid(pid, &status, 0);
            if (pid > 0 && WIFEXITED(status) && WEXITSTATUS(status) != 0)
                out += "\n(exit code " + std::to_string(WEXITSTATUS(status)) + ")";
        }
        post([this, cmd, out, index]() {
            if (index < msgs_.size() && msgs_[index].role == Message::Shell) {
                Part r;
                r.text = out;
                msgs_[index].parts.push_back(r);
                ++msgs_[index].rev;
            }
            std::string capped = out.size() > kShellOutputCap ? out.substr(0, kShellOutputCap) + "\n…(truncated)" : out;
            shell_attachments_.push_back("I ran `" + cmd + "` in the work folder. Output:\n```\n" + capped + "\n```");
            shell_live_.store(false);
        });
    });
}

void EasyApp::remember(const std::string & text) {
    if (cfg_.work_dir.empty()) {
        app_.notify("Chat-only session: no work folder for AGENTS.md", kNoticeSeconds, gfx::ui::Tone::Warn);
        return;
    }
    std::string path = cfg_.work_dir + "/AGENTS.md";
    std::string body;
    read_file(path, body, static_cast<size_t>(-1));
    if (!body.empty() && body.back() != '\n') body += "\n";
    body += "- " + text + "\n";
    std::string err;
    if (write_file_atomic(path, body, S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH, err))
        add_info("[dim]Remembered in AGENTS.md (used from the next start):[/dim] " + esc(text));
    else
        app_.notify("Could not write AGENTS.md: " + err, kLongNoticeSeconds, gfx::ui::Tone::Bad);
}

void EasyApp::submit() {
    std::string text = prompt_.text;
    std::string t = trim(text);
    if (t.empty()) return;
    if (history_.empty() || history_.back() != text) history_.push_back(text);
    if (history_.size() > kHistoryMax) history_.erase(history_.begin());
    history_pos_ = -1;
    prompt_.clear();
    comp_items_.clear();
    if (t[0] == '/') {
        run_command(t);
        return;
    }
    if (t[0] == '!') {
        std::string cmd = trim(t.substr(1));
        if (!cmd.empty()) run_shell(cmd);
        return;
    }
    if (t[0] == '#') {
        std::string note = trim(t.substr(1));
        if (!note.empty()) remember(note);
        return;
    }
    if (cfg_.url.empty()) {
        show_page(PageSetup);
        return;
    }
    std::string full = text;
    if (!shell_attachments_.empty()) {
        std::string pre;
        for (size_t i = 0; i < shell_attachments_.size(); ++i) pre += shell_attachments_[i] + "\n\n";
        full = pre + text;
        shell_attachments_.clear();
    }
    if (busy_) {
        queued_.push_back(full);
        Message u;
        u.role = Message::User;
        u.queued = true;
        u.done = true;
        Part p;
        p.text = text;
        u.parts.push_back(p);
        msgs_.push_back(u);
        chat_dirty_ = true;
        chat_.follow();
        return;
    }
    start_turn(full, text);
}

// ------------------------------------------------------------- commands --

std::string EasyApp::plan_markdown(const std::vector<easyai::PlanItem> & items) const {
    std::string s = "**Todos**\n\n";
    bool any = false;
    for (size_t i = 0; i < items.size(); ++i) {
        if (items[i].status == "deleted") continue;
        any = true;
        s += std::string(items[i].status == "done" ? "- [x] " : "- [ ] ") + items[i].text +
             (items[i].status == "working" ? " *(in progress)*" : items[i].status == "error" ? " *(failed)*" : "") + "\n";
    }
    if (!any) s += "No todos yet.";
    return s;
}

void EasyApp::clear_conversation() {
    finish_worker();
    if (busy_) {
        app_.notify("Wait for the current answer to finish (Esc stops it)", kNoticeSeconds, gfx::ui::Tone::Warn);
        return;
    }
    cli_.clear_history();
    plan_.clear();
    msgs_.clear();
    queued_.clear();
    shell_attachments_.clear();
    ctx_pct_ = -1;
    last_tok_ = -1;
    last_tps_ = -1;
    if (hooks_.save_session) {
        std::string err;
        hooks_.save_session(&err);
    }
    chat_dirty_ = true;
    app_.notify("New conversation", kNoticeSeconds, gfx::ui::Tone::Good);
}

void EasyApp::export_transcript(const std::string & path_in) {
    std::string path = path_in.empty() ? "easy-code-session.md" : path_in;
    if (!path.empty() && path[0] != '/' && !cfg_.work_dir.empty()) path = cfg_.work_dir + "/" + path;
    std::ostringstream o;
    o << "# easy-code session\n\n";
    for (size_t i = 0; i < msgs_.size(); ++i) {
        const Message & m = msgs_[i];
        if (m.role == Message::User) o << "## You\n\n" << (m.parts.empty() ? "" : m.parts[0].text) << "\n\n";
        else if (m.role == Message::Shell) {
            o << "## Command\n\n```\n$ " << (m.parts.empty() ? "" : m.parts[0].text) << "\n";
            if (m.parts.size() > 1) o << m.parts[1].text << "\n";
            o << "```\n\n";
        } else if (m.role == Message::Assistant) {
            o << "## Assistant\n\n";
            for (size_t k = 0; k < m.parts.size(); ++k) {
                const Part & p = m.parts[k];
                if (p.kind == PartKind::Text) o << p.text << "\n\n";
                else if (p.kind == PartKind::Reasoning) o << "<details><summary>Thinking</summary>\n\n" << p.text << "\n\n</details>\n\n";
                else o << "**Tool** `" << p.tool.name << "` " << p.tool.args << "\n\n```\n" << p.tool.result << "\n```\n\n";
            }
            if (!m.error.empty()) o << "> Error: " << m.error << "\n\n";
        }
    }
    std::string err;
    if (write_file_atomic(path, o.str(), S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH, err))
        app_.notify("Saved " + abbreviate_home(path), kNoticeSeconds, gfx::ui::Tone::Good);
    else
        app_.notify("Could not save: " + err, kLongNoticeSeconds, gfx::ui::Tone::Bad);
}

void EasyApp::suspend_terminal() {
    std::string s = "\x1b[?2004l\x1b[?1000l\x1b[?1002l\x1b[?1006l\x1b[0m\x1b[?25h\x1b[?1049l";
    ssize_t n = ::write(STDOUT_FILENO, s.data(), s.size());
    (void)n;
    if (have_termios_) ::tcsetattr(STDIN_FILENO, TCSANOW, &saved_termios_);
}

void EasyApp::resume_terminal() {
    termios raw = saved_termios_;
    term::makeRaw(raw);
    raw.c_lflag &= static_cast<tcflag_t>(~ISIG);
    if (have_termios_) ::tcsetattr(STDIN_FILENO, TCSANOW, &raw);
    std::string s = "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[?2004h\x1b[?1000h\x1b[?1002h\x1b[?1006h";
    ssize_t n = ::write(STDOUT_FILENO, s.data(), s.size());
    (void)n;
    app_.invalidate();
}

bool EasyApp::edit_in_editor(std::string & text, const std::string & path_or_suffix) {
    const char * ed = std::getenv("VISUAL");
    if (!ed || !*ed) ed = std::getenv("EDITOR");
    std::string editor = ed && *ed ? ed : "vi";
    std::string path = path_or_suffix;
    bool temp = path.empty() || path[0] != '/';
    if (temp) {
        char tmpl[] = "/tmp/easy-code-prompt-XXXXXX";
        int fd = ::mkstemp(tmpl);
        if (fd < 0) return false;
        ssize_t n = ::write(fd, text.data(), text.size());
        (void)n;
        ::close(fd);
        path = tmpl;
    }
    suspend_terminal();
    std::string cmd = editor + " '" + path + "'";
    int rc = std::system(cmd.c_str());
    resume_terminal();
    std::string out;
    bool ok = read_file(path, out, static_cast<size_t>(-1));
    if (temp) ::unlink(path.c_str());
    if (!ok || rc != 0) return false;
    while (!out.empty() && out.back() == '\n') out.pop_back();
    text = out;
    return true;
}

void EasyApp::open_model_picker() {
    if (cfg_.url.empty()) { show_page(PageSetup); return; }
    if (side_thread_.joinable()) side_thread_.join();
    app_.notify("Asking the server for its models…", kNoticeSeconds);
    const std::string url = cfg_.url, key = cfg_.api_key;
    side_thread_ = std::thread([this, url, key]() {
        std::vector<easyai::RemoteModel> models;
        std::string err;
        std::unique_ptr<easyai::Client> c = hooks_.side_client(url, key);
        bool ok = c && c->list_models(models);
        if (!ok && c) err = c->last_error();
        post([this, ok, models, err]() {
            if (!ok) {
                app_.notify("Could not list models: " + err, kLongNoticeSeconds, gfx::ui::Tone::Bad);
                return;
            }
            picker_.title = "Choose the model";
            picker_.items.clear();
            int current = 0;
            for (size_t i = 0; i < models.size(); ++i) {
                picker_.items.push_back(std::make_pair(models[i].id, models[i].owned_by));
                if (models[i].id == cfg_.model) current = static_cast<int>(i);
            }
            picker_.on_pick = [this, models](int idx) {
                app_.focus(prompt_);
                if (idx < 0) return;
                if (busy_) {
                    app_.notify("Wait for the current answer to finish", kNoticeSeconds, gfx::ui::Tone::Warn);
                    return;
                }
                cfg_.model = models[static_cast<size_t>(idx)].id;
                cli_.model(cfg_.model);
                app_.notify("Model: " + cfg_.model, kNoticeSeconds, gfx::ui::Tone::Good);
            };
            picker_.start(current);
            picker_.place(app_.screen());
            app_.openPopup(picker_, true);
            app_.focus(picker_);
        });
    });
}

void EasyApp::open_theme_picker() {
    picker_.title = "Choose the colours";
    picker_.items.clear();
    int current = 0;
    for (size_t i = 0; i < theme_list_.size(); ++i) {
        picker_.items.push_back(std::make_pair(theme_list_[i], std::string()));
        if (theme_list_[i] == theme_name_) current = static_cast<int>(i);
    }
    picker_.on_pick = [this](int idx) {
        app_.focus(prompt_);
        if (idx < 0) return;
        apply_theme(theme_list_[static_cast<size_t>(idx)]);
        cfg_.theme = theme_name_;
    };
    picker_.start(current);
    picker_.place(app_.screen());
    app_.openPopup(picker_, true);
    app_.focus(picker_);
}

void EasyApp::open_permissions() {
    std::vector<std::string> rules;
    {
        std::lock_guard<std::mutex> lk(rules_mu_);
        for (std::set<std::string>::const_iterator it = allowed_prefixes_.begin(); it != allowed_prefixes_.end(); ++it) {
            if (it->compare(0, 5, "bash:") == 0)
                rules.push_back("simple commands starting with `" + it->substr(5) + "`");
            else
                rules.push_back("all " + it->substr(0, it->size() - 1) + " code");
        }
        for (std::set<std::string>::const_iterator it = allowed_tools_.begin(); it != allowed_tools_.end(); ++it)
            rules.push_back("the tool " + *it);
    }
    choice_.title = "Permissions";
    choice_.question = "What may easy-code do without asking?";
    choice_.accent = app_.theme().accent;
    choice_.choices.clear();
    for (size_t i = 0; i < mode_list_.size(); ++i) choice_.choices.push_back(mode_list_[i]);
    choice_.choices.push_back("Forget the \"don't ask again\" answers");
    choice_.selected = mode_.load();
    choice_.body = [this, rules](ChatRows & out, int width) {
        add_wrapped(out, "[b]ask[/b] — asks before changing a file or running a command (safe default).", width, 0);
        add_wrapped(out, "[b]edits[/b] — changes files without asking; commands still ask.", width, 0);
        add_wrapped(out, "[b]plan[/b] — read-only: it looks around and explains, nothing is changed.", width, 0);
        add_wrapped(out, "[b]auto[/b] — never asks. Only for folders you can afford to lose.", width, 0);
        add_blank(out);
        if (rules.empty()) add_wrapped(out, "[dim]No \"don't ask again\" answers this session.[/dim]", width, 0);
        else {
            add_wrapped(out, "Allowed without asking this session:", width, 0);
            for (size_t i = 0; i < rules.size(); ++i) add_wrapped(out, "[dim]•[/dim] " + esc(rules[i]), width, 2);
        }
    };
    choice_.on_close = [this](int idx) {
        app_.focus(prompt_);
        if (idx < 0) return;
        if (idx < static_cast<int>(mode_list_.size())) set_mode(static_cast<Mode>(idx));
        else {
            std::lock_guard<std::mutex> lk(rules_mu_);
            allowed_prefixes_.clear();
            allowed_tools_.clear();
            app_.notify("Forgotten — easy-code will ask again", kNoticeSeconds, gfx::ui::Tone::Good);
        }
    };
    choice_.place(app_.screen());
    app_.openPopup(choice_, true);
    app_.focus(choice_);
}

void EasyApp::open_palette() {
    picker_.title = "Commands";
    picker_.items.clear();
    for (size_t i = 0; i < sizeof kCommands / sizeof kCommands[0]; ++i)
        picker_.items.push_back(std::make_pair(std::string(kCommands[i].name), std::string(kCommands[i].help)));
    picker_.on_pick = [this](int idx) {
        app_.focus(prompt_);
        if (idx < 0) return;
        run_command(picker_.items[static_cast<size_t>(idx)].first);
    };
    picker_.start(0);
    picker_.place(app_.screen());
    app_.openPopup(picker_, true);
    app_.focus(picker_);
}

void EasyApp::run_command(const std::string & line) {
    std::string cmd = line, arg;
    size_t sp = line.find_first_of(" \t");
    if (sp != std::string::npos) {
        cmd = line.substr(0, sp);
        arg = trim(line.substr(sp + 1));
    }
    if (cmd == "/help") show_page(PageHelp);
    else if (cmd == "/clear" || cmd == "/new" || cmd == "/reset") clear_conversation();
    else if (cmd == "/compact" || cmd == "/compress") start_compress();
    else if (cmd == "/plan" || cmd == "/todos") {
        if (busy_) app_.notify("The todo list is shown as it changes", kNoticeSeconds);
        else add_info(plan_markdown(plan_.items()));
    } else if (cmd == "/tools") {
        std::string s = "**Tools the assistant can use**\n\n";
        const std::vector<easyai::Tool> & tools = cli_.tools();
        for (size_t i = 0; i < tools.size(); ++i) {
            std::string d = first_line(tools[i].description);
            if (d.size() > 100) d = d.substr(0, 100) + "…";
            s += "- `" + tools[i].name + "` — " + d + "\n";
        }
        add_info(s);
    } else if (cmd == "/model" || cmd == "/models") {
        if (!arg.empty()) {
            if (busy_) app_.notify("Wait for the current answer to finish", kNoticeSeconds, gfx::ui::Tone::Warn);
            else { cfg_.model = arg; cli_.model(arg); app_.notify("Model: " + arg, kNoticeSeconds, gfx::ui::Tone::Good); }
        } else {
            open_model_picker();
        }
    } else if (cmd == "/manager") { show_page(PageModels); }
    else if (cmd == "/status") { show_page(PageModels); models_->enter(0); }
    else if (cmd == "/settings" || cmd == "/config") show_page(PageSettings);
    else if (cmd == "/theme") {
        if (!arg.empty()) {
            gfx::Theme t;
            Palette p;
            if (make_theme(arg, t, p)) { apply_theme(arg); cfg_.theme = arg; }
            else app_.notify("Unknown theme " + arg, kNoticeSeconds, gfx::ui::Tone::Warn);
        } else {
            open_theme_picker();
        }
    } else if (cmd == "/permissions") open_permissions();
    else if (cmd == "/mode") {
        if (arg == "ask" || arg == "edits" || arg == "plan" || arg == "auto") set_mode(mode_of(arg));
        else app_.notify("Use /mode ask, /mode edits, /mode plan or /mode auto", kNoticeSeconds, gfx::ui::Tone::Warn);
    } else if (cmd == "/init") {
        if (cfg_.work_dir.empty()) app_.notify("Chat-only session: no work folder", kNoticeSeconds, gfx::ui::Tone::Warn);
        else if (busy_) app_.notify("Wait for the current answer to finish", kNoticeSeconds, gfx::ui::Tone::Warn);
        else start_turn(kInitPrompt, "/init — describe this project in AGENTS.md");
    } else if (cmd == "/memory") {
        if (cfg_.work_dir.empty()) { app_.notify("Chat-only session: no work folder", kNoticeSeconds, gfx::ui::Tone::Warn); return; }
        std::string path = cfg_.work_dir + "/AGENTS.md";
        std::string body;
        if (!read_file(path, body, static_cast<size_t>(-1))) {
            std::string err;
            write_file_atomic(path, "# Project instructions\n\n", S_IRUSR | S_IWUSR | S_IRGRP | S_IROTH, err);
        }
        std::string dummy;
        edit_in_editor(dummy, path);
        app_.notify("AGENTS.md is used from the next start", kNoticeSeconds);
    } else if (cmd == "/editor") {
        std::string text = prompt_.text;
        if (edit_in_editor(text, std::string())) prompt_.set_text(text);
    } else if (cmd == "/export") export_transcript(arg);
    else if (cmd == "/exit" || cmd == "/quit") quit_app();
    else app_.notify("Unknown command " + cmd + " — /help lists them", kNoticeSeconds, gfx::ui::Tone::Warn);
}

// ---------------------------------------------------------------- pages --

void EasyApp::show_page(int page) {
    if (page == PageModels && cfg_.url.empty()) page = PageSetup;
    page_ = page;
    comp_items_.clear();
    if (page == PageChat) app_.focus(prompt_);
    else if (page == PageModels) { models_->enter(); models_->focus(); }
    else if (page == PageSettings) { load_settings_from_ini(); settings_.refresh(); app_.focus(settings_); settings_.focusFirst(); }
    else if (page == PageHelp) app_.focus(help_);
    else if (page == PageSetup) { app_.focus(setup_); setup_.focusFirst(); }
    app_.relayout();
}

// The INI this run loaded when the user may write it (an installer's
// /etc/easyai file usually is root-owned), else the per-user one.
std::string EasyApp::save_path() const {
    if (!cfg_.config_path.empty() && ::access(cfg_.config_path.c_str(), W_OK) == 0) return cfg_.config_path;
    return home_dir() + "/.easyai/easy-code.ini";
}

void EasyApp::build_help() {
    const gfx::Theme & t = app_.theme();
    std::string md =
        "# easy-code\n\n"
        "Type what you want in plain words and press **Enter**. easy-code reads the files of the folder you "
        "started it in, changes them and runs commands to get the job done — and asks you first, unless you "
        "allow it.\n\n"
        "## Keys\n\n"
        "| Key | What it does |\n|---|---|\n"
        "| Enter | send |\n"
        "| Shift+Enter / Ctrl+J | new line (also Alt+Enter, or `\\` at the end) |\n"
        "| ↑ / ↓ | earlier prompts (or move between lines) |\n"
        "| Esc | stop the answer · back to the chat |\n"
        "| Ctrl+C | clear the prompt; twice to quit |\n"
        "| Ctrl+D | quit (on an empty prompt) |\n"
        "| Shift+Tab | change what easy-code may do without asking |\n"
        "| Ctrl+R | show / hide the model's thinking |\n"
        "| Ctrl+O | show / hide full tool output |\n"
        "| Ctrl+P | all commands |\n"
        "| PgUp / PgDn, mouse wheel | scroll · End follows again |\n"
        "| F1 / F2 / F3 | Help / Settings / Models |\n"
        "| Ctrl+L | redraw the screen |\n\n"
        "To select text with the mouse, hold **Shift** while dragging.\n\n"
        "## Start a line with\n\n"
        "- `/` — a command (list below)\n"
        "- `@` — a file of this folder (Tab completes)\n"
        "- `!` — run a shell command yourself; its output goes with your next message\n"
        "- `#` — a note added to AGENTS.md (instructions easy-code reads at start)\n\n"
        "## What easy-code may do without asking\n\n"
        "- **ask** — asks before changing a file or running a command (default)\n"
        "- **edits** — changes files freely, still asks before commands\n"
        "- **plan** — read-only: it looks and explains, nothing is changed\n"
        "- **auto** — never asks (only for throw-away folders)\n\n"
        "When it asks: **Yes**, **Yes, and don't ask again** (this session), or **No** — then type what you "
        "want instead.\n\n"
        "## Commands\n\n"
        "| Command | What it does |\n|---|---|\n";
    for (size_t i = 0; i < sizeof kCommands / sizeof kCommands[0]; ++i)
        md += std::string("| `") + kCommands[i].name + "` | " + kCommands[i].help + " |\n";
    md += "\n## Settings\n\nF2 opens Settings: server, key, model, colours and the default permission mode. "
          "Save writes " + abbreviate_home(save_path()) + ".\n";
    ChatRows rows;
    help_width_ = help_.content_width();
    add_markdown(rows, md, std::max(1, help_width_ - 1), 0, pal_, t);
    help_.set_rows(rows);
    help_.to_top();
}

void EasyApp::load_settings_from_ini() {
    set_url_ = cfg_.url;
    set_key_ = cfg_.api_key;
    set_model_ = cfg_.model;
    set_mode_ = mode_.load();
    set_show_reasoning_ = show_reasoning_;
    set_theme_ = 0;
    for (size_t i = 0; i < theme_list_.size(); ++i)
        if (theme_list_[i] == theme_name_) set_theme_ = static_cast<int>(i);
    std::string err;
    easyai::config::Ini ini = easyai::config::load_ini_file(cfg_.config_path, err);
    auto on = [](const std::string & v) { return v == "on" || v == "true" || v == "yes" || v == "1"; };
    set_continue_ = on(ini.get("cli", "auto_continue"));
    set_chat_only_ = on(ini.get("cli", "chat_only"));
    set_temperature_ = ini.get("cli", "temperature");
    set_max_tokens_ = ini.get("cli", "max_tokens");
}

void EasyApp::build_settings() {
    settings_.section("Connection");
    settings_.text("Server address", &set_url_, "http://my-ai-box:8080");
    settings_.password("API key", &set_key_, "(none)");
    settings_.text("Model", &set_model_, "EasyAi");
    settings_.section("Behaviour");
    settings_.choice("Without asking", mode_list_, &set_mode_);
    settings_.check("Show the model's thinking", &set_show_reasoning_);
    settings_.choice("Colours", theme_list_, &set_theme_);
    settings_.check("Continue the last conversation at start", &set_continue_);
    settings_.check("Chat only (no files, no commands) — next start", &set_chat_only_);
    settings_.section("Answers");
    settings_.text("Temperature", &set_temperature_, "server default");
    settings_.text("Longest answer (tokens)", &set_max_tokens_, "server default");
    settings_.separator();
    settings_.button("Save", [this]() { save_settings(); });
    settings_.button("Test connection", [this]() { test_connection(set_url_, set_key_); });
    settings_.button("Back to chat", [this]() { show_page(PageChat); });
    settings_.note("Saved to " + abbreviate_home(save_path()) +
                   " ([cli] section).");
}

void EasyApp::build_setup() {
    setup_.note("Welcome to easy-code. Tell it where your AI server is — usually the address of your "
                "easyai box, like http://ai-box.local:8080.");
    setup_.separator();
    setup_.text("Server address", &set_url_, "http://ai-box.local:8080");
    setup_.password("API key", &set_key_, "(leave empty if the server has none)");
    setup_.text("Model", &set_model_, "EasyAi");
    setup_.separator();
    setup_.button("Test connection", [this]() { test_connection(set_url_, set_key_); });
    setup_.button("Save and start", [this]() { save_setup(); });
    setup_.note("This is saved to ~/.easyai/easy-code.ini (only you can read it). Ctrl+C quits.");
}

namespace {

std::string normalize_url(std::string u) {
    u = trim(u);
    if (!u.empty() && u.compare(0, 7, "http://") != 0 && u.compare(0, 8, "https://") != 0) u = "http://" + u;
    while (!u.empty() && u.back() == '/') u.pop_back();
    return u;
}

}  // namespace

void EasyApp::test_connection(const std::string & url_in, const std::string & key) {
    std::string url = normalize_url(url_in);
    if (url.empty()) {
        app_.notify("Type the server address first", kNoticeSeconds, gfx::ui::Tone::Warn);
        return;
    }
    if (side_thread_.joinable()) side_thread_.join();
    app_.notify("Connecting to " + url + " …", kNoticeSeconds);
    side_thread_ = std::thread([this, url, key]() {
        std::unique_ptr<easyai::Client> c = hooks_.side_client(url, key);
        std::vector<easyai::RemoteModel> models;
        bool ok = c && c->list_models(models);
        std::string err = ok || !c ? std::string() : c->last_error();
        post([this, ok, models, err]() {
            if (!ok) {
                app_.notify("Could not connect: " + err, kLongNoticeSeconds, gfx::ui::Tone::Bad);
                return;
            }
            std::string names;
            for (size_t i = 0; i < models.size() && i < 4; ++i) names += (i ? ", " : "") + models[i].id;
            app_.notify("Connected — " + std::to_string(models.size()) + " model(s): " + names, kLongNoticeSeconds,
                        gfx::ui::Tone::Good);
            if (set_model_.empty() && !models.empty()) { set_model_ = models[0].id; settings_.refresh(); setup_.refresh(); }
        });
    });
}

void EasyApp::save_settings() {
    if (busy_) {
        app_.notify("Wait for the current answer to finish", kNoticeSeconds, gfx::ui::Tone::Warn);
        return;
    }
    const std::string path = save_path();
    std::vector<std::pair<std::string, std::string>> kv;
    std::string url = normalize_url(set_url_);
    kv.push_back(std::make_pair("url", url));
    kv.push_back(std::make_pair("api_key", set_key_));
    kv.push_back(std::make_pair("model", set_model_));
    kv.push_back(std::make_pair("permission_mode", std::string(mode_name(static_cast<Mode>(set_mode_)))));
    kv.push_back(std::make_pair("show_reasoning", std::string(set_show_reasoning_ ? "on" : "off")));
    kv.push_back(std::make_pair("theme", theme_list_[static_cast<size_t>(set_theme_)]));
    kv.push_back(std::make_pair("auto_continue", std::string(set_continue_ ? "on" : "off")));
    kv.push_back(std::make_pair("chat_only", std::string(set_chat_only_ ? "on" : "off")));
    kv.push_back(std::make_pair("temperature", trim(set_temperature_)));
    kv.push_back(std::make_pair("max_tokens", trim(set_max_tokens_)));
    std::string err;
    if (!ini_write_keys(path, "cli", kv, err)) {
        app_.notify("Could not save: " + err, kLongNoticeSeconds, gfx::ui::Tone::Bad);
        return;
    }
    cfg_.config_path = path;
    cfg_.url = url;
    cfg_.api_key = set_key_;
    cfg_.model = set_model_.empty() ? std::string("EasyAi") : set_model_;
    if (!url.empty()) cli_.endpoint(url);
    cli_.api_key(set_key_);
    cli_.model(cfg_.model);
    set_mode(static_cast<Mode>(set_mode_), false);
    show_reasoning_ = set_show_reasoning_;
    apply_theme(theme_list_[static_cast<size_t>(set_theme_)]);
    cfg_.theme = theme_name_;
    char * end = nullptr;
    std::string temp = trim(set_temperature_);
    if (!temp.empty()) {
        float v = std::strtof(temp.c_str(), &end);
        if (end && *end == '\0') cli_.temperature(v);
    }
    std::string mt = trim(set_max_tokens_);
    if (!mt.empty()) {
        long v = std::strtol(mt.c_str(), &end, 10);
        if (end && *end == '\0') cli_.max_tokens(static_cast<int>(v));
    }
    ++render_gen_;
    app_.notify("Saved " + abbreviate_home(path), kNoticeSeconds, gfx::ui::Tone::Good);
}

void EasyApp::save_setup() {
    std::string url = normalize_url(set_url_);
    if (url.empty()) {
        app_.notify("Type the server address first", kNoticeSeconds, gfx::ui::Tone::Warn);
        return;
    }
    const std::string path = save_path();
    std::vector<std::pair<std::string, std::string>> kv;
    kv.push_back(std::make_pair("url", url));
    kv.push_back(std::make_pair("api_key", set_key_));
    kv.push_back(std::make_pair("model", set_model_));
    std::string err;
    if (!ini_write_keys(path, "cli", kv, err)) {
        app_.notify("Could not save: " + err, kLongNoticeSeconds, gfx::ui::Tone::Bad);
        return;
    }
    cfg_.config_path = path;
    cfg_.url = url;
    cfg_.api_key = set_key_;
    cfg_.model = set_model_.empty() ? std::string("EasyAi") : set_model_;
    cli_.endpoint(url);
    cli_.api_key(set_key_);
    cli_.model(cfg_.model);
    build_help();
    app_.notify("Saved — you can start", kNoticeSeconds, gfx::ui::Tone::Good);
    show_page(PageChat);
}

// ---------------------------------------------------------------- input --

void EasyApp::on_prompt_changed() {
    comp_items_.clear();
    comp_kind_ = 0;
    const std::string & s = prompt_.text;
    const size_t cur = prompt_.cursor;
    if (!s.empty() && s[0] == '/' && s.find_first_of(" \n") == std::string::npos) {
        comp_kind_ = '/';
        comp_from_ = 0;
        std::vector<std::pair<int, int>> scored;
        for (size_t i = 0; i < sizeof kCommands / sizeof kCommands[0]; ++i) {
            int sc = fuzzy_score(s.substr(1), kCommands[i].name + 1);
            if (sc >= 0) scored.push_back(std::make_pair(sc, static_cast<int>(i)));
        }
        std::stable_sort(scored.begin(), scored.end(),
                         [](const std::pair<int, int> & a, const std::pair<int, int> & b) { return a.first > b.first; });
        for (size_t i = 0; i < scored.size(); ++i)
            comp_items_.push_back(std::make_pair(std::string(kCommands[scored[i].second].name),
                                                 std::string(kCommands[scored[i].second].help)));
    } else if (!cfg_.work_dir.empty()) {
        size_t b = cur;
        while (b > 0 && s[b - 1] != ' ' && s[b - 1] != '\n') --b;
        if (b < s.size() && s[b] == '@') {
            if (!files_scanned_) {
                file_index_ = scan_files(cfg_.work_dir, kFileScanCap);
                files_scanned_ = true;
            }
            comp_kind_ = '@';
            comp_from_ = b;
            std::string pat = s.substr(b + 1, cur - b - 1);
            std::vector<std::pair<int, size_t>> scored;
            for (size_t i = 0; i < file_index_.size(); ++i) {
                int sc = fuzzy_score(pat, file_index_[i]);
                if (sc >= 0) scored.push_back(std::make_pair(sc, i));
            }
            std::stable_sort(scored.begin(), scored.end(),
                             [](const std::pair<int, size_t> & a, const std::pair<int, size_t> & b2) { return a.first > b2.first; });
            for (size_t i = 0; i < scored.size() && i < 200; ++i)
                comp_items_.push_back(std::make_pair(file_index_[scored[i].second], std::string()));
        }
    }
    if (comp_sel_ >= static_cast<int>(comp_items_.size())) comp_sel_ = 0;
    if (comp_items_.empty()) comp_sel_ = 0;
}

void EasyApp::accept_completion(bool submit_after) {
    if (comp_items_.empty()) return;
    const std::string item = comp_items_[static_cast<size_t>(comp_sel_)].first;
    if (comp_kind_ == '/') {
        comp_items_.clear();
        prompt_.set_text(item + (submit_after ? "" : " "));
        comp_items_.clear();
        if (submit_after) submit();
    } else {
        std::string s = prompt_.text;
        size_t end = prompt_.cursor;
        s.replace(comp_from_, end - comp_from_, "@" + item + " ");
        prompt_.text = s;
        prompt_.cursor = comp_from_ + item.size() + 2;
        comp_items_.clear();
    }
    comp_sel_ = 0;
}

void EasyApp::draw_overlay(gfx::ui::Painter & p) {
    if (page_ != PageChat || comp_items_.empty() || app_.popupOpen()) return;
    const gfx::Theme & t = app_.theme();
    const int n = std::min(kCompletionRows, static_cast<int>(comp_items_.size()));
    int top = std::max(0, comp_sel_ - n + 1);
    const int x = prompt_.bounds.x + 1;
    const int w = std::max(10, prompt_.bounds.width - 2);
    const int y0 = prompt_.bounds.y - n;
    if (y0 < 1) return;
    for (int i = 0; i < n; ++i) {
        size_t idx = static_cast<size_t>(top + i);
        bool sel = static_cast<int>(idx) == comp_sel_;
        gfx::Rect r = gfx::rect(x, y0 + i, w, 1);
        p.fill(r, sel ? t.accent : t.panel);
        Rgb fg = sel ? t.accentText : t.text;
        int lw = p.text(x + 1, y0 + i, gfx::ui::truncate(comp_items_[idx].first, w / 2), fg, sel ? gfx::ui::Bold : 0);
        if (!comp_items_[idx].second.empty())
            p.text(x + 1 + std::max(lw + 2, 16), y0 + i,
                   gfx::ui::truncate(comp_items_[idx].second, std::max(0, w - std::max(lw + 2, 16) - 2)),
                   sel ? t.accentText : t.dim);
    }
}

bool EasyApp::filter(const Event & e) {
    if (e.type == term::EventType::Resize) {
        choice_.place(app_.screen());
        question_.place(app_.screen());
        picker_.place(app_.screen());
        text_dialog_.place(app_.screen());
        build_help();
        chat_dirty_ = true;
        return false;
    }
    if (app_.popupOpen()) return false;
    if (e.type == term::EventType::Mouse) {
        if (page_ == PageChat && (e.button == term::MouseButton::WheelUp || e.button == term::MouseButton::WheelDown)) {
            chat_.scroll_by(e.button == term::MouseButton::WheelUp ? -3 : 3);
            return true;
        }
        return false;
    }
    if (e.type != term::EventType::Key) return false;
    const int k = e.key;
    if (k == term::KeyF1) { show_page(PageHelp); return true; }
    if (k == term::KeyF2) { show_page(PageSettings); return true; }
    if (k == term::KeyF3) { show_page(PageModels); return true; }
    if (e.ctrl && k == 'l') { app_.invalidate(); return true; }
    if (page_ == PageSetup) {
        if (e.ctrl && (k == 'c' || k == 'd')) { quit_app(); return true; }
        return false;
    }
    if (page_ != PageChat) {
        if (k == term::KeyEscape) { show_page(PageChat); return true; }
        if (e.ctrl && k == 'c') { show_page(PageChat); return true; }
        if (page_ == PageModels && models_->handle_key(e)) return true;
        if (page_ == PageHelp) {
            if (k == term::KeyUp) { help_.scroll_by(-1); return true; }
            if (k == term::KeyDown) { help_.scroll_by(1); return true; }
            if (k == term::KeyHome) { help_.to_top(); return true; }
        }
        return false;
    }
    // chat page
    if (!comp_items_.empty()) {
        const int n = static_cast<int>(comp_items_.size());
        if (k == term::KeyUp) { comp_sel_ = (comp_sel_ + n - 1) % n; return true; }
        if (k == term::KeyDown) { comp_sel_ = (comp_sel_ + 1) % n; return true; }
        if (k == term::KeyTab) { accept_completion(false); return true; }
        if (k == term::KeyEnter && !e.shift && !e.alt) { accept_completion(comp_kind_ == '/'); return true; }
        if (k == term::KeyEscape) { comp_items_.clear(); return true; }
    }
    if (k == term::KeyEscape) {
        if (busy_) interrupt();
        return true;
    }
    if (e.ctrl && k == 'c') {
        if (!prompt_.text.empty()) { prompt_.clear(); return true; }
        if (busy_) { interrupt(); return true; }
        long long now = now_ms();
        if (now - ctrl_c_at_ < kQuitWindowMs) { quit_app(); return true; }
        ctrl_c_at_ = now;
        app_.notify("Press Ctrl+C again to quit", static_cast<double>(kQuitWindowMs) / 1000.0);
        return true;
    }
    if (e.ctrl && k == 'd' && prompt_.text.empty()) { quit_app(); return true; }
    if (k == term::KeyBackTab) {
        Mode m = static_cast<Mode>(mode_.load());
        Mode next = m == Mode::Ask ? Mode::Edits : m == Mode::Edits ? Mode::Plan : Mode::Ask;
        set_mode(next);
        return true;
    }
    if (k == term::KeyTab) return true;
    if (e.ctrl && k == 'r') { show_reasoning_ = !show_reasoning_; ++render_gen_; return true; }
    if (e.ctrl && k == 'o') { expand_tools_ = !expand_tools_; ++render_gen_; return true; }
    if (e.ctrl && k == 'p') { open_palette(); return true; }
    if (k == term::KeyPageUp) { chat_.page(-1); return true; }
    if (k == term::KeyPageDown) { chat_.page(1); return true; }
    if (k == term::KeyEnd && prompt_.text.empty()) { chat_.follow(); return true; }
    if (k == term::KeyHome && prompt_.text.empty()) { chat_.to_top(); return true; }
    if (app_.focused() != &prompt_) app_.focus(prompt_);
    return false;
}

// Splits raw terminal bytes into events. Handles what parseEvent does not:
// bracketed paste, CSI-u / modifyOtherKeys Shift+Enter, Alt+Enter, Ctrl+J.
void EasyApp::handle_input(const std::string & bytes) {
    pending_input_ += bytes;
    static const std::string kPasteOpen = "\x1b[200~", kPasteClose = "\x1b[201~";
    for (;;) {
        if (pending_input_.empty()) return;
        if (pending_input_.compare(0, kPasteOpen.size(), kPasteOpen) == 0) {
            size_t end = pending_input_.find(kPasteClose);
            if (end == std::string::npos) {
                if (pending_input_.size() < kPasteMax) return;
                end = pending_input_.size();
            }
            std::string text = pending_input_.substr(kPasteOpen.size(), end - kPasteOpen.size());
            pending_input_.erase(0, std::min(pending_input_.size(), end + kPasteClose.size()));
            if (app_.popupOpen()) {
                for (size_t i = 0; i < text.size(); ++i) {
                    if (text[i] == '\n' || text[i] == '\r') continue;
                    Event ev;
                    ev.type = term::EventType::Key;
                    ev.key = static_cast<unsigned char>(text[i]);
                    if ((ev.key & 0x80) == 0) app_.dispatch(ev);
                }
            } else if (page_ == PageChat) {
                if (app_.focused() != &prompt_) app_.focus(prompt_);
                prompt_.insert(text);
            }
            continue;
        }
        static const char * const kNewlineSeqs[] = {"\x1b[13;2u", "\x1b[13;3u", "\x1b[13;5u", "\x1b[27;2;13~",
                                                    "\x1b[27;5;13~", "\x1b\r", "\x1b\n"};
        bool matched = false;
        for (size_t i = 0; i < sizeof kNewlineSeqs / sizeof kNewlineSeqs[0]; ++i) {
            size_t len = std::strlen(kNewlineSeqs[i]);
            if (pending_input_.compare(0, len, kNewlineSeqs[i]) == 0) {
                pending_input_.erase(0, len);
                Event ev;
                ev.type = term::EventType::Key;
                ev.key = term::KeyEnter;
                ev.shift = true;
                app_.dispatch(ev);
                matched = true;
                break;
            }
        }
        if (matched) continue;
        if (pending_input_[0] == '\n') {
            pending_input_.erase(0, 1);
            Event ev;
            ev.type = term::EventType::Key;
            ev.key = term::KeyEnter;
            ev.shift = true;
            app_.dispatch(ev);
            continue;
        }
        // An escape sequence that may still be arriving.
        if (pending_input_[0] == 0x1b && pending_input_.size() < kPasteOpen.size() &&
            kPasteOpen.compare(0, pending_input_.size(), pending_input_) == 0 && pending_input_.size() > 1)
            return;
        Event ev;
        if (!term::parseEvent(pending_input_, ev)) return;
        app_.dispatch(ev);
    }
}

void EasyApp::quit_app() {
    quitting_.store(true);
    resolve_pending(-1);
    if (busy_) cli_.request_cancel();
    app_.quit();
}

// ------------------------------------------------------------------ run --

int EasyApp::run() {
    if (::pipe(g_wake_fd) != 0) return 1;
    ::fcntl(g_wake_fd[0], F_SETFL, O_NONBLOCK);
    ::fcntl(g_wake_fd[1], F_SETFL, O_NONBLOCK);
    ::fcntl(g_wake_fd[0], F_SETFD, FD_CLOEXEC);
    ::fcntl(g_wake_fd[1], F_SETFD, FD_CLOEXEC);
    have_termios_ = ::tcgetattr(STDIN_FILENO, &saved_termios_) == 0;

    install_callbacks();
    wrap_tools();
    seed_from_history();
    build_ui();
    show_page(cfg_.url.empty() ? PageSetup : cfg_.start_page == "models" ? PageModels : PageChat);
    if (cfg_.url.empty()) load_settings_from_ini();

    {
        term::Session session(true);
        if (have_termios_) {
            termios raw;
            ::tcgetattr(STDIN_FILENO, &raw);
            raw.c_lflag &= static_cast<tcflag_t>(~ISIG);
            ::tcsetattr(STDIN_FILENO, TCSANOW, &raw);
        }
        session.enableMouse(true);
        session.write("\x1b[?2004h");
        struct sigaction sa;
        std::memset(&sa, 0, sizeof sa);
        sigemptyset(&sa.sa_mask);
        sa.sa_handler = on_winch;
        ::sigaction(SIGWINCH, &sa, nullptr);
        sa.sa_handler = on_terminate;
        ::sigaction(SIGTERM, &sa, nullptr);
        ::sigaction(SIGHUP, &sa, nullptr);
        ::sigaction(SIGINT, &sa, nullptr);

        std::string out;
        int last_w = -1;
        while (!app_.quitting()) {
            drain_posted();
            if (g_terminate) quit_app();
            if (g_resized) {
                g_resized = 0;
                Event ev;
                ev.type = term::EventType::Resize;
                app_.dispatch(ev);
            }
            if (busy_ || shell_live_.load()) ++spin_;
            if (page_ == PageModels && models_->wants_ticks()) models_->tick();
            // A frame lays the widgets out; when that changed a size the
            // rows built before it are stale: build and draw once more.
            for (int pass = 0; pass < kLayoutPasses; ++pass) {
                update_status();
                refresh_chat();
                if (page_ == PageHelp && help_.content_width() != help_width_) build_help();
                out.clear();
                app_.frame(out);
                session.write(out);
                const int w = chat_.content_width() * kSizeKey + status_.bounds.width;
                const bool help_stale = page_ == PageHelp && help_.content_width() != help_width_;
                if (w == last_w && !help_stale) break;
                last_w = w;
            }
            if (app_.quitting()) break;

            int timeout = -1;
            if (busy_ || shell_live_.load()) timeout = kSpinIntervalMs;
            else if (page_ == PageModels && models_->wants_ticks()) timeout = kModelsIntervalMs;
            else if (app_.noticeActive()) timeout = kNoticeIntervalMs;
            pollfd fds[2];
            fds[0].fd = STDIN_FILENO;
            fds[0].events = POLLIN;
            fds[0].revents = 0;
            fds[1].fd = g_wake_fd[0];
            fds[1].events = POLLIN;
            fds[1].revents = 0;
            int r = ::poll(fds, 2, timeout);
            if (r < 0) continue;
            if (fds[1].revents & POLLIN) {
                char buf[256];
                while (::read(g_wake_fd[0], buf, sizeof buf) > 0) {
                }
            }
            if (fds[0].revents & (POLLIN | POLLHUP)) {
                char buf[kReadChunk];
                ssize_t n = ::read(STDIN_FILENO, buf, sizeof buf);
                if (n == 0 && (fds[0].revents & POLLHUP)) quit_app();
                if (n > 0) {
                    std::string bytes(buf, static_cast<size_t>(n));
                    // A lone Esc, or a sequence cut by the read: wait briefly for the rest.
                    if (bytes[bytes.size() - 1] == 0x1b || (bytes[0] == 0x1b && bytes.size() < 3)) {
                        pollfd more;
                        more.fd = STDIN_FILENO;
                        more.events = POLLIN;
                        more.revents = 0;
                        if (::poll(&more, 1, kEscapeWaitMs) > 0) {
                            ssize_t m = ::read(STDIN_FILENO, buf, sizeof buf);
                            if (m > 0) bytes.append(buf, static_cast<size_t>(m));
                        }
                    }
                    handle_input(bytes);
                }
            }
        }
        quitting_.store(true);
        resolve_pending(-1);
        if (worker_.joinable()) {
            cli_.request_cancel();
            worker_.join();
        }
        drain_posted();
        session.write("\x1b[?2004l");
    }
    std::signal(SIGWINCH, SIG_DFL);
    if (shell_thread_.joinable()) shell_thread_.join();
    if (side_thread_.joinable()) side_thread_.join();
    ::close(g_wake_fd[0]);
    ::close(g_wake_fd[1]);
    g_wake_fd[0] = g_wake_fd[1] = -1;
    return 0;
}

}  // namespace

int run_app(easyai::Client & cli, easyai::Plan & plan, const AppConfig & cfg, const AppHooks & hooks) {
    EasyApp app(cli, plan, cfg, hooks);
    return app.run();
}

}  // namespace easy_code
