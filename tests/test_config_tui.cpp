// The full-screen configurator of easyai-config (services/easyai_config_tui.cpp),
// driven with keys and the mouse on Graphicx's offscreen TestScreen, on a
// temporary copy of resources/easyai.ini.example: what a person sees, what
// reaches the file, and what must never reach it.
//
//   easyai-test-config-tui <repo root> [<folder for screen dumps> [<ini file to show>]]
//
// With a folder, the screens are also written there as text, at 80x24 and
// 140x40, to be looked at (the ini file is copied first, never edited).
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "easyai/settings.hpp"
#include "easyai_config_tui.hpp"
#include "graphicx/testing.h"
#include "graphicx/widgets.h"
#include "inix/Config.h"
#include "inix/Document.h"

namespace term = gfx::terminal;
using gfx::ui::App;
using gfx::ui::TestScreen;

static int g_fail = 0, g_n = 0;
static TestScreen * g_screen = nullptr;      // with EASYAI_TEST_SHOW set, a failed check prints what was on it
static void failed(const std::string & what, const char * file, int line) {
    ++g_fail;
    std::printf("FAIL %s  (%s:%d)\n", what.c_str(), file, line);
    if (g_screen && std::getenv("EASYAI_TEST_SHOW")) std::printf("%s\n", g_screen->text().c_str());
}
#define CHECK(cond, what) do { ++g_n; if (!(cond)) failed(what, __FILE__, __LINE__); } while (0)
struct Shown {
    explicit Shown(TestScreen & s) { g_screen = &s; }
    ~Shown() { g_screen = nullptr; }
};

static std::string slurp(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream ss; ss << in.rdbuf();
    return ss.str();
}

static void spill(const std::string & path, const std::string & data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << data;
}

static bool has(const std::string & text, const std::string & part) { return text.find(part) != std::string::npos; }

// The values of a file, read the way the server's configurator reads them.
static inix::Values values_of(const std::string & path) {
    inix::Config c(easyai::settings::schema(slurp(path)), path);
    std::vector<inix::Problem> p;
    c.load(p);
    return c.all();
}

static std::vector<std::string> notes_of(const std::string & text) {
    std::vector<std::string> v;
    std::stringstream ss(text);
    for (std::string l; std::getline(ss, l);) {
        const std::size_t a = l.find_first_not_of(" \t");
        if (a != std::string::npos && (l[a] == '#' || l[a] == ';')) v.push_back(l);
    }
    return v;
}

// Every note of `before` is still in `after`, in the same order.
static bool notes_kept(const std::string & before, const std::string & after) {
    const std::vector<std::string> a = notes_of(before), b = notes_of(after);
    std::size_t at = 0;
    for (const auto & l : a) {
        while (at < b.size() && b[at] != l) ++at;
        if (at == b.size()) return false;
        ++at;
    }
    return true;
}

static std::vector<std::string> history_of(const std::string & path) {
    const std::size_t d = path.rfind('/');
    const std::string dir = path.substr(0, d + 1) + "." + path.substr(d + 1) + ".history";
    std::vector<std::string> v;
    if (DIR * h = ::opendir(dir.c_str())) {
        while (const dirent * e = ::readdir(h)) if (e->d_name[0] != '.') v.push_back(dir + "/" + e->d_name);
        ::closedir(h);
    }
    return v;
}

// Search for a setting and stand on the first one found.
static void find(TestScreen & s, const std::string & what) {
    s.type("/");
    s.type(what);
    s.key(term::KeyEnter);
}

static std::string g_shots;
static void shot(TestScreen & s, const std::string & name) {
    if (g_shots.empty()) return;
    const std::string size = std::to_string(s.columns()) + "x" + std::to_string(s.rows());
    spill(g_shots + "/" + size + "-" + name + ".txt", s.text() + "\n");
}

// ------------------------------------------------------------------ tests ----

static void test_changes(const std::string & file) {
    const std::string original = slurp(file);
    const inix::Values before = values_of(file);
    App app;
    easyai_config::Tui tui(app, file);
    CHECK(tui.ready(), "the reference file opens: " + tui.error());
    if (!tui.ready()) return;
    TestScreen s(app, 80, 24);
    Shown shown(s);
    CHECK(!tui.read_only(), "a file of our own can be written");
    CHECK(s.contains("Sections") && s.contains("Server") && s.contains("Engine") && s.contains("Voice assistant"),
          "the sections are listed under their groups");
    CHECK(s.contains("easyai-config") && s.contains("no changes"), "the top line names the tool and the state");

    // a switch flips in place
    const bool verbose = before.at("SERVER.verbose") == "on";
    find(s, "server.verbose");
    CHECK(s.contains("Verbose log") && s.contains("1 found"), "search finds a key by its name");
    CHECK(s.contains("[SERVER] verbose") && s.contains("Writes requests, tool calls"), "the explanation says where the key lives and what it does");
    s.type(" ");
    CHECK(tui.pending() == 1, "Space flips a switch into a pending change");
    CHECK(s.contains(verbose ? "[ ] off" : "[x] on") && s.contains("1 change not saved"), "the row and the top line show it");
    s.key(term::KeyEscape);
    CHECK(s.contains("*1"), "the section is marked as holding a change");

    // a choice offers only what is allowed, each with what it means
    find(s, "engine.preset");
    s.key(term::KeyEnter);
    CHECK(s.contains("Deterministic") && s.contains("Precise") && s.contains("Wild") && s.contains("Esc cancel"),
          "Enter on a choice lists the allowed options");
    CHECK(s.contains("No randomness"), "each option says what it means");
    s.type("p");                       // a letter jumps to the option starting with it
    s.key(term::KeyEnter);
    CHECK(tui.pending() == 2 && s.contains("Precise"), "picking an option makes it a pending change");
    s.key(term::KeyEscape);

    // a number out of its range is refused where it is typed
    find(s, "server.port");
    s.type("70000");
    CHECK(s.contains("must be from 1 to 65535"), "the limit is said while typing");
    s.key(term::KeyEnter);
    CHECK(tui.pending() == 2, "Enter on a number out of range changes nothing");
    CHECK(s.contains("must be from 1 to 65535") && s.contains("70000"), "the row stays open with the reason");
    s.key(term::KeyEscape);
    CHECK(!s.contains("70000") && tui.pending() == 2, "Esc gives the old value back");
    s.key(term::KeyEscape);

    // a rule between two values blocks saving: a certificate without its key
    find(s, "server.tls_cert");
    s.key(term::KeyEnter);
    CHECK(s.contains("TLS certificate") && s.contains("Enter OK"), "Enter on a path opens the line editor");
    s.type("/tmp/none.pem");
    s.key(term::KeyEnter);
    CHECK(tui.pending() == 3 && s.contains("https needs both"), "the rule's sentence is shown at the key");
    s.type("s");
    CHECK(!s.contains("Save these changes?"), "saving is not offered while a change is wrong");
    CHECK(slurp(file) == original, "a refused save leaves the file alone");
    s.type("u");
    s.advance(10);                     // the notice at the bottom has gone
    CHECK(tui.pending() == 2 && !s.contains("https needs both"), "u undoes the one change");
    s.key(term::KeyEscape);

    // the review, then the file
    s.type("s");
    CHECK(s.contains("Save these changes?"), "s opens the review");
    CHECK(s.contains(std::string("Verbose log: ") + (verbose ? "on → off" : "off → on")), "the review lists a change as old → new");
    CHECK(s.contains("Sampling preset:") && s.contains("→ Precise"), "the review names options by their labels");
    CHECK(slurp(file) == original, "nothing is written before Save");
    s.key(term::KeyEnter);
    CHECK(s.contains("Saved") && s.contains("sudo systemctl restart easyai-server") && s.contains("dashboard"),
          "after saving it says how to restart the server");
    s.key(term::KeyEnter);
    CHECK(tui.pending() == 0 && s.contains("no changes"), "nothing is pending after the save");

    const std::string after = slurp(file);
    const inix::Values now = values_of(file);
    CHECK(after != original, "the file changed");
    CHECK(now.at("SERVER.verbose") == (verbose ? "off" : "on"), "the switch is in the file");
    CHECK(now.at("ENGINE.preset") == "precise", "the choice is in the file");
    CHECK(now.at("SERVER.port") == before.at("SERVER.port"), "the refused number never reached the file");
    CHECK(now.at("SERVER.tls_cert") == before.at("SERVER.tls_cert"), "the undone change never reached the file");
    CHECK(notes_kept(original, after), "every note of the file is still there, in order");
    std::size_t differ = 0;
    for (const auto & kv : now) differ += before.count(kv.first) && before.at(kv.first) != kv.second;
    CHECK(differ == 2, "only the two settings changed: " + std::to_string(differ));
    const std::vector<std::string> history = history_of(file);
    CHECK(history.size() == 1 && slurp(history.empty() ? "" : history[0]) == original, "the previous file is kept beside it");

    // stepping stays inside the range; d and u put things back
    find(s, "server.port");
    const std::string port = before.at("SERVER.port");
    s.type("+");
    CHECK(tui.pending() == 1 && s.contains(std::to_string(std::atoi(port.c_str()) + 1)), "+ steps a number up");
    s.type("u");
    CHECK(tui.pending() == 0, "u undoes it");
    s.type("1");
    s.key(term::KeyEnter);
    CHECK(tui.pending() == 1, "a number in range is taken");
    for (int i = 0; i < 3; ++i) s.type("-");
    s.type("s");
    CHECK(s.contains("Port: " + port + " → 1") , "stepping down stops at the lowest value");
    s.key(term::KeyEscape);
    s.type("D");
    CHECK(s.contains("Discard the changes?"), "D asks before discarding");
    s.key(term::KeyRight);
    s.key(term::KeyEnter);
    CHECK(tui.pending() == 0, "discarding drops every change");
    s.key(term::KeyEscape);

    // a secret is typed masked and never shown
    find(s, "server.api_key");
    s.key(term::KeyEnter);
    CHECK(s.contains("a new secret") && s.contains("never shown"), "Enter on a secret asks for a new one");
    s.type("hunter2-hunter2-hunter2");
    CHECK(!s.contains("hunter2"), "what is typed for a secret is masked");
    s.key(term::KeyEnter);
    CHECK(tui.pending() == 1 && s.contains("a new secret") && !s.contains("hunter2"), "the row says only that a new secret waits");
    s.type("s");
    CHECK(s.contains("API key: a new secret") && !s.contains("hunter2"), "the review does not show it either");
    s.key(term::KeyEnter);
    s.key(term::KeyEnter);
    CHECK(values_of(file).at("SERVER.api_key") == "hunter2-hunter2-hunter2", "the secret is in the file");
    CHECK(!s.contains("hunter2") && s.contains("set"), "and the screen only says it is set");
    s.key(term::KeyDelete);
    CHECK(tui.pending() == 1 && s.contains("removed"), "Del marks a secret for removal");
    s.type("u");
    s.key(term::KeyEscape);

    // leaving with changes asks first
    find(s, "server.verbose");
    s.type(" ");
    s.type("q");
    CHECK(s.contains("Leave without saving?") && !app.quitting(), "q asks when changes are not saved");
    s.key(term::KeyEscape);
    CHECK(!app.quitting() && tui.pending() == 1, "Esc goes back to editing");
    s.type("u");
    s.type("q");
    CHECK(app.quitting(), "q leaves at once when nothing is pending");
}

static void test_parts(const std::string & file) {
    App app;
    easyai_config::Tui tui(app, file);
    if (!tui.ready()) { CHECK(false, "the file opens: " + tui.error()); return; }
    TestScreen s(app, 100, 30);
    Shown shown(s);

    // refused while a change waits
    find(s, "server.verbose");
    s.type(" ");
    s.type("a");
    CHECK(s.contains("Save or discard first"), "adding is refused while changes are not saved");
    s.key(term::KeyEnter);
    s.type("u");
    s.key(term::KeyEscape);

    // a model profile
    s.type("a");
    CHECK(s.contains("Add what?") && s.contains("A model profile") && s.contains("A peer model") && s.contains("An MCP user"),
          "a offers the three parts that repeat");
    s.key(term::KeyEnter);
    s.type("bad name");
    s.key(term::KeyEnter);
    CHECK(s.contains("New model profile") && s.contains("The name may hold"), "a bad name is refused in the dialog");
    for (int i = 0; i < 8; ++i) s.key(term::KeyBackspace);
    s.type("Test1.5");
    s.key(term::KeyEnter);
    CHECK(has(slurp(file), "[MODEL_Test1.5]"), "the profile's section is in the file");
    CHECK(s.contains("Profile: Test1.5") && s.contains("Context window"), "and on the screen, with the engine's keys");
    s.type("x");
    CHECK(s.contains("Remove the model profile Test1.5?"), "x asks before removing it");
    s.key(term::KeyRight);
    s.key(term::KeyEnter);
    CHECK(!has(slurp(file), "MODEL_Test1.5") && !s.contains("Profile: Test1.5"), "the profile is gone from the file and the screen");

    // an MCP user: the token is shown once
    s.type("a");
    s.key(term::KeyDown);
    s.key(term::KeyDown);
    s.key(term::KeyEnter);
    s.type("tester");
    s.key(term::KeyEnter);
    const std::string token = inix::Document::parse(slurp(file)).get("MCP_USER.tester");
    CHECK(token.size() == 64, "the new user has a token in the file");
    CHECK(s.contains("Added: tester") && s.contains(token), "the token is shown once");
    s.key(term::KeyEnter);
    CHECK(!s.contains(token) && s.contains("tester"), "and never again");
    s.type("x");
    CHECK(s.contains("Remove the MCP user tester?"), "x on a user's row removes that user");
    s.key(term::KeyRight);
    s.key(term::KeyEnter);
    CHECK(!has(slurp(file), "tester ="), "the user is gone from the file");
}

static void test_entry(const std::string & file, const std::string & original) {
    // problems already in the file are shown before the first key
    std::string text = original;
    const std::size_t at = text.find("\n[SERVER]\n");
    CHECK(at != std::string::npos, "the reference file has a [SERVER] section");
    if (at == std::string::npos) return;
    text.insert(at + 10, "port = 99999\nno_such_key = 1\n");
    spill(file, text);
    {
        App app;
        easyai_config::Tui tui(app, file);
        TestScreen s(app, 80, 24);
        Shown shown(s);
        CHECK(s.contains("Problems in the file") && s.contains("must be from 1 to 65535") && s.contains("no_such_key"),
              "problems of the file are listed on entry");
        CHECK(s.contains("line "), "with their line numbers");
        s.key(term::KeyEnter);
        CHECK(!s.contains("[ OK ]") && s.contains("2 problems in the file (p)"), "Enter closes the list; the top line keeps the count");
        s.type("p");
        CHECK(s.contains("[ OK ]") && s.contains("no_such_key"), "p shows the list again");
        s.key(term::KeyEnter);
        find(s, "server.port");
        CHECK(s.contains("└ line") && s.contains("Problem"), "the problem stands at its key and in the explanation");
        // the default is in use; choosing it on purpose still replaces the bad line
        s.type("d");
        CHECK(tui.pending() == 1, "d on a key the file holds wrongly is a change");
        s.type("s");
        s.key(term::KeyEnter);
        s.key(term::KeyEnter);
        CHECK(!has(slurp(file), "99999") && values_of(file).at("SERVER.port") == "8080", "saving it takes the bad value out of the file");
        CHECK(s.contains("1 problem in the file (p)"), "and one problem is left");
    }

    // a file this user cannot write: everything can be read, nothing changed
    spill(file, original);
    if (::geteuid() != 0) {
        ::chmod(file.c_str(), 0444);
        App app;
        easyai_config::Tui tui(app, file);
        TestScreen s(app, 80, 24);
        Shown shown(s);
        CHECK(tui.read_only(), "a file without write permission is read-only");
        CHECK(s.contains("Read-only") && s.contains("cannot be written"), "it says so on entry");
        CHECK(s.contains("chmod u+w") || s.contains("sudo"), "and how to get to change it");
        shot(s, "0-entry-read-only");
        s.key(term::KeyEnter);
        CHECK(s.contains("read-only"), "and on the top line");
        find(s, "server.verbose");
        CHECK(s.contains("[SERVER] verbose") && s.contains("Writes requests, tool calls"), "the explanations can still be read");
        s.type(" ");
        CHECK(tui.pending() == 0 && s.contains("Read-only"), "a change is refused with the reason");
        ::chmod(file.c_str(), 0644);
    }
}

static void test_screen(const std::string & file) {
    App app;
    easyai_config::Tui tui(app, file);
    if (!tui.ready()) { CHECK(false, "the file opens: " + tui.error()); return; }
    TestScreen s(app, 80, 24);
    Shown shown(s);
    if (s.contains("Problems in the file")) s.key(term::KeyEnter);

    // the mouse: a click goes to a row, a second one changes it
    CHECK(s.clickText("Engine"), "the section list can be clicked");
    CHECK(s.contains("[ENGINE]") && s.contains("Loading"), "a click shows that section under its sub-headings");
    CHECK(s.clickText("Sampling preset"), "a setting can be clicked");
    CHECK(s.contains("[ENGINE] preset") && s.contains("A named bundle"), "the click explains it");
    s.clickText("Sampling preset");
    CHECK(s.contains("Deterministic") && s.contains("Esc cancel"), "a second click opens its control");
    CHECK(s.clickText("Balanced") && tui.pending() == 1 && !s.contains("Esc cancel"), "a click on an option takes it");
    s.type("u");
    CHECK(tui.pending() == 0, "u puts it back");
    int wx = 0, wy = 0;
    s.find("Sampling preset", wx, wy);
    s.wheel(wx, wy, false);
    CHECK(s.contains("[ENGINE] temperature"), "the wheel moves to the next setting");

    // advanced keys are folded away until asked for
    CHECK(!s.contains("Seed"), "advanced keys are not shown at first");
    s.key(term::KeyEnd);
    CHECK(s.contains("Advanced:") && s.contains("Enter shows them"), "a row says how many there are");
    s.key(term::KeyEnter);
    s.key(term::KeyEnd);
    CHECK(s.contains("Seed"), "Enter on it shows them");

    // a key whose condition does not hold is not shown
    find(s, "engine.spec_draft_model");
    CHECK(s.contains("Nothing matches"), "Draft model is hidden while Speculative decoding does not need it");
    s.key(term::KeyEscape);
    find(s, "engine.spec_type");
    s.key(term::KeyEnter);
    s.type("s");                       // Second model
    s.key(term::KeyEnter);
    s.key(term::KeyEscape);
    find(s, "engine.spec_draft_model");
    CHECK(s.contains("Draft model") && s.contains("1 found"), "and appears when it does");
    s.key(term::KeyRight);             // into the explanation, to its end
    s.key(term::KeyEnd);
    CHECK(s.contains("Only when") && s.contains("Speculative decoding is Second model or") && s.contains("EAGLE-3 head"), "its condition is explained in words");
    s.key(term::KeyEscape);
    s.key(term::KeyEscape);

    // the help, and other sizes
    s.type("?");
    CHECK(s.contains("Keys") && s.contains("use the default") && s.contains("review the changes"), "? lists the keys");
    s.key(term::KeyEscape);
    s.resize(140, 40);
    CHECK(s.contains("Sections") && s.contains("[ENGINE] spec_draft_model") && s.contains("Only when"), "a wide terminal shows the whole explanation");
    int x = 0, y = 0, kx = 0, ky = 0;
    CHECK(s.find("[ENGINE] spec_draft_model", x, y) && s.find("Sections", kx, ky) && y == ky && x > 70, "which stands at the right, beside the two lists");
    s.resize(60, 16);
    CHECK(s.contains("Sections") && s.contains("Draft model"), "a small terminal still works");
    s.resize(30, 8);
    CHECK(s.contains("make the window larger"), "a tiny one says so and does not break");
    s.resize(80, 24);
    CHECK(s.contains("Sections") && s.contains("[ENGINE] spec_draft_model"), "and comes back");
}

static void test_more(const std::string & file) {
    App app;
    easyai_config::Tui tui(app, file);
    if (!tui.ready()) { CHECK(false, "the file opens: " + tui.error()); return; }
    TestScreen s(app, 80, 24);
    Shown shown(s);

    // Tab goes round the three panes; the bottom line follows and can be clicked
    CHECK(s.contains("Enter open"), "the bottom line starts with the keys of the section list");
    s.key(term::KeyTab);
    CHECK(s.contains("Enter edit") || s.contains("Enter type") || s.contains("Enter choose"), "Tab goes to the settings");
    s.key(term::KeyTab);
    CHECK(s.contains("↑↓ scroll"), "Tab again goes to the explanation");
    s.key(term::KeyTab);
    CHECK(s.contains("Enter open"), "and round to the sections");
    CHECK(s.clickText("? help") && s.contains("use the default"), "a key named on the bottom line can be clicked");
    s.key(term::KeyEscape);

    // a list, comma separated: each entry is checked
    find(s, "engine.override_kv");
    CHECK(s.contains("Metadata overrides"), "search finds advanced keys too");
    s.key(term::KeyEnter);
    CHECK(s.contains("Separate the entries with commas"), "a list is typed with commas");
    s.type("nonsense");
    s.key(term::KeyEnter);
    CHECK(s.contains("entry 1 (nonsense) must be key=type:value") && tui.pending() == 0, "a bad entry is refused with the reason");
    for (int i = 0; i < 8; ++i) s.key(term::KeyBackspace);
    s.type("a.b=int:1, c.d=str:x");
    s.key(term::KeyEnter);
    CHECK(tui.pending() == 1 && s.contains("a.b=int:1, c.d=str:x"), "a good list is taken");
    s.type("u");
    s.key(term::KeyEscape);

    // suggestions are offered, not enforced
    find(s, "server.host");
    s.key(term::KeyEnter);
    CHECK(s.contains("Tab offers: 127.0.0.1"), "suggested values are offered");
    s.key(term::KeyTab);
    s.key(term::KeyTab);
    s.key(term::KeyEnter);
    CHECK(tui.pending() <= 1 && s.contains("0.0.0.0"), "Tab puts a suggestion in the field");
    s.key(term::KeyEnter);
    for (int i = 0; i < 20; ++i) s.key(term::KeyBackspace);
    s.type("not a host!");
    s.key(term::KeyEnter);
    CHECK(s.contains("must be a host name or an IP address"), "a pattern is checked before the value is taken");
    s.key(term::KeyEscape);

    // someone else changes the file while it is open
    const std::size_t had = tui.pending();
    std::string text = slurp(file);
    const std::size_t at = text.find("\n[SERVER]\n");
    text.insert(at + 10, "webui_title = Changed outside\n");
    ::sleep(1);                        // the file's time has whole seconds
    spill(file, text);
    s.advance(5);
    CHECK(s.contains("changed on disk"), "a change made by someone else is noticed");
    CHECK(tui.pending() == had, "and the changes waiting here are kept");
    s.advance(10);
    s.key(term::KeyEscape);
    find(s, "server.webui_title");
    CHECK(s.contains("Changed outside"), "the new value is shown");
    s.key(term::KeyEscape);

    // dialogs follow the window, down to a size where nothing fits
    find(s, "engine.spec_type");
    s.key(term::KeyEnter);
    for (int w : {140, 60, 30, 12, 80}) s.resize(w, w / 3 + 2);
    CHECK(s.contains("Speculative decoding"), "a list of options survives the window changing");
    s.key(term::KeyEscape);
    s.type("?");
    for (int w : {140, 40, 10, 80}) s.resize(w, w / 4 + 3);
    s.key(term::KeyEscape);
    find(s, "server.host");
    s.key(term::KeyEnter);
    for (int w : {140, 40, 10, 80}) s.resize(w, w / 4 + 3);
    s.key(term::KeyEscape);
    s.resize(80, 24);
    CHECK(s.contains("Sections"), "and the screen is whole again at 80x24");
}

// Keys, clicks and window sizes at random: nothing may break, whatever the order.
static void test_random(const std::string & file) {
    App app;
    easyai_config::Tui tui(app, file);
    if (!tui.ready()) { CHECK(false, "the file opens: " + tui.error()); return; }
    TestScreen s(app, 80, 24);
    const int keys[] = {term::KeyUp, term::KeyDown, term::KeyDown, term::KeyDown, term::KeyLeft, term::KeyRight, term::KeyEnter, term::KeyEnter,
                        term::KeyEscape, term::KeyTab, term::KeyBackTab, term::KeyPageUp, term::KeyPageDown, term::KeyHome, term::KeyEnd,
                        term::KeyBackspace, term::KeyDelete, term::KeyF1, ' ', '+', '-', '/', '?', 'a', 'x', 'd', 'u', 'D', 'v', 'p', 's',
                        'e', 'n', 'o', 't', '1', '7', '0', '.', 'j', 'k'};
    const int n_keys = (int) (sizeof keys / sizeof keys[0]);
    unsigned long long seed = 20261231;            // EASYAI_TEST_SEED tries another order
    if (const char * e = std::getenv("EASYAI_TEST_SEED")) seed = std::strtoull(e, nullptr, 10);
    auto next = [&seed](int below) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return (int) ((seed >> 33) % (unsigned long long) below);
    };
    int w = 80, h = 24;
    for (int i = 0; i < 6000; ++i) {
        const int what = next(100);
        if (what < 78) s.key(keys[next(n_keys)], false, next(40) == 0);
        else if (what < 90) s.click(next(w), next(h));
        else if (what < 96) s.wheel(next(w), next(h), next(2) == 0);
        else { w = 8 + next(160); h = 3 + next(50); s.resize(w, h); }
    }
    s.resize(80, 24);
    for (int i = 0; i < 6; ++i) s.key(term::KeyEscape);
    CHECK(s.contains("easyai-config") && s.contains("Sections"), "6000 random keys, clicks and sizes leave a working screen");
    CHECK(easyai::settings::schema(slurp(file)).selfCheck().empty(), "and a file that still reads");
    std::vector<inix::Problem> p;
    inix::Config c(easyai::settings::schema(slurp(file)), file);
    c.load(p);
    std::size_t errors = 0;
    for (const auto & x : p) errors += x.level == inix::Problem::Error;
    CHECK(errors == 0, "with no value that breaks its rules: " + std::to_string(errors));
    std::printf("random run: %zu saves, %zu changes waiting at the end\n", history_of(file).size(), tui.pending());
}

// Who owns what after a save: the installer's file is root:<group>, writable by the group, and the
// server's own page must still get in after someone else saved here.
static void test_owner(const std::string & file) {
    if (::geteuid() == 0) { std::printf("skip: the owner checks are for a user who is not root\n"); return; }
    gid_t groups[64];
    const int n = ::getgroups(64, groups);
    gid_t other = ::getegid();
    for (int i = 0; i < n; ++i) if (groups[i] != ::getegid()) { other = groups[i]; break; }
    if (other == ::getegid()) { std::printf("skip: this user has one group only, the group checks need two\n"); return; }
    if (::chown(file.c_str(), (uid_t) -1, other) != 0 || ::chmod(file.c_str(), 0660) != 0) { CHECK(false, "the test file takes another group"); return; }
    const std::string dir = file.substr(0, file.rfind('/') + 1) + "." + file.substr(file.rfind('/') + 1) + ".history";
    for (const auto & old : history_of(file)) ::unlink(old.c_str());      // what the tests before this one kept
    ::rmdir(dir.c_str());
    {
        App app;
        easyai_config::Tui tui(app, file);
        if (!tui.ready()) { CHECK(false, "the file opens: " + tui.error()); return; }
        TestScreen s(app, 80, 24);
        Shown shown(s);
        find(s, "server.verbose");
        s.key(term::KeyEnter);
        s.type("s");
        CHECK(s.contains("is kept in"), "the review says where the file as it is goes");
        s.key(term::KeyEnter);
        CHECK(s.contains("Saved") && s.contains("is kept in"), "saved, the earlier file kept");
        struct stat st;
        CHECK(::stat(file.c_str(), &st) == 0 && st.st_gid == other && (st.st_mode & 0777) == 0660, "the file keeps its group and its mode");
        CHECK(::stat(dir.c_str(), &st) == 0 && st.st_gid == other && (st.st_mode & 0777) == 0770, "the folder of earlier versions goes to the same group");
        const std::vector<std::string> h = history_of(file);
        CHECK(h.size() == 1 && ::stat(h[0].c_str(), &st) == 0 && st.st_gid == other && (st.st_mode & 0777) == 0660,
              "and so does the version kept in it");
        s.key(term::KeyEnter);

        // someone else's folder: the save works, and the screen does not claim a copy was kept
        ::chmod(dir.c_str(), 0500);
        s.key(term::KeyEnter);
        s.type("s");
        CHECK(s.contains("No copy of the file as it is now can be kept"), "a folder that cannot be written is said before saving");
        s.key(term::KeyEnter);
        CHECK(s.contains("Saved") && s.contains("has not been kept"), "and after");
        CHECK(history_of(file).size() == 1, "nothing was added to it");
        ::chmod(dir.c_str(), 0700);
    }
    // a file only its owner writes keeps its history to its owner
    ::chmod(file.c_str(), 0600);
    {
        App app;
        easyai_config::Tui tui(app, file);
        TestScreen s(app, 80, 24);
        Shown shown(s);
        find(s, "server.verbose");
        s.key(term::KeyEnter);
        s.type("s");
        s.key(term::KeyEnter);
        struct stat st;
        CHECK(::stat(dir.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700, "a private file keeps a private folder of earlier versions");
        CHECK(::stat(file.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600, "and stays private itself");
    }
}

// ------------------------------------------------------------------ dumps ----

static void dumps(const std::string & file, int columns, int rows) {
    App app;
    easyai_config::Tui tui(app, file);
    if (!tui.ready()) return;
    TestScreen s(app, columns, rows);
    Shown shown(s);
    if (s.contains("Problems in the file")) { shot(s, "0-entry-problems"); s.key(term::KeyEnter); }
    shot(s, "1-sections");
    s.type("a");
    s.key(term::KeyDown);
    s.key(term::KeyDown);
    shot(s, "1b-add-what");
    s.key(term::KeyEnter);
    s.type("laptop");
    shot(s, "1c-name-of-the-new-user");
    s.key(term::KeyEnter);
    shot(s, "1d-token-shown-once");
    s.key(term::KeyEnter);
    shot(s, "1e-the-new-user");
    s.key(term::KeyLeft);
    s.key(term::KeyHome);
    s.key(term::KeyDown);
    s.key(term::KeyEnter);
    shot(s, "2-settings-of-a-section");
    find(s, "engine.preset");
    shot(s, "3-search-result-and-explanation");
    s.key(term::KeyEnter);
    shot(s, "4-choice-picker");
    s.type("p");
    s.key(term::KeyEnter);
    s.key(term::KeyEscape);
    find(s, "engine.spec_type");
    s.key(term::KeyEnter);
    shot(s, "4b-choice-picker-long");
    s.key(term::KeyEscape);
    s.key(term::KeyEscape);
    find(s, "server.verbose");
    s.type(" ");
    s.key(term::KeyEscape);
    find(s, "server.port");
    s.type("70000");
    shot(s, "5-number-being-edited-with-error");
    s.key(term::KeyEscape);
    s.type("+");
    s.key(term::KeyEscape);
    find(s, "server.host");
    s.key(term::KeyEnter);
    shot(s, "6-line-editor");
    s.key(term::KeyEscape);
    s.key(term::KeyEscape);
    find(s, "server.api_key");
    s.key(term::KeyEnter);
    s.type("typed-but-hidden");
    shot(s, "7-secret-entry");
    s.key(term::KeyEnter);
    s.key(term::KeyEscape);
    s.type("s");
    shot(s, "8-review");
    s.key(term::KeyEscape);
    s.type("?");
    shot(s, "9-help");
    s.key(term::KeyEscape);
    s.type("a");
    shot(s, "10-add-refused-while-changes-wait");
    s.key(term::KeyEscape);
    s.key(term::KeyLeft);
    shot(s, "11-sections-with-marks");
    s.type("q");
    shot(s, "12-leave-without-saving");
    s.key(term::KeyEscape);
    s.type("s");
    s.key(term::KeyEnter);
    shot(s, "13-saved");
}

int main(int argc, char ** argv) {
    const std::string root = argc > 1 ? argv[1] : ".";
    g_shots = argc > 2 ? argv[2] : "";
    const std::string shown = argc > 3 ? argv[3] : root + "/resources/easyai.ini.example";

    char tmpl[] = "/tmp/easyai-config-tui-XXXXXX";
    const char * made = ::mkdtemp(tmpl);
    if (!made) { std::printf("FAIL cannot make a temporary folder\n"); return 1; }
    const std::string dir = made, file = dir + "/easyai.ini";
    const std::string reference = slurp(root + "/resources/easyai.ini.example");
    CHECK(!reference.empty(), "resources/easyai.ini.example read");

    if (!g_shots.empty()) ::mkdir(g_shots.c_str(), 0755);
    spill(file, reference);
    test_changes(file);
    spill(file, reference);
    test_parts(file);
    test_entry(file, reference);
    spill(file, reference);
    test_screen(file);
    spill(file, reference);
    test_more(file);
    spill(file, reference);
    test_owner(file);
    ::chmod(file.c_str(), 0644);
    spill(file, reference);
    test_random(file);

    if (!g_shots.empty()) {
        spill(file, slurp(shown));
        dumps(file, 80, 24);
        spill(file, slurp(shown));
        dumps(file, 140, 40);
        std::printf("screens written to %s\n", g_shots.c_str());
    }

    const std::string clean = "rm -rf '" + dir + "'";
    if (std::system(clean.c_str()) != 0) std::printf("note: %s was left behind\n", dir.c_str());
    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAILED" : "ok", g_n, g_fail);
    return g_fail ? 1 : 0;
}
