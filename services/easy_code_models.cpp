// easy-code — the Models page: the server's /models dashboard (Status,
// Local, Recommend, Downloads) on Graphicx. Every request runs on the page's
// own thread over a second Client (the chat Client may be streaming) and the
// result comes back to the interface thread through `post`.
#include "easy_code_tui.hpp"

#include "easyai/client.hpp"
#include "easyai/model_manager.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <deque>
#include <mutex>

namespace easy_code {

namespace term = gfx::terminal;
using json = nlohmann::json;
using gfx::ui::Event;

namespace {

const long long kStatusRefreshMs   = 2000;
const long long kDownloadRefreshMs = 800;
const int       kStatusColumns     = 3;
const int       kWideStatusWidth   = 120;
const int       kStatusLabelWidth  = 18;
const int       kCatalogueLimit    = 100;

enum Tab { TabStatus = 0, TabLocal, TabRecommend, TabDownloads, TabCount };

long long now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

const json & jobj(const json & j, const char * k) {
    static const json null_j;
    if (j.is_object()) {
        json::const_iterator it = j.find(k);
        if (it != j.end()) return *it;
    }
    return null_j;
}

std::string js(const json & j, const char * k, const std::string & def = std::string()) {
    const json & v = jobj(j, k);
    if (v.is_string()) return v.get<std::string>();
    if (v.is_number_integer()) return std::to_string(v.get<long long>());
    if (v.is_number_float()) {
        char b[32];
        std::snprintf(b, sizeof b, "%g", v.get<double>());
        return b;
    }
    if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    return def;
}

double jd(const json & j, const char * k) {
    const json & v = jobj(j, k);
    if (v.is_number()) return v.get<double>();
    return 0;
}

bool jb(const json & j, const char * k, bool def = false) {
    const json & v = jobj(j, k);
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number()) return v.get<double>() != 0;
    return def;
}

std::string fmt_bytes(double b) {
    const char * const u[] = {"B", "KB", "MB", "GB", "TB", "PB"};
    int i = 0;
    while (b >= 1024.0 && i < 5) { b /= 1024.0; ++i; }
    char out[40];
    std::snprintf(out, sizeof out, i == 0 ? "%.0f %s" : "%.1f %s", b, u[i]);
    return out;
}

std::string fmt_int(long long n) {
    std::string s = std::to_string(n < 0 ? -n : n), out;
    int c = 0;
    for (std::string::reverse_iterator it = s.rbegin(); it != s.rend(); ++it) {
        if (c && c % 3 == 0) out += ',';
        out += *it;
        ++c;
    }
    if (n < 0) out += '-';
    std::reverse(out.begin(), out.end());
    return out;
}

std::string f1(double x) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f", x);
    return b;
}

std::string base_name(const std::string & p) {
    size_t s = p.find_last_of('/');
    return s == std::string::npos ? p : p.substr(s + 1);
}

std::string urlenc(const std::string & s) {
    std::string o;
    const char * hex = "0123456789ABCDEF";
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') o += static_cast<char>(c);
        else { o += '%'; o += hex[c >> 4]; o += hex[c & 15]; }
    }
    return o;
}

const std::vector<std::string> & fit_opts() {
    static const std::vector<std::string> v = {"good", "marginal", "perfect", "any"};
    return v;
}
const std::vector<std::string> & sort_opts() {
    static const std::vector<std::string> v = {"score", "downloads", "likes", "params", "tps", "mem"};
    return v;
}
const std::vector<std::string> & uc_opts() {
    static const std::vector<std::string> v = {"all", "general", "coding", "reasoning", "chat", "multimodal", "embedding"};
    return v;
}

std::string tone_tag(easyai::manager::StatusTone t) {
    switch (t) {
        case easyai::manager::StatusTone::Good:   return "[good]";
        case easyai::manager::StatusTone::Warn:   return "[warn]";
        case easyai::manager::StatusTone::Bad:    return "[bad]";
        case easyai::manager::StatusTone::Muted:  return "[dim]";
        case easyai::manager::StatusTone::Accent: return "[accent]";
        default:                                  return "[text]";
    }
}

}  // namespace

struct ModelsPage::Impl {
    gfx::ui::App & app;
    Poster post;
    ClientMaker make_client;
    std::string password;
    ModelsPage * owner;

    gfx::ui::Tabs tabs;
    gfx::ui::RichLabel header;
    ChatView status_view;
    gfx::ui::Table local_table;
    gfx::ui::Table rec_table;
    gfx::ui::RichLabel dl_label;
    gfx::ui::ProgressBar dl_bar;
    gfx::ui::Table files_table;
    gfx::ui::RichLabel hint;
    ChoiceDialog detail;
    TextDialog input;

    int tab = TabStatus;
    json status, local, recommend, files, dlstatus;
    bool local_loaded = false, rec_loaded = false;
    long long status_at = 0, dl_at = 0;
    std::string rec_search, dl_repo;
    int rec_minfit = 0, rec_usecase = 0, rec_sort = 0;
    bool rec_finder = false;
    int rec_prev_minfit = 0, rec_prev_sort = 0;

    // request thread
    std::thread thread;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::function<void(easyai::Client &)>> jobs;
    bool stop = false;
    int in_flight = 0;
    std::unique_ptr<easyai::Client> client;
    bool logged_in = false;

    Impl(gfx::ui::App & a, Poster p, ClientMaker m, const std::string & pw, ModelsPage * o)
        : app(a), post(p), make_client(m), password(pw), owner(o) {
        tabs.tabs.push_back("Status");
        tabs.tabs.push_back("Local");
        tabs.tabs.push_back("Recommend");
        tabs.tabs.push_back("Downloads");
        tabs.onChange = [this](int i) { show_tab(i); };
        local_table.sortable = false;
        local_table.border = false;
        local_table.addColumn("", 2);
        local_table.addColumn("name");
        local_table.addColumn("size", 11, gfx::Align::Right);
        local_table.addColumn("modified", 12);
        local_table.onActivate = [this](int) { local_detail(); };
        rec_table.sortable = false;
        rec_table.border = false;
        rec_table.addColumn("model");
        rec_table.addColumn("params", 7, gfx::Align::Right);
        rec_table.addColumn("quant", 8);
        rec_table.addColumn("fit", 9);
        rec_table.addColumn("mode", 11);
        rec_table.addColumn("score", 6, gfx::Align::Right);
        rec_table.addColumn("tok/s", 7, gfx::Align::Right);
        rec_table.addColumn("downloads", 11, gfx::Align::Right);
        rec_table.onActivate = [this](int) { rec_detail(); };
        files_table.sortable = false;
        files_table.border = false;
        files_table.addColumn("file");
        files_table.addColumn("size", 12, gfx::Align::Right);
        files_table.onActivate = [this](int) { download_selected(); };
        dl_bar.showPercent = true;
        status_view.to_top();
        app.add(tabs);
        app.add(header);
        app.add(status_view);
        app.add(local_table);
        app.add(rec_table);
        app.add(dl_label);
        app.add(dl_bar);
        app.add(files_table);
        app.add(hint);
        thread = std::thread([this]() { loop(); });
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        if (thread.joinable()) thread.join();
    }

    void loop() {
        for (;;) {
            std::function<void(easyai::Client &)> job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [this]() { return stop || !jobs.empty(); });
                if (stop) return;
                job = jobs.front();
                jobs.pop_front();
            }
            if (!client) client = make_client();
            if (client && ensure_login(*client)) job(*client);
            post([this]() { --in_flight; });
        }
    }

    // Request thread. False (and a prompt posted) while a password is needed.
    bool ensure_login(easyai::Client & c) {
        if (logged_in) return true;
        if (!easyai::manager::login_required(c)) { logged_in = true; return true; }
        std::string pw;
        {
            std::lock_guard<std::mutex> lk(mu);
            pw = password;
        }
        if (pw.empty()) {
            post([this]() { ask_password(); });
            return false;
        }
        if (c.models_login(pw)) { logged_in = true; return true; }
        std::string err = c.last_error();
        post([this, err]() {
            std::lock_guard<std::mutex> lk(mu);
            password.clear();
            note("Model manager login failed: " + err, gfx::ui::Tone::Bad);
        });
        return false;
    }

    void submit(std::function<void(easyai::Client &)> job) {
        ++in_flight;
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(job);
        }
        cv.notify_one();
    }

    void note(const std::string & text, gfx::ui::Tone tone = gfx::ui::Tone::Normal) {
        if (owner->notify) owner->notify(text, tone);
    }

    void ask_password() {
        if (app.popupOpen()) return;
        input.title = "Model manager";
        input.label = "This server's model manager needs its password";
        input.hint = "The webui password (--webui-password / EASYAI_WEBUI_PASSWORD).";
        input.value.clear();
        input.masked = true;
        input.on_close = [this](bool ok, const std::string & v) {
            if (!ok || v.empty()) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                password = v;
            }
            refresh_current(true);
        };
        input.place(app.screen());
        app.openPopup(input, true);
    }

    void ask_text(const std::string & title, const std::string & label, const std::string & value,
                  std::function<void(const std::string &)> done) {
        input.title = title;
        input.label = label;
        input.hint.clear();
        input.value = value;
        input.masked = false;
        input.on_close = [done](bool ok, const std::string & v) {
            if (ok) done(v);
        };
        input.place(app.screen());
        app.openPopup(input, true);
    }

    // GET / POST on the request thread; the result lands on the interface thread.
    void get(const std::string & path, std::function<void(bool, const json &, const std::string &)> done) {
        submit([this, path, done](easyai::Client & c) {
            std::string body;
            int status_code = 0;
            bool ok = c.get_json(path, body, &status_code);
            json j = ok ? json::parse(body, nullptr, false) : json();
            std::string err = ok ? std::string() : c.last_error();
            if (ok && j.is_discarded()) { ok = false; err = "bad JSON from " + path; }
            if (status_code == 401) logged_in = false;
            post([done, ok, j, err]() { done(ok, j, err); });
        });
    }

    void post_json(const std::string & path, const json & b, std::function<void(bool, const json &, const std::string &)> done) {
        submit([this, path, b, done](easyai::Client & c) {
            std::string body;
            bool ok = c.post_json(path, b.dump(), body);
            json j = ok ? json::parse(body, nullptr, false) : json();
            std::string err = ok ? std::string() : c.last_error();
            if (ok && j.is_discarded()) j = json::object();
            post([done, ok, j, err]() { done(ok, j, err); });
        });
    }

    // ---- fetching ----
    void fetch_status() {
        status_at = now_ms();
        get("/models/api/status", [this](bool ok, const json & j, const std::string & err) {
            if (!ok) { header.text = "[bad]" + gfx::ui::escapeRich(err) + "[/bad]"; return; }
            status = j;
            render_status();
        });
    }

    void fetch_local() {
        get("/models/api/local", [this](bool ok, const json & j, const std::string & err) {
            local_loaded = true;
            if (!ok) { note(err, gfx::ui::Tone::Bad); return; }
            local = j;
            render_local();
        });
    }

    void sync_finder() {
        const bool want = !rec_search.empty();
        if (want && !rec_finder) {
            rec_prev_minfit = rec_minfit;
            rec_prev_sort = rec_sort;
            rec_minfit = static_cast<int>(fit_opts().size()) - 1;
            rec_sort = 1;
        } else if (!want && rec_finder) {
            rec_minfit = rec_prev_minfit;
            rec_sort = rec_prev_sort;
        }
        rec_finder = want;
    }

    void fetch_recommend() {
        sync_finder();
        std::string p = "/models/api/models?limit=" + std::to_string(kCatalogueLimit) + "&sort=" + urlenc(sort_opts()[static_cast<size_t>(rec_sort)]);
        p += "&min_fit=" + urlenc(fit_opts()[static_cast<size_t>(rec_minfit)]);
        p += "&use_case=" + urlenc(uc_opts()[static_cast<size_t>(rec_usecase)]);
        if (!rec_search.empty()) p += "&search=" + urlenc(rec_search);
        render_rec_header();
        get(p, [this](bool ok, const json & j, const std::string & err) {
            rec_loaded = true;
            if (!ok) { note(err, gfx::ui::Tone::Bad); return; }
            recommend = j;
            render_recommend();
        });
    }

    void fetch_dl() {
        dl_at = now_ms();
        get("/models/api/download/status", [this](bool ok, const json & j, const std::string &) {
            if (ok) dlstatus = j;
            render_downloads();
        });
    }

    void list_files() {
        if (dl_repo.empty()) return;
        get("/models/api/hf/files?repo=" + urlenc(dl_repo), [this](bool ok, const json & j, const std::string & err) {
            if (!ok) { note(err, gfx::ui::Tone::Bad); return; }
            files = j;
            files_table.selected = 0;
            render_downloads();
        });
    }

    void refresh_current(bool force) {
        if (tab == TabStatus) fetch_status();
        else if (tab == TabLocal && (force || !local_loaded)) fetch_local();
        else if (tab == TabRecommend && (force || !rec_loaded)) fetch_recommend();
        else if (tab == TabDownloads) fetch_dl();
    }

    // ---- rendering ----
    void render_status() {
        std::vector<easyai::manager::StatusPanel> panels = easyai::manager::status_panels(status.dump());
        const int width = std::max(20, status_view.content_width() - 1);
        const bool wide = width >= kWideStatusWidth;
        std::vector<ChatRows> cols(wide ? kStatusColumns : 1);
        const int colw = wide ? (width - (kStatusColumns - 1) * 2) / kStatusColumns : width;
        for (size_t i = 0; i < panels.size(); ++i) {
            ChatRows & out = cols[wide ? static_cast<size_t>(std::max(0, std::min(kStatusColumns - 1, panels[i].column))) : 0];
            if (!out.empty()) add_blank(out);
            add_wrapped(out, "[b][accent]" + gfx::ui::escapeRich(panels[i].title) + "[/accent][/b]", colw, 0);
            for (size_t k = 0; k < panels[i].rows.size(); ++k) {
                const easyai::manager::StatusRow & r = panels[i].rows[k];
                std::string label = gfx::ui::truncate(r.label, kStatusLabelWidth - 1);
                label += std::string(static_cast<size_t>(std::max(0, kStatusLabelWidth - gfx::ui::columns(label))), ' ');
                add_wrapped(out, tone_tag(r.tone) + gfx::ui::escapeRich(r.value) + "[/]", colw, 0,
                            "[dim]" + gfx::ui::escapeRich(label) + "[/dim]",
                            std::string(static_cast<size_t>(kStatusLabelWidth), ' '));
            }
        }
        ChatRows rows;
        size_t n = 0;
        for (size_t c = 0; c < cols.size(); ++c) n = std::max(n, cols[c].size());
        for (size_t y = 0; y < n; ++y) {
            ChatRow row;
            for (size_t c = 0; c < cols.size(); ++c) {
                gfx::ui::RichLine cell = y < cols[c].size() ? cols[c][y].line : gfx::ui::RichLine();
                int have = gfx::ui::richColumns(cell);
                row.line.insert(row.line.end(), cell.begin(), cell.end());
                if (c + 1 < cols.size()) {
                    gfx::ui::RichSpan pad;
                    pad.text.assign(static_cast<size_t>(std::max(0, colw - have) + 2), ' ');
                    pad.style = gfx::ui::richStyle();
                    row.line.push_back(pad);
                }
            }
            rows.push_back(row);
        }
        status_view.set_rows(rows);
        header.text = "[dim]Live server status · refreshes every 2s[/dim]";
    }

    void render_local() {
        local_table.rows.clear();
        const json & m = jobj(local, "models");
        if (m.is_array()) {
            for (json::const_iterator it = m.begin(); it != m.end(); ++it) {
                const json & mm = *it;
                bool cur = jb(mm, "is_current"), def = jb(mm, "is_default");
                std::string marker = cur && def ? "◉" : cur ? "●" : def ? "○" : " ";
                std::string nm = js(mm, "name");
                if (!js(mm, "link_target").empty()) nm += " → " + js(mm, "link_target");
                std::time_t mt = static_cast<std::time_t>(jd(mm, "mtime"));
                char date[16] = "—";
                if (mt > 0) {
                    std::tm tmv;
                    localtime_r(&mt, &tmv);
                    std::strftime(date, sizeof date, "%Y-%m-%d", &tmv);
                }
                std::vector<std::string> row;
                row.push_back(marker);
                row.push_back(nm);
                row.push_back(fmt_bytes(jd(mm, "size_bytes")));
                row.push_back(date);
                local_table.rows.push_back(row);
            }
        }
        if (local_table.selected >= static_cast<int>(local_table.rows.size()))
            local_table.selected = static_cast<int>(local_table.rows.size()) - 1;
        if (local_table.selected < 0 && !local_table.rows.empty()) local_table.selected = 0;
        std::string run = js(local, "running"), def = js(local, "default_target");
        std::string h = "[dim]" + gfx::ui::escapeRich(js(local, "dir")) + "  ·  [/dim][good]●[/good][dim] running  [/dim][accent]○[/accent][dim] default at next start[/dim]";
        if (!run.empty() && !def.empty() && run != def)
            h += "  [warn]running " + gfx::ui::escapeRich(base_name(run)) + " ≠ default " + gfx::ui::escapeRich(base_name(def)) + "[/warn]";
        if (local_table.rows.empty()) h += "  [dim](no models yet — see the Downloads tab)[/dim]";
        if (tab == TabLocal) header.text = h;
    }

    void render_rec_header() {
        std::string h = std::string(rec_finder ? "[accent]search[/accent]" : "[dim]recommended[/dim]") +
                        "[dim]  text:[/dim] " + gfx::ui::escapeRich(rec_search.empty() ? std::string("(none)") : rec_search) +
                        "[dim]  fit≥[/dim]" + fit_opts()[static_cast<size_t>(rec_minfit)] +
                        "[dim]  use:[/dim]" + uc_opts()[static_cast<size_t>(rec_usecase)] +
                        "[dim]  sort:[/dim]" + sort_opts()[static_cast<size_t>(rec_sort)];
        if (jb(recommend, "refreshing")) h += "   [warn]rebuilding from HuggingFace…[/warn]";
        if (tab == TabRecommend) header.text = h;
    }

    void render_recommend() {
        rec_table.rows.clear();
        const json & m = jobj(recommend, "models");
        if (m.is_array()) {
            for (json::const_iterator it = m.begin(); it != m.end(); ++it) {
                const json & mm = *it;
                std::vector<std::string> row;
                row.push_back(js(mm, "name"));
                row.push_back(f1(jd(mm, "params_b")) + "B");
                row.push_back(js(mm, "best_quant"));
                row.push_back(js(mm, "fit_level"));
                row.push_back(js(mm, "run_mode_label"));
                row.push_back(std::to_string(static_cast<long long>(jd(mm, "score") + 0.5)));
                row.push_back(f1(jd(mm, "estimated_tps")));
                row.push_back(fmt_int(static_cast<long long>(jd(mm, "hf_downloads"))));
                rec_table.rows.push_back(row);
            }
        }
        rec_table.selected = rec_table.rows.empty() ? -1 : 0;
        render_rec_header();
    }

    void render_downloads() {
        std::string state = js(dlstatus, "state", "idle");
        if (state == "downloading") {
            double pct = jd(dlstatus, "percent");
            dl_label.text = "[warn]downloading[/warn] " + gfx::ui::escapeRich(base_name(js(dlstatus, "filename"))) +
                            "\n[dim]" + fmt_bytes(jd(dlstatus, "downloaded_bytes")) + " / " +
                            fmt_bytes(jd(dlstatus, "total_bytes")) + "   (c cancels)[/dim]";
            dl_bar.value = pct / 100.0;
            dl_bar.visible = true;
        } else {
            dl_bar.visible = false;
            if (state == "error") dl_label.text = "[bad]last download failed: " + gfx::ui::escapeRich(js(dlstatus, "error")) + "[/bad]";
            else if (state == "done") dl_label.text = "[good]" + gfx::ui::escapeRich(base_name(js(dlstatus, "filename"))) + " — downloaded[/good]";
            else dl_label.text = "[dim]no download running[/dim]";
        }
        files_table.rows.clear();
        const json & f = jobj(files, "files");
        if (f.is_array())
            for (json::const_iterator it = f.begin(); it != f.end(); ++it) {
                std::vector<std::string> row;
                row.push_back(js(*it, "path"));
                row.push_back(fmt_bytes(jd(*it, "size_bytes")));
                files_table.rows.push_back(row);
            }
        if (files_table.selected >= static_cast<int>(files_table.rows.size())) files_table.selected = 0;
        if (tab == TabDownloads)
            header.text = "[dim]HuggingFace repo:[/dim] " +
                          (dl_repo.empty() ? std::string("[dim](press e to type one, e.g. Qwen/Qwen3-8B-GGUF)[/dim]")
                                           : "[accent]" + gfx::ui::escapeRich(dl_repo) + "[/accent]");
    }

    // ---- actions ----
    std::string local_name() const {
        const json & m = jobj(local, "models");
        int s = local_table.selected;
        if (!m.is_array() || s < 0 || s >= static_cast<int>(m.size())) return std::string();
        return js(m[static_cast<size_t>(s)], "name");
    }

    std::string rec_name() const {
        const json & m = jobj(recommend, "models");
        int s = rec_table.selected;
        if (!m.is_array() || s < 0 || s >= static_cast<int>(m.size())) return std::string();
        return js(m[static_cast<size_t>(s)], "name");
    }

    void run_model(const std::string & name) {
        note("Switching to " + name + " …");
        json b;
        b["name"] = name;
        b["link"] = false;
        post_json("/models/api/run", b, [this, name](bool ok, const json & j, const std::string & err) {
            if (!ok) { note(err, gfx::ui::Tone::Bad); return; }
            if (jb(j, "ok", true)) {
                std::string id = js(j, "model_id", name);
                note("Now running " + id, gfx::ui::Tone::Good);
                if (owner->on_model_switched) owner->on_model_switched(id);
            } else {
                note(js(j, "error", "run failed"), gfx::ui::Tone::Bad);
            }
            fetch_local();
        });
    }

    void simple_post(const std::string & path, const json & b, const std::string & done_text, std::function<void()> after) {
        post_json(path, b, [this, done_text, after](bool ok, const json & j, const std::string & err) {
            if (!ok) note(err, gfx::ui::Tone::Bad);
            else if (!jb(j, "ok", true)) note(js(j, "error", "failed"), gfx::ui::Tone::Bad);
            else note(done_text, gfx::ui::Tone::Good);
            if (after) after();
        });
    }

    void start_download(const std::string & repo, const std::string & filename) {
        json b;
        b["repo"] = repo;
        if (!filename.empty()) b["filename"] = filename;
        simple_post("/models/api/download", b, "Download started: " + repo, [this]() { fetch_dl(); });
    }

    void download_selected() {
        const json & f = jobj(files, "files");
        int s = files_table.selected;
        if (f.is_array() && s >= 0 && s < static_cast<int>(f.size()))
            start_download(js(files, "repo", dl_repo), js(f[static_cast<size_t>(s)], "path"));
        else if (!dl_repo.empty())
            start_download(dl_repo, std::string());
    }

    void flatten(ChatRows & out, const json & o, int width, int depth) {
        if (!o.is_object()) return;
        for (json::const_iterator it = o.begin(); it != o.end(); ++it) {
            const json & v = it.value();
            if (v.is_object()) {
                add_wrapped(out, "[accent]" + gfx::ui::escapeRich(it.key()) + "[/accent]", width - depth * 2, depth * 2);
                flatten(out, v, width, depth + 1);
            } else if (v.is_array()) {
                add_wrapped(out, "[dim]" + gfx::ui::escapeRich(it.key()) + " [" + std::to_string(v.size()) + "][/dim]", width, depth * 2);
            } else {
                std::string val = v.is_string() ? v.get<std::string>() : v.dump();
                std::string key = gfx::ui::truncate(it.key(), kStatusLabelWidth + 4);
                key += std::string(static_cast<size_t>(std::max(0, kStatusLabelWidth + 5 - gfx::ui::columns(key))), ' ');
                add_wrapped(out, gfx::ui::escapeRich(val), width - depth * 2, depth * 2, "[dim]" + gfx::ui::escapeRich(key) + "[/dim]",
                            std::string(static_cast<size_t>(kStatusLabelWidth + 5), ' '));
            }
        }
    }

    void show_detail(const std::string & title, const json & d, const std::vector<const char *> & secs, bool can_download,
                     const std::string & repo) {
        detail.title = title;
        detail.question = can_download ? "Download the best quantization of this model?" : "";
        detail.choices.clear();
        if (can_download) detail.choices.push_back("Download");
        detail.choices.push_back("Close");
        detail.selected = 0;
        detail.accent = app.theme().accent;
        detail.body = [this, d, secs](ChatRows & out, int width) {
            for (size_t i = 0; i < secs.size(); ++i) {
                const json & o = jobj(d, secs[i]);
                if (o.is_object() && !o.empty()) {
                    add_wrapped(out, std::string("[b]") + secs[i] + "[/b]", width, 0);
                    flatten(out, o, width, 1);
                    add_blank(out);
                }
            }
            const json & srcs = jobj(d, "gguf_sources");
            if (srcs.is_array() && !srcs.empty()) {
                add_wrapped(out, "[b]GGUF sources[/b]", width, 0);
                for (json::const_iterator it = srcs.begin(); it != srcs.end(); ++it)
                    add_wrapped(out, gfx::ui::escapeRich(it->is_string() ? it->get<std::string>() : js(*it, "repo")), width, 2);
            }
        };
        detail.on_close = [this, can_download, repo](int idx) {
            if (can_download && idx == 0) {
                start_download(repo, std::string());
                show_tab(TabDownloads);
            }
        };
        detail.place(app.screen());
        app.openPopup(detail, true);
    }

    void local_detail() {
        std::string name = local_name();
        if (name.empty()) return;
        get("/models/api/local/detail?file=" + urlenc(name), [this, name](bool ok, const json & d, const std::string & err) {
            if (!ok) { note(err, gfx::ui::Tone::Bad); return; }
            std::vector<const char *> secs = {"params", "fit", "system", "ini_profile"};
            show_detail(js(d, "display_name", name), d, secs, false, std::string());
        });
    }

    void rec_detail() {
        std::string repo = rec_name();
        if (repo.empty()) return;
        get("/models/api/hf/detail?repo=" + urlenc(repo), [this, repo](bool ok, const json & d, const std::string & err) {
            if (!ok) { note(err, gfx::ui::Tone::Bad); return; }
            std::vector<const char *> secs = {"params", "fit", "plan"};
            show_detail(repo, d, secs, true, repo);
        });
    }

    void show_tab(int t) {
        tab = std::max(0, std::min(TabCount - 1, t));
        tabs.selected = tab;
        header.text.clear();
        if (tab == TabLocal) render_local();
        if (tab == TabRecommend) render_rec_header();
        if (tab == TabDownloads) render_downloads();
        refresh_current(false);
        focus();
        app.relayout();
    }

    void focus() {
        if (tab == TabLocal) app.focus(local_table);
        else if (tab == TabRecommend) app.focus(rec_table);
        else if (tab == TabDownloads) app.focus(files_table);
        else app.focus(status_view);
    }

    std::string hint_text() const {
        switch (tab) {
            case TabStatus:    return "[dim]1-4 / Tab tabs · r refresh · PgUp/PgDn scroll · Esc back to chat[/dim]";
            case TabLocal:     return "[dim]↑↓ choose · Enter details · r run now · s make default · d delete · Esc back[/dim]";
            case TabRecommend: return "[dim]↑↓ choose · Enter details · / search · f fit · u use · s sort · R rebuild · Esc back[/dim]";
            default:           return "[dim]e type a repo · l list files · Enter / d download · c cancel · Esc back[/dim]";
        }
    }

    bool key(const Event & e) {
        if (e.type != term::EventType::Key || e.ctrl) return false;
        const int k = e.key;
        if (k == term::KeyTab) { show_tab((tab + 1) % TabCount); return true; }
        if (k == term::KeyBackTab) { show_tab((tab + TabCount - 1) % TabCount); return true; }
        if (k >= '1' && k <= '4') { show_tab(k - '1'); return true; }
        if (tab == TabStatus) {
            if (k == 'r' || k == 'R') { fetch_status(); return true; }
            if (k == term::KeyUp) { status_view.scroll_by(-1); return true; }
            if (k == term::KeyDown) { status_view.scroll_by(1); return true; }
            return false;
        }
        if (tab == TabLocal) {
            std::string name = local_name();
            if ((k == 'r' || k == 'R') && !name.empty()) { run_model(name); return true; }
            if ((k == 's' || k == 'S') && !name.empty()) {
                json b;
                b["name"] = name;
                simple_post("/models/api/symlink", b, name + " is the default at next start", [this]() { fetch_local(); });
                return true;
            }
            if ((k == 'd' || k == 'D') && !name.empty()) {
                app.confirm("Delete model", "Delete " + name + " from the server's disk?", [this, name]() {
                    json b;
                    b["name"] = name;
                    simple_post("/models/api/local/delete", b, "Deleted " + name, [this]() { fetch_local(); });
                }, "Delete", "Keep");
                return true;
            }
            return false;
        }
        if (tab == TabRecommend) {
            if (k == '/') {
                ask_text("Search", "Search HuggingFace (empty = recommendations)", rec_search, [this](const std::string & v) {
                    rec_search = v;
                    fetch_recommend();
                });
                return true;
            }
            if (k == 'f' || k == 'F') { rec_minfit = (rec_minfit + 1) % static_cast<int>(fit_opts().size()); fetch_recommend(); return true; }
            if (k == 'u' || k == 'U') { rec_usecase = (rec_usecase + 1) % static_cast<int>(uc_opts().size()); fetch_recommend(); return true; }
            if (k == 's') { rec_sort = (rec_sort + 1) % static_cast<int>(sort_opts().size()); fetch_recommend(); return true; }
            if (k == 'R') {
                simple_post("/models/api/refresh", json::object(), "Catalogue rebuild requested", [this]() { fetch_recommend(); });
                return true;
            }
            return false;
        }
        if (k == 'e' || k == 'E') {
            ask_text("Download", "HuggingFace repo (owner/name)", dl_repo, [this](const std::string & v) {
                dl_repo = v;
                files = json();
                render_downloads();
                list_files();
            });
            return true;
        }
        if (k == 'l' || k == 'L') { list_files(); return true; }
        if (k == 'c' || k == 'C') {
            simple_post("/models/api/download/cancel", json::object(), "Download cancel requested", [this]() { fetch_dl(); });
            return true;
        }
        if (k == 'd' || k == 'D') { download_selected(); return true; }
        return false;
    }
};

ModelsPage::ModelsPage(gfx::ui::App & app, Poster post, ClientMaker make_client, const std::string & webui_password)
    : p_(new Impl(app, post, make_client, webui_password, this)) {}

ModelsPage::~ModelsPage() {}

gfx::ui::Layout ModelsPage::layout() {
    Impl & p = *p_;
    gfx::ui::Layout downloads = gfx::ui::column();
    downloads.add(p.dl_label, gfx::ui::fixed(2));
    downloads.add(gfx::ui::Layout(p.dl_bar).showIf([this]() { return p_->dl_bar.visible; }), gfx::ui::fixed(1));
    downloads.add(p.files_table, gfx::ui::flex());
    gfx::ui::Layout pages = gfx::ui::stack();
    pages.page([this]() { return p_->tab; });
    pages.add(p.status_view);
    pages.add(p.local_table);
    pages.add(p.rec_table);
    pages.add(downloads);
    gfx::ui::Layout root = gfx::ui::column();
    root.padding(0, 1, 0, 1);
    root.add(p.tabs, gfx::ui::fixed(1));
    root.add(p.header, gfx::ui::fixed(1));
    root.add(pages, gfx::ui::flex());
    root.add(p.hint, gfx::ui::fixed(1));
    return root;
}

void ModelsPage::enter(int tab) {
    p_->hint.text = p_->hint_text();
    p_->show_tab(tab < 0 ? p_->tab : tab);
    p_->hint.text = p_->hint_text();
}

bool ModelsPage::handle_key(const Event & e) {
    bool r = p_->key(e);
    p_->hint.text = p_->hint_text();
    return r;
}

bool ModelsPage::wants_ticks() const {
    if (p_->tab == TabStatus) return true;
    if (p_->tab == TabDownloads) return js(p_->dlstatus, "state") == "downloading";
    return false;
}

void ModelsPage::tick() {
    if (p_->in_flight > 0 || p_->app.popupOpen()) return;
    long long now = now_ms();
    if (p_->tab == TabStatus && now - p_->status_at >= kStatusRefreshMs) p_->fetch_status();
    if (p_->tab == TabDownloads && now - p_->dl_at >= kDownloadRefreshMs) p_->fetch_dl();
}

void ModelsPage::focus() { p_->focus(); }

std::string ModelsPage::hint() const { return p_->hint_text(); }

}  // namespace easy_code
