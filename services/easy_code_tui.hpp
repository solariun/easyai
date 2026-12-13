// easy-code — the full-screen Graphicx application (Chat, Models, Settings,
// Help, Setup pages). See spec.md "easy-code — Graphicx UI".
#pragma once

#include <graphicx/tui.h>

#include <functional>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "easy_code_widgets.hpp"

namespace easyai {
class Client;
class Plan;
}

namespace easy_code {

struct AppConfig {
    std::string url;
    std::string api_key;
    std::string model;
    std::string theme;
    std::string version;
    std::string work_dir;          // absolute; empty = chat only (no file tools)
    std::string permission_mode;   // ask | edits | plan | auto
    std::string session_path;      // empty = not saved
    std::string config_path;       // INI the Settings / Setup pages write
    std::string webui_password;
    std::string start_page;        // chat | models | setup
    bool show_reasoning = true;
    int  http_retries   = 5;
    std::set<std::string> external_tools;   // tools loaded from manifests
};

struct AppHooks {
    std::function<bool(std::string *)> save_session;
    std::function<bool(std::string *)> compress;
    // A second Client configured like the chat one (TLS, timeouts) for the
    // Models page and model listing while a turn streams on the first.
    std::function<std::unique_ptr<easyai::Client>(const std::string & url, const std::string & api_key)> side_client;
};

int run_app(easyai::Client & cli, easyai::Plan & plan, const AppConfig & cfg, const AppHooks & hooks);

// ------------------------------------------------------------ Models page --
// Lives in easy_code_models.cpp. Network calls run on its own thread and
// come back through `post` (executed on the interface thread).

class ModelsPage {
public:
    typedef std::function<void(std::function<void()>)> Poster;
    typedef std::function<std::unique_ptr<easyai::Client>()> ClientMaker;

    ModelsPage(gfx::ui::App & app, Poster post, ClientMaker make_client, const std::string & webui_password);
    ~ModelsPage();

    gfx::ui::Layout layout();
    void set_palette(const Palette & pal) { pal_ = pal; }
    void enter(int tab = -1);              // page shown (tab: 0 status, 1 local, 2 recommend, 3 downloads)
    bool handle_key(const gfx::ui::Event & e);
    bool wants_ticks() const;              // auto refresh while shown
    void tick();
    void focus();
    std::string hint() const;
    std::function<void(const std::string &, gfx::ui::Tone)> notify;
    std::function<void(const std::string &)> on_model_switched;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
    Palette pal_;
};

}  // namespace easy_code
