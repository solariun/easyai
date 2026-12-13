// easyai/model_manager.hpp — server status for terminals and programs.
//
// Reads the server's /models/api/status (the data behind the web /models
// Status tab) through an easyai::Client — auth, retries and TLS included —
// and either prints it (print_status, behind `easy-code --status`) or hands
// it back as titled rows (status_panels) for an interface to draw. The
// interactive Models page (local GGUFs, HuggingFace catalogue, downloads)
// is part of easy-code (services/easy_code_models.cpp).
//
//   easyai::manager::print_status(client, st);          // --status
//   auto panels = easyai::manager::status_panels(json); // any UI
#pragma once

#include <cstdio>
#include <string>
#include <vector>

namespace easyai {
class Client;
namespace ui { struct Style; }
}

namespace easyai::manager {

// One-shot: GET /models/api/status and print the comprehensive status (every
// field the webui Status tab shows) to `out`, colorized per `st`. If the
// server's /models gate is closed it logs in first — using `webui_password`,
// or, on a TTY, prompting for it (echo off). Returns a process exit code (0
// on success, 1 on transport / parse / auth failure — the reason is written
// to stderr).
int print_status(Client & cli, const ui::Style & st, std::FILE * out = stdout,
                 const std::string & webui_password = "");

// True when the server's /models gate wants a password this Client has not
// given yet (GET /models/api/auth). Log in with Client::models_login().
// A transport failure answers false: the real request reports it.
bool login_required(Client & cli);

// The status, as the panels print_status draws: a title, rows of
// label / value / tone, and the column (0..2) the panel belongs to on a
// wide screen. Empty when `status_json` is not a JSON object.
enum class StatusTone { Normal = 0, Good, Warn, Bad, Muted, Accent };
struct StatusRow {
    std::string label, value;
    StatusTone  tone = StatusTone::Normal;
};
struct StatusPanel {
    std::string            title;
    int                    column = 0;
    std::vector<StatusRow> rows;
};
std::vector<StatusPanel> status_panels(const std::string & status_json);

}  // namespace easyai::manager
