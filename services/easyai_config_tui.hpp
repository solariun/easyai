// The full-screen configurator of easyai-config (Graphicx).
//
// Everything on the screen is drawn from the description of easyai.ini
// (easyai::settings::schema, an inix::Schema): the sections, a control fit
// for each key's type, only the values that are allowed, and what each one
// means. The web configurator (/models → Settings) is drawn from the same
// description, so both offer the same keys under the same rules.
#pragma once
#include <cstddef>
#include <memory>
#include <string>

namespace gfx { namespace ui { class App; } }

namespace easyai_config {

// Opens it on `path`; returns the process exit code (2 when there is no
// terminal or the file cannot be read).
int run_tui(const std::string & path);

// The configurator on an App the caller owns. run_tui() gives it a terminal;
// tests/test_config_tui.cpp gives it a gfx::ui::TestScreen and drives it with
// keys. The App must outlive the Tui.
class Tui {
public:
    Tui(gfx::ui::App & app, const std::string & path);
    ~Tui();
    Tui(const Tui &) = delete;
    Tui & operator=(const Tui &) = delete;

    bool ready() const;                  // false: the file could not be read
    const std::string & error() const;   // why, when not ready
    bool read_only() const;              // the file cannot be written by this user
    std::size_t pending() const;         // changes made and not saved yet

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace easyai_config
