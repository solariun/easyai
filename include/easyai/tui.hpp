// easyai/tui.hpp — the bridge between the builtin `question` tool and an
// interactive interface.
//
// The `question` tool (easyai::tools::question()) asks the user to pick
// among options. The library draws nothing: an interface (easy-code's
// Graphicx application) registers an asker with set_question_asker() for
// as long as it can show a dialog, and clears it when it stops. With no
// asker the tool returns a clean "no interactive terminal" error.
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace easyai::tui {

struct QuestionOption {
    std::string label;
    std::string description;
};
struct QuestionItem {
    std::string question;                 // full question text
    std::string header;                   // short chip, e.g. "Theme"
    bool        multiple = false;         // allow multi-select
    bool        custom   = true;          // offer a free-text answer
    std::vector<QuestionOption> options;
};

// Shows `items` and blocks until the user answers. Returns false when the
// user dismissed the dialog; on success `answers_out[i]` holds the
// selected label(s) (or the typed answer) for items[i]. Called on the
// thread running the tool, never the interface's own thread.
using QuestionAsker = std::function<bool(const std::vector<QuestionItem> & items,
                                         std::vector<std::vector<std::string>> & answers_out)>;

// Install (or, with an empty function, remove) the asker.
void set_question_asker(QuestionAsker asker);

bool asker_active();
bool ask_questions(const std::vector<QuestionItem> & items,
                   std::vector<std::vector<std::string>> & answers_out);

}  // namespace easyai::tui
