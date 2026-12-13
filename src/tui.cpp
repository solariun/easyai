// src/tui.cpp — question-tool bridge (see easyai/tui.hpp).
#include "easyai/tui.hpp"

#include <mutex>

namespace easyai::tui {
namespace {
std::mutex    g_mu;
QuestionAsker g_asker;
}  // namespace

void set_question_asker(QuestionAsker asker) {
    std::lock_guard<std::mutex> lk(g_mu);
    g_asker = std::move(asker);
}

bool asker_active() {
    std::lock_guard<std::mutex> lk(g_mu);
    return static_cast<bool>(g_asker);
}

bool ask_questions(const std::vector<QuestionItem> & items,
                   std::vector<std::vector<std::string>> & answers_out) {
    QuestionAsker asker;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        asker = g_asker;
    }
    if (!asker) return false;
    return asker(items, answers_out);
}

}  // namespace easyai::tui
