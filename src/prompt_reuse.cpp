#include "easyai/prompt_reuse.hpp"

#include <algorithm>

namespace easyai {
namespace prompt_reuse {

std::size_t common_prefix(const std::vector<std::int32_t> & a,
                          const std::vector<std::int32_t> & b) {
    const std::size_t n = std::min(a.size(), b.size());
    std::size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

std::size_t keep_count(const std::vector<std::int32_t> & in_memory,
                       const std::vector<std::int32_t> & prompt) {
    if (prompt.empty()) return 0;
    return std::min(common_prefix(in_memory, prompt), prompt.size() - 1);
}

bool can_cut_back(int keep, int pos_min, int n_swa) {
    if (keep <= 0 || pos_min < 0) return false;
    if (pos_min == 0) return true;   // everything from the first token is still there
    const int threshold = std::max(0, n_swa > 0 ? keep - n_swa + 2 : keep);
    return pos_min < threshold;
}

int checkpoint_resume(int n_tokens, int pos_min, int pos_max) {
    return std::max(0, std::min(n_tokens, std::max(pos_min + 1, pos_max)));
}

int pick_checkpoint(const std::vector<int> & sizes, int keep) {
    int best = -1;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        if (sizes[i] <= 0 || sizes[i] > keep) continue;
        if (best < 0 || sizes[i] > sizes[(std::size_t) best]) best = (int) i;
    }
    return best;
}

std::vector<int> feed_stops(int from, int total, std::initializer_list<int> marks) {
    std::vector<int> out;
    for (int m : marks) if (m > from && m < total) out.push_back(m);
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

}  // namespace prompt_reuse
}  // namespace easyai
