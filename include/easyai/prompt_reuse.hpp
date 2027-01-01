// Prompt reuse: how much of what the model already holds in its memory a new
// prompt can keep (spec.md "Prompt reuse"). Model-free arithmetic, so it can
// be tested without a model; the engine does the llama.cpp calls.
//
// The server gets the whole conversation with every request. Until
// 2027-01-01 the engine emptied the model's memory and read all of it again
// each time: 50 to 90 s before the first token for the 4 000 tokens of system
// text and tool list alone. Now the memory is kept and compared token by
// token with the new prompt; only what differs is read.
#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace easyai {
namespace prompt_reuse {

// Number of leading tokens two lists share.
std::size_t common_prefix(const std::vector<std::int32_t> & a,
                          const std::vector<std::int32_t> & b);

// How many tokens of the memory the new prompt keeps: the shared prefix, but
// never the whole prompt — its last token is always read again, because the
// model's first output is produced from it.
std::size_t keep_count(const std::vector<std::int32_t> & in_memory,
                       const std::vector<std::int32_t> & prompt);

// Can the memory itself be cut back to `keep` tokens and stay correct?
// llama.cpp's rule (tools/server, server_prompt::get_reuse): the smallest
// position the memory still holds (`pos_min`) must lie below a threshold;
// a memory that still holds its first token can always be cut.
//   attention only        pos_min is 0                       → yes
//   sliding window (SWA)  the window before `keep` must still be there
//   recurrent / hybrid    the state exists for the last position only
//                         (pass n_swa = 0): no, unless nothing is cut
bool can_cut_back(int keep, int pos_min, int n_swa);

// Where reading resumes after a checkpoint of `n_tokens` tokens is restored
// (llama.cpp: max(pos_min + 1, pos_max), never past the checkpoint).
int checkpoint_resume(int n_tokens, int pos_min, int pos_max);

// Index of the checkpoint to restore for a cut back to `keep` tokens: the
// largest one that is not longer than `keep`; -1 when none. `sizes` are the
// token counts of the saved checkpoints, 0 = none saved in that place.
int pick_checkpoint(const std::vector<int> & sizes, int keep);

// Positions where feeding the prompt stops to save a checkpoint: the marks
// strictly between `from` and `total`, ascending, each once.
std::vector<int> feed_stops(int from, int total, std::initializer_list<int> marks);

}  // namespace prompt_reuse
}  // namespace easyai
