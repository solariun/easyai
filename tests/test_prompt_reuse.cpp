// Prompt reuse arithmetic (spec.md "Prompt reuse"). Model-free.
#include "easyai/prompt_reuse.hpp"
#include "easyai/preamble.hpp"

#include <cctype>
#include <string>

#include <cstdio>
#include <vector>

using namespace easyai::prompt_reuse;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

int main() {
    using T = std::vector<std::int32_t>;

    // ---- shared prefix ------------------------------------------------------
    CHECK(common_prefix(T{}, T{}) == 0);
    CHECK(common_prefix(T{1, 2, 3}, T{}) == 0);
    CHECK(common_prefix(T{1, 2, 3}, T{1, 2, 3}) == 3);
    CHECK(common_prefix(T{1, 2, 3}, T{1, 2, 4, 5}) == 2);
    CHECK(common_prefix(T{9, 2, 3}, T{1, 2, 3}) == 0);

    // ---- what a new prompt keeps -------------------------------------------
    // the same system text, another question: everything up to the question
    CHECK(keep_count(T{1, 2, 3, 40, 41}, T{1, 2, 3, 50, 51, 52}) == 3);
    // the conversation goes on: all of the memory
    CHECK(keep_count(T{1, 2, 3}, T{1, 2, 3, 4, 5}) == 3);
    // the very same prompt again (a retry): the last token is read again
    CHECK(keep_count(T{1, 2, 3}, T{1, 2, 3}) == 2);
    // the memory holds the prompt and an answer; the prompt comes again
    CHECK(keep_count(T{1, 2, 3, 7, 8, 9}, T{1, 2, 3}) == 2);
    CHECK(keep_count(T{}, T{1, 2, 3}) == 0);
    CHECK(keep_count(T{1, 2, 3}, T{}) == 0);
    CHECK(keep_count(T{1}, T{1}) == 0);

    // ---- may the memory itself be cut back? --------------------------------
    CHECK(can_cut_back(100, 0, 0));          // attention only: always
    CHECK(!can_cut_back(0, 0, 0));           // nothing kept: that is a clear, not a cut
    CHECK(!can_cut_back(100, -1, 0));        // empty memory
    // hybrid / recurrent (Qwen4, Nemotron, Mistral 5): the state exists for
    // the last position only — 4 600 tokens in memory, keep 4 100: no
    CHECK(!can_cut_back(4100, 4599, 0));
    // sliding window of 1024: the window before the cut must still be there
    CHECK(can_cut_back(5000, 3000, 1024));   // holds from 3000, needs from 3978
    CHECK(!can_cut_back(5000, 4200, 1024));  // already dropped what is needed
    CHECK(can_cut_back(500, 0, 1024));       // shorter than the window

    // ---- where a restored checkpoint resumes -------------------------------
    CHECK(checkpoint_resume(4100, 4099, 4099) == 4100);  // recurrent state: right after it
    CHECK(checkpoint_resume(4100, 3076, 4099) == 4099);  // sliding window: its last token again
    CHECK(checkpoint_resume(1, 0, 0) == 1);
    CHECK(checkpoint_resume(10, -1, -1) == 0);

    // ---- which checkpoint ----------------------------------------------------
    // [turn, base]: after the last message (4 180) and after the fixed part (4 050)
    CHECK(pick_checkpoint({4180, 4050}, 4200) == 0);   // the conversation goes on
    CHECK(pick_checkpoint({4180, 4050}, 4180) == 0);
    CHECK(pick_checkpoint({4180, 4050}, 4100) == 1);   // a new conversation: the fixed part
    CHECK(pick_checkpoint({4180, 4050}, 4000) == -1);  // the system text changed
    CHECK(pick_checkpoint({0, 4050}, 9000) == 1);
    CHECK(pick_checkpoint({0, 0}, 9000) == -1);
    CHECK(pick_checkpoint({}, 9000) == -1);

    // ---- where feeding stops to save one -----------------------------------
    CHECK((feed_stops(0, 4200, {4050, 4180}) == std::vector<int>{4050, 4180}));
    CHECK((feed_stops(4050, 4200, {4050, 4180}) == std::vector<int>{4180}));   // the fixed part is already in
    CHECK((feed_stops(0, 4200, {4180, 4050}) == std::vector<int>{4050, 4180}));
    CHECK((feed_stops(0, 4200, {4050, 4050}) == std::vector<int>{4050}));
    CHECK(feed_stops(0, 4200, {0, 4200, 5000}).empty());                       // nothing strictly inside
    CHECK(feed_stops(4190, 4200, {4050, 4180}).empty());

    // ---- the date block: the start of every prompt -------------------------
    // "day" must give the same text whatever the time of day; the others
    // carry the time. A colon between two digits is a time of day.
    {
        auto has_time = [](const std::string & s) {
            for (std::size_t i = 2; i + 2 < s.size(); ++i) {
                if (s[i] == ':' && std::isdigit((unsigned char) s[i - 1]) && std::isdigit((unsigned char) s[i - 2]) &&
                    std::isdigit((unsigned char) s[i + 1]) && std::isdigit((unsigned char) s[i + 2])) return true;
            }
            return false;
        };
        easyai::preamble::Options o;
        o.inject_datetime = true;
        CHECK(o.datetime_precision == "second");          // a program that builds it once keeps the time
        CHECK(has_time(easyai::preamble::build(o)));
        o.datetime_precision = "minute";
        CHECK(has_time(easyai::preamble::build(o)));
        o.datetime_precision = "day";
        const std::string day = easyai::preamble::build(o);
        CHECK(!has_time(day));
        CHECK(day.find("Current date: ") != std::string::npos);
        CHECK(day.find("`datetime` tool") != std::string::npos);   // where the time of day comes from
        CHECK(day == easyai::preamble::build(o));
    }

    if (failures) { std::printf("%d failure(s)\n", failures); return 1; }
    std::printf("prompt_reuse: all checks passed\n");
    return 0;
}
