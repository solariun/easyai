// Reasoning-effort fallback ladder (spec.md "Reasoning-effort fallback ladder").
// Renders real Jinja templates through llama.cpp without loading a model.
#include "easyai/engine.hpp"
#include "chat.h"
#include "peg-parser.h"
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>
#include "easyai/preamble.hpp"

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond); ++failures; } else { std::printf("ok   %s\n", #cond); } } while (0)

// Mirrors the production template that only knows xhigh / medium / low.
static const char * kStrict =
    "{%- set reasoning_effort = reasoning_effort | default('xhigh') %}"
    "{%- if reasoning_effort not in ['xhigh', 'medium', 'low'] %}"
    "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported types are xhigh (default), medium, and low.') }}"
    "{%- endif %}"
    "effort={{ reasoning_effort }}\n"
    "{%- for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
    "{%- if add_generation_prompt %}<|assistant|>{% endif %}";

// Rejects every effort, including the absent one.
static const char * kRejectAll =
    "{{- raise_exception('reasoning effort unsupported here') }}";

// Throws for a reason unrelated to effort.
static const char * kUnrelated =
    "{{- raise_exception('history is malformed') }}";

static common_chat_templates_inputs inputs() {
    common_chat_templates_inputs in;
    common_chat_msg u; u.role = "user"; u.content = "hi";
    in.messages.push_back(u);
    in.add_generation_prompt = true;
    in.use_jinja = true;
    return in;
}

static std::string render(const char * tmpl, const std::string & level,
                          std::map<std::string, std::string> & remap) {
    auto t = common_chat_templates_init(nullptr, tmpl);
    auto in = inputs();
    return easyai::apply_reasoning_effort(t.get(), in, level, remap).prompt.str();
}


// ---- Gemma 4: PEG rules match special tokens by id (2026-12-19) --------
#ifndef EASYAI_LLAMA_TEMPLATES
#define EASYAI_LLAMA_TEMPLATES "../llama.cpp/models/templates"
#endif
static std::string read_file(const std::string & path) {
    std::ifstream f(path);
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}
// Fake vocab ids for the Gemma 4 markers (no model needed).
static common_peg_tokens gemma4_specials() {
    common_peg_tokens t;
    const char * pieces[] = {"<|turn>", "<turn|>", "<|channel>", "<channel|>",
                             "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>",
                             "<|\"|>", "<bos>", "<eos>"};
    llama_token id = 0;
    for (const char * pc : pieces) {
        t.ids.emplace(pc, id);
        t.tokens.emplace(id, common_peg_token{pc, LLAMA_TOKEN_ATTR_CONTROL});
        ++id;
    }
    return t;
}
static common_chat_params gemma4_params(const std::string & src, bool with_tool) {
    auto t = common_chat_templates_init(nullptr, src, "<bos>", "<eos>");
    common_chat_templates_set_specials(t.get(), gemma4_specials());
    auto in = inputs();
    in.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
    in.enable_thinking  = true;
    if (with_tool) {
        common_chat_tool dt;
        dt.name = "datetime";
        dt.description = "Current date and time.";
        dt.parameters = "{\"type\":\"object\",\"properties\":{}}";
        in.tools.push_back(dt);
    }
    return common_chat_templates_apply(t.get(), in);
}

static void test_gemma4_parse() {
    const common_peg_tokens sp = gemma4_specials();
    {   // chat_parse_input: a special carries its id over exactly its text
        const auto in = easyai::chat_parse_input("a<|turn>bé", sp);
        CHECK(in.text == "a<|turn>bé");
        CHECK(in.tokens.size() == in.text.size());
        const llama_token plain = 11;   // lowest non-special id
        CHECK(in.tokens[0] == plain);
        CHECK(in.tokens[1] == 0);
        bool rest_null = true;
        for (size_t i = 2; i < 8; ++i) rest_null = rest_null && in.tokens[i] == LLAMA_TOKEN_NULL;
        CHECK(rest_null);
        CHECK(in.tokens[8] == plain);                       // 'b'
        CHECK(in.tokens[9] == plain);                       // 'é' starts here...
        CHECK(in.tokens[10] == LLAMA_TOKEN_NULL);           // ...and spans 2 bytes
        // Without specials it is the plain text input.
        const auto none = easyai::chat_parse_input("<|turn>", common_peg_tokens{});
        CHECK(none.tokens.size() == 7 && none.tokens[0] == LLAMA_TOKEN_NULL);
        // Piece by piece builds the same input as the whole text.
        common_chat_input inc;
        for (const char * pc : {"a", "<|turn>", "b", "é"}) inc.append(easyai::chat_parse_input(pc, sp));
        CHECK(inc.text == in.text && inc.tokens == in.tokens);
    }

    const std::string src = read_file(std::string(EASYAI_LLAMA_TEMPLATES) + "/google-gemma-4-31B-it.jinja");
    if (src.empty()) {
        std::printf("skip Gemma 4 template not found under %s\n", EASYAI_LLAMA_TEMPLATES);
        return;
    }
    {   // The reply that leaked on 2026-12-19: thought + datetime tool call.
        const common_chat_params p = gemma4_params(src, true);
        CHECK(p.format == COMMON_CHAT_FORMAT_PEG_GEMMA4);
        const std::string raw =
            "<|channel>thought\nThe user wants the time.\nPlan: call `datetime`.<channel|>"
            "<|tool_call>call:datetime{}<tool_call|>";
        const common_chat_parser_params pp = easyai::chat_parser_params(p);
        const common_chat_msg m = common_chat_parse(easyai::chat_parse_input(raw, pp.parser.tokens()), false, pp);
        CHECK(m.content.empty());
        CHECK(m.reasoning_content == "The user wants the time.\nPlan: call `datetime`.");
        CHECK(m.tool_calls.size() == 1);
        CHECK(!m.tool_calls.empty() && m.tool_calls[0].name == "datetime");
        // Text-only input (the old call) cannot see the markers.
        bool leaked = false;
        try {
            common_chat_parser_params old(p);
            old.parser = p.parser;
            const common_chat_msg o = common_chat_parse(common_chat_input(raw), false, old);
            leaked = o.tool_calls.empty();
        } catch (const std::exception &) { leaked = true; }
        CHECK(leaked);
    }
    {   // Plain answer: reasoning split from content, streamed piece by piece.
        const common_chat_params p = gemma4_params(src, false);
        const common_chat_parser_params pp = easyai::chat_parser_params(p);
        const char * pieces[] = {"<|channel>", "thought", "\n", "Short", " plan", ".", "<channel|>",
                                 "It is", " noon", "."};
        common_chat_input acc;
        bool no_markup = true;
        for (const char * pc : pieces) {
            acc.append(easyai::chat_parse_input(pc, pp.parser.tokens()));
            const common_chat_msg m = common_chat_parse(acc, true, pp);
            no_markup = no_markup && m.content.find("<|") == std::string::npos &&
                        m.content.find("thought") == std::string::npos;
        }
        CHECK(no_markup);
        const common_chat_msg m = common_chat_parse(acc, false, pp);
        CHECK(m.reasoning_content == "Short plan.");
        CHECK(m.content == "It is noon.");
    }
}

int main() {
    {   // max → xhigh (nearest lower neighbour), cached
        std::map<std::string, std::string> remap;
        CHECK(render(kStrict, "max", remap).find("effort=xhigh") == 0);
        CHECK(remap.at("max") == "xhigh");
        CHECK(render(kStrict, "max", remap).find("effort=xhigh") == 0);
        CHECK(remap.size() == 1);
    }
    {   // high → medium (lower before higher on ties)
        std::map<std::string, std::string> remap;
        CHECK(render(kStrict, "high", remap).find("effort=medium") == 0);
        CHECK(remap.at("high") == "medium");
    }
    {   // minimal → low (nothing below, climb)
        std::map<std::string, std::string> remap;
        CHECK(render(kStrict, "minimal", remap).find("effort=low") == 0);
    }
    {   // accepted level: no remap entry, no retry
        std::map<std::string, std::string> remap;
        CHECK(render(kStrict, "low", remap).find("effort=low") == 0);
        CHECK(remap.empty());
    }
    {   // unknown word → ladder from the top: max rejected, xhigh accepted
        std::map<std::string, std::string> remap;
        CHECK(render(kStrict, "turbo", remap).find("effort=xhigh") == 0);
        CHECK(remap.at("turbo") == "xhigh");
    }
    {   // every candidate rejected → original message rethrown
        std::map<std::string, std::string> remap;
        bool threw = false;
        try { render(kRejectAll, "max", remap); }
        catch (const std::exception & e) {
            threw = std::string(e.what()).find("reasoning effort unsupported here") != std::string::npos;
        }
        CHECK(threw);
        CHECK(remap.empty());
    }
    {   // unrelated exception propagates untouched, no ladder walk
        std::map<std::string, std::string> remap;
        bool threw = false;
        try { render(kUnrelated, "max", remap); }
        catch (const std::exception & e) {
            threw = std::string(e.what()).find("history is malformed") != std::string::npos;
        }
        CHECK(threw);
        CHECK(remap.empty());
    }
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    // ---- CONTROL tokens the parsers need are rendered as text (2026-12-19) --
    // Qwen4 types <think>/</think>/<tool_call> as CONTROL: rendered with
    // special=false they came out empty, the reasoning leaked into content
    // and tool calls disappeared.
    CHECK(easyai::renders_control_piece("<think>"));
    CHECK(easyai::renders_control_piece("</think>"));
    CHECK(easyai::renders_control_piece("<tool_call>"));
    CHECK(easyai::renders_control_piece("</tool_call>"));
    CHECK(easyai::renders_control_piece("<thinking>"));
    CHECK(!easyai::renders_control_piece("<|im_start|>"));
    CHECK(!easyai::renders_control_piece("<|vision_pad|>"));
    CHECK(!easyai::renders_control_piece("<tool_response>"));
    CHECK(!easyai::renders_control_piece("<think> "));
    CHECK(!easyai::renders_control_piece(""));

    // rope_freq_scale is an extension factor; llama.cpp gets 1/factor.
    CHECK(easyai::rope_freq_scale_from_factor(4.0f) == 0.25f);
    CHECK(easyai::rope_freq_scale_from_factor(2.0f) == 0.5f);
    CHECK(easyai::rope_freq_scale_from_factor(8.0f) == 0.125f);
    CHECK(easyai::rope_freq_scale_from_factor(1.0f) == 1.0f);
    CHECK(easyai::rope_freq_scale_from_factor(0.0f) == 0.0f);
    CHECK(easyai::rope_freq_scale_from_factor(-1.0f) == 0.0f);

    // Streamed tool-call markup never reaches visible content.
    auto hide = [](std::string c) { easyai::hide_tool_call_markup(c); return c; };
    CHECK(hide("<tool_call>\n<function=x>\n</function>\n</tool_call>Hi!") == "Hi!");
    CHECK(hide("a<tool_call>x</tool_call><tool_call>y</tool_call>b") == "ab");
    CHECK(hide("ok <tool_call>\n<function=browse") == "ok ");
    CHECK(hide("ok <tool_c") == "ok ");
    CHECK(hide("ok <") == "ok ");
    CHECK(hide("1 < 2") == "1 < 2");
    CHECK(hide("<b>bold</b>") == "<b>bold</b>");
    CHECK(hide("plain") == "plain");
    // Monotonic over a token stream: each step extends the previous one.
    {
        const char * steps[] = {"Hi", "Hi <", "Hi <tool_call>", "Hi <tool_call>\n<function=f>",
                                "Hi <tool_call>\n<function=f></tool_call>",
                                "Hi <tool_call>\n<function=f></tool_call> there"};
        std::string prev;
        bool mono = true;
        for (const char * st : steps) {
            std::string v = hide(st);
            if (v.compare(0, prev.size(), prev) != 0) mono = false;
            prev = v;
        }
        CHECK(mono);
        CHECK(prev == "Hi  there");
    }

    // Prompt cache helpers.
    {
        const std::vector<std::int32_t> a = {1, 2, 3, 4, 5}, b = {1, 2, 3, 9}, c = {7};
        CHECK(easyai::common_prefix_len(a, b) == 3);
        CHECK(easyai::common_prefix_len(a, a) == 5);
        CHECK(easyai::common_prefix_len(a, c) == 0);
        CHECK(easyai::common_prefix_len(a, {}) == 0);
        CHECK(easyai::best_checkpoint_at_or_below({100, 4000, 4271}, 4271) == 2);
        CHECK(easyai::best_checkpoint_at_or_below({100, 4000, 4271}, 4100) == 1);
        CHECK(easyai::best_checkpoint_at_or_below({4000, 100}, 4100) == 0);
        CHECK(easyai::best_checkpoint_at_or_below({4000}, 50) == -1);
        CHECK(easyai::best_checkpoint_at_or_below({}, 50) == -1);
        CHECK(easyai::best_checkpoint_at_or_below({0, 10}, 5) == -1);
    }
    // The server's preamble states the date only; the time rides in the
    // user message, so the system prompt is identical across a day.
    {
        easyai::preamble::Options o;
        o.knowledge_cutoff = "";
        o.time_in_message  = true;
        const std::string p1 = easyai::preamble::build(o);
        CHECK(p1.find("Current date: ") != std::string::npos);
        CHECK(p1.find("[current time:") != std::string::npos);
        CHECK(p1.find("Current date and time:") == std::string::npos);
        o.time_in_message = false;
        CHECK(easyai::preamble::build(o).find("Current date and time:") != std::string::npos);
        const std::string tn = easyai::preamble::time_note();
        CHECK(tn.rfind("[current time: ", 0) == 0 && tn.back() == ']');
    }

    test_gemma4_parse();

    // Engine callbacks end with the request (2026-12-19): the streaming
    // handler's lambdas outlived it and the next sync request crashed.
    {
        easyai::Engine e;
        CHECK(!e.has_callbacks());
        e.on_token([](const std::string &) {});
        e.on_prompt_progress([](const easyai::PromptProgressReport &) {});
        e.on_tool([](const easyai::ToolCall &, const easyai::ToolResult &) {});
        e.on_hop_reset([] {});
        CHECK(e.has_callbacks());
        e.clear_callbacks();
        CHECK(!e.has_callbacks());
    }

    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
