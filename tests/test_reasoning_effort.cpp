// Reasoning-effort fallback ladder (spec.md "Reasoning-effort fallback ladder").
// Renders real Jinja templates through llama.cpp without loading a model.
#include "easyai/engine.hpp"
#include "chat.h"
#include "peg-parser.h"
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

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

int main(int argc, char ** argv) {
    const char * fixture = argc > 1 ? argv[1] : "tests/fixtures/qwen4_chat_template.jinja";
    {   // Qwen4 marks "</think>" as a control token. The template lists the
        // special tokens its parser needs; each one that is a single token
        // stays in the generated text, everything else stays hidden.
        const std::map<std::string, std::vector<int32_t>> vocab = {
            {"<think>",     {248068}},
            {"</think>",    {248069}},
            {"<tool_call>", {11, 12, 13}},   // several tokens: not a special token here
        };
        auto tokenize = [&vocab](const std::string & name) {
            auto it = vocab.find(name);
            return it == vocab.end() ? std::vector<int32_t>{} : it->second;
        };
        const std::set<int32_t> keep = easyai::tokens_kept_in_text(
            {"<think>", "</think>", "<tool_call>", "<unknown>"}, tokenize);
        CHECK(keep.count(248069) == 1);
        CHECK(keep.count(248068) == 1);
        CHECK(keep.size() == 2);
        CHECK(easyai::tokens_kept_in_text({}, tokenize).empty());
    }
    {   // The real Qwen4 chat template (tests/fixtures/qwen4_chat_template.jinja,
        // taken unchanged from the Qwen4-35B-A3B GGUF, Apache-2.0), set up the
        // way a loaded model sets it up: the vocabulary's special tokens are
        // known to the template, and llama.cpp's parser then matches
        // "</think>" and "<tool_call>" by token id, not by their characters.
        std::string tmpl;
        if (std::FILE * fp = std::fopen(fixture, "rb")) {
            char buf[4096]; size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) tmpl.append(buf, n);
            std::fclose(fp);
        }
        CHECK(!tmpl.empty());
        if (!tmpl.empty()) {
            // The two think ids are Qwen4's; the others only have to differ.
            const std::map<std::string, llama_token> special = {
                {"<think>", 248068}, {"</think>", 248069},
                {"<tool_call>", 248058}, {"</tool_call>", 248059},
                {"<|im_start|>", 248045}, {"<|im_end|>", 248046},
            };
            // What the engine hands the parser: every piece with its token id.
            auto with_ids = [&special](const std::string & text) {
                common_chat_input in;
                for (size_t i = 0; i < text.size();) {
                    bool marker = false;
                    for (const auto & kv : special) {
                        if (text.compare(i, kv.first.size(), kv.first) == 0) {
                            in.append(kv.first, kv.second);
                            i += kv.first.size();
                            marker = true;
                            break;
                        }
                    }
                    if (!marker) in.append(std::string(1, text[i++]), 7);
                }
                return in;
            };

            auto t = common_chat_templates_init(nullptr, tmpl);
            common_peg_tokens vocab_specials;
            for (const auto & kv : special) {
                vocab_specials.ids.emplace(kv.first, kv.second);
                vocab_specials.tokens.emplace(
                    kv.second, common_peg_token{kv.first, LLAMA_TOKEN_ATTR_CONTROL});
            }
            common_chat_templates_set_specials(t.get(), vocab_specials);

            auto in = inputs();
            in.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
            common_chat_tool search;
            search.name        = "search_web";
            search.description = "Search the web";
            search.parameters  = R"({"type":"object","properties":{"query":{"type":"string"}},"required":["query"]})";
            in.tools       = {search};
            in.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
            const common_chat_params p = common_chat_templates_apply(t.get(), in);
            bool has_close = false, has_call = false;
            for (const auto & tok : p.preserved_tokens) {
                if (tok == "</think>")    has_close = true;
                if (tok == "<tool_call>") has_call  = true;
            }
            CHECK(has_close);
            CHECK(has_call);
            const std::string prompt = p.prompt.str();
            CHECK(prompt.size() > 7 && prompt.compare(prompt.size() - 7, 7, "<think>") == 0);

            common_chat_parser_params pp(p);
            pp.parser            = p.parser;
            pp.generation_prompt = with_ids(p.generation_prompt);

            const common_chat_msg ok = common_chat_parse(
                with_ids("It is a greeting.</think>Hello! Good to see you."), false, pp);
            CHECK(ok.reasoning_content == "It is a greeting.");
            CHECK(ok.content == "Hello! Good to see you.");

            // Thinking, then a tool call, as Qwen4 writes it.
            const std::string reply =
                "Let me search.</think><tool_call>\n<function=search_web>\n"
                "<parameter=query>\nkernel ioctl\n</parameter>\n</function>\n</tool_call>";
            const common_chat_msg call = common_chat_parse(with_ids(reply), false, pp);
            CHECK(call.reasoning_content == "Let me search.");
            CHECK(call.content.empty());
            CHECK(call.tool_calls.size() == 1);
            if (call.tool_calls.size() == 1) {
                CHECK(call.tool_calls[0].name == "search_web");
                CHECK(call.tool_calls[0].arguments.find("kernel ioctl") != std::string::npos);
            }
            // While it streams, no part of the tool call may show as answer text.
            bool leaked = false;
            for (size_t cut = 1; cut <= reply.size(); ++cut) {
                // cut only between whole tokens: a marker is one token
                bool inside_marker = false;
                for (const auto & kv : special) {
                    for (size_t at = reply.find(kv.first); at != std::string::npos;
                         at = reply.find(kv.first, at + 1)) {
                        if (cut > at && cut < at + kv.first.size()) inside_marker = true;
                    }
                }
                if (inside_marker) continue;
                try {
                    const common_chat_msg part = common_chat_parse(
                        with_ids(reply.substr(0, cut)), true, pp);
                    if (!part.content.empty()) leaked = true;
                } catch (const std::exception &) { /* waits for more text */ }
            }
            CHECK(!leaked);

            // The same reply without token ids — what the engine handed over
            // before the fix: no thinking, no tool call, all of it answer text.
            common_chat_parser_params text_only(p);
            text_only.parser = p.parser;
            const common_chat_msg lost = common_chat_parse(common_chat_input(reply), false, text_only);
            CHECK(lost.tool_calls.empty());
            CHECK(lost.reasoning_content.empty());
            CHECK(lost.content.find("<tool_call>") != std::string::npos);
        }
    }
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
    return failures ? 1 : 0;
}
