// Reasoning-effort fallback ladder (spec.md "Reasoning-effort fallback ladder").
// Renders real Jinja templates through llama.cpp without loading a model.
#include "easyai/engine.hpp"
#include "chat.h"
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
        // taken unchanged from the Qwen4-35B-A3B GGUF, Apache-2.0). It opens
        // the thinking itself and Qwen4 marks "</think>" as a control token.
        // llama.cpp must name that marker among the tokens to keep, and with
        // the marker in the text its parser must split thinking from answer.
        std::string tmpl;
        if (std::FILE * fp = std::fopen(fixture, "rb")) {
            char buf[4096]; size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) tmpl.append(buf, n);
            std::fclose(fp);
        }
        CHECK(!tmpl.empty());
        if (!tmpl.empty()) {
            auto t = common_chat_templates_init(nullptr, tmpl);
            auto in = inputs();
            in.reasoning_format = COMMON_REASONING_FORMAT_AUTO;
            const common_chat_params p = common_chat_templates_apply(t.get(), in);
            bool has_close = false;
            for (const auto & tok : p.preserved_tokens) if (tok == "</think>") has_close = true;
            CHECK(has_close);
            const std::string prompt = p.prompt.str();
            CHECK(prompt.size() > 7 && prompt.compare(prompt.size() - 7, 7, "<think>") == 0);

            common_chat_parser_params pp(p);
            pp.parser = p.parser;
            const common_chat_msg ok = common_chat_parse(
                common_chat_input("It is a greeting.</think>Hello! Good to see you."), false, pp);
            CHECK(ok.reasoning_content == "It is a greeting.");
            CHECK(ok.content == "Hello! Good to see you.");
            // What the engine produced before the fix: the marker dropped,
            // so the whole reply counted as thinking and the answer was empty.
            const common_chat_msg lost = common_chat_parse(
                common_chat_input("It is a greeting.Hello! Good to see you."), false, pp);
            CHECK(lost.content.empty());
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
