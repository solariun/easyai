// easyai/settings.cpp — the description of easyai.ini (see settings.hpp).
//
// Rules for whoever adds a key:
//   * the server reads values as plain text through kFlags() setters, so a
//     type whose normal form the setters cannot read is not used here:
//     no inix::Size ("8MB" would be read as 8) and no inix::Duration ("10m"
//     would be read as 10). Bytes and seconds are Integer with a unit.
//   * an empty value means "not set" for the server (the setters skip it), so
//     "the model's own" / "from the preset" defaults are an empty default;
//   * a [MODEL_<pattern>] profile takes every [ENGINE] key with an empty
//     default: empty there means "as in [ENGINE]".
#include "easyai/settings.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>

#include "easyai/assistant.hpp"
#include "inix/Document.h"

namespace easyai::settings {

namespace {

using inix::Param;
using inix::Schema;

std::string trim(const std::string & s) {
    std::size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) ++a;
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

bool starts_with(const std::string & s, const std::string & p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

// "[NAME]" → NAME, else "".
std::string header_of(const std::string & line) {
    const std::string t = trim(line);
    if (t.size() < 3 || t.front() != '[' || t.back() != ']') return "";
    return trim(t.substr(1, t.size() - 2));
}

std::vector<std::string> lines_of(const std::string & text) {
    std::vector<std::string> v;
    std::size_t a = 0;
    while (a < text.size()) {
        std::size_t b = text.find('\n', a);
        if (b == std::string::npos) b = text.size();
        std::string l = text.substr(a, b - a);
        if (!l.empty() && l.back() == '\r') l.pop_back();
        v.push_back(l);
        a = b + 1;
    }
    return v;
}

std::string join(const std::vector<std::string> & v) {
    std::string s;
    for (const auto & l : v) s += l + "\n";
    return s;
}

const char * const kModel = "MODEL_";
const char * const kPeer  = "REMOTE_MODEL_";

// ---- [ENGINE] and every [MODEL_<pattern>] ---------------------------------

// What an empty key of a [MODEL_<pattern>] profile shows.
const char * const kAsInEngine = "as in [ENGINE]";

void engine_keys(Schema & s, const std::string & sec, bool profile) {
    const std::string k = sec + ".";
    auto add = [&](const char * name, inix::Type t, const std::string & def) -> Param & {
        Param & p = s.add(k + name, t, profile ? std::string() : def).restart();
        if (profile) p.placeholder(kAsInEngine);
        return p;
    };

    // -- Loading
    add("context", inix::Integer, "8192").label("Context window").unit("tokens").group("Loading")
        .range(256, 2097152).step(1024).widget("number")
        .help("How many tokens the model keeps in view at once: the system prompt, the tool list, "
              "the whole conversation and the answer being written.")
        .effect("Less memory and a faster start; long conversations are cut sooner.",
                "Longer conversations and bigger files fit; the memory for it is taken when the model loads.");
    add("ngl", inix::Integer, "-1").label("Layers on the GPU").group("Loading")
        .range(-1, 999).widget("number")
        .help("How many of the model's layers run on the GPU. -1 fits as many as the GPU memory holds, "
              "0 keeps everything on the CPU, 99 forces all of them (the load fails if they do not fit).")
        .effect("More of the model runs on the CPU: slower, less GPU memory.",
                "More of the model runs on the GPU: faster while it fits.");
    add("threads", inix::Integer, "0").label("CPU threads").group("Loading")
        .range(0, 256).widget("number")
        .help("CPU threads used while writing the answer. 0 lets the engine choose from the number of cores.");
    add("threads_batch", inix::Integer, "0").label("CPU threads for the prompt").group("Loading")
        .range(0, 256).widget("number")
        .help("CPU threads used while reading the prompt. 0 follows CPU threads.");
    add("batch", inix::Integer, "0").label("Batch size").unit("tokens").group("Loading")
        .range(0, 65536).widget("number")
        .help("How many prompt tokens are handed to the model in one step. 0 lets the engine choose.")
        .effect("Smaller steps: less memory for the work buffers, a slower prompt.",
                "Bigger steps: a faster prompt on a GPU, more memory for the work buffers.");
    add("parallel", inix::Integer, "1").label("Parallel sequences").group("Loading")
        .range(1, 64).widget("number").advanced()
        .help("Kept for llama-server compatibility. This engine answers one request at a time; "
              "a value above 1 only prints a warning.");
    add("preset", inix::Choice, "auto").label("Sampling preset").group("Sampling")
        .help("A named bundle of temperature, top-p, top-k and min-p. The four values below, when set, "
              "win over it, and so does what a request asks for.")
        .option("auto", "Auto", "No preset: the values the model's own file recommends.")
        .option("deterministic", "Deterministic", "No randomness: the same prompt gives the same answer (temperature 0).")
        .option("precise", "Precise", "Stays with the most likely words. For code, mathematics and facts (temperature 0.2).")
        .option("balanced", "Balanced", "The usual middle ground (temperature 0.7).")
        .option("creative", "Creative", "More varied wording, for writing and ideas.")
        .option("wild", "Wild", "Very varied, often off the subject.");

    // -- Memory
    add("flash_attn", inix::Switch, "off").label("Flash attention").group("Memory")
        .help("A faster way to compute attention that also uses less memory, on the backends that have it.")
        .effect("The ordinary attention path.", "The faster path, where the backend supports it.");
    add("mlock", inix::Switch, "off").label("Pin the model in memory").group("Memory")
        .help("Asks the system never to push the model's weights out of memory. Needs "
              "LimitMEMLOCK=infinity on the service. Ignored for the paged part of a model larger than memory.")
        .effect("The system may swap the weights out under pressure.", "The weights stay in memory.");
    add("no_mmap", inix::Switch, "off").label("Read the whole file at load").group("Memory")
        .help("Reads the model file into memory at once in place of mapping it from disk. A slower start, "
              "steadier speed afterwards. Ignored for the paged part of a model larger than memory.")
        .effect("The file is mapped and read as it is needed.", "The file is read whole when the model loads.");
    add("memory_mode", inix::Choice, "auto").label("Models larger than memory").group("Memory")
        .help("Where the weights live when the model is bigger than the memory of this machine. An integrated GPU "
              "that has memory of its own (set in the BIOS) counts with that memory plus half of what the main memory "
              "can spare: a model that fits there loads whole and is much faster (measured 11 to 27 tokens per second).")
        .option("auto", "Auto", "A model that fits loads whole; one that does not is paged; a full load that fails is tried once more paged.")
        .option("gpu", "All in memory", "Everything in GPU memory. The load fails when it does not fit.")
        .option("paged", "Paged", "The experts of a mixture-of-experts model stay in the file and are read from disk when the "
                                  "router picks them; attention and the conversation stay on the GPU. Speed then depends on the disk.");
    add("expert_cache", inix::Text, "auto").label("GPU cache of hot experts").group("Memory")
        .regex("auto|off|[0-9]{1,7}", "auto, off or a number of MiB").suggest("auto").suggest("off")
        .help("Paged models only: GPU memory that keeps the experts used most often. auto uses the memory left on a "
              "separate graphics card or in an integrated GPU's own memory (measured 8 to 18 tokens per second on "
              "Qwen4 35B), and stays off on plain shared memory, where it measured slower. A number is that many MiB. "
              "A very large context leaves less for it: the conversation memory is taken from the same GPU memory.");
    add("no_prompt_reuse", inix::Switch, "off").label("Read the whole prompt every time").group("Memory").advanced()
        .help("By default the model keeps what it has read, and a new request reads only what differs from it: "
              "with the same system text and tools, the wait before the first token drops from about a minute "
              "to a few seconds.")
        .effect("The model's memory is kept between requests and compared with the new prompt.",
                "The model's memory is emptied at every request, as before 2027.");
    add("no_expert_prefetch", inix::Switch, "off").label("No read-ahead of experts").group("Memory").advanced()
        .help("Paged models only. The read-ahead asks the disk for an expert as soon as the router picks it.")
        .effect("Read-ahead on (measured 3 to 10 % faster).", "Read-ahead off.");
    add("no_kv_offload", inix::Switch, "off").label("Keep the conversation on the CPU").group("Memory").advanced()
        .help("Keeps the conversation memory (KV cache) in main memory even when the layers are on the GPU.")
        .effect("The conversation memory is on the GPU with the layers.", "It stays in main memory: slower, for very small GPUs.");
    add("kv_unified", inix::Switch, "off").label("One shared conversation buffer").group("Memory").advanced()
        .help("One conversation buffer shared by all sequences, as llama-server offers.");
    for (const char * key : {"cache_type_k", "cache_type_v"}) {
        const bool is_k = std::string(key) == "cache_type_k";
        add(key, inix::Choice, "f16").label(is_k ? "Conversation memory precision (keys)" : "Conversation memory precision (values)")
            .group("Memory").widget("select")
            .help(std::string("The number format of the ") + (is_k ? "keys" : "values") +
                  " in the conversation memory (KV cache). Fewer bits use less memory for the same context.")
            .effect("", "")
            .option("f32", "f32", "32 bits. Twice the memory of f16, no gain in practice.")
            .option("f16", "f16", "16 bits. The engine's own format.")
            .option("bf16", "bf16", "16 bits, another layout. Same size as f16.")
            .option("q8_0", "q8_0", "8 bits. Half the memory, answers stay very close to f16.")
            .option("q5_1", "q5_1", "5 bits.")
            .option("q5_0", "q5_0", "5 bits.")
            .option("q4_1", "q4_1", "4 bits.")
            .option("q4_0", "q4_0", "4 bits. A quarter of the memory; long conversations may drift.")
            .option("iq4_nl", "iq4_nl", "4 bits, non-linear.");
    }
    add("numa", inix::Choice, "").label("NUMA placement").group("Memory").advanced()
        .help("For machines with several processor sockets. Empty leaves it to the system.")
        .option("distribute", "Distribute", "Spread the work over all nodes.")
        .option("isolate", "Isolate", "Stay on the node the server started on.")
        .option("numactl", "numactl", "Use the placement given by numactl.")
        .option("mirror", "Mirror", "Keep a copy of the weights on each node.");
    add("split_mode", inix::Choice, "layer").label("Split over several GPUs").group("Memory").advanced()
        .help("How a model is divided when the machine has more than one GPU.")
        .option("none", "None", "One GPU only.")
        .option("layer", "By layer", "Whole layers go to each GPU.")
        .option("row", "By row", "Each layer's matrices are divided over the GPUs.")
        .option("tensor", "By tensor", "Each tensor is placed on its own.");

    // -- Context extension
    add("rope_scaling", inix::Choice, "").label("Context extension method").group("Context extension").advanced()
        .help("How positions are stretched to run a context longer than the model was trained with. "
              "Empty uses what the model's file says. A wrong setting makes a model loop or lose track.")
        .option("none", "None", "No stretching: the trained context only.")
        .option("linear", "Linear", "Positions are divided by the frequency scale.")
        .option("yarn", "YaRN", "The YaRN method, for models trained or tuned for it.");
    add("rope_freq_scale", inix::Real, "0").label("Frequency scale").group("Context extension").advanced()
        .range(0, 64).step(0.5).widget("number")
        .help("How many times the trained context is stretched. 0 uses the model's own value.");
    add("yarn_orig_ctx", inix::Integer, "0").label("Trained context for YaRN").unit("tokens").group("Context extension").advanced()
        .range(0, 2097152).widget("number")
        .help("The context the model was trained with, for YaRN. 0 reads it from the model's file.");
    s.add(k + "override_kv", inix::Text, "", true).restart().label("Metadata overrides").group("Context extension").advanced()
        .regex("[A-Za-z0-9_.\\-]+=(int|float|bool|str):.*", "key=type:value, with type int, float, bool or str")
        .help("Values of the model file's metadata replaced at load, without rebuilding the file. "
              "One entry per override, for example tokenizer.ggml.eos_token_id=int:151645.");

    // -- Speculative decoding
    add("spec_type", inix::Choice, "none").label("Speculative decoding").group("Speed").widget("select")
        .help("Lets something cheap propose the next tokens, which the model then checks in one step. "
              "The answer is the same. It is faster when the whole model computes on the GPU; on a model paged "
              "from disk it measured slower (Qwen4 35B: 9 tokens per second with the built-in head, 12 to 18 without).")
        .option("none", "Off", "One token per step.")
        .option("auto", "Auto", "Uses the built-in head when the model's file has one and stays off when it has not. "
                                "One setting for every model the server loads or swaps to.")
        .option("draft-mtp", "Built-in head (MTP)", "The prediction head trained into the model itself (Qwen 3.5, 3.6 and 4, "
                                                   "Nemotron, DeepSeek V3, GLM). No second model. A model without one runs as Off.")
        .option("draft-simple", "Second model", "A smaller model with the same vocabulary proposes the tokens. Needs Draft model.")
        // the engine connects draft-mtp and draft-simple to its decode loop;
        // the others are accepted and run as "none" (engine.cpp, "not yet wired")
        .option("draft-eagle3", "EAGLE-3 head", "An EAGLE-3 draft head given as Draft model. Not connected in this version: runs as Off.")
        .option("ngram-simple", "Repeats (simple)", "Proposes text that already appeared in the conversation. Not connected in this version: runs as Off.")
        .option("ngram-map-k", "Repeats (keys)", "The same, looked up by the last words. Not connected in this version: runs as Off.")
        .option("ngram-map-k4v", "Repeats (keys, 4 values)", "The same, keeping four continuations per key. Not connected in this version: runs as Off.")
        .option("ngram-mod", "Repeats (hashed)", "The same, with a small fixed table. Not connected in this version: runs as Off.")
        .option("ngram-cache", "Repeats (3 levels)", "The same, with a three-level cache. Not connected in this version: runs as Off.");
    add("spec_draft_n_max", inix::Integer, "3").label("Tokens proposed per step").group("Speed")
        .range(0, 64).widget("number")
        .help("The most tokens proposed before the model checks them. 0 uses llama.cpp's own 3. "
              "Measured with the built-in head on Qwen4 35B: 2 was faster than 4.")
        .effect("Fewer wasted proposals when they are often wrong.", "More tokens per step when they are often right.");
    Param & draft = add("spec_draft_model", inix::Path, "").label("Draft model").group("Speed")
        .help("The GGUF file of the second model, for Second model and EAGLE-3 head.");
    if (!profile) draft.when(k + "spec_type=draft-simple|draft-eagle3");

    // -- Chat template and reasoning
    add("chat_template_file", inix::Path, "").label("Chat template file").group("Reasoning").advanced()
        .help("A Jinja file used in place of the chat template inside the model's file. Empty keeps the model's own.");
    add("reasoning_format", inix::Choice, "auto").label("Where the thinking goes").group("Reasoning").advanced()
        .help("How the model's thinking is separated from its answer.")
        .option("auto", "Auto", "Chosen from the model's chat template.")
        .option("deepseek", "Separate", "Thinking goes to its own field, also while streaming.")
        .option("deepseek-legacy", "Separate, inline while streaming", "Separate in whole answers, left in the text while streaming.")
        .option("none", "Inline", "The thinking stays in the answer text.");
    add("reasoning_effort", inix::Choice, "max").label("How hard it thinks").group("Reasoning")
        .help("How much a reasoning model thinks before it answers, for chat templates that have levels.")
        .effect("", "")
        .option("auto", "Auto", "The chat template's own level.")
        .option("minimal", "Minimal", "Almost none: the fastest answers.")
        .option("low", "Low", "A short think.")
        .option("medium", "Medium", "The middle.")
        .option("high", "High", "A long think.")
        .option("xhigh", "Very high", "Longer still.")
        .option("max", "Maximum", "The deepest level the template accepts: the slowest and most careful.");

    // -- Sampling
    add("temperature", inix::Real, "").label("Temperature").group("Sampling")
        .range(0, 2).step(0.05).placeholder(profile ? kAsInEngine : "from the preset")
        .help("How freely the next word is picked. Empty takes it from the preset.")
        .effect("Steadier, more repeatable answers.", "More varied answers, more mistakes.");
    add("top_p", inix::Real, "").label("Top-p").group("Sampling")
        .range(0, 1).step(0.01).placeholder(profile ? kAsInEngine : "from the preset")
        .help("Only the most likely words whose chances add up to this share are considered. Empty takes it from the preset.")
        .effect("Fewer words to pick from.", "More words to pick from; 1 turns it off.");
    add("top_k", inix::Integer, "").label("Top-k").group("Sampling")
        .range(0, 1000).widget("number").placeholder(profile ? kAsInEngine : "from the preset")
        .help("Only this many of the most likely words are considered. 0 turns it off. Empty takes it from the preset.");
    add("min_p", inix::Real, "").label("Min-p").group("Sampling")
        .range(0, 1).step(0.01).placeholder(profile ? kAsInEngine : "from the preset")
        .help("Words less likely than this share of the best word are dropped. Empty takes it from the preset.")
        .effect("More unusual words stay possible.", "Only words close to the best one stay.");
    add("repeat_penalty", inix::Real, "1").label("Repeat penalty").group("Sampling")
        .range(0.5, 2).step(0.01)
        .help("Makes words that were just used less likely. 1 is off.")
        .effect("Repeats are allowed.", "Repeats are pushed away; too high and the wording gets strange.");
    add("presence_penalty", inix::Real, "").label("Presence penalty").group("Sampling")
        .range(-2, 2).step(0.1).placeholder(profile ? kAsInEngine : "the engine's own")
        .help("Makes any word already used in the answer less likely, once. Empty keeps the engine's own value.")
        .effect("Staying on the same words is fine.", "New words and subjects are preferred; helps against loops in long tool work.");
    add("frequency_penalty", inix::Real, "").label("Frequency penalty").group("Sampling")
        .range(-2, 2).step(0.05).placeholder(profile ? kAsInEngine : "the engine's own")
        .help("Makes a word less likely each time it is used again. Empty keeps the engine's own value.")
        .effect("Repeating a word costs nothing.", "Each repeat costs more.");
    add("max_tokens", inix::Integer, "-1").label("Longest answer").unit("tokens").group("Sampling")
        .range(-1, 1048576).widget("number")
        .help("The most tokens one answer may have, thinking included. -1 is no limit: until the model stops or the context is full.");
    add("max_incomplete_retries", inix::Integer, "10").label("Retries of an unfinished turn").group("Reasoning").advanced()
        .range(0, 100).widget("number")
        .help("How many times the engine asks again when the model only announces what it will do and stops. 0 never retries.");
    add("seed", inix::Integer, "0").label("Seed").group("Sampling").advanced()
        .range(0, 4294967295.0).widget("number")
        .help("A fixed number makes the random picks repeatable. 0 picks a new one each time.");
}

// ---- [SERVER] --------------------------------------------------------------

void server_keys(Schema & s) {
    const std::string k = "SERVER.";
    auto add = [&](const char * name, inix::Type t, const std::string & def) -> Param & {
        return s.add(k + name, t, def).restart();
    };

    add("model", inix::Path, "").label("Model file").group("Model")
        .help("The GGUF file loaded when the server starts. The installer points it at "
              "/var/lib/easyai/models/ai.gguf, a link the Models page re-points.");
    add("alias", inix::Text, "").label("Public model name").group("Model").length(0, 80)
        .help("The model id shown to clients, whatever file is loaded. Empty shows the file's name. "
              "A matching per-model profile with its own name wins.");

    add("host", inix::Host, "127.0.0.1").label("Listen on").group("Network")
        .suggest("127.0.0.1").suggest("0.0.0.0")
        .help("The address the server answers on. 127.0.0.1 is this machine only; 0.0.0.0 is every network it is on.");
    add("port", inix::Integer, "8080").label("Port").group("Network").range(1, 65535).widget("number")
        .help("The TCP port. Ports under 1024 need the service to be allowed to bind them (the installer's unit is).");
    add("tls_cert", inix::Path, "").label("TLS certificate").group("Network")
        .help("A PEM certificate: with its key, the server answers on https. Browsers allow the microphone only on https or localhost.");
    add("tls_key", inix::Path, "").label("TLS private key").group("Network")
        .help("The PEM private key of the certificate.");
    add("max_body", inix::Integer, "8388608").label("Largest request").unit("bytes").group("Network").advanced()
        .range(1024, 1073741824.0).widget("number")
        .help("A request body larger than this is refused with 413.");
    add("http_timeout", inix::Integer, "600").label("Timeout").unit("s").group("Network").advanced()
        .range(1, 604800).widget("number")
        .help("How long a connection may stay silent, for the server's own listener and for its calls to an MCP server.")
        .effect("Stuck connections are dropped sooner.", "Slow models and long tool calls are not cut off.");
    add("http_retries", inix::Integer, "5").label("Retries of outgoing calls").group("Network").advanced()
        .range(0, 20).widget("number")
        .help("How many times a failed outgoing HTTP call is tried again (refused, timed out, 5xx). 0 never retries.");

    s.add(k + "api_key", inix::Secret, "").restart().label("API key").group("Access")
        .help("The Bearer token every /v1 request must carry. Empty leaves the API open, which is only safe "
              "when Listen on is 127.0.0.1. Make one with: openssl rand -hex 32");
    s.add(k + "webui_password", inix::Secret, "").restart().label("Dashboard password").group("Access")
        .help("The password of the Models page and of this configurator. Empty leaves them open.");
    add("mcp_auth", inix::Choice, "on").label("MCP needs a token").group("Access")
        .help("Whether POST /mcp asks for the token of a user listed under MCP users.")
        .option("on", "On", "A token of an MCP user is required.")
        .option("off", "Off", "Anyone who reaches the server may call its tools. For a test bench only.");

    add("local_tools", inix::Switch, "on").label("Built-in tools").group("Tools")
        .help("The server's own tools: web search and fetch, date and time, memory, and the ones allowed below.")
        .effect("The model gets no built-in tool; tools from an MCP server still work.", "The built-in tools are offered to the model.");
    add("sandbox", inix::Path, "").label("Work folder").group("Tools")
        .help("The only folder the file, Python and shell tools may touch. Empty: no file work at all.");
    add("allow_fs", inix::Switch, "off").label("File tool").group("Tools")
        .help("Lets the model read and write files inside the work folder. Needs a work folder.")
        .effect("No file tool.", "The model can read and write files in the work folder.");
    add("allow_python", inix::Switch, "off").label("Python tool").group("Tools")
        .help("Lets the model run Python 3 code, inside the work folder.")
        .effect("No Python tool.", "The model can run Python code as the service's user.");
    add("allow_bash", inix::Switch, "off").label("Shell tool").group("Tools")
        .help("Lets the model run shell commands as the service's user. This is not a hardened sandbox. "
              "It also registers the file and Python tools.")
        .effect("No shell tool.", "The model can run any command the service's user can.");
    add("use_google", inix::Switch, "off").label("Google in web search").group("Tools")
        .help("Adds Google to the web tool. Needs GOOGLE_API_KEY and GOOGLE_CSE_ID in the service's environment; "
              "without them the tool falls back to DuckDuckGo.");
    add("external_tools", inix::Path, "").label("External tools folder").group("Tools")
        .help("A folder of EASYAI-<name>.tools files, each describing commands the model may call. Empty: none.");
    add("memory", inix::Path, "").label("Memory folder").group("Tools").formerly(k + "rag")
        .help("Where the memory tools keep what the model is asked to remember, one Markdown file per entry. Empty: no memory tools.");
    add("mcp", inix::Text, "").label("Upstream MCP server").group("Tools").length(0, 512)
        .help("The URL of another MCP server whose tools are offered to the model beside the built-in ones. Empty: none.");
    s.add(k + "mcp_token", inix::Secret, "").restart().label("Upstream MCP token").group("Tools")
        .help("The Bearer token sent to the upstream MCP server.");

    add("system_file", inix::Path, "").label("System prompt file").group("Prompt")
        .help("A text file that replaces the built-in system prompt. The built-in one lists only the tools that are "
              "really on; a file of your own is used as written.");
    add("system_inline", inix::Text, "").label("System prompt text").group("Prompt").length(0, 4096)
        .help("A one-line system prompt written here. The file above wins when both are set.");
    add("inject_datetime", inix::Switch, "on").label("Tell the model the date").group("Prompt")
        .help("Adds today's date to the system prompt of every turn. How exact it is: the next setting.")
        .effect("The model does not know the date unless it uses a tool.", "The model knows the date.");
    add("datetime_precision", inix::Choice, "day").label("How exact the date is").group("Prompt")
        .help("The date is written at the start of every prompt. When that text changes, the model reads the whole "
              "prompt again: about a minute on a small GPU for the system text and the tool list alone.")
        .option("day", "The date", "The date, the weekday and the time zone. The prompt stays the same all day, so "
                                   "what the model has read is reused; it asks the datetime tool for the time of day.")
        .option("minute", "Date and minute", "The prompt changes every minute: it is read again at most requests.")
        .option("second", "Date and second", "The prompt changes at every request: it is read again each time "
                                             "(how it was before 2027).");
    add("knowledge_cutoff", inix::Text, "2024-10").label("Model knowledge ends").group("Prompt")
        .regex("[0-9]{4}-(0[1-9]|1[0-2])", "a year and month such as 2024-10")
        .help("Told to the model with the date, so it knows what it cannot know without searching.");
    add("reasoning", inix::Switch, "on").label("Thinking").group("Prompt")
        .help("Turns on the chat template's thinking, for models that think before answering.")
        .effect("The model answers at once: faster, less careful.", "The model thinks first.");
    add("no_think", inix::Switch, "off").label("Hide inline thinking").group("Prompt").advanced()
        .help("Removes <think> blocks from the answer text for clients that cannot do it; the thinking is still sent in its own field.");

    add("metrics", inix::Switch, "off").label("Prometheus /metrics").group("Logging")
        .help("Serves counters and timings at /metrics for a monitoring system.");
    add("verbose", inix::Switch, "off").label("Verbose log").group("Logging")
        .help("Writes requests, tool calls and the model's raw output to the service log.")
        .effect("Only starts, errors and the periodic status line.", "Everything: useful to investigate, large on a busy server.");
    add("metrics_interval", inix::Integer, "300").label("Status line every").unit("s").group("Logging")
        .range(0, 86400).widget("number")
        .help("A line with memory, GPU, CPU and request counts is logged this often. 0 turns it off.");

    add("webui_title", inix::Text, "Deep").label("Name in the chat page").group("Chat page").length(0, 60)
        .help("Shown in the browser tab and at the top of the chat.");
    add("webui_icon", inix::Path, "").label("Icon").group("Chat page")
        .help("An .ico, .png or .svg file used as the page's icon. Empty keeps the built-in one.");
    add("webui_placeholder", inix::Text, "Type a message…").label("Hint in the message box").group("Chat page").length(0, 120)
        .help("The grey text shown in the empty message box.");
    add("webui_mode", inix::Choice, "modern").label("Chat page").group("Chat page")
        .help("Which chat page the server serves.")
        .option("modern", "Full", "The complete chat application.")
        .option("minimal", "Minimal", "One small page, for very old browsers or debugging.");

    add("download_dir", inix::Path, "").label("Models folder").group("Models page")
        .help("Where models are downloaded to, listed and loaded from. Empty: the folder of the model file.");
    add("data_dir", inix::Path, "").label("Catalogue folder").group("Models page").advanced()
        .help("Where the list of models found on Hugging Face is kept. Empty: the models folder.");
    add("catalog_size", inix::Integer, "1000").label("Models per listing").group("Models page").advanced()
        .range(1, 1000).widget("number")
        .help("How many of the most downloaded and most recent model repositories a listing holds. Searching is always live.");

    s.rule({k + "tls_cert", k + "tls_key"}, [k](const inix::Values & v) -> std::string {
        const auto c = v.find(k + "tls_cert"), key = v.find(k + "tls_key");
        const bool has_c = c != v.end() && !c->second.empty(), has_k = key != v.end() && !key->second.empty();
        return has_c == has_k ? "" : "https needs both the TLS certificate and the TLS private key.";
    });
}

// ---- [STT] and [TTS] -------------------------------------------------------

void voice_keys(Schema & s) {
    auto stt = [&](const char * name, inix::Type t, const std::string & def) -> Param & {
        return s.add(std::string("STT.") + name, t, def).restart();
    };
    stt("model", inix::Path, "").label("Whisper model").group("Listening")
        .help("A whisper ggml-*.bin file: it turns speech into text for the microphone in the chat, the assistant and "
              "/v1/audio/transcriptions. Empty or missing: no transcription, the server still starts.");
    stt("language", inix::Text, "auto").label("Language").group("Listening")
        .regex("auto|[a-z]{2,3}", "auto or a language code such as pt or en").suggest("auto").suggest("pt").suggest("en")
        .help("The language of the speech. auto detects it.");
    stt("threads", inix::Integer, "0").label("CPU threads").group("Listening").range(0, 256).widget("number")
        .help("CPU threads for transcription. 0 uses whisper's own choice.");

    auto tts = [&](const char * name, inix::Type t, const std::string & def) -> Param & {
        return s.add(std::string("TTS.") + name, t, def).restart();
    };
    tts("engine", inix::Choice, "auto").label("Voice engine").group("Speaking")
        .help("What turns text into speech for /v1/audio/speech and the assistant.")
        .option("auto", "Auto", "Kokoro when its files are found, else another box when its URL answers, else piper, else none.")
        .option("kokoro", "Kokoro", "The natural voice, run inside the server. Needs the model, the voices and onnxruntime.")
        .option("http", "Another box", "Asks the /v1/audio/speech of the box given as URL.")
        .option("piper", "Piper", "The piper program with a voice file.")
        .option("say", "say (macOS)", "The macOS say command.")
        .option("espeak", "eSpeak", "The robotic voice. Only when chosen here, never picked automatically.")
        .option("none", "None", "No speech.");
    tts("kokoro_model", inix::Path, "").label("Kokoro model").group("Kokoro")
        .help("The Kokoro-82M .onnx file.");
    tts("kokoro_voices", inix::Path, "").label("Kokoro voices").group("Kokoro")
        .help("The voices-v1.0.bin file with the 54 Kokoro voices.");
    tts("kokoro_voice_pt", inix::Text, "").label("Voice for Portuguese").group("Kokoro")
        .regex("[a-z]{2}_[a-z0-9]+", "a Kokoro voice id such as pm_alex").placeholder("pm_alex")
        .suggest("pm_alex").suggest("pm_santa").suggest("pf_dora")
        .help("The Kokoro voice used for Portuguese. Empty: pm_alex. easyai-server --list-voices prints them all.");
    tts("kokoro_voice_en", inix::Text, "").label("Voice for English").group("Kokoro")
        .regex("[a-z]{2}_[a-z0-9]+", "a Kokoro voice id such as am_michael").placeholder("am_michael")
        .suggest("am_michael").suggest("am_fenrir").suggest("am_puck").suggest("af_heart")
        .help("The Kokoro voice used for English. Empty: am_michael.");
    tts("onnxruntime", inix::Path, "").label("onnxruntime library").group("Kokoro").advanced()
        .help("The libonnxruntime shared library. Empty: looked for in the usual places.");
    tts("espeak_lib", inix::Path, "").label("espeak-ng library").group("Kokoro").advanced()
        .help("The libespeak-ng shared library Kokoro uses to spell words. Empty: looked for in the usual places.");
    tts("espeak_data", inix::Path, "").label("espeak-ng data").group("Kokoro").advanced()
        .help("The espeak-ng-data folder. Empty: beside the library.");
    tts("url", inix::Text, "").label("URL of the other box").group("Other engines").length(0, 512)
        .help("For Another box: its base address, for example http://other-box:8080.");
    tts("piper", inix::Text, "piper").label("Piper program").group("Other engines").length(0, 512)
        .help("The piper binary, a name on the PATH or a full path.");
    tts("voice_pt", inix::Text, "").label("Fallback voice for Portuguese").group("Other engines").length(0, 512)
        .help("A piper .onnx file, a say voice or an espeak voice, for Portuguese.");
    tts("voice_en", inix::Text, "").label("Fallback voice for English").group("Other engines").length(0, 512)
        .help("The same, for English.");
}

// ---- [ASSISTANT]: straight from Assistant::options(), so nothing is declared twice.

std::string sentence(std::string h) {
    if (h.empty()) return h;
    h[0] = (char) std::toupper((unsigned char) h[0]);
    if (h.back() != '.' && h.back() != '?' && h.back() != ')') h += '.';
    return h;
}

std::string label_of(std::string key, std::string & unit) {
    static const std::pair<const char *, const char *> words[] = {
        {"tts", "TTS"}, {"stt", "STT"}, {"api", "API"}, {"tls", "TLS"}, {"pt", "Portuguese"}, {"en", "English"},
        {"mic", "microphone"}, {"db", "dB"}, {"kokoro", "Kokoro"},
    };
    if (key.size() > 3 && key.compare(key.size() - 3, 3, "_ms") == 0) { unit = "ms"; key.resize(key.size() - 3); }
    else if (key.size() > 2 && key.compare(key.size() - 2, 2, "_s") == 0) { unit = "s"; key.resize(key.size() - 2); }
    else if (key.size() > 3 && key.compare(key.size() - 3, 3, "_db") == 0) { unit = "dB"; key.resize(key.size() - 3); }
    std::string out, word;
    auto flush = [&] {
        if (word.empty()) return;
        for (const auto & w : words) if (word == w.first) { word = w.second; break; }
        out += (out.empty() ? "" : " ") + word;
        word.clear();
    };
    for (char c : key) { if (c == '_') flush(); else word += c; }
    flush();
    if (!out.empty()) out[0] = (char) std::toupper((unsigned char) out[0]);
    return out;
}

void assistant_keys(Schema & s) {
    for (const auto & o : easyai::Assistant::options()) {
        const std::string key = "ASSISTANT." + o.key;
        std::string unit;
        const std::string label = label_of(o.key, unit);
        Param * p = nullptr;
        if (o.key == "api_key")                          p = &s.add(key, inix::Secret, "");
        else if (o.type == easyai::Assistant::Option::Bool) p = &s.add(key, inix::Switch, o.def == "on" ? "on" : "off");
        else if (o.type == easyai::Assistant::Option::Int) {
            p = &s.add(key, inix::Integer, o.def);
            if (o.min != 0 || o.max != 0) p->range(o.min, o.max);
            p->widget("number");
        } else if (!o.choices.empty()) {
            p = &s.add(key, inix::Choice, o.def);
            std::size_t a = 0;
            while (a <= o.choices.size()) {
                const std::size_t bar = o.choices.find('|', a);
                const std::string c = o.choices.substr(a, bar == std::string::npos ? std::string::npos : bar - a);
                if (!c.empty()) p->option(c, c);
                if (bar == std::string::npos) break;
                a = bar + 1;
            }
        } else {
            p = &s.add(key, inix::Text, o.def);
            p->length(0, 4096);
        }
        p->label(label).help(sentence(o.help)).group(o.group.empty() ? "General" : o.group);
        if (!unit.empty()) p->unit(unit);
        if (o.group == "Advanced") p->advanced();
    }
}

// ---- [REMOTE_MODEL_<name>] -------------------------------------------------

void peer_keys(Schema & s, const std::string & sec) {
    const std::string k = sec + ".";
    auto add = [&](const char * name, inix::Type t, const std::string & def) -> Param & {
        return s.add(k + name, t, def).restart();
    };
    add("enabled", inix::Switch, "off").label("Use this peer").group("Peer")
        .help("Offers the model a tool that asks this other model for a second opinion.")
        .effect("The server never calls this peer.", "The model may consult this peer during a turn.");
    add("url", inix::Text, "").label("Address").group("Peer").length(0, 512)
        .help("The peer's OpenAI-compatible address, reachable from this server. A bare host gets http://.");
    s.add(k + "key", inix::Secret, "").restart().label("Token").group("Peer")
        .help("The Bearer token the peer asks for.");
    add("model", inix::Text, "").label("Model id").group("Peer").length(0, 120).placeholder("easyai")
        .help("The model name sent in the request. Empty: easyai.");
    add("description", inix::Text, "").label("What it is good for").group("Peer").length(0, 500)
        .help("Shown to the model, so it knows when to ask this peer.");
    add("timeout", inix::Integer, "").label("Timeout").unit("s").group("Peer").range(1, 86400).widget("number").placeholder("300")
        .help("How long one call may take. Empty: 300.");
    add("temperature", inix::Real, "").label("Temperature").group("Sampling").range(0, 2).step(0.05).placeholder("the peer's own")
        .help("Empty leaves it to the peer.");
    add("top_p", inix::Real, "").label("Top-p").group("Sampling").range(0, 1).step(0.01).placeholder("the peer's own")
        .help("Empty leaves it to the peer.");
    add("top_k", inix::Integer, "").label("Top-k").group("Sampling").range(0, 1000).widget("number").placeholder("the peer's own")
        .help("Empty leaves it to the peer.");
    add("min_p", inix::Real, "").label("Min-p").group("Sampling").range(0, 1).step(0.01).placeholder("the peer's own")
        .help("Empty leaves it to the peer.");
    add("max_tokens", inix::Integer, "").label("Longest answer").unit("tokens").group("Sampling")
        .range(-1, 1048576).widget("number").placeholder("the peer's own")
        .help("Empty leaves it to the peer; -1 is no limit.");
    add("tls_insecure", inix::Switch, "off").label("Skip certificate check").group("Peer").advanced()
        .help("For a peer with a self-signed https certificate, on a network you trust.");
    add("ca_cert_path", inix::Path, "").label("Certificate authority file").group("Peer").advanced()
        .help("A PEM bundle used to check the peer's https certificate.");
}

bool random_token(std::string & out) {
    unsigned char raw[32];
    std::ifstream in("/dev/urandom", std::ios::binary);
    if (!in.read((char *) raw, sizeof raw)) return false;
    static const char hex[] = "0123456789abcdef";
    out.clear();
    for (unsigned char c : raw) { out += hex[c >> 4]; out += hex[c & 15]; }
    return true;
}

}  // namespace

// ---- public ----------------------------------------------------------------

bool valid_name(const std::string & name, bool dots_allowed) {
    if (name.empty() || name.size() > 80) return false;
    for (char c : name) {
        const bool ok = std::isalnum((unsigned char) c) || c == '-' || c == '_' || c == '+' || (dots_allowed && c == '.');
        if (!ok) return false;
    }
    return name.front() != '.' && name.back() != '.';
}

std::string section_of(const std::string & kind, const std::string & name) {
    if (kind == "profile") return kModel + name;
    if (kind == "peer")    return kPeer + name;
    return "";
}

Found scan(const std::string & ini_text) {
    Found f;
    std::string section;
    for (const std::string & l : lines_of(ini_text)) {
        const std::string t = trim(l);
        if (t.empty() || t[0] == '#' || t[0] == ';') continue;
        const std::string h = header_of(l);
        if (!h.empty()) {
            section = h;
            // REMOTE_MODEL_ is tested first: it does not start with MODEL_, but keep the order obvious.
            if (starts_with(h, kPeer)) {
                const std::string n = h.substr(std::string(kPeer).size());
                if (valid_name(n, false) && std::find(f.peers.begin(), f.peers.end(), n) == f.peers.end()) f.peers.push_back(n);
            } else if (starts_with(h, kModel)) {
                const std::string n = h.substr(std::string(kModel).size());
                if (valid_name(n, true) && std::find(f.profiles.begin(), f.profiles.end(), n) == f.profiles.end()) f.profiles.push_back(n);
            }
            continue;
        }
        if (section != "MCP_USER") continue;
        const std::size_t eq = t.find('=');
        if (eq == std::string::npos || eq == 0) continue;
        const std::string user = trim(t.substr(0, eq));
        if (valid_name(user, false) && std::find(f.mcp_users.begin(), f.mcp_users.end(), user) == f.mcp_users.end()) f.mcp_users.push_back(user);
    }
    return f;
}

inix::Schema schema(const std::string & ini_text) {
    const Found f = scan(ini_text);
    Schema s;
    s.title("easyai");

    s.section("SERVER", "Server", "The network address, who may use the server, the tools the model gets and the pages it serves.", "Server");
    server_keys(s);

    s.section("ENGINE", "Engine", "How the model is loaded and how it writes: memory, speed, thinking and sampling. "
                                  "A per-model profile can change any of these for one family of models.", "Model");
    engine_keys(s, "ENGINE", false);
    for (const std::string & n : f.profiles) {
        const std::string sec = kModel + n;
        s.section(sec, "Profile: " + n, "Used in place of the Engine values when the loaded model's file name starts with \"" + n +
                  "\" (the longest matching profile wins). An empty value means: as in Engine.", "Model");
        s.add(sec + ".alias", inix::Text, "").restart().label("Public model name").group("Model").length(0, 80)
            .help("The model id shown to clients while this profile is in use. Empty keeps the server's public model name.");
        engine_keys(s, sec, true);
    }

    s.section("STT", "Speech to text", "Whisper, for the microphone in the chat, the assistant's ears and /v1/audio/transcriptions.", "Voice");
    s.section("TTS", "Text to speech", "The voice of /v1/audio/speech and of the assistant.", "Voice");
    voice_keys(s);
    s.section("ASSISTANT", "Voice assistant", "The assistant that listens on this machine's microphone and answers aloud. "
                                              "The Assistant page changes these live; here they are saved for the next start.", "Voice");
    assistant_keys(s);

    for (const std::string & n : f.peers) {
        const std::string sec = kPeer + n;
        s.section(sec, "Peer: " + n, "Another model this server's model may consult as the tool ai-" + n + ".", "Peers and access");
        peer_keys(s, sec);
    }
    if (!f.mcp_users.empty()) {
        s.section("MCP_USER", "MCP users", "Who may call this server's tools over MCP. Each user has a token, sent as "
                                           "Authorization: Bearer <token>. The name appears in the log.", "Peers and access");
        for (const std::string & u : f.mcp_users)
            s.add("MCP_USER." + u, inix::Secret, "").label(u).group("Users").length(16, 512)
                .help("The token of " + u + ". At least 16 characters; make one with: openssl rand -hex 32");
    }
    return s;
}

bool add(std::string & ini_text, const std::string & kind, const std::string & name, std::string & err) {
    err.clear();
    if (kind != "profile" && kind != "peer" && kind != "mcp_user") { err = "Unknown kind: " + kind + "."; return false; }
    if (!valid_name(name, kind == "profile")) {
        err = std::string("The name may hold letters, digits, dash, underscore and plus") + (kind == "profile" ? ", and dots inside." : ".");
        return false;
    }
    const Found f = scan(ini_text);
    const auto & have = kind == "profile" ? f.profiles : kind == "peer" ? f.peers : f.mcp_users;
    if (std::find(have.begin(), have.end(), name) != have.end()) { err = name + " exists already."; return false; }

    std::string text = ini_text;
    if (!text.empty() && text.back() != '\n') text += '\n';
    if (kind == "profile") {
        text += "\n; Used when the loaded model's file name starts with \"" + name + "\". Empty or missing keys: as in [ENGINE].\n"
                "[" + std::string(kModel) + name + "]\n";
    } else if (kind == "peer") {
        text += "\n; A peer model, offered to this server's model as the tool ai-" + name + ".\n"
                "[" + std::string(kPeer) + name + "]\nenabled = off\n";
    } else {
        std::string token;
        if (!random_token(token)) { err = "No random numbers from /dev/urandom."; return false; }
        std::vector<std::string> ls = lines_of(text);
        std::size_t at = ls.size();          // the line after the last one of [MCP_USER]
        bool in = false, found = false;
        for (std::size_t i = 0; i < ls.size(); ++i) {
            const std::string h = header_of(ls[i]);
            const std::string t = trim(ls[i]);
            if (!h.empty() && !(t[0] == '#' || t[0] == ';')) {
                if (in) break;
                in = h == "MCP_USER";
                if (in) { found = true; at = i + 1; }
                continue;
            }
            if (in && !t.empty() && t[0] != '#' && t[0] != ';') at = i + 1;
        }
        if (!found) { ls.push_back(""); ls.push_back("[MCP_USER]"); at = ls.size(); }
        ls.insert(ls.begin() + (long) at, name + " = " + token);
        text = join(ls);
    }
    ini_text = text;
    return true;
}

bool remove(std::string & ini_text, const std::string & kind, const std::string & name, std::string & err) {
    err.clear();
    if (kind != "profile" && kind != "peer" && kind != "mcp_user") { err = "Unknown kind: " + kind + "."; return false; }
    std::vector<std::string> ls = lines_of(ini_text), out, held;
    const std::string want = kind == "mcp_user" ? "MCP_USER" : section_of(kind, name);
    bool in = false, done = false;
    for (std::size_t i = 0; i < ls.size(); ++i) {
        const std::string t = trim(ls[i]);
        const bool note = t.empty() || t[0] == '#' || t[0] == ';';
        const std::string h = note ? "" : header_of(ls[i]);
        if (kind == "mcp_user") {
            if (!h.empty()) in = h == want;
            if (in && !note && h.empty()) {
                const std::size_t eq = t.find('=');
                if (eq != std::string::npos && trim(t.substr(0, eq)) == name) { done = true; continue; }
            }
            out.push_back(ls[i]);
            continue;
        }
        if (!h.empty()) {
            // Notes right above a header belong to that header: the ones held back while
            // dropping the section are the next section's, so they return.
            // Notes that follow the section's last value with no blank line between are its own.
            std::size_t keep = 0;
            if (in) {
                while (keep < held.size() && !trim(held[keep]).empty()) ++keep;
                if (keep == held.size()) keep = 0;        // no blank line: cannot tell, keep them all
            }
            out.insert(out.end(), held.begin() + (long) keep, held.end());
            held.clear();
            in = h == want;
            if (in) {
                done = true;
                // the one-line note add() wrote above it goes too
                if (!out.empty() && out.back().find("\"" + name + "\"") != std::string::npos && trim(out.back())[0] == ';') out.pop_back();
                else if (!out.empty() && out.back().find("ai-" + name + ".") != std::string::npos && trim(out.back())[0] == ';') out.pop_back();
                continue;
            }
        }
        if (!in) { out.push_back(ls[i]); continue; }
        if (note) held.push_back(ls[i]);      // maybe the next section's
        else held.clear();                    // a value: the notes before it were this section's
    }
    if (!done) { err = name + " is not in the file."; return false; }
    if (kind != "mcp_user") while (!out.empty() && trim(out.back()).empty()) out.pop_back();
    ini_text = join(out);
    return true;
}

}  // namespace easyai::settings
