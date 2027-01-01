// The description of easyai.ini (src/settings.cpp) against the things it
// describes: every INI key of the server's kFlags() table, every
// [ASSISTANT] option, the reference file resources/easyai.ini.example,
// and the edits both configurators make through it.
//
//   easyai-test-settings <repo root>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <unistd.h>

#include "easyai/assistant.hpp"
#include "easyai/settings.hpp"
#include "inix/Config.h"

static int g_fail = 0, g_n = 0;
#define CHECK(cond, what) do { ++g_n; if (!(cond)) { ++g_fail; std::printf("FAIL %s  (%s:%d)\n", std::string(what).c_str(), __FILE__, __LINE__); } } while (0)

static std::string slurp(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream ss; ss << in.rdbuf();
    return ss.str();
}

static int errors_of(const std::vector<inix::Problem> & p, std::string * first = nullptr) {
    int n = 0;
    for (const auto & x : p) if (x.level == inix::Problem::Error) { if (!n && first) *first = x.key + ": " + x.message; ++n; }
    return n;
}

int main(int argc, char ** argv) {
    const std::string root = argc > 1 ? argv[1] : ".";
    using namespace easyai;

    // 1. the description itself is sound, with and without the repeating parts
    const std::string with_parts =
        "[SERVER]\nport = 80\n[MODEL_Qwen3.6]\ntemperature = 0.4\n[REMOTE_MODEL_pro]\nenabled = on\n[MCP_USER]\ngustavo = 0123456789abcdef0123\n";
    for (const std::string & text : {std::string(), with_parts}) {
        const inix::Schema s = settings::schema(text);
        const std::vector<std::string> wrong = s.selfCheck();
        CHECK(wrong.empty(), "schema selfCheck: " + (wrong.empty() ? std::string() : wrong[0]));
        for (const auto & p : s.params()) {
            CHECK(!p.label().empty(), p.key() + " has a label");
            CHECK(!p.help().empty(), p.key() + " has an explanation");
            if (p.type() == inix::Choice) for (const auto & o : p.options())
                CHECK(!o.label.empty(), p.key() + " option " + o.value + " has a label");
        }
    }
    const inix::Schema s = settings::schema(with_parts);

    // 2. every INI key of kFlags() is described (same parsing as tests/test_ini_keys.sh)
    {
        const std::string src = slurp(root + "/services/server.cpp");
        CHECK(!src.empty(), "services/server.cpp read");
        const std::size_t a = src.find("static const std::vector<FlagDef> & kFlags() {");
        const std::size_t b = src.find("return table;", a);
        CHECK(a != std::string::npos && b != std::string::npos, "kFlags() table found");
        const std::string table = src.substr(a, b - a);
        const std::regex row("\\{ *\\{[^}]*\\}, *\"([A-Z_]+)\", *\"([a-z0-9_]+)\"");
        std::set<std::string> former;
        for (const auto & p : s.params()) for (const auto & f : p.formerly()) former.insert(f);
        int rows = 0;
        std::set<std::string> engine_keys;
        for (std::sregex_iterator i(table.begin(), table.end(), row), e; i != e; ++i) {
            const std::string key = (*i)[1].str() + "." + (*i)[2].str();
            ++rows;
            CHECK(s.find(key) || former.count(key), "[" + (*i)[1].str() + "] " + (*i)[2].str() + " is described in src/settings.cpp");
            if ((*i)[1].str() == "ENGINE") engine_keys.insert((*i)[2].str());
        }
        CHECK(rows >= 80, "80+ kFlags rows parsed, got " + std::to_string(rows));
        // ... and a profile takes every [ENGINE] key, each allowed to be empty
        for (const std::string & k : engine_keys) {
            const inix::Param * p = s.find("MODEL_Qwen3.6." + k);
            CHECK(p != nullptr, "profile key " + k);
            std::string out, err;
            if (p) CHECK(p->check("", out, err), "profile key " + k + " may be empty: " + err);
        }
        // nothing described that the server does not read
        std::set<std::string> known;
        for (std::sregex_iterator i(table.begin(), table.end(), row), e; i != e; ++i) known.insert((*i)[1].str() + "." + (*i)[2].str());
        for (const auto & p : s.params()) {
            const std::string sec = inix::Document::sectionOf(p.key());
            if (sec == "SERVER" || sec == "ENGINE" || sec == "STT" || sec == "TTS")
                CHECK(known.count(p.key()), p.key() + " is read by the server (kFlags)");
        }
    }

    // 3. every [ASSISTANT] option, with its own default accepted
    for (const auto & o : Assistant::options()) {
        const inix::Param * p = s.find("ASSISTANT." + o.key);
        CHECK(p != nullptr, "[ASSISTANT] " + o.key + " is described");
        if (p && !p->isSecret()) CHECK(p->def() == o.def, "[ASSISTANT] " + o.key + " default " + p->def() + " == " + o.def);
    }

    // 4. the reference file, with every example line switched on, has no error
    //    and no key the description does not know
    {
        const std::string ref = slurp(root + "/resources/easyai.ini.example");
        CHECK(!ref.empty(), "resources/easyai.ini.example read");
        std::string on;
        std::istringstream in(ref);
        std::string line;
        const std::regex example("^;([A-Za-z0-9_-]+ *=.*|\\[[A-Za-z0-9_.+-]+\\])$");
        while (std::getline(in, line)) {
            std::smatch m;
            on += (std::regex_match(line, m, example) ? m[1].str() : line) + "\n";
        }
        const inix::Schema rs = settings::schema(on);
        const std::string path = "/tmp/easyai-test-settings-" + std::to_string(getpid()) + ".ini";
        { std::ofstream out(path); out << on; }
        inix::Config c(rs, path);
        std::vector<inix::Problem> p;
        CHECK(c.load(p), "reference file loads");
        for (const auto & x : p) {
            // placeholders the reference shows on purpose
            const bool twice = x.message.find("set twice") != std::string::npos;
            if (x.level == inix::Problem::Error || (!twice && x.message.find("no setting called") != std::string::npos))
                CHECK(false, "reference line " + std::to_string(x.line) + " " + x.key + ": " + x.message);
        }
        const settings::Found f = settings::scan(on);
        CHECK(f.profiles.size() == 1 && f.profiles[0] == "TEMPLATE", "reference has [MODEL_TEMPLATE]");
        CHECK(f.peers.size() == 3, "reference has three peers, got " + std::to_string(f.peers.size()));
        CHECK(f.mcp_users.size() == 2, "reference has two MCP users");

        // 5. changes: refused whole when one value is wrong, written with the notes kept when right
        std::vector<inix::Problem> why;
        CHECK(!c.change({{"ENGINE.spec_type", "draft-mtp"}, {"ENGINE.context", "many"}}, why), "a bad value refuses the whole change");
        CHECK(c.get("ENGINE.spec_type") != "draft-mtp", "nothing changed after a refusal");
        why.clear();
        CHECK(!c.change({{"ENGINE.spec_type", "turbo"}}, why) && errors_of(why) == 1, "a value outside the allowed list is refused");
        why.clear();
        CHECK(!c.change({{"ENGINE.temperature", "9"}}, why), "a number out of range is refused");
        why.clear();
        CHECK(!c.change({{"SERVER.tls_cert", "/etc/easyai/tls/cert.pem"}, {"SERVER.tls_key", ""}}, why), "a certificate without its key is refused");
        why.clear();
        std::string first;
        const bool ok = c.change({{"ENGINE.spec_type", "draft-mtp"}, {"ENGINE.spec_draft_n_max", "3"}, {"SERVER.port", "80"}}, why);
        errors_of(why, &first);
        CHECK(ok, "a good change is accepted: " + first);
        const std::string after = slurp(path);
        CHECK(after.find("spec_type        = draft-mtp") != std::string::npos || after.find("spec_type = draft-mtp") != std::string::npos, "the value is in the file");
        CHECK(after.find("; [ENGINE] — model loading + inference tunables") != std::string::npos, "the notes are still in the file");
        const std::string shown = c.text(true);
        CHECK(shown.find("api_key          = ********") != std::string::npos && shown.find("gustavo  = ********") != std::string::npos &&
              shown.find("webui_password    = ********") != std::string::npos, "secrets are masked in the text shown");
        CHECK(slurp(path).find("api_key          = REPLACE-WITH-OPENSSL-RAND-HEX-32") != std::string::npos, "and untouched in the file");
        std::system(("rm -rf '" + path + "' \"$(dirname '" + path + "')/.$(basename '" + path + "').history\"").c_str());
    }

    // 6. the repeating parts: add and remove are exact opposites and leave the neighbours alone
    {
        const std::string base = "[SERVER]\nport = 80\n\n; notes of the engine\n[ENGINE]\ncontext = 4096\n";
        std::string t = base, err;
        CHECK(settings::add(t, "profile", "Qwen4", err), "add profile: " + err);
        CHECK(settings::scan(t).profiles.size() == 1, "profile found after add");
        CHECK(!settings::add(t, "profile", "Qwen4", err), "the same profile twice is refused");
        CHECK(!settings::add(t, "profile", "bad name", err), "a name with a space is refused");
        CHECK(!settings::add(t, "peer", "a.b", err), "a peer name with a dot is refused");
        CHECK(settings::add(t, "peer", "pro", err), "add peer: " + err);
        CHECK(settings::add(t, "mcp_user", "gustavo", err), "add MCP user: " + err);
        const settings::Found f = settings::scan(t);
        CHECK(f.peers.size() == 1 && f.mcp_users.size() == 1, "peer and user found");
        const inix::Schema ps = settings::schema(t);
        CHECK(ps.find("MODEL_Qwen4.temperature") && ps.find("REMOTE_MODEL_pro.url") && ps.find("MCP_USER.gustavo"), "the added parts are described");
        CHECK(settings::remove(t, "mcp_user", "gustavo", err), "remove MCP user: " + err);
        CHECK(settings::remove(t, "peer", "pro", err), "remove peer: " + err);
        CHECK(settings::remove(t, "profile", "Qwen4", err), "remove profile: " + err);
        CHECK(!settings::remove(t, "profile", "Qwen4", err), "removing what is not there is refused");
        CHECK(t.find("[SERVER]\nport = 80\n\n; notes of the engine\n[ENGINE]\ncontext = 4096\n") == 0, "the rest of the file is as it was");
        CHECK(t.find("MODEL_") == std::string::npos && t.find("ai-pro") == std::string::npos, "nothing of the removed parts is left");

        // a section in the middle goes without the next section's notes
        std::string m = "[MODEL_A]\ntemperature = 0.2\n; a note of A\n\n; ==== notes of STT ====\n[STT]\nlanguage = pt\n";
        CHECK(settings::remove(m, "profile", "A", err), "remove a middle section: " + err);
        CHECK(m == "\n; ==== notes of STT ====\n[STT]\nlanguage = pt\n" || m == "; ==== notes of STT ====\n[STT]\nlanguage = pt\n", "the next section keeps its notes: [" + m + "]");
    }

    std::printf("%s  %d checks, %d failed\n", g_fail ? "FAIL" : "ok  ", g_n, g_fail);
    return g_fail ? 1 : 0;
}
