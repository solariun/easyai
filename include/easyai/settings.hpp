// easyai/settings.hpp — ONE description of every key of easyai.ini.
//
// The description is an inix::Schema (third_party/INIx): for each key its
// type, limits, allowed values with what each one means, default and a plain
// explanation. Two editors are drawn from it and from nothing else:
//
//   * the web configurator  — /models → Settings (easyai-server)
//   * the terminal one      — easyai-config (Graphicx)
//
// so a key added here appears in both, with the same rules. The server keeps
// reading the file through its kFlags() table; tests/test_settings.cpp fails
// when a kFlags() INI key or an [ASSISTANT] option has no entry here.
//
// Sections that exist once ([SERVER], [ENGINE], [STT], [TTS], [ASSISTANT])
// are always described. Sections that repeat are described per file:
// one for each [MODEL_<pattern>] and [REMOTE_MODEL_<name>] found in the text,
// and one secret for each user of [MCP_USER].
#pragma once

#include <string>
#include <vector>

#include "inix/Schema.h"

namespace easyai::settings {

// The repeating parts found in an INI text, in file order.
struct Found {
    std::vector<std::string> profiles;   // "Qwen3.6"   for [MODEL_Qwen3.6]
    std::vector<std::string> peers;      // "pro"       for [REMOTE_MODEL_pro]
    std::vector<std::string> mcp_users;  // "gustavo"   for a line of [MCP_USER]
};
Found scan(const std::string & ini_text);

// The whole description for this text.
inix::Schema schema(const std::string & ini_text);

// What may follow MODEL_ / REMOTE_MODEL_ and name an MCP user: letters,
// digits, dash, underscore, plus (and dots for a profile, e.g. Qwen3.6).
bool valid_name(const std::string & name, bool dots_allowed);

// Edits of the repeating parts, on the text. Each returns false + err and
// leaves the text alone when the name is bad or the part exists / is missing.
// `kind` is "profile", "peer" or "mcp_user".
bool add(std::string & ini_text, const std::string & kind, const std::string & name, std::string & err);
bool remove(std::string & ini_text, const std::string & kind, const std::string & name, std::string & err);

// "MODEL_x" / "REMOTE_MODEL_x" for a kind + name ("" for mcp_user).
std::string section_of(const std::string & kind, const std::string & name);

}  // namespace easyai::settings
