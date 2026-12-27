// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>

namespace hsp::npchair {
struct Ref {
    std::string plugin;
    std::uint32_t id = 0;
    std::string editorId;
};
struct Line {
    Ref npc, part;
};
enum class Parse { Entry, Blank, Bad };

enum class Selection { normal, custom, braids, untouched };

constexpr Selection Choose(bool serana, bool enabled, bool available, bool custom, bool same) {
    if (custom && (!serana || !same)) return Selection::custom;
    if (!serana) return Selection::normal;
    return enabled && available ? Selection::braids : Selection::untouched;
}

inline std::string_view Trim(std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.remove_suffix(1);
    return s;
}

inline bool ParseRef(std::string_view s, bool allowEditorId, Ref& out, std::string& why) {
    out = Ref{};
    s = Trim(s);
    if (s.empty()) { why = "nothing given"; return false; }
    const auto bar = s.rfind('|');
    if (bar == std::string_view::npos) {
        if (!allowEditorId) { why = "expected Plugin|FormID"; return false; }
        for (const char c : s)
            if (c == ' ' || c == '\t' || c == '=') { why = "an editor ID has no spaces"; return false; }
        out.editorId = std::string(s);
        return true;
    }
    const std::string_view plugin = Trim(s.substr(0, bar));
    std::string_view hex = Trim(s.substr(bar + 1));
    if (plugin.empty()) { why = "no plugin name before '|'"; return false; }
    if (plugin.find('|') != std::string_view::npos) { why = "more than one '|'"; return false; }
    if (hex.size() >= 2 && hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) hex.remove_prefix(2);
    if (hex.empty() || hex.size() > 8) { why = "the form ID must be 1 to 8 hex digits"; return false; }
    std::uint32_t v = 0;
    for (const char c : hex) {
        const int d = std::isdigit(static_cast<unsigned char>(c)) ? c - '0'
                    : (c >= 'a' && c <= 'f') ? c - 'a' + 10
                    : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
        if (d < 0) { why = "the form ID is not hex"; return false; }
        v = (v << 4) | std::uint32_t(d);
    }
    out.plugin = std::string(plugin);
    out.id = v & 0x00FFFFFFu;
    if (out.id == 0) { why = "form ID 0"; return false; }
    return true;
}

inline Parse ParseLine(std::string_view text, Line& out, std::string& why) {
    out = Line{};
    why.clear();
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF && static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF)
        text.remove_prefix(3);
    for (std::size_t i = 0; i < text.size(); ++i) {
        if ((text[i] == ';' || text[i] == '#') && (i == 0 || text[i - 1] == ' ' || text[i - 1] == '\t')) {
            text = text.substr(0, i);
            break;
        }
    }
    text = Trim(text);
    if (text.empty() || text.front() == '[') return Parse::Blank;
    const auto bar = text.find('|');
    if (bar == std::string_view::npos) { why = "no '|' in the NPC (expected Plugin|FormID = hair)"; return Parse::Bad; }
    const auto eq = text.find('=', bar);
    if (eq == std::string_view::npos) { why = "no '=' after the NPC"; return Parse::Bad; }
    std::string w;
    if (!ParseRef(text.substr(0, eq), false, out.npc, w)) { why = "NPC: " + w; return Parse::Bad; }
    if (!ParseRef(text.substr(eq + 1), true, out.part, w)) { why = "head part: " + w; return Parse::Bad; }
    return Parse::Entry;
}

}
