// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <cctype>
#include <string>
#include <string_view>
#include <vector>

namespace hsp::headgear {
inline void SplitWords(std::string_view s, std::vector<std::string>& out) {
    out.clear();
    std::string cur;
    auto flush = [&] {
        if (!cur.empty()) out.push_back(cur);
        cur.clear();
    };
    for (std::size_t i = 0; i < s.size(); ++i) {
        const auto c = static_cast<unsigned char>(s[i]);
        if (c > 127 || !std::isalpha(c)) {
            flush();
            continue;
        }
        if (std::isupper(c) && !cur.empty()) {
            const auto prev = static_cast<unsigned char>(s[i - 1]);
            const bool nextLower = i + 1 < s.size() && static_cast<unsigned char>(s[i + 1]) <= 127 &&
                                   std::islower(static_cast<unsigned char>(s[i + 1]));
            if (std::islower(prev) || (std::isupper(prev) && nextLower)) flush();
        }
        cur.push_back(static_cast<char>(std::tolower(c)));
    }
    flush();
}

enum class Verdict { kNone, kHood, kHelmet };

inline bool IsAnyOf(const std::string& w, std::initializer_list<std::string_view> list) {
    for (auto x : list)
        if (w == x) return true;
    return false;
}

inline Verdict TextVerdict(std::string_view text, bool& hat) {
    thread_local std::vector<std::string> words;
    SplitWords(text, words);
    bool helmet = false;
    for (const auto& w : words) {
        if (IsAnyOf(w, {"hood", "hooded", "hoods", "cowl", "cowls", "shroud", "shrouded", "scarf", "headscarf", "kerchief",
                        "headwrap", "veil", "coif", "babushka", "bandana", "balaclava", "turban", "mantle", "robe", "robes"}))
            return Verdict::kHood;
        if (IsAnyOf(w, {"helmet", "helmets", "helm", "helms", "circlet", "circlets", "crown", "tiara", "diadem", "mask", "wig",
                        "wigs"}))
            helmet = true;
        else if (IsAnyOf(w, {"hat", "hats", "cap", "caps"}))
            hat = true;
    }
    return helmet ? Verdict::kHelmet : Verdict::kNone;
}

struct ItemFacts {
    bool body = false;
    bool clothing = false;
    bool hair = false;
    bool longHair = false;
    std::string_view name, editorID;
    std::vector<std::string_view> models;
};

struct ItemKind {
    bool hood = false;
    bool explicitHelmet = false;
    const char* why = "";
};

inline ItemKind ClassifyItem(const ItemFacts& f) {
    ItemKind k;
    if (f.body) {
        k.hood = true;
        k.why = "body slot";
        return k;
    }
    bool hat = false;
    auto decide = [&](std::string_view text, const char* src) {
        if (text.empty()) return false;
        const Verdict v = TextVerdict(text, hat);
        if (v == Verdict::kNone) return false;
        k.hood = v == Verdict::kHood;
        k.explicitHelmet = v == Verdict::kHelmet;
        k.why = src;
        return true;
    };
    if (decide(f.name, "name") || decide(f.editorID, "editor ID")) return k;
    for (auto m : f.models)
        if (decide(m, "model")) return k;
    if (f.clothing && f.hair && f.longHair) {
        k.hood = true;
        k.why = "cloth on the hair and long-hair slots";
        return k;
    }
    k.explicitHelmet = hat;
    k.why = hat ? "hat" : "";
    return k;
}

}
