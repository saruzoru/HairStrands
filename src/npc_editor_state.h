// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "npc_catalog.h"
#include "length_ui.h"
#include <algorithm>
#include <array>
#include <vector>

namespace hsp::menu {
namespace {
struct SearchResults {
    std::array<char,160> query{};
    std::string last;
    std::vector<RE::FormID> ids;
    int first = 0;
    bool refresh = true;

    void reset() { *this = {}; }
    static bool has(std::string_view key, const std::string& query) {
        size_t cursor=0;
        for (;;) {
            cursor=query.find_first_not_of(" \t",cursor);
            if (cursor==std::string::npos) return true;
            const auto end=query.find_first_of(" \t",cursor);
            if (key.find(std::string_view(query).substr(cursor,end-cursor))==std::string_view::npos) return false;
            if (end==std::string::npos) return true;
            cursor=end;
        }
    }
    template <class T, class Match>
    void filter(const std::vector<T>& source, Match accept) {
        if (!refresh && last==query.data()) return;
        last=query.data();
        const auto normalized=catalog::Lower(last);
        refresh=false;
        first=0;
        ids.clear();
        for (const auto& item:source)
            if (accept(item) && has(item.key,normalized)) ids.push_back(item.id);
    }
};
struct NpcEditor {
    RE::FormID id{};
    bool picker=false;
    bool matching=true;
    bool individual=false;
    int list=0;
    float angle=35;
    std::uint32_t generation{};
    std::string notice;
    length::NpcStyle draft;
    SearchResults people,styles,saved;
    std::uint32_t savedEpoch=0;

    void done() {
        catalog::ForgetPortrait();
        id=0; individual=false; picker=false; matching=true; draft={}; angle=35.f;
        styles.reset();
    }
    void begin(RE::FormID base) {
        done();
        notice.clear();
        id=base;
        draft=length::BaseStyle(base).value_or(length::NpcStyle{});
    }
    void old(RE::FormID ref) {
        done();
        notice.clear();
        id=ref;
        individual=true;
        draft=length::ActorStyle(id);
    }
};
NpcEditor g_editor;
}
}
