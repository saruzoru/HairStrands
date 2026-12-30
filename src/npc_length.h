// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <algorithm>
#include <cstddef>

namespace hsp::npc_length {
inline constexpr int kBanks = 4;
inline constexpr int kSlotsPerBank = 4;
inline constexpr int kCapacity = kBanks * kSlotsPerBank;

template<class Candidates>
int Rank(Candidates& list) {
    auto normal = [](const auto& a, const auto& b) {
        if (a.prio != b.prio) return a.prio;
        if (a.on != b.on) return a.on;
        if (a.key != b.key) return a.key < b.key;
        return a.id < b.id;
    };
    std::sort(list.begin(), list.end(), [&](const auto& a, const auto& b) {
        if (a.assigned != b.assigned) return a.assigned;
        if (a.assigned) {
            if (a.visible != b.visible) return a.visible;
            if (a.visible && a.owner != b.owner) return a.owner;
            if (a.on != b.on) return a.on;
        }
        if (a.ovr != b.ovr) return a.ovr;
        return normal(a, b);
    });
    int assigned = 0, overrides = 0;
    for (auto& c : list) {
        if (c.assigned && assigned < kCapacity) {
            ++assigned;
            c.pinned = true;
        } else {
            c.assigned = false;
            c.pinned = c.ovr && overrides < 8;
            if (c.pinned) ++overrides;
        }
    }
    std::sort(list.begin(), list.end(), [&](const auto& a, const auto& b) {
        if (a.pinned != b.pinned) return a.pinned;
        const bool first = a.assigned && a.visible, second = b.assigned && b.visible;
        if (first != second) return first;
        return normal(a, b);
    });
    return assigned + overrides;
}

}
