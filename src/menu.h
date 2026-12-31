// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "config.h"
#include "RE/B/BSCoreTypes.h"

#include <vector>

namespace hsp::menu {
void Register(const Config& initial);

struct Pending {
    Config cfg;
};
bool Consume(Pending& out);

struct NpcChoice {
    RE::FormID id = 0;
    std::string name;
    float distance = 0;
    bool nearby = false;
    RE::FormID base = 0;
};
bool WantsNpcChoices();
void PublishNpcChoices(std::vector<NpcChoice> choices);

struct LiveStats {
    int hairs = 0;
    float msPerFrame = 0;
    float peakTip = 0;
    float atLimit = 0;
    unsigned resets = 0;
    float wind = 0;
    float air = 0;
    float wetness = 0;
    float underwater = 0;
    int colliders = 0;
    std::string renderer;
    int guides = 0;
    int pinned = 0;
    float guidePeak = 0;
    int npcs = 0;
    int npcPinned = 0;
    float npcMs = 0;
    std::string npcList;
};
void Publish(const LiveStats& s);

}
