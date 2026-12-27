// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "RE/Skyrim.h"

#include <cstddef>
#include <functional>

namespace hsp::npchair {
void Load(const std::function<bool(const char* model)>& converted);

struct Choice {
    RE::BGSHeadPart* part = nullptr;
    const char* model = nullptr;
    bool untouched = false;
};

Choice For(const RE::TESNPC* npc, bool enabled);
RE::BGSHeadPart* SeranaLine();
bool Active(bool enabled);

}
