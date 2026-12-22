// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "RE/Skyrim.h"

#include <cstddef>
#include <functional>

namespace hsp::npchair {
void Load(const std::function<bool(const char* model)>& converted);

RE::BGSHeadPart* For(const RE::TESNPC* npc);

std::size_t Count();

}
