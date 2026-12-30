// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace hsp::length {
enum class Kind : std::uint32_t { kLength = 0, kVariation = 1, kTaper = 2, kCurl = 3, kGrease = 4 };
constexpr std::uint32_t kKinds = 5;

void InstallSerialization();

void InstallEvents();

void SetDefault(float v);
void SetDefault(Kind k, float v);
float For(RE::FormID actor);
float For(RE::FormID actor, Kind k);
float OwnOr(RE::FormID actor, Kind k, float fallback);
void Set(RE::FormID actor, float v);
void Set(RE::FormID actor, Kind k, float v);
bool HasOwn(RE::FormID actor);
void AddNpc(RE::FormID actor);
std::vector<RE::FormID> NpcIDs();
void Clear(RE::FormID actor);
std::uint32_t Epoch();

void NoteHair(const std::string& name);
std::string CurrentHair();
bool RaceMenuSliderSeen();

}
