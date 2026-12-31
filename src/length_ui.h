// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include "npc_style_io.h"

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

using NpcStyle = style_io::Style;
static_assert(NpcStyle{}.values.size() == kKinds);
std::optional<NpcStyle> BaseStyle(RE::FormID base);
NpcStyle ActorStyle(RE::FormID actor);
bool SaveNpcStyle(RE::FormID id, bool individual, NpcStyle style, std::uint32_t generation, RE::FormID owner = 0);
bool SetActorOff(RE::FormID actor, RE::FormID base, bool disabled, std::uint32_t generation);
std::vector<style_io::Off> ActorExclusions();
style_io::Settings NpcSettings();
std::vector<RE::FormID> BaseIDs();
std::uint32_t GameGeneration();
void Clear(RE::FormID actor);
std::uint32_t Epoch();

void NoteHair(const std::string& name);
std::string CurrentHair();
bool RaceMenuSliderSeen();

}
