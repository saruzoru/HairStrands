// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace hsp::report {
constexpr std::uint32_t kFormatVersion = 1;

enum Kind : std::uint32_t {
    kMainStrand = 0,
    kCard = 3,
    kRibbon = 1,
    kLayerChild = 2,
};

struct Unit {
    std::int32_t parent = -1;
    std::int32_t guide[3] = {-1, -1, -1};
    float weight[3] = {0, 0, 0};
    std::int32_t start = -1;
    std::uint32_t flags = 0;
};
static_assert(sizeof(Unit) == 36);
constexpr std::uint32_t kUnitDrawn = 1u;
constexpr std::uint32_t kUnitRibbonDrawn = 2u;

struct Shape {
    std::string name;
    std::uint32_t kind = kMainStrand;
    std::uint32_t part = 0;
    std::uint32_t units = 0;
    std::uint32_t points = 0;
    std::uint32_t unitBase = 0;
    std::uint32_t visible = 0;
    std::uint32_t source = 0;
    std::uint32_t hair = 0;
    std::vector<float> world;
    std::vector<Unit> unit;
};
constexpr std::uint32_t kSourceKept = 0;
constexpr std::uint32_t kSourceRewrite = 1;
constexpr std::uint32_t kSourceDynamic = 2;

std::filesystem::path Dir();

void InstallInput();

void Request(const char* source);

void PollKey();

std::string KeyStats();

void Chunk(std::vector<std::uint8_t>& out, const char* tag, const void* data, std::size_t bytes);

std::size_t PutShape(std::vector<std::uint8_t>& out, const Shape& s);

void SaveNow(const char* source);

}
