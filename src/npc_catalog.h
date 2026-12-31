// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "RE/B/BSCoreTypes.h"
#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
namespace hsp::portrait { struct Mesh; }
namespace hsp::catalog {
using ID = RE::FormID;
struct Person {
    ID id{}, race{};
    std::string name, file, raceName, key;
    bool female{}, unique{};
};
struct Style {
    ID id{};
    std::string name, file, key;
    std::vector<ID> races;
    bool male{}, female{};
    bool matches(const Person&) const;
};
struct Index {
    std::vector<Person> people;
    std::vector<Style> hair;
    std::unordered_map<ID, std::size_t> peopleByID, hairByID;
    const Person* person(ID id) const;
    const Style* style(ID id) const;
};
struct Profile {
    ID id{}, chosen{}, original{};
    bool serana{}, face{}, strands{}, available{}, nativeHair{}, nativeOnly{};
    std::string name, originalName;
    std::uint64_t token{};
    std::uint32_t generation{};
    std::shared_ptr<const portrait::Mesh> mesh;
    std::array<float,3> hairTint{0.32f,0.19f,0.10f}, skinTint{0.77f,0.56f,0.42f};
};
std::string Lower(std::string_view text);
std::shared_ptr<const Index> RequestIndex();
std::shared_ptr<const Profile> RequestPortrait(ID id, ID hair, bool serana, bool nativeOnly = false);
void ForgetPortrait();
bool Converted(const char* model);
}
