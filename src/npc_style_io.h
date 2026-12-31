// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace hsp::length::style_io {
inline constexpr std::uint32_t kVersion = 1;
inline constexpr std::uint32_t kMaxRecords = 65536;
inline constexpr std::uint32_t kOffVersion = 2;

struct Style {
    std::uint32_t hair = 0;
    std::array<float, 5> values{};
    bool disabled = false;
    bool customized() const { return hair || std::any_of(values.begin(), values.end(), [](float v) { return v != 0.f; }); }
    bool defaults() const { return !disabled && !customized(); }
    bool operator==(const Style&) const = default;
};

enum class Scope : std::uint32_t { Base = 1, Actor = 2 };
struct Off {
    std::uint32_t id;
    Scope scope;
    std::uint32_t owner = 0;
};
static_assert(sizeof(Off) == 12 && std::is_trivially_copyable_v<Off>);

struct Row {
    std::uint32_t base, hair;
    std::array<float, 5> values;
};
static_assert(sizeof(Row) == 28 && std::is_trivially_copyable_v<Row>);

inline bool ValidBase(std::uint32_t id) {
    return id != 0 && id != 0x07 && id != 0x14 && id != 0xFFFFFFFFu;
}

inline bool Normalize(std::array<float, 5>& values) {
    for (float& v : values) {
        if (!std::isfinite(v)) return false;
        v = std::clamp(v, 0.0f, 1.0f);
    }
    return true;
}

struct Settings {
    std::unordered_map<std::uint32_t, Style> bases;
    std::unordered_map<std::uint32_t, std::uint32_t> offActors;

    bool actorOff(std::uint32_t actor, std::uint32_t base) const {
        const auto it = offActors.find(actor);
        return it != offActors.end() && (!it->second || it->second == base);
    }
    bool setActorOff(std::uint32_t actor, std::uint32_t base, bool disabled) {
        if (!ValidBase(actor) || (base && (!ValidBase(base) || base == actor))) return false;
        if (disabled) {
            if (offActors.size() >= kMaxRecords && !offActors.contains(actor)) return false;
            offActors.insert_or_assign(actor, base);
        } else if (actorOff(actor, base)) offActors.erase(actor);
        return true;
    }

    bool allows(std::uint32_t actor, std::uint32_t base, bool followersOnly, bool teammate) const {
        if (actor == 0x14) return true;
        if ((followersOnly && !teammate) || actorOff(actor, base)) return false;
        const auto it = bases.find(base);
        return it == bases.end() || !it->second.disabled;
    }
    bool setBase(std::uint32_t id, Style value) {
        if (!ValidBase(id) || !Normalize(value.values)) return false;
        if (value.defaults()) bases.erase(id);
        else {
            if (bases.size() >= kMaxRecords && !bases.contains(id)) return false;
            bases.insert_or_assign(id, value);
        }
        return true;
    }
    void records(std::vector<Row>& styles, std::vector<Off>& off) const {
        styles.clear();
        off.clear();
        styles.reserve(bases.size());
        for (const auto& [base, style] : bases) {
            if (style.customized()) styles.push_back({base, style.hair, style.values});
            if (style.disabled) off.push_back({base, Scope::Base});
        }
        for (auto [id, base] : offActors) off.push_back({id, Scope::Actor, base});
    }
    template <class Actors>
    bool restoreOff(Off row, const Actors& actors) {
        if (!ValidBase(row.id)) return false;
        if (row.scope == Scope::Base) {
            if (row.owner) return false;
            if (bases.size() >= kMaxRecords && !bases.contains(row.id)) return false;
            bases[row.id].disabled = true;
            return true;
        }
        return row.scope == Scope::Actor && (row.owner || actors.contains(row.id)) &&
               setActorOff(row.id, row.owner, true);
    }
};

template <class Reader, class IsNPC, class IsActor>
std::optional<Off> ReadOff(Reader& reader, std::uint32_t version, std::uint32_t length, IsNPC npc, IsActor actor) {
    Off row{};
    if (!((version == 1 && length == 8) || (version == kOffVersion && length == sizeof(row))) ||
        reader.ReadRecordData(&row, length) != length ||
        !ValidBase(row.id) || (row.scope != Scope::Base && row.scope != Scope::Actor)) return std::nullopt;
    std::uint32_t id = 0;
    if (!reader.ResolveFormID(row.id, id) || !ValidBase(id)) return std::nullopt;
    if (row.scope == Scope::Base) {
        if (row.owner || !npc(id)) return std::nullopt;
    } else {
        if (!actor(id)) return std::nullopt;
        if (row.owner) {
            std::uint32_t owner = 0;
            if (!ValidBase(row.owner) || !reader.ResolveFormID(row.owner, owner) ||
                !ValidBase(owner) || owner == id || !npc(owner)) return std::nullopt;
            row.owner = owner;
        }
    }
    row.id = id;
    return row;
}

template <class Reader, class IsNPC, class IsHair>
std::optional<Row> Read(Reader& reader, std::uint32_t version, std::uint32_t length, IsNPC npc, IsHair hair) {
    Row row{};
    if (version != kVersion || length != sizeof(row) || reader.ReadRecordData(&row, length) != length ||
        !ValidBase(row.base) || !Normalize(row.values)) return std::nullopt;
    std::uint32_t base = 0, part = 0;
    if (!reader.ResolveFormID(row.base, base) || !ValidBase(base) || !npc(base)) return std::nullopt;
    row.base = base;
    if (row.hair && reader.ResolveFormID(row.hair, part) && part && hair(part)) row.hair = part;
    else row.hair = 0;
    return row;
}

}
