// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "torso_shell.h"

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace hsp::cape {
constexpr std::uint32_t kMaxCapes = 4;
constexpr float kCapePad = 0.70f;
constexpr float kCapeRise = 125.0f;

struct State {
    struct One {
        std::vector<float> pos, prev, next;
        std::vector<std::uint32_t> idx;
        std::uint32_t meshSerial = 0, frameSerial = 0;
        std::uint32_t flags = 0;
        bool have = false, hasPrev = false;
        float refToSpine2[12]{};
    };
    One cape[kMaxCapes];
    std::uint32_t count = 0;
    hs::TorsoShell::Overlay overlay;
    std::chrono::steady_clock::time_point builtAt{};

    const hs::TorsoShell* pendShell = nullptr;
    float pendRise = 0.0f;
    bool pending = false;

    std::uint32_t builds = 0, tris = 0, verts = 0;
    double ms = 0.0, msDraw = 0.0;
};

const hs::TorsoShell::Overlay* Build(State& st, std::uint32_t formId, const hs::TorsoShell& shell, const hs::M34* bones,
                                     const hs::V3* hairLow, float lead);

void Finish(State& st);

void None(State& st);

bool OwnsShape(std::uint32_t formId, const void* geometry);

std::uint32_t Stamp(std::uint32_t formId);

std::string Line(const State& st);

}
