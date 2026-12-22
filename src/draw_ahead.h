// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

namespace hs {
constexpr float kAheadShare = 0.75f;

constexpr float kAheadMax = 1.0f;
constexpr float kAheadJump = 3.0f;

inline bool drawAhead(float* dst, const float* held, const float* prev, std::size_t verts, float age, float gap) {
    if (!dst || !held || !prev || verts == 0 || !(gap > 1e-4f) || !std::isfinite(age) || !std::isfinite(gap)) return false;
    const float k = std::clamp(kAheadShare * age / gap, 0.0f, kAheadMax);
    for (std::size_t v = 0; v < verts; ++v) {
        const float* h = held + v * 4;
        const float* p = prev + v * 4;
        float* d = dst + v * 4;
        const float dx = h[0] - p[0], dy = h[1] - p[1], dz = h[2] - p[2];
        if (!(std::fabs(dx) <= kAheadJump && std::fabs(dy) <= kAheadJump && std::fabs(dz) <= kAheadJump)) {
            std::memcpy(d, h, 16);
            continue;
        }
        d[0] = h[0] + dx * k;
        d[1] = h[1] + dy * k;
        d[2] = h[2] + dz * k;
        std::memcpy(d + 3, h + 3, 4);
    }
    return true;
}

}
