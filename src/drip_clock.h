// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hs {
struct DripClock {
    using Clock = std::chrono::steady_clock;
    float credit = 0.f;
    float next = 0.f;
    std::uint32_t frame = 0;
    bool seen = false;
    Clock::time_point last{};

    void reset() { credit = next = 0.f; }

    template <class Random>
    bool tick(float dt, float rate, std::uint32_t current, Clock::time_point now, Random&& random, bool available = true) {
        if (!(dt > 0.f && rate > 0.f)) return false;
        if (seen && current == frame) return false;
        seen = true;
        frame = current;
        const auto delay = [&]() {
            const float u = random();

            return 0.66f + 1.02f * u * u;
        };
        if (next == 0.f) next = delay();

        credit = std::min(next + 0.24f, credit + dt * rate);
        if (credit < next || !available) return false;
        const float minimum = std::min(0.090f, 0.72f / rate);
        if (last != Clock::time_point{} && std::chrono::duration<float>(now - last).count() < minimum)
            return false;
        credit -= next;
        next = delay();
        last = now;
        return true;
    }
};

struct DripRelease {
    DripClock::Clock::time_point when;
    std::uint32_t actor, frame;
    int side;
    bool pause;

    bool allows(DripClock::Clock::time_point now, std::uint32_t current, std::uint32_t id,
                float setting, int candidate = 0) const {
        if (frame == current) return false;
        const float elapsed = std::chrono::duration<float>(now - when).count();
        if (actor != id) return elapsed >= 0.016f;
        const bool longer = pause || candidate * side < 0;
        return elapsed >= std::min(longer ? 0.160f : 0.086f, (longer ? 1.28f : 0.69f) / setting);
    }
};

template <class V>
bool readDripTip(const void* buffer, std::size_t bytes, std::uint32_t strand, std::uint32_t rows,
                 bool reversed, V& tip, V& above, std::size_t& tipRow, std::size_t& aboveRow) {
    if (!buffer || rows < 3 || std::size_t(strand) >= bytes / (8 * sizeof(float)) / rows) return false;
    const auto* data = static_cast<const float*>(buffer);
    std::uint32_t run = 0;
    for (std::uint32_t j = 0; j < rows; ++j) {
        const std::size_t i = std::size_t(strand) * rows + (reversed ? j : rows - 1 - j);
        const float* v = data + i * 8;
        const float x = v[0] - v[4], y = v[1] - v[5], z = v[2] - v[6];
        const float width2 = x * x + y * y + z * z;
        if (!std::isfinite(width2)) return false;
        if (width2 < 1.e-6f) {
            if (run) return false;
            continue;
        }
        const V centre{(v[0] + v[4]) * .5f, (v[1] + v[5]) * .5f, (v[2] + v[6]) * .5f};
        if (!run) { tip = centre; tipRow = i; }
        if (++run == 3) { above = centre; aboveRow = i; return true; }
    }
    return false;
}
}
