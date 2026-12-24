// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>

namespace hs {
struct DripClock {
    using Clock = std::chrono::steady_clock;
    float credit = 0.f;
    float next = 0.f;
    std::uint32_t frame = 0;
    Clock::time_point last{};

    void reset() { credit = next = 0.f; }

    template <class Random>
    bool tick(float dt, float rate, std::uint32_t current, Clock::time_point now, Random&& random) {
        if (!(dt > 0.f && rate > 0.f)) return false;
        if (last != Clock::time_point{} && current == frame) return false;
        const auto delay = [&]() {
            const float u = random();

            return 0.6f + 1.2f * u * u;
        };
        if (next == 0.f) next = delay();

        credit = std::min(next + 0.45f, credit + dt * rate);
        if (credit < next) return false;
        const float minimum = std::min(0.070f, 0.48f / rate);
        if (last != Clock::time_point{} && std::chrono::duration<float>(now - last).count() < minimum)
            return false;
        credit -= next;
        next = delay();
        last = now;
        frame = current;
        return true;
    }
};
}
