// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "strand_sim.h"
#include <chrono>
#include <cstring>

namespace hs {
struct TangentCadence {
    using Clock = std::chrono::steady_clock;
    std::vector<float> held;
    std::vector<uint32_t> seen;
    std::vector<uint8_t> packed;
    M34 previous{};
    V3 lastRay{};
    Clock::time_point when{};
    uint32_t interval = 1, serial = 0, first = 0, after = 0, resets = 0;
    uint64_t work = 0, visits = 0, poses = 0, forced = 0;
    bool full = true, own = false, hasRay = false, switched = false;

    void prepare(int requested, size_t strands, size_t points, const M34* pose, const V3* camera, bool cut, bool ownSide) {
        const auto n = uint32_t(std::clamp(requested, 1, 4));
        switched = n != interval;
        interval = n;
        const bool sideChanged = own != ownSide;
        own = ownSide;
        if (n == 1 || !strands || !points || points > 64) {
            interval = 1;
            full = true;
            return;
        }
        const auto now = Clock::now();
        full = cut || switched || sideChanged || !pose || now - when > std::chrono::milliseconds(100)
               || seen.size() != strands || held.size() != strands * points * 2;
        when = now;
        if (pose) {
            float turn = 0;
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
                float delta = pose->m[i][j] - previous.m[i][j];
                turn += delta * delta;
            }

            if (!(turn < 0.0097f)) full = true;
            previous = *pose;
            V3 ray{};
            if (camera) ray = *camera - pose->point({0, 0, 70});
            const float d = len(ray);
            const bool valid = camera && d > 0.01f && d < 1e6f;
            if (valid) {
                ray *= 1.0f / d;
                if (!hasRay || dot(lastRay, ray) < 0.99756f) full = true;
                lastRay = ray;
            } else if (camera || hasRay) full = true;
            hasRay = valid;
        }
        held.resize(strands * points * 2);
        seen.resize(strands);
        packed.assign(strands, 0);
        if (++serial == 0) { serial = 1; full = true; }
        const size_t k = serial % n;
        first = uint32_t(strands * k / n);
        after = uint32_t(strands * (k + 1) / n);
    }

    void checkReset(uint32_t value) {
        if (value != resets) full = true;
        resets = value;
    }
    bool due(size_t s) const {
        return full || s >= seen.size() || seen[s] + 1 != serial || (s >= first && s < after);
    }

    bool start(size_t s, size_t p, float* dyn, bool& fresh) {
        fresh = true;
        if (s >= seen.size() || held.size() != seen.size() * p * 2) return true;
        const bool update = due(s);
        fresh = full || seen[s] + 1 != serial;
        seen[s] = serial;
        if (update) { packed[s] = 1; return true; }
        const size_t end = (s + 1) * p * 2;
        for (size_t v = s * p * 2; v < end; ++v) dyn[4*v+3] = held[v];
        return false;
    }
    void remember(size_t s, size_t p, const float* dyn) {
        if (s >= seen.size() || held.size() != seen.size() * p * 2) return;
        const size_t end = (s + 1) * p * 2;
        for (size_t v = s * p * 2; v < end; ++v) held[v] = dyn[4*v+3];
    }

    uint32_t bands() const { return interval == 1 && !switched ? 3u : 1u; }
    void submitted() {
        if (interval == 1) return;
        ++poses;
        forced += full ? 1 : 0;
        for (size_t i = 0; i < seen.size(); ++i) {
            visits += seen[i] == serial;
            work += packed[i];
        }
    }
    void resetStats() { work = visits = poses = forced = 0; }
};
}
