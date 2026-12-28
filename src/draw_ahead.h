// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <execution>
#include <immintrin.h>
#include <vector>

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

constexpr float kLateHold = 4.0f;
constexpr float kLateIn = 0.15f, kLateOut = 0.6f;
constexpr float kPastShare = 0.6f;
constexpr float kPastMax = 1.0f;
constexpr float kPoseJump = 12.0f;
constexpr double kPoseGap = 0.3;

struct PoseClock {
    double now = 0.0, prev = 0.0, prev2 = 0.0;
    float delay = 0.0f, quiet = 1e6f;
    void tick(float dt, bool late, bool on) {
        if (!std::isfinite(dt) || dt < 0.0f) dt = 0.0f;
        prev2 = prev;
        prev = now;
        now += double(dt);
        quiet = late ? 0.0f : std::min(quiet + dt, 1e6f);
        delay = on && quiet < kLateHold ? std::min(delay + dt / kLateIn, 1.0f) : std::max(delay - dt / kLateOut, 0.0f);
    }
    double want() const { return delay >= 1.0f ? prev2 : prev - double(delay) * (prev - prev2); }
};

inline float poseShare(double want, double now, double was) {
    const double gap = now - was, to = want - now;
    if (!(gap > 1e-4) || !(gap < kPoseGap) || std::fabs(to) < 1e-6) return 0.0f;
    if (to < 0.0) return float(std::max(to / gap, -1.0));
    return to < kPoseGap ? std::min(kPastShare * float(to / gap), kPastMax) : 0.0f;
}

inline void drawBetween(float* dst, const float* now, const float* was, std::size_t per, std::size_t first, std::size_t last, float k, float most) {
    const __m128 xyz = _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1)), sign = _mm_set1_ps(-0.0f);
    const __m128 kk = _mm_and_ps(xyz, _mm_set1_ps(k)), lim = _mm_set1_ps(most);
    for (std::size_t s = first; s < last; ++s) {
        const float *n = now + s * per * 4, *p = was + s * per * 4;
        float* d = dst + s * per * 4;
        __m128 in = _mm_castsi128_ps(_mm_set1_epi32(-1));
        for (std::size_t v = 0; v < per; ++v) {
            const __m128 a = _mm_loadu_ps(n + v * 4), w = _mm_and_ps(_mm_sub_ps(a, _mm_loadu_ps(p + v * 4)), xyz);
            in = _mm_and_ps(in, _mm_cmple_ps(_mm_andnot_ps(sign, w), lim));
            const __m128 to = _mm_add_ps(a, _mm_mul_ps(w, kk));
            _mm_storeu_ps(d + v * 4, _mm_or_ps(_mm_and_ps(xyz, to), _mm_andnot_ps(xyz, a)));
        }
        if ((_mm_movemask_ps(in) & 7) != 7) std::memcpy(d, n, per * 16);
    }
}
inline void drawBetween(float* dst, const float* now, const float* was, std::size_t strands, std::size_t per, float k, double gap, bool parallel) {
    const float most = kPoseJump * std::max(1.0f, float(gap * 50.0));
    constexpr std::size_t kLump = 128;
    if (!parallel || strands < 4 * kLump) return drawBetween(dst, now, was, per, 0, strands, k, most);
    static thread_local std::vector<std::size_t> lumps;
    lumps.resize((strands + kLump - 1) / kLump);
    for (std::size_t i = 0; i < lumps.size(); ++i) lumps[i] = i * kLump;
    std::for_each(std::execution::par, lumps.begin(), lumps.end(),
                  [=](std::size_t f) { drawBetween(dst, now, was, per, f, std::min(f + kLump, strands), k, most); });
}

struct PoseTrack {
    std::vector<float> now, was;
    double tNow = 0.0, tWas = 0.0;
    void clear() { now.clear(); was.clear(); }

    void take(std::vector<float>& src, double t, bool cut, bool swap) {
        const bool same = now.size() == src.size() && !now.empty();
        if (!same) was.clear();
        else if (cut) was.clear();
        else if (std::fabs(t - tNow) > 1e-6) { was.swap(now); tWas = tNow; }
        tNow = t;
        if (swap && same) {
            now.swap(src);
            if (src.size() != now.size()) src = now;
        } else {
            now.assign(src.begin(), src.end());
        }
    }
    float share(double want) const { return was.size() == now.size() && !now.empty() ? poseShare(want, tNow, tWas) : 0.0f; }
    void place(float* dst, double want, std::size_t per, bool parallel) const {
        const float k = share(want);
        if (k == 0.0f) std::memcpy(dst, now.data(), now.size() * 4);
        else drawBetween(dst, now.data(), was.data(), now.size() / 4 / per, per, k, tNow - tWas, parallel);
    }
};

}
