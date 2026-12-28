// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "strand_sim.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <vector>

namespace hs {
class BraidDrape {
    static constexpr int rows = 27;
    static constexpr float top = 6.0f;
    using Profile = std::array<float, rows>;
    struct Pick { V3 rest; float arc, radial, blend; };
    struct Slice {
        float depth[6]{};
        void add(float d) {
            if (d <= depth[0]) return;
            int i = 0;
            while (i < 5 && d > depth[i + 1]) { depth[i] = depth[i + 1]; ++i; }
            depth[i] = d;
        }
        float surface() const {
            return depth[0] > 0.0f ? (depth[1] + depth[2] + depth[3] + depth[4]) * 0.25f : 0.0f;
        }
    };
    Slice samples_[rows]{};
    Profile rest_{}, prev_{}, depth_{}, arc_{};
    std::vector<Pick> points_;
    M34 toSkin_;
    bool valid_ = false;
    float weight_ = 0.0f;

    static float ramp(float t) {
        t = std::clamp(t, 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    }
    static float get(const Profile& p, float u) {
        u = std::clamp(u, 0.0f, float(rows - 1));
        const int i = std::min(int(u), rows - 2);
        return p[i] + (p[i + 1] - p[i]) * (u - float(i));
    }
    static void smooth(Profile& p) {
        const auto q = p;
        for (int i = 1; i < rows - 1; ++i)
            p[i] = (q[i-1] + 2.0f * q[i] + q[i+1]) * 0.25f;
    }
    static Profile lengths(const Profile& p) {
        Profile result{};
        for (int i = 1; i < rows; ++i) {
            const float dy = p[i] - p[i-1];
            result[i] = result[i-1] + std::sqrt(1.0f + dy * dy);
        }
        return result;
    }

    static bool inverse(const M34& a, M34& b) {
        float s = 0;
        for (int j = 0; j < 3; ++j) s += a.m[0][j] * a.m[0][j];
        if (!std::isfinite(s) || s < 1.0e-8f) return false;
        for (int i = 0; i < 3; ++i) {
            b.m[i][3] = 0;
            for (int j = 0; j < 3; ++j) {
                b.m[i][j] = a.m[j][i] / s;
                b.m[i][3] -= b.m[i][j] * a.m[j][3];
            }
        }
        return true;
    }
public:
    static std::unique_ptr<BraidDrape> bind(const std::vector<V3>& kept, size_t cap, const M34& toHead) {
        if (cap > kept.size()) return {};
        const size_t n = kept.size() - cap;

        if (n < 100 || n > 1000) return {};
        Profile mean{}, count{};
        float low = top, high = -top;
        for (size_t k = 0; k < n; ++k) {
            const V3 p = toHead.point(kept[k]);
            if (!finite(p) || std::fabs(p.x) > 2.25f || p.y > -3.2f || p.z < -19.8f) return {};
            low = std::min(low, p.z);
            high = std::max(high, p.z);
            const int i = std::clamp(int(top - p.z + 0.5f), 0, rows - 1);
            if (p.z <= top + 0.5f) { mean[i] -= p.y; count[i] += 1.0f; }
        }
        if (low > -10.0f || high < 6.5f || count[0] < 2.0f) return {};
        int last = 0;
        for (int i = 0; i < rows; ++i) {
            if (!count[i]) continue;
            if (i - last > 4) return {};
            mean[i] /= count[i];
            for (int k = last+1; k < i; ++k)
                mean[k] = mean[last] + (mean[i] - mean[last]) * float(k-last) / float(i-last);
            last = i;
        }
        std::fill(mean.begin()+last+1, mean.end(), mean[last]);
        smooth(mean); smooth(mean);
        auto b = std::make_unique<BraidDrape>();
        if (!inverse(toHead, b->toSkin_)) return {};
        b->rest_ = mean;
        const Profile arc = lengths(mean);
        b->points_.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const V3 p = toHead.point(kept[i]);
            const float u = top - p.z;
            b->points_.push_back({p, get(arc, u), -p.y - get(mean, u), ramp(u * 0.65f)});
        }
        return b;
    }
    void reset() { valid_ = false; weight_ = 0.0f; }
    void begin() { for (auto& s : samples_) s = {}; }
    void collect(const M34& head, const M34& shape, const float* pairs, size_t k, size_t q) {
        M34 inv;
        if (!pairs || !inverse(head, inv)) return;
        const M34 m = inv * shape;
        for (size_t r = 0; r < k; ++r) {
            V3 a{};
            bool have = false;
            for (size_t j = 0; j < q; ++j, pairs += 8) {
                const V3 l{pairs[0],pairs[1],pairs[2]}, h{pairs[4],pairs[5],pairs[6]};
                if (dot(h-l,h-l) < 1e-6f) { have = false; continue; }
                const V3 b = m.point((l+h)*0.5f);
                if (have && a.z > b.z + 0.01f && a.z > top - rows && b.z < top &&
                    std::min(a.x,b.x) < 2.0f && std::max(a.x,b.x) > -2.0f && a.y < -3.0f) {
                    const int first = int(std::max(0.0f, top-a.z)) + 1;
                    const int end = int(std::min(float(rows-1), top-b.z));
                    const float iz = 1.0f / (a.z-b.z);
                    for (int i = first; i <= end; ++i) {
                        const float t = (a.z - (top-i)) * iz;
                        const float x = a.x + (b.x-a.x)*t;
                        const float d = -a.y - (b.y-a.y)*t;
                        if (std::fabs(x) < 1.8f && d > 4.0f && d < 38.0f)
                            samples_[i].add(d - 0.14f*x*x);
                    }
                }
                a = b;
                have = true;
            }
        }
    }
    void solve(float dt, float length) {
        if (!std::isfinite(dt) || !std::isfinite(length) || length < 0.001f) { reset(); return; }
        if (valid_ && dt == 0.0f) return;
        Profile target = rest_;
        for (int i = 1; i < rows; ++i) {
            const float depth = samples_[i].surface();
            target[i] = std::max(rest_[i], std::min(depth + 0.93f, rest_[i] + 14.0f));
        }

        for (int i = rows-2; i > 0; --i) target[i] = std::max(target[i], target[i+1]-1.15f);
        for (int i = 1; i < rows; ++i) target[i] = std::clamp(target[i], target[i-1]-0.45f, target[i-1]+1.35f);
        smooth(target); smooth(target);
        const float h = std::clamp(dt, 0.0f, 0.10f);
        for (int i = 0; i < rows; ++i) {
            const float delta = prev_[i] - target[i];
            const float tau = delta > 0.0f ? 0.085f : 0.018f;
            if (valid_ && dt < 0.12f)
                target[i] += std::clamp(delta * tau / (tau+h), -0.3f, 1.8f);
        }
        valid_ = true;
        prev_ = depth_ = target;
        arc_ = lengths(depth_);
        weight_ = ramp(length * 5.0f);
    }
    void write(float* dst, size_t count) const {
        if (!dst || !valid_ || points_.size() > count) return;
        for (const auto& p : points_) {
            const float blend = p.blend * weight_;
            if (blend > 0.0f) {
                int i = 1;
                while (i < rows-1 && arc_[i] < p.arc) ++i;
                const float u = float(i-1) + (p.arc - arc_[i-1]) / (arc_[i]-arc_[i-1]);
                const float slope = 0.5f * (get(depth_,u+1)-get(depth_,u-1));
                const float y = p.radial / std::sqrt(1.0f+slope*slope);
                const V3 v = toSkin_.point({p.rest.x, -get(depth_,u)-y, top-u+y*slope});
                dst[0] += (v.x-dst[0])*blend;
                dst[1] += (v.y-dst[1])*blend;
                dst[2] += (v.z-dst[2])*blend;
            }
            dst += 4;
        }
    }
};
}
