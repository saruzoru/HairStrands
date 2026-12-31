// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "fine_ribbons.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <emmintrin.h>
#include <execution>

namespace hs {
namespace {
constexpr float kDeg = 57.29578f;
__m128 all(float a) { return _mm_set1_ps(a); }
__m128 mad(__m128 a, __m128 b, __m128 c) { return _mm_add_ps(_mm_mul_ps(a, b), c); }
template <int I>
__m128 lane(__m128 a) { return _mm_shuffle_ps(a, a, _MM_SHUFFLE(I, I, I, I)); }
float dot3(__m128 a, __m128 b) {
    const __m128 m = _mm_mul_ps(a, b);
    return _mm_cvtss_f32(_mm_add_ss(_mm_add_ss(m, lane<1>(m)), lane<2>(m)));
}
template <class F>
void spread(bool parallel, std::vector<uint32_t>& of, F&& f) {
    if (parallel) std::for_each(std::execution::par, of.begin(), of.end(), f);
    else std::for_each(of.begin(), of.end(), f);
}
}

bool FineRibbons::init(uint32_t ribbons, uint32_t points) {
    if (!ribbons || points < 4 || points > 64) return false;
    points_ = points;
    rib_.assign(ribbons, {});
    const size_t nv = size_t(ribbons) * points * 2;
    out_.assign(nv * 4, 0.0f);
    uv_.assign(nv * 2, 0.0f);
    nbt_.assign(nv * 8, 128);
    col_.assign(nv, 0xFFFFFFFFu);
    dirty_.assign(ribbons, 0);
    turns_.assign(size_t(ribbons) * 65, 0.0f);
    reset();
    return true;
}

void FineRibbons::reset() {
    for (size_t k = 0; k < rib_.size(); ++k) {
        if (rib_[k].strand >= 0) clear(k);
        rib_[k] = {};
    }
    std::fill(of_.begin(), of_.end(), -1);
    std::fill(turn_.begin(), turn_.end(), 0.0f);
    tick_ = 0;
    used_ = shown_ = 0;
    asks_.clear();
}

void FineRibbons::split(Rib& r, const float* turns) const {
    const int n = int(r.to), m = int(points_) - 1;
    float need[64];
    for (int i = 0; i < n; ++i) {
        r.sub[i] = 1;
        need[i] = 0.08f + turns[i] + turns[i + 1];
    }
    for (int left = m - n; left > 0; --left) {
        int best = 0;
        for (int i = 1; i < n; ++i)
            if (need[i] * float(r.sub[best]) > need[best] * float(r.sub[i])) best = i;
        ++r.sub[best];
    }
    r.since = 0.0f;
}

float FineRibbons::left(const Rib& r, const float* turns) {
    float most = 0.0f;
    for (int i = 0; i < int(r.to); ++i) most = std::max(most, (turns[i] + turns[i + 1]) / float(r.sub[i]));
    return most;
}

bool FineRibbons::measure(const FineIn& in, size_t s, size_t rim, size_t& to, float* turns, float& most, bool whole) const {
    const size_t P = in.points;
    const float* d = in.dyn + s * P * 8;
    V3 c[64];
    if (in.split && (*in.split)[s] && in.centre) std::copy_n(in.centre->begin() + std::ptrdiff_t(s * P), P, c);
    else for (size_t j = 0; j < P; ++j) c[j] = {(d[j * 8] + d[j * 8 + 4]) * 0.5f, (d[j * 8 + 1] + d[j * 8 + 5]) * 0.5f, (d[j * 8 + 2] + d[j * 8 + 6]) * 0.5f};
    if (whole) std::fill(turns, turns + P + 1, 0.0f);
    static const float straight = std::cos(kEnter / kDeg) + 1e-4f;
    most = 0.0f;
    to = 0;
    V3 x{};
    float xx = 0.0f;
    while (to + 1 < P) {
        const V3 y = c[to + 1] - c[to];
        const float yy = dot(y, y);
        if (!(yy > 1e-5f)) break;
        if (to > 0) {
            const float cs = dot(x, y) / std::sqrt(xx * yy);
            if (cs < (whole ? 0.9998f : straight)) {
                const float a = std::acos(std::max(cs, -1.0f));
                constexpr float kSeen[4] = {1.0f, 1.0f, 0.8f, 0.6f};
                const float seen = a * (to >= rim ? 1.0f : rim - to < 4 ? kSeen[rim - to] : 0.3f);
                if (whole) turns[to] = seen;
                most = std::max(most, seen);
            }
        }
        x = y;
        xx = yy;
        ++to;
    }
    return to >= 2 && to < points_;
}

void FineRibbons::update(const FineIn& in, uint32_t most) {
    const size_t S = in.strands, P = in.points;
    shown_ = 0;
    if (rib_.empty() || !in.dyn || !in.bytes || !in.uv || !in.skin || !in.mats || in.mats->empty() || P < 3 || P > 64 || in.skin->size() != S * P) {
        reset();
        return;
    }
    if (of_.size() != S || pointsIn_ != P) {
        reset();
        of_.assign(S, -1);
        turn_.assign(S, 0.0f);
        pointsIn_ = uint32_t(P);
    }
    most = std::min<uint32_t>(most, uint32_t(rib_.size()));
    const bool on = in.on && in.from && in.from->size() == S && most > 0;
    const float dt = std::clamp(in.dt, 0.0f, 0.1f), dtQ = dt * float(kQuarter);
    if (on != on_) {
        on_ = on;
        tick_ = 0;
        std::fill(turn_.begin(), turn_.end(), 0.0f);
    }

    const size_t turnNow = tick_++ % kQuarter;
    const bool give = on && turnNow == kQuarter - 1;
    wait_.clear();
    float turns[65];
    const float enter = kEnter / kDeg, leave = kLeave / kDeg;
    if (on || used_) {
        auto skip = [&](size_t s) { return of_[s] < 0 && (!on || (in.reversed && s < in.reversed->size() && (*in.reversed)[s])); };
        constexpr size_t kRun = 64;
        look_.resize(S / kQuarter + 1);
        runs_.clear();
        for (size_t s = turnNow; s < S; s += kQuarter * kRun) runs_.push_back(uint32_t(s));
        spread(in.parallel, runs_, [&](uint32_t s0) {
            for (size_t s = s0, e = std::min(S, s0 + kQuarter * kRun); s < e; s += kQuarter) {
                if (skip(s)) continue;
                size_t n;
                Look& l = look_[s / kQuarter];
                l.can = measure(in, s, in.from && s < in.from->size() ? (*in.from)[s] : 0, n, of_[s] < 0 ? nullptr : &turns_[size_t(of_[s]) * 65], l.turn, of_[s] >= 0);
                l.to = uint8_t(n);
            }
        });
        for (size_t s = turnNow; s < S; s += kQuarter) {
            if (skip(s)) continue;
            const int32_t k = of_[s];
            const Look& l = look_[s / kQuarter];
            const size_t to = l.to;
            const float turn = l.turn;
            const bool can = l.can != 0;
            const float* turns = k < 0 ? nullptr : &turns_[size_t(k) * 65];
            if (k < 0) {
                turn_[s] = can ? turn : 0.0f;
                continue;
            }
            Rib& r = rib_[k];
            r.turn = turn;
            if (!can) {
                clear(size_t(k));
                of_[s] = -1;
                turn_[s] = 0.0f;
                r = {};
                --used_;
                continue;
            }
            r.calm = turn < leave ? r.calm + dtQ : 0.0f;
            r.since += dtQ;
            if (r.calm > kHold || !on) r.leaving = true;
            else if (r.leaving && turn > enter && used_ < most) r.leaving = false;
            if (r.to != to) {
                r.to = uint8_t(to);
                split(r, turns);
                dirty_[k] = 2;
            } else if (r.since > kSplit) {
                const float now = left(r, turns);
                r.since = 0.0f;
                if (now > kSplitAt / kDeg) {
                    Rib n = r;
                    split(n, turns);
                    if (left(n, turns) < 0.8f * now) { r = n; dirty_[k] = 2; }
                }
            }
        }
    }
    if (used_ > most) {
        uint32_t n = used_ - most;
        for (Rib& r : rib_)
            if (n && r.strand >= 0) { r.leaving = true; --n; }
    }
    if (give || !on) asks_.clear();
    if (give)
        for (size_t s = 0; s < S; ++s)
            if (of_[s] < 0 && turn_[s] > enter) wait_.push_back({turn_[s], uint32_t(s)});
    if (!wait_.empty()) {
        const size_t room = most > used_ ? most - used_ : 0;
        const size_t look = std::min(wait_.size(), room + 16);
        std::partial_sort(wait_.begin(), wait_.begin() + look, wait_.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        size_t next = 0;
        for (size_t k = 0; k < rib_.size() && next < std::min(room, look); ++k) {
            Rib& r = rib_[k];
            if (r.strand >= 0) continue;
            const uint32_t s = wait_[next++].second;
            if (in.split && (*in.split)[s]) {
                asks_.push_back(s);
                --k;
                continue;
            }
            r = {};
            r.strand = int32_t(s);
            of_[s] = int32_t(k);
            ++used_;
            r.turn = wait_[next - 1].first;
            size_t to;
            float turn;
            if (!measure(in, s, (*in.from)[s], to, turns, turn)) {
                r = {};
                of_[s] = -1;
                turn_[s] = 0.0f;
                --used_;
                continue;
            }
            r.to = uint8_t(to);
            split(r, turns);
            dirty_[k] = 2;
        }

        for (size_t i = next; i < look; ++i) {
            Rib* calm = nullptr;
            for (Rib& r : rib_)
                if (r.strand >= 0 && !r.leaving && (!calm || r.turn < calm->turn)) calm = &r;
            if (!calm || wait_[i].first < calm->turn * kSwap) break;
            calm->leaving = true;
        }
    }
    const float step = dt / kEase;
    bool fresh = false;
    work_.clear();
    for (size_t k = 0; k < rib_.size(); ++k) {
        Rib& r = rib_[k];
        if (r.strand < 0) continue;
        if (r.age < kWait) {
            ++r.age;
            if (r.leaving) r.age = 0;
        } else {
            r.w = std::clamp(r.w + (r.leaving ? -step : step), 0.0f, 1.0f);
        }
        if (r.leaving && r.w <= 0.0f) {
            clear(k);
            of_[r.strand] = -1;
            turn_[r.strand] = 0.0f;
            r = {};
            --used_;
            continue;
        }
        shown_ += r.age >= kWait ? 1u : 0u;
        work_.push_back(uint32_t(k));
    }
    if (work_.empty()) return;

    M3 back;
    if (!invertLinear(in.bone, back)) return;
    const V3 origin{in.bone.m[0][3], in.bone.m[1][3], in.bone.m[2][3]};
    rel_.resize(in.mats->size());
    for (size_t q = 0; q < rel_.size(); ++q) {
        const auto& m = (*in.mats)[q].m;
        for (int z = 0; z < 4; ++z) {
            const V3 a{m[0][z], m[1][z], m[2][z]}, x = back.mul(z == 3 ? a - origin : a);
            rel_[q].col[z] = _mm_setr_ps(x.x, x.y, x.z, 0.0f);
        }
    }
    for (const uint32_t k : work_) fresh |= dirty_[k] >= 2;
    if (fresh) ++version_;
    spread(in.parallel, work_, [&](uint32_t k) {
        build(in, k);
        if (in.each) in.each(in.user, k);
    });
}

void FineRibbons::clear(size_t k) {
    const size_t v0 = k * points_ * 2;
    for (size_t v = 0; v < size_t(points_) * 2; v += 2) std::memcpy(&out_[(v0 + v + 1) * 4], &out_[(v0 + v) * 4], 12);
}

void FineRibbons::build(const FineIn& in, uint32_t k) {
    const Rib& r = rib_[k];
    const size_t P = in.points, b = size_t(r.strand) * P, M = points_, n1 = r.to;
    const size_t rim = in.from && size_t(r.strand) < in.from->size() ? (*in.from)[size_t(r.strand)] : 0;

    __m128 c[64], h[64], dir[64];
    __m128 F0[128], F1[128];
    float Bx[128], L[64];
    const bool newUv = dirty_[k] >= 2, frames = newUv || bytesNow(k, in.turn, in.turns);
    const __m128 half = all(0.5f), one = all(1.0f), k0 = all(127.5f), kd = all(1.0f / 127.5f);
    const __m128 last = _mm_castsi128_ps(_mm_setr_epi32(0, 0, 0, -1));
    const __m128i zero = _mm_setzero_si128();
    for (size_t j = 0; j <= n1; ++j) {
        const PointSkin& sk = (*in.skin)[b + j];
        Rel m = rel_[0];
        if (sk.w[0] == 1.0f && sk.bone[0] < rel_.size()) m = rel_[sk.bone[0]];
        else {
            Rel t{};
            float sum = 0.0f;
            for (int q = 0; q < 4; ++q)
                if (sk.w[q] > 0.0f && sk.bone[q] < rel_.size()) {
                    const __m128 w = all(sk.w[q]);
                    for (int z = 0; z < 4; ++z) t.col[z] = mad(rel_[sk.bone[q]].col[z], w, t.col[z]);
                    sum += sk.w[q];
                }
            if (sum >= 1e-4f) m = t;
        }
        const size_t v = (b + j) * 2;
        __m128 e[2];
        for (size_t q = 0; q < 2; ++q) {
            const __m128 p = _mm_loadu_ps(in.dyn + (v + q) * 4);
            e[q] = mad(m.col[0], lane<0>(p), mad(m.col[1], lane<1>(p), mad(m.col[2], lane<2>(p), m.col[3])));
            if (!frames) {
                const uint8_t* by = in.bytes + (v + q) * in.stride;
                const __m128 y = _mm_sub_ps(_mm_mul_ps(all(float(by[3])), kd), one), z = _mm_sub_ps(_mm_mul_ps(all(float(by[7])), kd), one);
                const __m128 s = mad(m.col[0], lane<3>(p), mad(m.col[1], y, _mm_mul_ps(m.col[2], z)));
                const __m128 x2 = _mm_mul_ps(s, s);
                const __m128 l = _mm_sqrt_ss(_mm_max_ss(_mm_add_ss(x2, _mm_add_ss(lane<1>(x2), lane<2>(x2))), _mm_set_ss(1e-12f)));
                Bx[j * 2 + q] = _mm_cvtss_f32(_mm_div_ss(s, l));
                continue;
            }
            const __m128i d = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(in.bytes + (v + q) * in.stride)), zero);
            const __m128 f0 = _mm_sub_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi16(d, zero)), kd), one);
            const __m128 f1 = _mm_sub_ps(_mm_mul_ps(_mm_cvtepi32_ps(_mm_unpackhi_epi16(d, zero)), kd), one);
            __m128 n = mad(m.col[0], lane<0>(f0), mad(m.col[1], lane<1>(f0), _mm_mul_ps(m.col[2], lane<2>(f0))));
            __m128 g = mad(m.col[0], lane<0>(f1), mad(m.col[1], lane<1>(f1), _mm_mul_ps(m.col[2], lane<2>(f1))));
            __m128 s = mad(m.col[0], lane<3>(p), mad(m.col[1], lane<3>(f0), _mm_mul_ps(m.col[2], lane<3>(f1))));
            __m128 z = _mm_setzero_ps();
            _MM_TRANSPOSE4_PS(n, g, s, z);
            const __m128 l = _mm_sqrt_ps(_mm_max_ps(mad(n, n, mad(g, g, _mm_mul_ps(s, s))), all(1e-12f)));
            n = _mm_div_ps(n, l); g = _mm_div_ps(g, l); s = _mm_div_ps(s, l); z = _mm_setzero_ps();
            _MM_TRANSPOSE4_PS(n, g, s, z);
            F0[j * 2 + q] = _mm_or_ps(n, _mm_and_ps(last, lane<1>(s)));
            F1[j * 2 + q] = _mm_or_ps(g, _mm_and_ps(last, lane<2>(s)));
            Bx[j * 2 + q] = _mm_cvtss_f32(s);
        }
        c[j] = _mm_mul_ps(_mm_add_ps(e[0], e[1]), half);
        h[j] = _mm_mul_ps(_mm_sub_ps(e[1], e[0]), half);
    }

    for (size_t j = 0; j < n1; ++j) {
        const __m128 y = _mm_sub_ps(c[j + 1], c[j]);
        L[j] = std::max(std::sqrt(dot3(y, y)), 1e-4f);
    }
    dir[0] = _mm_mul_ps(_mm_sub_ps(c[1], c[0]), all(1.0f / L[0]));
    dir[n1] = _mm_mul_ps(_mm_sub_ps(c[n1], c[n1 - 1]), all(1.0f / L[n1 - 1]));
    for (size_t j = 1; j < n1; ++j) {
        const float f = 1.0f / (L[j - 1] + L[j]);
        dir[j] = mad(_mm_sub_ps(c[j], c[j - 1]), all(L[j] / L[j - 1] * f), _mm_mul_ps(_mm_sub_ps(c[j + 1], c[j]), all(L[j - 1] / L[j] * f)));
    }
    const float w = r.w * r.w * (3.0f - 2.0f * r.w);
    const bool seen = r.age >= kWait;
    float* o = &out_[size_t(k) * M * 8];
    uint8_t* bytes = &nbt_[size_t(k) * M * 16];
    size_t i = 0;
    __m128i diff = zero;
    auto put = [&](size_t j, float t) {
        const __m128 y = _mm_sub_ps(c[j + 1], c[j]), tt = all(t);
        __m128 p = mad(y, tt, c[j]);

        if (j >= rim && w > 0.0f && t > 0.0f && t < 1.0f) {
            const float t2 = t * t, t3 = t2 * t;
            p = mad(y, all(w * (3.0f * t2 - 2.0f * t3 - t)), mad(dir[j], all(w * L[j] * (t3 - 2.0f * t2 + t)), mad(dir[j + 1], all(w * L[j] * (t3 - t2)), p)));
        }
        const __m128 side = seen ? mad(_mm_sub_ps(h[j + 1], h[j]), tt, h[j]) : _mm_setzero_ps();
        _mm_storeu_ps(o + i * 8, _mm_sub_ps(p, side));
        _mm_storeu_ps(o + i * 8 + 4, _mm_add_ps(p, side));
        __m128i half2[2];
        for (size_t q = 0; q < 2; ++q) {
            const size_t i0 = j * 2 + q, i1 = i0 + 2;
            o[i * 8 + q * 4 + 3] = Bx[i0] + (Bx[i1] - Bx[i0]) * t;
            if (!frames) continue;
            const __m128 a0 = mad(_mm_sub_ps(F0[i1], F0[i0]), tt, F0[i0]), a1 = mad(_mm_sub_ps(F1[i1], F1[i0]), tt, F1[i0]);
            half2[q] = _mm_packs_epi32(_mm_cvtps_epi32(_mm_mul_ps(_mm_add_ps(a0, one), k0)), _mm_cvtps_epi32(_mm_mul_ps(_mm_add_ps(a1, one), k0)));
        }
        if (!frames) { ++i; return; }
        const __m128i is = _mm_packus_epi16(half2[0], half2[1]);
        __m128i* at = reinterpret_cast<__m128i*>(bytes + i * 16);
        diff = _mm_or_si128(diff, _mm_xor_si128(is, _mm_loadu_si128(at)));
        _mm_storeu_si128(at, is);
        if (newUv)
            for (size_t q = 0; q < 2; ++q) {
                const size_t v = (size_t(k) * M + i) * 2 + q, a = (b + j) * 2 + q;
                uv_[v * 2] = in.uv[a * 2] + (in.uv[a * 2 + 4] - in.uv[a * 2]) * t;
                uv_[v * 2 + 1] = in.uv[a * 2 + 1] + (in.uv[a * 2 + 5] - in.uv[a * 2 + 1]) * t;
                uint32_t cc = 0xFFFFFFFFu;
                if (in.col) {
                    const uint32_t x0 = in.col[a], x1 = in.col[a + 2];
                    cc = 0;
                    for (int z = 0; z < 32; z += 8) {
                        const float f0 = float((x0 >> z) & 255), f1 = float((x1 >> z) & 255);
                        cc |= uint32_t(f0 + (f1 - f0) * t + 0.5f) << z;
                    }
                }
                col_[v] = cc;
            }
        ++i;
    };
    for (size_t j = 0; j < n1; ++j) {
        const int n = r.sub[j];
        const float f = 1.0f / float(n);
        for (int q = 0; q < n && i + 1 < M; ++q) put(j, float(q) * f);
    }
    while (i < M) put(n1 - 1, 1.0f);
    if (_mm_movemask_epi8(_mm_cmpeq_epi8(diff, zero)) != 0xFFFF) dirty_[k] = std::max<uint8_t>(dirty_[k], 1);
}

void FineRibbons::collapse(float* dyn) const {
    for (uint32_t k = 0; k < rib_.size(); ++k) collapse(k, dyn);
}
void FineRibbons::collapse(uint32_t k, float* dyn) const {
    if (!drawn(k)) return;
    float* d = dyn + size_t(rib_[k].strand) * pointsIn_ * 8;

    for (size_t j = 0; j < pointsIn_; ++j, d += 8)
        for (int z = 0; z < 3; ++z) d[z] = d[z + 4] = (d[z] + d[z + 4]) * 0.5f;
}

}
