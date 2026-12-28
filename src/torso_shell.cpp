// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "torso_shell.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <emmintrin.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_map>

namespace hs {
namespace {
constexpr float kPi = 3.14159274f;

inline V3 cross(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 lin(const M34& m, const V3& v) {
    return {m.m[0][0] * v.x + m.m[0][1] * v.y + m.m[0][2] * v.z, m.m[1][0] * v.x + m.m[1][1] * v.y + m.m[1][2] * v.z,
            m.m[2][0] * v.x + m.m[2][1] * v.y + m.m[2][2] * v.z};
}
inline V3 vmin(const V3& a, const V3& b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline V3 vmax(const V3& a, const V3& b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
inline bool finiteM(const M34& m) {
    for (const auto& row : m.m) for (float v : row) if (!std::isfinite(v)) return false;
    return true;
}
inline float axisOf(const V3& v, int a) { return a == 0 ? v.x : (a == 1 ? v.y : v.z); }

std::atomic<uint32_t> g_nextId{1};

inline bool hitTri(const V3& o, const V3& d, const TorsoTri& tr, float& t) {
    const V3 e1 = tr.b - tr.a, e2 = tr.c - tr.a;
    const V3 p = cross(d, e2);
    const float det = dot(e1, p);
    if (std::fabs(det) < 1e-12f) return false;
    const float inv = 1.0f / det;
    const V3 s = o - tr.a;
    const float u = dot(s, p) * inv;
    if (u < -1e-4f || u > 1.0001f) return false;
    const V3 q = cross(s, e1);
    const float v = dot(d, q) * inv;
    if (v < -1e-4f || u + v > 1.0001f) return false;
    t = dot(e2, q) * inv;
    return std::isfinite(t);
}

}

void TorsoBvh::build(std::vector<TorsoTri> tris) {
    tris_ = std::move(tris);
    nodes_.clear();
    if (tris_.empty()) return;
    std::vector<V3> cent(tris_.size());
    for (size_t i = 0; i < tris_.size(); ++i) cent[i] = (tris_[i].a + tris_[i].b + tris_[i].c) * (1.0f / 3.0f);
    nodes_.reserve(tris_.size() / 2 + 16);
    buildNode(cent, 0, uint32_t(tris_.size()), 0);
}

uint32_t TorsoBvh::buildNode(std::vector<V3>& cent, uint32_t first, uint32_t count, int depth) {
    const uint32_t idx = uint32_t(nodes_.size());
    nodes_.emplace_back();
    V3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f}, clo = lo, chi = hi;
    for (uint32_t i = first; i < first + count; ++i) {
        const TorsoTri& t = tris_[i];
        lo = vmin(lo, vmin(t.a, vmin(t.b, t.c)));
        hi = vmax(hi, vmax(t.a, vmax(t.b, t.c)));
        clo = vmin(clo, cent[i]);
        chi = vmax(chi, cent[i]);
    }
    Node n;
    n.lo = lo - V3{1e-3f, 1e-3f, 1e-3f};
    n.hi = hi + V3{1e-3f, 1e-3f, 1e-3f};
    const V3 ext = chi - clo;
    const int axis = ext.x >= ext.y ? (ext.x >= ext.z ? 0 : 2) : (ext.y >= ext.z ? 1 : 2);
    if (count <= 4 || depth > 48 || !(axisOf(ext, axis) > 1e-6f)) {
        n.first = first;
        n.count = count;
        nodes_[idx] = n;
        return idx;
    }

    std::vector<uint32_t> ord(count);
    std::iota(ord.begin(), ord.end(), first);
    const uint32_t half = count / 2;
    std::nth_element(ord.begin(), ord.begin() + half, ord.end(),
                     [&](uint32_t a, uint32_t b) { return axisOf(cent[a], axis) < axisOf(cent[b], axis); });
    std::vector<TorsoTri> tt(count);
    std::vector<V3> cc(count);
    for (uint32_t i = 0; i < count; ++i) { tt[i] = tris_[ord[i]]; cc[i] = cent[ord[i]]; }
    std::copy(tt.begin(), tt.end(), tris_.begin() + first);
    std::copy(cc.begin(), cc.end(), cent.begin() + first);
    const uint32_t l = buildNode(cent, first, half, depth + 1);
    const uint32_t r = buildNode(cent, first + half, count - half, depth + 1);
    n.left = l;
    n.right = r;
    nodes_[idx] = n;
    return idx;
}

void TorsoBvh::farthestRow(const V3& o, const float* cs, const float* sn, int rays, int sub,
                           float tMin, float tMax, float* row) const {
    if (nodes_.empty()) return;
    struct Entry { uint32_t node, mask; };
    Entry stack[128];
    const __m128 one = _mm_set1_ps(1.0f), limit = _mm_set1_ps(tMax);
    for (int r = 0; r < rays;) {
        bool packet = r + 4 <= rays;
        for (int i = r; packet && i < r + 4; ++i)
            packet = std::fabs(cs[i]) >= 1e-9f && std::fabs(sn[i]) >= 1e-9f;
        if (!packet) {
            float t;
            if (farthest(o, {cs[r], sn[r], 0.0f}, tMin, tMax, t)) row[r / sub] = std::max(row[r / sub], t);
            ++r;
            continue;
        }
        const __m128 ix = _mm_div_ps(one, _mm_loadu_ps(cs + r));
        const __m128 iy = _mm_div_ps(one, _mm_loadu_ps(sn + r));
        alignas(16) float best[4] = {tMin, tMin, tMin, tMin};
        int sp = 0;
        stack[sp++] = {0, 15};
        while (sp > 0) {
            const Entry entry = stack[--sp];
            const Node& n = nodes_[entry.node];
            if (o.z < n.lo.z || o.z > n.hi.z) continue;
            const __m128 ax = _mm_mul_ps(_mm_set1_ps(n.lo.x - o.x), ix);
            const __m128 bx = _mm_mul_ps(_mm_set1_ps(n.hi.x - o.x), ix);
            const __m128 ay = _mm_mul_ps(_mm_set1_ps(n.lo.y - o.y), iy);
            const __m128 by = _mm_mul_ps(_mm_set1_ps(n.hi.y - o.y), iy);
            const __m128 lo = _mm_max_ps(_mm_load_ps(best), _mm_max_ps(_mm_min_ps(ax, bx), _mm_min_ps(ay, by)));
            const __m128 hi = _mm_min_ps(limit, _mm_min_ps(_mm_max_ps(ax, bx), _mm_max_ps(ay, by)));
            const uint32_t mask = entry.mask & uint32_t(_mm_movemask_ps(_mm_cmple_ps(lo, hi)));
            if (!mask) continue;
            if (n.count) {
                for (uint32_t bits = mask; bits; bits &= bits - 1) {
                    const int lane = std::countr_zero(bits);
                    const V3 dir{cs[r + lane], sn[r + lane], 0.0f};
                    float b = best[lane];
                    for (uint32_t i = n.first; i < n.first + n.count; ++i) {
                        float t;
                        if (hitTri(o, dir, tris_[i], t) && t > b && t <= tMax) b = t;
                    }
                    best[lane] = b;
                }
            } else if (sp + 2 <= 128) {
                stack[sp++] = {n.left, mask};
                stack[sp++] = {n.right, mask};
            }
        }
        for (int k = 0; k < 4; ++k) {
            if (best[k] > tMin) row[(r + k) / sub] = std::max(row[(r + k) / sub], best[k]);
        }
        r += 4;
    }
}

bool TorsoBvh::cast(const V3& o, const V3& d, float tMin, float tMax, bool wantFar, float& t) const {
    if (nodes_.empty()) return false;
    float best = wantFar ? tMin : tMax;
    bool hit = false;
    uint32_t stack[128];
    int sp = 0;
    stack[sp++] = 0;
    const float od[3] = {o.x, o.y, o.z}, dd[3] = {d.x, d.y, d.z};
    float inv[3];
    bool flat[3];
    for (int a = 0; a < 3; ++a) {
        flat[a] = std::fabs(dd[a]) < 1e-9f;
        inv[a] = flat[a] ? 0.0f : 1.0f / dd[a];
    }
    while (sp > 0) {
        const Node& n = nodes_[stack[--sp]];
        const float lo[3] = {n.lo.x, n.lo.y, n.lo.z}, hi[3] = {n.hi.x, n.hi.y, n.hi.z};
        float t0 = wantFar ? best : tMin, t1 = wantFar ? tMax : best;
        bool miss = false;
        for (int a = 0; a < 3 && !miss; ++a) {
            if (flat[a]) {
                miss = od[a] < lo[a] || od[a] > hi[a];
            } else {
                float ta = (lo[a] - od[a]) * inv[a], tb = (hi[a] - od[a]) * inv[a];
                if (ta > tb) std::swap(ta, tb);
                t0 = std::max(t0, ta);
                t1 = std::min(t1, tb);
                miss = t0 > t1;
            }
        }
        if (miss) continue;
        if (n.count) {
            for (uint32_t i = n.first; i < n.first + n.count; ++i) {
                float tt;
                if (!hitTri(o, d, tris_[i], tt) || !(tt > tMin) || !(tt <= tMax)) continue;
                if (wantFar ? tt > best : tt < best) { best = tt; hit = true; }
                else if (!hit && tt == best) hit = true;
            }
        } else if (sp + 2 <= 128) {
            stack[sp++] = n.left;
            stack[sp++] = n.right;
        }
    }
    t = best;
    return hit;
}

void TorsoShell::chartRay(float h, float th, V3& o, V3& d) const {
    o = axisAt(h);
    d = V3{std::cos(th), std::sin(th), 0.0f};
}

float TorsoShell::table(float h, float th) const {
    if (!ok_) return 0.0f;
    const float v = (h - hBase_) * invDh_;
    if (v < 0.0f || v > float(rows_ - 1)) return 0.0f;
    float u = (th + kPi) * azScale_;
    u -= std::floor(u / float(nAz_)) * float(nAz_);
    int j = int(v);
    if (j > rows_ - 2) j = rows_ - 2;
    const float fv = std::min(v - float(j), 1.0f);
    int i = int(u);
    const float fu = u - float(i);
    if (i < 0 || i >= nAz_) i = 0;
    const int i1 = i + 1 == nAz_ ? 0 : i + 1;
    const Cell* a = &tab_[size_t(i) * size_t(rows_) + size_t(j)];
    const Cell* b = &tab_[size_t(i1) * size_t(rows_) + size_t(j)];
    const float R0 = float(a[0].body) * (1.0f - fu) + float(b[0].body) * fu;
    const float R1 = float(a[1].body) * (1.0f - fu) + float(b[1].body) * fu;
    return (R0 + (R1 - R0) * fv) * kUnit;
}

bool TorsoShell::ledge(float h, float th) const {
    if (!ok_) return false;
    const float v = (h - hBase_) * invDh_;
    if (v < 0.0f || v > float(rows_ - 1)) return false;
    float u = (th + kPi) * azScale_;
    u -= std::floor(u / float(nAz_)) * float(nAz_);
    const int j = std::min(int(v), rows_ - 2);
    int i = int(u);
    if (i < 0 || i >= nAz_) i = 0;
    const int i1 = i + 1 == nAz_ ? 0 : i + 1;
    const Cell* a = &tab_[size_t(i) * size_t(rows_) + size_t(j)];
    const Cell* b = &tab_[size_t(i1) * size_t(rows_) + size_t(j)];
    return ((a[0].hi | a[1].hi | b[0].hi | b[1].hi) & 1u) != 0;
}

float TorsoShell::lid(float th, float r) const {
    if (!ok_ || lid_.empty()) return -1e30f;
    float u = (th + kPi) * azScale_;
    u -= std::floor(u / float(nAz_)) * float(nAz_);
    int i = int(u);
    const float fu = u - float(i);
    if (i < 0 || i >= nAz_) i = 0;
    const int i1 = i + 1 == nAz_ ? 0 : i + 1;
    return lidAt(i, i1, fu, r);
}

float TorsoShell::lidAbove(float h, float th, float r) const {
    if (!ok_ || lid_.empty()) return -1e30f;
    const float L = lid(th, r);
    return L > -1e29f ? h - L : -1e30f;
}

void TorsoShell::bakeLid(const std::vector<TorsoTri>& tris, float hLo, TorsoShellInfo& info) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    lid_.clear();
    lidNr_ = 0;
    const float ball = opt_.lidBall;
    if (!(ball > 0.0f) || tris.empty()) return;
    const float dr = std::clamp(opt_.lidDr, 0.25f, 1.0f);
    lidInvDr_ = 1.0f / dr;
    lidNr_ = int(opt_.maxRadius * lidInvDr_) + 3;
    const size_t nCol = size_t(nAz_) * size_t(lidNr_);
    const float dTh = 2.0f * kPi / float(nAz_);
    const float hHi = hBase_ + float(rows_ - 1) * dh_;
    std::vector<float> top(nCol, -1e30f);
    uint32_t samples = 0;
    auto stamp = [&](const V3& p) {
        if (!(p.z >= hLo) || !(p.z <= hHi)) return;
        const V3 o = axisAt(p.z);
        const float dx = p.x - o.x, dy = p.y - o.y;
        const float kr = std::sqrt(dx * dx + dy * dy) * lidInvDr_ + 0.5f;
        if (!(kr >= 1.0f) || kr >= float(lidNr_)) return;

        const float u = (torso_detail::fastAtan2(dy, dx) + kPi) * azScale_;
        int i = int(u + 0.5f);
        if (std::fabs(u - float(i)) >= 0.5f - 0.0005f * azScale_)
            i = int((std::atan2(dy, dx) + kPi) * azScale_ + 0.5f);
        if (i == nAz_) i = 0;
        float& c = top[size_t(i) * size_t(lidNr_) + size_t(int(kr))];
        if (p.z > c) c = p.z;
        ++samples;
    };
    for (const TorsoTri& tr : tris) {
        if (std::max(tr.a.z, std::max(tr.b.z, tr.c.z)) < hLo) continue;
        float rmin = 1e30f;
        for (const V3* v : {&tr.a, &tr.b, &tr.c}) {
            const V3 o = axisAt(v->z);
            rmin = std::min(rmin, std::sqrt((v->x - o.x) * (v->x - o.x) + (v->y - o.y) * (v->y - o.y)));
        }
        const float sp = std::clamp(0.5f * std::min(dr, std::max(rmin, 0.5f) * dTh), 0.03f, 0.25f);
        const float e = std::max(len(tr.b - tr.a), std::max(len(tr.c - tr.a), len(tr.c - tr.b)));
        if (!std::isfinite(e)) continue;
        const int n = std::clamp(int(std::ceil(e / sp)), 1, 96);
        const float inv = 1.0f / float(n);
        const V3 eb = (tr.b - tr.a) * inv, ec = (tr.c - tr.a) * inv;
        for (int a = 0; a <= n; ++a)
            for (int b = 0; a + b <= n; ++b) stamp(tr.a + eb * float(a) + ec * float(b));
    }

    const int reachK = int(ball * lidInvDr_) + 1;
    auto roll = [&](const std::vector<float>& src, std::vector<float>& dst, bool dilate) {
        std::vector<uint8_t> none(dilate ? 0 : nCol, 0);
        dst.assign(nCol, dilate ? -1e30f : 1e30f);
        for (int k = 1; k < lidNr_; ++k) {
            const float rk = float(k) * dr;
            for (int q = std::max(1, k - reachK); q <= std::min(lidNr_ - 1, k + reachK); ++q) {
                const float rq = float(q) * dr;
                const float cmin = (rk * rk + rq * rq - ball * ball) / (2.0f * rk * rq);
                if (cmin > 1.0f) continue;
                const int w = cmin <= -1.0f ? nAz_ / 2 : std::min(nAz_ / 2, int(std::acos(cmin) / dTh));
                for (int di = -w; di <= w; ++di) {
                    const float d2 = rk * rk + rq * rq - 2.0f * rk * rq * std::cos(float(di) * dTh);
                    const float hb = std::sqrt(std::max(0.0f, ball * ball - d2));
                    if (!(d2 <= ball * ball)) continue;
                    for (int i = 0; i < nAz_; ++i) {
                        int j = i + di;
                        j = j < 0 ? j + nAz_ : (j >= nAz_ ? j - nAz_ : j);
                        const float s = src[size_t(j) * size_t(lidNr_) + size_t(q)];
                        const size_t x = size_t(i) * size_t(lidNr_) + size_t(k);
                        if (dilate) {
                            if (s > -1e29f && s + hb > dst[x]) dst[x] = s + hb;
                        } else if (!(s > -1e29f)) {
                            none[x] = 1;
                        } else if (s - hb < dst[x]) {
                            dst[x] = s - hb;
                        }
                    }
                }
            }
        }
        if (!dilate)
            for (size_t x = 0; x < nCol; ++x)
                if (none[x] || !(dst[x] < 1e29f)) dst[x] = -1e30f;
    };
    std::vector<float> up;
    roll(top, up, true);
    roll(up, lid_, false);
    for (size_t x = 0; x < nCol; ++x)
        if (size_t(x % size_t(lidNr_)) == 0) lid_[x] = -1e30f;
    uint32_t cols = 0;
    for (const float v : lid_) cols += v > -1e29f ? 1u : 0u;
    info.lidCols = cols;
    info.lidSamples = samples;
    info.msLid = std::chrono::duration<float, std::milli>(clk::now() - t0).count();
}

constexpr float kRidge = 4.0f;
void TorsoShell::dropThin(std::vector<float>& cell, float hLo, TorsoShellInfo& info) {
    const auto t0 = std::chrono::steady_clock::now();
    const float rad = opt_.thin;
    if (!(rad > 0.0f) || lid_.empty()) return;
    const float dTh = 2.0f * kPi / float(nAz_), dr = 1.0f / lidInvDr_;
    const int nj = rows_ - 1, j0 = std::clamp(int((hLo - hBase_) * invDh_) + 1, 0, nj);
    const auto turn = [&](int i) { return i < 0 ? i + nAz_ : (i >= nAz_ ? i - nAz_ : i); };

    std::vector<float> low(cell.size(), 0.0f), open(cell.size(), 0.0f);
    const int up = int(rad * invDh_);
    auto disc = [&](int j, float R, auto&& f) {
        for (int dj = -up; dj <= up; ++dj) {
            const int jj = j + dj;
            if (jj < j0 || jj >= nj) continue;
            const float h = float(dj) * dh_;
            const int w = std::min(nAz_ / 2 - 1, int(std::sqrt(std::max(0.0f, rad * rad - h * h)) / (std::max(R, 1.0f) * dTh)));
            f(jj, w);
        }
    };
    for (int j = j0; j < nj; ++j)
        for (int i = 0; i < nAz_; ++i) {
            const float R = cell[size_t(j) * size_t(nAz_) + size_t(i)];
            if (!(R > 0.0f)) continue;
            float m = R;
            disc(j, R, [&](int jj, int w) {
                const float* row = &cell[size_t(jj) * size_t(nAz_)];
                for (int di = -w; di <= w; ++di) m = std::min(m, row[turn(i + di)]);
            });
            low[size_t(j) * size_t(nAz_) + size_t(i)] = m;
        }
    for (int j = j0; j < nj; ++j)
        for (int i = 0; i < nAz_; ++i) {
            const float R = cell[size_t(j) * size_t(nAz_) + size_t(i)], m = low[size_t(j) * size_t(nAz_) + size_t(i)];
            if (!(R > 0.0f)) continue;
            disc(j, R, [&](int jj, int w) {
                float* row = &open[size_t(jj) * size_t(nAz_)];
                for (int di = -w; di <= w; ++di) {
                    float& o = row[turn(i + di)];
                    o = std::max(o, m);
                }
            });
        }
    for (const float slope : {0.0f, 0.577f, -0.577f})
        for (int j = j0; j < nj; ++j)
            for (int i = 0; i < nAz_; ++i) {
                float m = cell[size_t(j) * size_t(nAz_) + size_t(i)];
                if (!(m > open[size_t(j) * size_t(nAz_) + size_t(i)] + 0.25f)) continue;
                const float s = std::max(m, 1.0f) * dTh, dj = s * slope * invDh_;
                const int w = std::min(nAz_ / 2 - 1, int(0.5f * kRidge / (s * std::sqrt(1.0f + slope * slope))));
                auto line = [&](auto&& f) {
                    for (int di = -w; di <= w; ++di) {
                        const int jj = j + int(std::floor(float(di) * dj + 0.5f));
                        if (jj >= j0 && jj < nj) f(size_t(jj) * size_t(nAz_) + size_t(turn(i + di)));
                    }
                };
                line([&](size_t c) { m = std::min(m, cell[c]); });
                line([&](size_t c) { open[c] = std::max(open[c], m); });
            }

    const size_t nCol = lid_.size();
    std::vector<float> lowL(lid_), openL(nCol, -1e30f);
    const int reachK = int(rad * lidInvDr_);
    auto discL = [&](int k, auto&& f) {
        const float rk = float(k) * dr;
        for (int q = std::max(1, k - reachK); q <= std::min(lidNr_ - 1, k + reachK); ++q) {
            const float rq = float(q) * dr, c = (rk * rk + rq * rq - rad * rad) / (2.0f * rk * rq);
            if (c > 1.0f) continue;
            f(q, c <= -1.0f ? nAz_ / 2 - 1 : std::min(nAz_ / 2 - 1, int(std::acos(c) / dTh)));
        }
    };
    for (int k = 1; k < lidNr_; ++k)
        discL(k, [&](int q, int w) {
            for (int i = 0; i < nAz_; ++i) {
                float& m = lowL[size_t(i) * size_t(lidNr_) + size_t(k)];
                for (int di = -w; di <= w; ++di) m = std::min(m, lid_[size_t(turn(i + di)) * size_t(lidNr_) + size_t(q)]);
            }
        });
    for (int k = 1; k < lidNr_; ++k)
        discL(k, [&](int q, int w) {
            for (int i = 0; i < nAz_; ++i) {
                float& o = openL[size_t(i) * size_t(lidNr_) + size_t(k)];
                for (int di = -w; di <= w; ++di) o = std::max(o, lowL[size_t(turn(i + di)) * size_t(lidNr_) + size_t(q)]);
            }
        });
    for (int k = 1; k < lidNr_; ++k) {
        const int w = std::min(nAz_ / 2 - 1, int(0.5f * kRidge / (float(k) * dr * dTh)));
        for (int i = 0; i < nAz_; ++i) {
            float m = lid_[size_t(i) * size_t(lidNr_) + size_t(k)];
            if (!(m > openL[size_t(i) * size_t(lidNr_) + size_t(k)] + 0.25f)) continue;
            for (int di = -w; di <= w; ++di) m = std::min(m, lid_[size_t(turn(i + di)) * size_t(lidNr_) + size_t(k)]);
            for (int di = -w; di <= w; ++di) {
                float& o = openL[size_t(turn(i + di)) * size_t(lidNr_) + size_t(k)];
                o = std::max(o, m);
            }
        }
    }

    for (int j = j0; j < nj; ++j)
        for (int i = 0; i < nAz_; ++i) {
            float& R = cell[size_t(j) * size_t(nAz_) + size_t(i)];
            const float o = open[size_t(j) * size_t(nAz_) + size_t(i)];
            if (!(R > o + 0.25f)) continue;
            const int k = std::clamp(int((R - 0.5f) * lidInvDr_ + 0.5f), 1, lidNr_ - 1);
            if (openL[size_t(i) * size_t(lidNr_) + size_t(k)] >= hBase_ + (float(j) + 0.5f) * dh_ - 0.5f) continue;
            R = o;
            ++info.thinCells;
        }

    for (int i = 0; i < nAz_; ++i)
        for (int k = 1; k < lidNr_; ++k) {
            float& L = lid_[size_t(i) * size_t(lidNr_) + size_t(k)];
            const float o = openL[size_t(i) * size_t(lidNr_) + size_t(k)];
            if (!(L > o + 0.25f)) continue;
            float at = o;
            const float r = float(k) * dr;
            for (int j = nj - 1; j >= j0; --j)
                if (cell[size_t(j) * size_t(nAz_) + size_t(i)] > r) { at = std::max(at, hBase_ + float(j + 1) * dh_); break; }
            if (!(L > at)) continue;
            L = at;
            ++info.thinCols;
        }
    info.msThin = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void TorsoShell::bakePads(const TorsoShellInput& in, TorsoShellInfo& info) {
    const auto t0 = std::chrono::steady_clock::now();
    pad_[0].clear();
    pad_[1].clear();
    padMaxR_ = 0.0f;
    padZLo_ = 1e30f;
    padZHi_ = -1e30f;
    if (!(opt_.padCell > 0.0f)) return;
    const float band = opt_.padBand;
    const float zLo = bind_[3].m[2][3] - opt_.lidBelow, zHi = zHeadNode_;
    std::vector<TorsoTri> all;
    std::vector<uint32_t> piece;
    all.reserve(in.body.size() + in.padOnly.size());
    for (const auto* v : {&in.body, &in.padOnly})
        for (const TorsoTri& t : *v)
            if (finite(t.a) && finite(t.b) && finite(t.c)) all.push_back(t);
    {
        const size_t nt = all.size();
        std::unordered_map<uint64_t, uint32_t> vid;
        vid.reserve(nt * 2);
        std::vector<uint32_t> tv(nt * 3);
        auto key = [](const V3& v) {
            const auto q = [](float x) { return uint64_t(int64_t(std::lround(double(x) * 1024.0)) & 0x1FFFFF); };
            return (q(v.x) << 42) | (q(v.y) << 21) | q(v.z);
        };
        for (size_t t = 0; t < nt; ++t) {
            const V3* c[3] = {&all[t].a, &all[t].b, &all[t].c};
            for (int k = 0; k < 3; ++k) tv[t * 3 + size_t(k)] = vid.emplace(key(*c[k]), uint32_t(vid.size())).first->second;
        }
        std::vector<uint32_t> par(nt);
        std::iota(par.begin(), par.end(), 0u);
        auto root = [&](uint32_t x) { while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; } return x; };
        std::unordered_map<uint64_t, std::pair<uint32_t, uint32_t>> edge;
        edge.reserve(nt * 3);
        for (size_t t = 0; t < nt; ++t)
            for (int k = 0; k < 3; ++k) {
                const uint32_t a = tv[t * 3 + size_t(k)], b = tv[t * 3 + size_t((k + 1) % 3)];
                if (a == b) continue;
                const uint64_t e = (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
                auto it = edge.find(e);
                if (it == edge.end()) { edge.emplace(e, std::make_pair(uint32_t(t), 1u)); continue; }
                ++it->second.second;
                const uint32_t ra = root(uint32_t(t)), rb = root(it->second.first);
                if (ra != rb) par[ra] = rb;
            }
        std::vector<uint32_t> edges(nt, 0), open(nt, 0);
        for (const auto& kv : edge) {
            const uint32_t r = root(kv.second.first);
            ++edges[r];
            open[r] += kv.second.second == 1 ? 1u : 0u;
        }
        std::vector<TorsoTri> solid;
        solid.reserve(nt);
        for (size_t t = 0; t < nt; ++t) {
            const uint32_t r = root(uint32_t(t));
            if (open[r] * 20u <= edges[r]) {
                solid.push_back(all[t]);
                piece.push_back(r);
            }
        }
        all.swap(solid);
    }
    for (int side = 0; side < 2; ++side) {
        const float sx = side == 0 ? 1.0f : -1.0f;
        V3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
        uint32_t n = 0;
        for (const TorsoTri& t : all)
            for (const V3* v : {&t.a, &t.b, &t.c}) {
                if (v->z < zLo || v->z > zHi) continue;
                const V3 o = axisAt(v->z);
                const float lat = (v->x - o.x) * sx, rr = std::sqrt((v->x - o.x) * (v->x - o.x) + (v->y - o.y) * (v->y - o.y));
                if (lat < kPadSideIn - band || rr > opt_.maxRadius) continue;
                lo = vmin(lo, *v);
                hi = vmax(hi, *v);
                padMaxR_ = std::max(padMaxR_, rr);
                ++n;
            }
        if (n < 3) continue;
        lo -= V3{band, band, band};
        hi += V3{band, band, band};
        lo.z = std::max(lo.z, zLo - band);
        hi.z = std::min(hi.z, zHi + band);

        const float xIn = axisAt(0.5f * (lo.z + hi.z)).x + sx * (kPadSideIn - band);
        if (side == 0) lo.x = std::max(lo.x, xIn);
        else hi.x = std::min(hi.x, xIn);
        PadField::Info pi;
        pad_[side].build(all, piece, lo, hi, opt_.padCell, band, pi);
        if (pad_[side].on()) {
            padZLo_ = std::min(padZLo_, pad_[side].lo().z);
            padZHi_ = std::max(padZHi_, pad_[side].hi().z);
        }
        info.padTris += pi.tris;
        info.padBlocks += pi.blocks;
    }
    padMaxR_ += band;
    info.padBytes = pad_[0].bytes() + pad_[1].bytes();
    info.msPad = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool TorsoShell::padDistance(float h, float th, float r, float& d) const {
    if (!ok_) return false;
    const V3 o = axisAt(h);
    const float c = std::cos(th), sn = std::sin(th);
    if (std::fabs(c * r) < kPadSideIn) return false;
    V3 g;
    return pad_[c >= 0.0f ? 0 : 1].sample(V3{o.x + c * r, o.y + sn * r, h}, d, g);
}

void TorsoShell::blendLid() {
    if (lid_.empty() || lidNr_ <= 0) return;
    const float dr = 1.0f / lidInvDr_;
    for (int i = 0; i < nAz_; ++i) {
        const float th = -kPi + float(i) / azScale_;
        const float cs = std::fabs(std::cos(th));
        const Cell* col = &tab_[size_t(i) * size_t(rows_)];
        for (int k = 1; k < lidNr_; ++k) {
            float& L = lid_[size_t(i) * size_t(lidNr_) + size_t(k)];
            const float r = float(k) * dr;
            float atop = -1e30f;
            for (int j = rows_ - 1; j >= 0; --j) {
                const float Rj = float(col[j].body) * kUnit;
                if (!(Rj > r)) continue;
                if (j + 1 < rows_) {
                    const float Rn = float(col[j + 1].body) * kUnit;
                    atop = hBase_ + (float(j) + (Rj - r) / std::max(Rj - Rn, 1e-6f)) * dh_;
                } else {
                    atop = hBase_ + float(j) * dh_;
                }
                break;
            }
            if (!(atop > -1e29f)) {
                L = -1e30f;
                continue;
            }
            if (!(L > -1e29f)) {
                L = atop;
                continue;
            }
            const float w = std::clamp((kLidSideOut - r * cs) / (kLidSideOut - kLidSideIn), 0.0f, 1.0f);
            L += (atop - L) * w;
        }
    }
}

bool TorsoShell::build(const TorsoShellInput& in, const TorsoShellOptions& optIn, TorsoShellInfo& info) {
    using clk = std::chrono::steady_clock;
    const auto tStart = clk::now();
    info = TorsoShellInfo{};
    ok_ = false;
    TorsoShellOptions opt = optIn;
    opt.az = std::clamp(opt.az, 32, 512);
    opt.dh = std::clamp(opt.dh, 0.25f, 2.0f);
    opt.sub = std::clamp(opt.sub, 1, 4);
    opt.below = std::clamp(opt.below, 0.5f, 30.0f);
    opt.maxRadius = std::clamp(opt.maxRadius, 8.0f, 60.0f);
    opt.minRadius = std::clamp(opt.minRadius, 0.0f, 4.0f);
    opt.fillGap = std::clamp(opt.fillGap, 0.0f, 3.0f);
    opt.above = std::isfinite(opt.above) ? std::clamp(opt.above, 0.0f, 40.0f) : 0.0f;
    opt.lidBall = std::isfinite(opt.lidBall) ? std::clamp(opt.lidBall, 0.0f, 4.0f) : 0.0f;
    opt.lidDr = std::isfinite(opt.lidDr) ? std::clamp(opt.lidDr, 0.25f, 1.0f) : 0.5f;
    opt.thin = std::isfinite(opt.thin) ? std::clamp(opt.thin, 0.0f, 4.0f) : 0.0f;
    opt.lidBelow = std::isfinite(opt.lidBelow) ? std::clamp(opt.lidBelow, 0.0f, 20.0f) : 2.0f;
    opt.padCell = std::isfinite(opt.padCell) && opt.padCell > 0.0f ? std::clamp(opt.padCell, 0.125f, 1.0f) : 0.0f;
    opt.padBand = std::isfinite(opt.padBand) ? std::clamp(opt.padBand, 2.0f * std::max(opt.padCell, 0.125f), 4.0f) : 1.25f;
    pad_[0].clear();
    pad_[1].clear();
    padMaxR_ = 0.0f;
    lid_.clear();
    lidNr_ = 0;
    opt_ = opt;
    float zb[kBones];
    M34 invBind[kBones];
    for (int b = 0; b < kBones; ++b) {
        if (!finiteM(in.bind[b])) { info.err = "a bone's bind transform is not finite"; return false; }
        bind_[b] = in.bind[b];
        zb[b] = in.bind[b].m[2][3];
        M3 il;
        if (!invertLinear(in.bind[b], il)) { info.err = "a bone's bind transform cannot be inverted"; return false; }
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) invBind[b].m[r][c] = il.m[r][c];
        const V3 t = il.mul(V3{in.bind[b].m[0][3], in.bind[b].m[1][3], in.bind[b].m[2][3]}) * -1.0f;
        invBind[b].m[0][3] = t.x; invBind[b].m[1][3] = t.y; invBind[b].m[2][3] = t.z;
        if (!finiteM(invBind[b])) { info.err = "a bone's bind transform cannot be inverted"; return false; }
    }
    for (int b = 1; b < kBones; ++b)
        if (!(zb[b] > zb[b - 1] + 0.5f)) { info.err = "the spine bones do not rise along z in the bake space"; return false; }

    {
        constexpr float kCollarR = 6.5f, kHeadRoom = 12.0f;

        float zTop = zb[4] - 6.0f;
        {
            const float nx = in.bind[4].m[0][3], ny = in.bind[4].m[1][3], zMax = zb[5] - 1.0f;
            auto take = [&](const V3& v) {
                if (!(v.z > zTop) || v.z > zMax) return;
                const float dx = v.x - nx, dy = v.y - ny;
                if (std::fabs(dx) > 14.0f || std::fabs(dy) > 14.0f || dx * dx + dy * dy < kCollarR * kCollarR) return;
                zTop = v.z;
            };
            for (const TorsoTri& t : in.body) { take(t.a); take(t.b); take(t.c); }
        }
        zTop_ = zTop;
        struct Def { int bone; float z; };
        Def defs[kMaxNodes];
        int nd = 0;
        defs[nd++] = {0, zb[0] - opt.below};
        defs[nd++] = {0, zb[0]};
        defs[nd++] = {1, zb[1]};
        defs[nd++] = {2, zb[2]};
        defs[nd++] = {3, zb[3]};
        if (zb[4] - 6.0f > zb[3] + 4.0f) defs[nd++] = {3, zb[4] - 6.0f};
        const int iNeck = nd;
        defs[nd++] = {4, zb[4]};
        const float zHeadNode = std::max(zb[5], zTop + kHeadRoom);
        zHeadNode_ = zHeadNode;
        defs[nd++] = {5, zHeadNode};
        if (opt.above >= 1.0f) defs[nd++] = {5, std::max(zb[5] + opt.above, zHeadNode + 1.0f)};

        for (int i = 0; i < nd; ++i) {
            const int b = defs[i].bone;
            const float z = defs[i].z;
            const float bx = in.bind[b].m[0][3], by = in.bind[b].m[1][3];
            float lx = 1e30f, hx = -1e30f, ly = 1e30f, hy = -1e30f;
            uint32_t n = 0;
            auto take = [&](const V3& v) {
                if (std::fabs(v.z - z) > 1.5f || std::fabs(v.x - bx) > 14.0f || std::fabs(v.y - by) > 14.0f) return;
                lx = std::min(lx, v.x); hx = std::max(hx, v.x);
                ly = std::min(ly, v.y); hy = std::max(hy, v.y);
                ++n;
            };
            for (const TorsoTri& t : in.body) { take(t.a); take(t.b); take(t.c); }
            Node& nd2 = node_[i];
            nd2.bone = b;
            nd2.h = z;
            if (n >= 12) nd2.o = V3{0.5f * (lx + hx), 0.5f * (ly + hy), z};
            else nd2.o = V3{bx, by + ((b >= 1 && b <= 3) ? 2.0f : 0.0f), z};
        }

        for (int i = 1; i < nd; ++i) {
            const float dz = node_[i].h - node_[i - 1].h;
            V3 dxy = node_[i].o - node_[i - 1].o;
            dxy.z = 0.0f;
            const float l = len(dxy);
            if (l > 0.6f * dz && l > 1e-6f) {
                const V3 lim = dxy * (0.6f * dz / l);
                node_[i].o.x = node_[i - 1].o.x + lim.x;
                node_[i].o.y = node_[i - 1].o.y + lim.y;
            }
        }
        nAx_ = nd;
        for (int i = 0; i < nd; ++i) { axO_[i] = node_[i].o; axH_[i] = node_[i].h; }

        if (zTop > zb[4] - 6.0f + 0.01f) node_[iNeck].bone = 3;
        if (zTop > zb[4] + 0.5f && zTop < node_[iNeck + 1].h - 0.5f) {
            for (int i = nd; i > iNeck + 1; --i) node_[i] = node_[i - 1];
            const Node& a = node_[iNeck];
            const Node& c = node_[iNeck + 2];
            Node& m = node_[iNeck + 1];
            m.bone = 3;
            m.h = zTop;
            m.o = a.o + (c.o - a.o) * ((zTop - a.h) / (c.h - a.h));
            ++nd;
        }
        nNodes_ = nd;
        for (int i = 0; i < nd; ++i) {
            Node& n2 = node_[i];
            n2.off = invBind[n2.bone].point(n2.o);
            n2.nL = lin(invBind[n2.bone], V3{0.0f, 0.0f, 1.0f});
            n2.xL = lin(invBind[n2.bone], V3{1.0f, 0.0f, 0.0f});
            n2.yL = lin(invBind[n2.bone], V3{0.0f, 1.0f, 0.0f});
        }
    }
    hBase_ = node_[0].h;
    dh_ = opt.dh;
    invDh_ = 1.0f / dh_;
    const float top = node_[nNodes_ - 1].h;
    rows_ = int(std::ceil((top - hBase_) / dh_)) + 1;
    nAz_ = opt.az;
    azScale_ = float(nAz_) / (2.0f * kPi);
    if (rows_ < 4 || rows_ > 2000) { info.err = "the table's height is out of range"; return false; }
    const size_t nCells = size_t(rows_ - 1) * size_t(nAz_);

    const int sub = opt.sub;
    std::vector<float> cs(size_t(nAz_) * sub), sn(size_t(nAz_) * sub);
    for (int i = 0; i < nAz_; ++i)
        for (int b = 0; b < sub; ++b) {
            const float th = -kPi + (float(i) + (float(b) + 0.5f) / float(sub)) * (2.0f * kPi / float(nAz_));
            cs[size_t(i) * sub + b] = std::cos(th);
            sn[size_t(i) * sub + b] = std::sin(th);
        }

    std::vector<float> cell(nCells, 0.0f);
    {
        const auto tb = clk::now();
        std::vector<TorsoTri> keep;
        keep.reserve(in.body.size());
        const float zLo = hBase_ - 0.5f, zHi = hBase_ + float(rows_ - 1) * dh_ + 0.5f;
        float kLo = 1e30f, kHi = -1e30f;
        for (const TorsoTri& t : in.body) {
            if (!finite(t.a) || !finite(t.b) || !finite(t.c)) continue;
            const float z0 = std::min(t.a.z, std::min(t.b.z, t.c.z)), z1 = std::max(t.a.z, std::max(t.b.z, t.c.z));
            if (z1 < zLo || z0 > zHi) continue;
            kLo = std::min(kLo, z0);
            kHi = std::max(kHi, z1);
            keep.push_back(t);
        }
        info.bodyTris = uint32_t(keep.size());
        if (!keep.empty()) {
            TorsoBvh bvh;
            bvh.build(std::move(keep));
            const int jLo = std::max(0, int((kLo - hBase_) * invDh_) - 1), jHi = std::min(rows_ - 1, int((kHi - hBase_) * invDh_) + 2);
            for (int j = jLo; j < jHi; ++j)
                for (int a = 0; a < sub; ++a) {
                    const float h = hBase_ + (float(j) + (float(a) + 0.5f) / float(sub)) * dh_;
                    const V3 o = axisAt(h);
                    float* row = &cell[size_t(j) * size_t(nAz_)];
                    bvh.farthestRow(o, cs.data(), sn.data(), int(cs.size()), sub, opt.minRadius, opt.maxRadius, row);
                    info.rays += uint32_t(cs.size());
                }
            bakeLid(bvh.tris(), zb[3] - opt.lidBelow, info);
        }

        if (opt.fillGap > 0.0f) {
            const int maxRun = int(opt.fillGap * azScale_);
            for (int j = 0; j + 1 < rows_; ++j) {
                float* row = &cell[size_t(j) * size_t(nAz_)];
                int start = -1;
                for (int i = 0; i < nAz_; ++i) if (row[i] > 0.0f) { start = i; break; }
                if (start < 0) continue;
                if (hBase_ + float(j) * dh_ > zb[4]) {
                    int have = 0;
                    for (int i = 0; i < nAz_; ++i) have += row[i] > 0.0f;
                    if (2 * have < nAz_) continue;
                }
                for (int k = 1; k <= nAz_;) {
                    const int i = (start + k) % nAz_;
                    if (row[i] > 0.0f) { ++k; continue; }
                    int run = 0;
                    while (run < nAz_ && !(row[(start + k + run) % nAz_] > 0.0f)) ++run;
                    if (run <= maxRun) {
                        const float ra = row[(start + k - 1) % nAz_], rb = row[(start + k + run) % nAz_];
                        for (int q = 0; q < run; ++q) {
                            row[(start + k + q) % nAz_] = ra + (rb - ra) * (float(q + 1) / float(run + 1));
                            ++info.filled;
                        }
                    }
                    k += run;
                }
            }
        }
        dropThin(cell, zb[3] - opt.lidBelow, info);
        info.msBody = std::chrono::duration<float, std::milli>(clk::now() - tb).count();
    }
    for (size_t k = 0; k < nCells; ++k) info.covered += cell[k] > 0.0f ? 1u : 0u;

    tab_.assign(size_t(nAz_) * size_t(rows_), Cell{});
    for (int i = 0; i < nAz_; ++i)
        for (int j = 0; j < rows_; ++j) {
            float body = 0.0f;
            for (int dj = -1; dj <= 0; ++dj)
                for (int di = -1; di <= 0; ++di) {
                    const int jj = j + dj;
                    if (jj < 0 || jj > rows_ - 2) continue;
                    body = std::max(body, cell[size_t(jj) * size_t(nAz_) + size_t((i + di + nAz_) % nAz_)]);
                }
            const float q = std::min(std::max(body, 0.0f), opt.maxRadius) / kUnit;
            tab_[size_t(i) * size_t(rows_) + size_t(j)].body = uint16_t(std::min(65535.0f, std::ceil(q)));
        }
    blendLid();

    const int step = int(kLedge * dh_ / kUnit);
    std::vector<float> rowTop(size_t(rows_), 0.0f);
    maxR_ = 0.0f;
    for (int i = 0; i < nAz_; ++i) {
        Cell* col = &tab_[size_t(i) * size_t(rows_)];
        for (int j = 0; j < rows_; ++j) {
            const int k0 = std::max(0, j - kWin), k1 = std::min(rows_ - 1, j + kWin);
            uint16_t mx = 0;
            bool led = false;
            for (int k = k0; k <= k1; ++k) {
                mx = std::max(mx, col[k].body);
                if (k < k1 && std::abs(int(col[k + 1].body) - int(col[k].body)) > step) led = true;
            }
            col[j].hi = uint16_t((((uint32_t(mx) + 1u) >> 1) << 1) | (led ? 1u : 0u));
            info.ledge += led ? 1u : 0u;
            rowTop[size_t(j)] = std::max(rowTop[size_t(j)], float(col[j].hi >> 1) * (2.0f * kUnit));
            maxR_ = std::max(maxR_, float(col[j].body) * kUnit);
        }
    }
    rowMax_.assign(size_t(rows_), 0.0f);
    for (int j = 0; j < rows_; ++j) rowMax_[size_t(j)] = std::max(rowTop[size_t(j)], rowTop[size_t(std::min(j + 1, rows_ - 1))]);
    bakePads(in, info);
    info.rows = uint32_t(rows_);
    info.az = uint32_t(nAz_);
    info.maxR = maxR_;
    info.bytes = bytes();
    info.ms = std::chrono::duration<float, std::milli>(clk::now() - tStart).count();
    if (info.covered == 0) { info.err = "no surface inside the table"; return false; }
    id_ = g_nextId.fetch_add(1);
    turned_ = in.turned;
    ok_ = true;
    return true;
}

void TorsoShell::pose(const M34* bones, Pose& out) const {
    out.ok = false;
    if (!ok_ || !bones) return;
    float ssum = 0.0f;
    bool fin = true;
    for (int i = 0; i < nNodes_; ++i) {
        const Node& nd = node_[i];
        const M34& M = bones[nd.bone];
        out.o[i] = M.point(nd.off);
        const V3 n = lin(M, nd.nL), x = lin(M, nd.xL), y = lin(M, nd.yL);
        const float nl = len(n), xl = len(x), yl = len(y);
        fin = fin && finite(out.o[i]) && nl > 1e-6f && xl > 1e-6f && yl > 1e-6f && nl < 1e6f;
        if (!fin) return;
        out.n[i] = n * (1.0f / nl);
        out.x[i] = x * (1.0f / xl);
        out.y[i] = y * (1.0f / yl);
        ssum += nl;
    }
    out.s = ssum / float(nNodes_);
    out.ok = std::isfinite(out.s) && out.s > 1e-3f;
    if (!out.ok) return;

    V3 n[kMaxNodes], x[kMaxNodes], y[kMaxNodes];
    for (int i = 0; i < nNodes_; ++i) {
        int a = i > 0 ? i - 1 : i, b = i + 1 < nNodes_ ? i + 1 : i;
        if (node_[i].bone < 4 && node_[b].bone >= 4) b = i;
        if (node_[i].bone < 4 && node_[a].bone >= 4) a = i;
        n[i] = out.n[a] + out.n[i] * 2.0f + out.n[b];
        x[i] = out.x[a] + out.x[i] * 2.0f + out.x[b];
        y[i] = out.y[a] + out.y[i] * 2.0f + out.y[b];
    }
    for (int i = 0; i < nNodes_; ++i) {
        const float nl = len(n[i]), xl = len(x[i]), yl = len(y[i]);
        if (!(nl > 1e-3f) || !(xl > 1e-3f) || !(yl > 1e-3f)) { out.ok = false; return; }
        out.n[i] = n[i] * (1.0f / nl);
        out.x[i] = x[i] * (1.0f / xl);
        out.y[i] = y[i] * (1.0f / yl);
    }
}

void TorsoShell::blend(const Pose& a, const Pose& b, float t, Pose& out) {
    for (int i = 0; i < kMaxNodes; ++i) {
        out.o[i] = a.o[i] + (b.o[i] - a.o[i]) * t;
        out.n[i] = a.n[i] + (b.n[i] - a.n[i]) * t;
        out.x[i] = a.x[i] + (b.x[i] - a.x[i]) * t;
        out.y[i] = a.y[i] + (b.y[i] - a.y[i]) * t;
    }
    out.s = a.s + (b.s - a.s) * t;
    out.ok = a.ok && b.ok;
}

void TorsoShell::frame(const Pose& p, Frame& f) const {
    f.ok = false;
    f.lo = V3{1e30f, 1e30f, 1e30f};
    f.hi = V3{-1e30f, -1e30f, -1e30f};
    if (!ok_ || !p.ok) return;
    V3 lo = p.o[0], hi = p.o[0];
    for (int s = 0; s + 1 < nNodes_; ++s) {
        Seg& g = f.seg[s];
        g.o = p.o[s];
        g.e = p.o[s + 1] - p.o[s];
        g.up = g.e * (1.0f / std::max(len(g.e), 1e-6f));
        const float a = dot(g.e, p.n[s]), b = dot(g.e, p.n[s + 1]);
        if (!(a > 1e-3f) || !(b > 1e-3f)) return;
        g.m0 = p.n[s] * (1.0f / a);
        g.m1 = p.n[s + 1] * (1.0f / b);
        g.x0 = p.x[s];
        g.dx = p.x[s + 1] - p.x[s];
        g.y0 = p.y[s];
        g.dy = p.y[s + 1] - p.y[s];
        g.h0 = node_[s].h;
        g.dh = node_[s + 1].h - node_[s].h;
        lo = vmin(lo, p.o[s + 1]);
        hi = vmax(hi, p.o[s + 1]);
    }

    const float pad = std::max(std::max(maxR_, padMaxR_), (f.ov && f.ov->shellId_ == id_) ? f.ov->maxR_ : 0.0f) * p.s + 3.0f;
    lo -= V3{pad, pad, pad};
    hi += V3{pad, pad, pad};
    if (!finite(lo) || !finite(hi)) return;
    f.lo = lo;
    f.hi = hi;
    f.s = p.s;
    f.ok = true;
}

namespace {
constexpr int kOvI = 2, kOvJ = 2;
constexpr float kCapeSame = 0.05f;
inline int ifloor(float x) { const int i = int(x); return i - (float(i) > x ? 1 : 0); }
inline int iceil(float x) { const int i = int(x); return i + (float(i) < x ? 1 : 0); }
}

void TorsoShell::overlayBegin(Overlay& ov, float hLow) const {
    if (!ok_ || (nAz_ % kOvI) != 0 || rows_ > 30000) {
        ov.clear();
        return;
    }
    const size_t n = tab_.size();
    const int azC = nAz_ / kOvI, rowsC = (rows_ + kOvJ - 1) / kOvJ + 1;
    if (ov.shellId_ != id_ || ov.tab_.size() != n) {
        ov.tab_ = tab_;
        ov.rowMax_ = rowMax_;
        ov.cap_.assign(n, 0);
        ov.rawC_.assign(size_t(azC) * size_t(rowsC), 0);
        ov.capLo_.assign(size_t(nAz_), int16_t(1));
        ov.capHi_.assign(size_t(nAz_), int16_t(0));
        ov.rcLo_.assign(size_t(azC), int16_t(1));
        ov.rcHi_.assign(size_t(azC), int16_t(0));
        ov.maxR_ = maxR_;
        ov.ref_.clear();
        ov.last_.clear();
        ov.predicted_.clear();
        ov.lastRaw_.clear();
        ov.drawn_ = false;
        ov.held_ = 0;

        ov.prof_.assign(size_t(rowsC) + 2, 0);
        ov.body_.assign(size_t(rows_) + 2 * size_t(kWin + 8), 0);
        ov.m8_.assign(size_t(rows_) + 2 * size_t(kWin + 8), 0);
        ov.cnt_.assign(size_t(rows_) + 1, 0);
        ov.top_.assign(size_t(rows_), 0);
        ov.shellId_ = id_;
    }
    ov.tris_ = 0;
    ov.world_.clear();
    ov.previousWorld_.clear();
    ov.cur_.clear();
    ov.idx_.clear();
    const float v = (hLow - hBase_) * invDh_;
    ov.jLow_ = v > 0.0f ? (std::min(int(v), rows_ - 1) / 16) * 16 : 0;
}

void TorsoShell::overlayAdd(Overlay& ov, const Frame& f, const M34& toWorld, const float* pos, uint32_t nPos, const float* prev,
                            float lead, const uint32_t* idx, uint32_t nIdx, float pad) const {
    if (!ok_ || ov.shellId_ != id_ || !f.ok || !pos || !idx || !nPos) return;
    const size_t base = ov.cur_.size();
    ov.cur_.resize(base + nPos);
    ov.world_.resize(base + nPos);
    ov.previousWorld_.resize(base + nPos);
    const size_t previousCount = ov.predicted_.size();
    if (previousCount < base + nPos) {
        ov.predicted_.resize(base + nPos);
        ov.lastRaw_.resize(base + nPos);
    }
    ov.pad_ = pad;
    const int nSeg = nNodes_ - 1;
    const float invS = 1.0f / f.s;
    constexpr float kRMax = 62.0f;
    int s = nSeg / 2;
    for (uint32_t k = 0; k < nPos; ++k) {
        V3 p{pos[3 * k], pos[3 * k + 1], pos[3 * k + 2]};
        const size_t slot = base + k;
        const V3 raw = p;
        if (prev && lead > 0.0f) {
            const V3 dp = p - V3{prev[3 * k], prev[3 * k + 1], prev[3 * k + 2]};
            V3 dl = dp * (lead * std::min(dot(dp, dp) * 4.0f, 1.0f));
            const float l2 = dot(dl, dl);
            if (l2 > kLeadMax * kLeadMax) dl = dl * (kLeadMax / std::sqrt(l2));
            p += dl;
        }

        V3 prior = p;
        if (prev && slot < previousCount) {
            const V3& last = ov.lastRaw_[slot];
            if (last.x == prev[3 * k] && last.y == prev[3 * k + 1] && last.z == prev[3 * k + 2])
                prior = ov.predicted_[slot];
        }
        ov.lastRaw_[slot] = raw;
        ov.predicted_[slot] = p;
        ov.previousWorld_[slot] = toWorld.point(prior);
        p = toWorld.point(p);
        ov.world_[slot] = p;
        Overlay::CV& c = ov.cur_[base + k];
        c = Overlay::CV{0.0f, 0.0f, -1.0f};
        if (!finite(p)) continue;
        if (!finite(ov.previousWorld_[slot])) ov.previousWorld_[slot] = p;

        V3 q;
        float D0 = 0.0f, D1 = 0.0f;
        for (int guard = 0;; ++guard) {
            const Seg& g = f.seg[s];
            q = p - g.o;
            D0 = dot(q, g.m0);
            D1 = dot(q, g.m1) - 1.0f;
            if (guard >= nSeg) break;
            if (D0 < 0.0f && s > 0) --s;
            else if (D1 >= 0.0f && s + 1 < nSeg) ++s;
            else break;
        }
        const Seg& g = f.seg[s];
        const float den = D0 - D1;
        if (!(den > 0.25f)) continue;
        const float t = D0 / den;
        if (!(t > -8.0f && t < 8.0f)) continue;
        const V3 rel = q - g.e * t;
        const V3 X = g.x0 + g.dx * t, Y = g.y0 + g.dy * t;
        c.u = (torso_detail::fastAtan2(dot(rel, Y), dot(rel, X)) + kPi) * azScale_;
        c.v = (g.h0 + g.dh * t - hBase_) * invDh_;
        c.r = std::min(len(rel) * invS + pad, kRMax);
    }
    for (uint32_t t3 = 0; t3 + 2 < nIdx; t3 += 3) {
        const uint32_t ia = idx[t3], ib = idx[t3 + 1], ic = idx[t3 + 2];
        if (ia >= nPos || ib >= nPos || ic >= nPos) continue;
        if (!finite(ov.world_[base + ia]) || !finite(ov.world_[base + ib]) || !finite(ov.world_[base + ic])) continue;
        ov.idx_.push_back(uint32_t(base) + ia);
        ov.idx_.push_back(uint32_t(base) + ib);
        ov.idx_.push_back(uint32_t(base) + ic);
    }
    ov.tris_ = uint32_t(ov.idx_.size() / 3);

    if (ov.ref_.capacity() < ov.cur_.size()) ov.ref_.reserve(ov.cur_.size());
    if (ov.last_.capacity() < ov.cur_.size()) ov.last_.reserve(ov.cur_.size());
}

void TorsoShell::overlayEnd(Overlay& ov, float rise) const {
    if (!ok_ || ov.shellId_ != id_) return;
    const float arc = 2.0f * kPi / float(nAz_);
    const float jLowF = float(ov.jLow_), jTopF = float(rows_ - 1);
    auto apart = [&](const std::vector<Overlay::CV>& was, float lim) {
        if (ov.cur_.size() != was.size()) return true;
        for (size_t k = 0; k < ov.cur_.size(); ++k) {
            const Overlay::CV& a = ov.cur_[k];
            const Overlay::CV& b = was[k];
            if ((a.r < 0.0f) != (b.r < 0.0f)) return true;
            if (a.r < 0.0f) continue;

            const bool in = a.v >= jLowF && a.v <= jTopF;
            if (in != (b.v >= jLowF && b.v <= jTopF)) return true;
            if (!in) continue;
            if (std::fabs(a.r - b.r) > lim || std::fabs(a.v - b.v) * dh_ > lim || std::fabs(a.u - b.u) * arc * a.r > lim) return true;
        }
        return false;
    };
    if (apart(ov.ref_, kCapeStill)) {
        ov.ref_.assign(ov.cur_.begin(), ov.cur_.end());
        ++ov.moveSerial_;
    }

    if (ov.drawn_ && ov.held_ == 0 && ov.jLow_ >= ov.jLowDrawn_ && !apart(ov.last_, kCapeSame)) return;
    ov.last_.assign(ov.cur_.begin(), ov.cur_.end());
    ov.jLowDrawn_ = ov.jLow_;
    ov.drawn_ = true;
    ++ov.draws_;

    const int azC = nAz_ / kOvI, rowsC = (rows_ + kOvJ - 1) / kOvJ + 1;
    const size_t RC = size_t(rowsC);
    for (int i = 0; i < azC; ++i) {
        if (ov.rcHi_[size_t(i)] >= ov.rcLo_[size_t(i)]) {
            uint16_t* raw = &ov.rawC_[size_t(i) * RC];
            std::fill(raw + ov.rcLo_[size_t(i)], raw + ov.rcHi_[size_t(i)] + 1, uint16_t(0));
        }
        ov.rcLo_[size_t(i)] = 1;
        ov.rcHi_[size_t(i)] = 0;
    }
    {
        const float fAz = float(azC), su = 1.0f / float(kOvI), sv = 1.0f / float(kOvJ);
        const int jLow = ov.jLow_ / kOvJ;
        const float qk = 1.0f / kUnit;
        for (size_t t3 = 0; t3 + 2 < ov.idx_.size(); t3 += 3) {
            const Overlay::CV& A = ov.cur_[ov.idx_[t3]];
            const Overlay::CV& B = ov.cur_[ov.idx_[t3 + 1]];
            const Overlay::CV& C = ov.cur_[ov.idx_[t3 + 2]];
            if (A.r < 0.0f || B.r < 0.0f || C.r < 0.0f) continue;
            const float va = A.v * sv, vb = B.v * sv, vc = C.v * sv;
            const float vLo = std::min(va, std::min(vb, vc)), vHi = std::max(va, std::max(vb, vc));
            const int j0 = std::max(ifloor(vLo), jLow), j1 = std::min(iceil(vHi), rowsC - 1);
            if (j0 > j1 || vHi - vLo > 100.0f) continue;
            const float ua = A.u * su;
            float ub = B.u * su, uc = C.u * su;
            if (ub - ua > 0.5f * fAz) ub -= fAz;
            else if (ub - ua < -0.5f * fAz) ub += fAz;
            if (uc - ua > 0.5f * fAz) uc -= fAz;
            else if (uc - ua < -0.5f * fAz) uc += fAz;
            const float uLo = std::min(ua, std::min(ub, uc)), uHi = std::max(ua, std::max(ub, uc));
            if (uHi - uLo > 0.25f * fAz) continue;
            const int i0 = ifloor(uLo), i1 = iceil(uHi);
            const float e1u = ub - ua, e1v = vb - va, e2u = uc - ua, e2v = vc - va;
            const float area = e1u * e2v - e2u * e1v, aa = std::fabs(area);
            const float ra = A.r * qk + 1.0f, rb = B.r * qk + 1.0f, rc = C.r * qk + 1.0f;
            const float rLo = std::min(ra, std::min(rb, rc)), rHi = std::max(ra, std::max(rb, rc));
            int col = i0 % azC;
            if (col < 0) col += azC;
            if (aa < 1e-3f) {
                if (i1 - i0 > 4 || j1 - j0 > 4) continue;
                const uint16_t qr = uint16_t(rHi);
                for (int i = i0; i <= i1; ++i, col = col + 1 == azC ? 0 : col + 1) {
                    uint16_t* raw = &ov.rawC_[size_t(col) * RC];
                    for (int j = j0; j <= j1; ++j) raw[j] = std::max(raw[j], qr);
                    ov.rcLo_[size_t(col)] = ov.rcHi_[size_t(col)] < ov.rcLo_[size_t(col)] ? int16_t(j0) : std::min(ov.rcLo_[size_t(col)], int16_t(j0));
                    ov.rcHi_[size_t(col)] = std::max(ov.rcHi_[size_t(col)], int16_t(j1));
                }
                continue;
            }

            const float inv = 1.0f / area, ia2 = 1.0f / aa;
            const float tol[3] = {std::sqrt((uc - ub) * (uc - ub) + (vc - vb) * (vc - vb)) * ia2, std::sqrt(e2u * e2u + e2v * e2v) * ia2,
                                  std::sqrt(e1u * e1u + e1v * e1v) * ia2};
            const float q1 = -e2u * inv, q2 = e1u * inv, q0 = -q1 - q2;
            const float qq[3] = {q0, q1, q2};
            float iq[3];
            for (int k = 0; k < 3; ++k) iq[k] = std::fabs(qq[k]) > 1e-9f ? 1.0f / qq[k] : 0.0f;
            const float c1 = ra * q0 + rb * q1 + rc * q2;
            for (int i = i0; i <= i1; ++i, col = col + 1 == azC ? 0 : col + 1) {
                const float du = float(i) - ua;
                const float p1 = (du * e2v + e2u * va) * inv, p2 = (-e1u * va - du * e1v) * inv, p0 = 1.0f - p1 - p2;
                const float pp[3] = {p0, p1, p2};
                float lo = float(j0), hi = float(j1);
                for (int k = 0; k < 3; ++k) {
                    const float lim = -tol[k] - pp[k];
                    if (iq[k] > 0.0f) lo = std::max(lo, lim * iq[k]);
                    else if (iq[k] < 0.0f) hi = std::min(hi, lim * iq[k]);
                    else if (lim > 0.0f) hi = -1e30f;
                }
                if (!(lo <= hi)) continue;
                const int ja = iceil(lo), jb = ifloor(hi);
                if (ja > jb) continue;
                uint16_t* raw = &ov.rawC_[size_t(col) * RC];
                float rr = ra * p0 + rb * p1 + rc * p2 + c1 * float(ja);
                for (int j = ja; j <= jb; ++j, rr += c1) {
                    const uint16_t qr = uint16_t(rr < rLo ? rLo : (rr > rHi ? rHi : rr));
                    if (qr > raw[j]) raw[j] = qr;
                }
                ov.rcLo_[size_t(col)] = ov.rcHi_[size_t(col)] < ov.rcLo_[size_t(col)] ? int16_t(ja) : std::min(ov.rcLo_[size_t(col)], int16_t(ja));
                ov.rcHi_[size_t(col)] = std::max(ov.rcHi_[size_t(col)], int16_t(jb));
            }
        }
    }

    const uint32_t riseQ = rise < 0.0f ? 65535u : uint32_t(std::min(65535.0f, rise / kUnit));

    const uint32_t edgeQ = rise < 0.0f ? riseQ : std::min(riseQ, uint32_t(2.52f / kUnit));
    const size_t R = size_t(rows_);
    const int step = int(kLedge * dh_ / kUnit);
    const int padN = kWin + 8;
    std::fill(ov.top_.begin(), ov.top_.end(), int16_t(0));
    std::copy(rowMax_.begin(), rowMax_.end(), ov.rowMax_.begin());
    ov.held_ = 0;
    float maxR = maxR_;
    int g0 = rows_, g1 = -1;
    for (int i = 0; i < nAz_; ++i) {
        const int Ia = i / kOvI, Ib = (i % kOvI) ? (Ia + 1 == azC ? 0 : Ia + 1) : Ia;
        int u0 = rows_, u1 = -1;
        int c0 = rowsC, c1 = -1;
        if (ov.rcHi_[size_t(Ia)] >= ov.rcLo_[size_t(Ia)]) { c0 = ov.rcLo_[size_t(Ia)]; c1 = ov.rcHi_[size_t(Ia)]; }
        if (ov.rcHi_[size_t(Ib)] >= ov.rcLo_[size_t(Ib)]) { c0 = std::min(c0, int(ov.rcLo_[size_t(Ib)])); c1 = std::max(c1, int(ov.rcHi_[size_t(Ib)])); }
        if (c1 >= c0) {
            u0 = std::max(ov.jLow_, (c0 - 1) * kOvJ + 1);
            u1 = std::min(rows_ - 1, (c1 + 1) * kOvJ - 1);
        }
        const int n0 = u0, n1 = u1;
        if (ov.capHi_[size_t(i)] >= ov.capLo_[size_t(i)]) { u0 = std::min(u0, int(ov.capLo_[size_t(i)])); u1 = std::max(u1, int(ov.capHi_[size_t(i)])); }
        if (u1 < u0) continue;
        const Cell* own = &tab_[size_t(i) * R];
        Cell* col = &ov.tab_[size_t(i) * R];
        uint16_t* cap = &ov.cap_[size_t(i) * R];
        if (n1 >= n0) {
            const uint16_t* ca = &ov.rawC_[size_t(Ia) * RC];
            const uint16_t* cb = &ov.rawC_[size_t(Ib) * RC];
            const int J0 = n0 / kOvJ, J1 = std::min(n1 / kOvJ + 1, rowsC - 1);
            for (int J = J0; J <= J1; ++J) ov.prof_[size_t(J)] = (ca[J] && cb[J]) ? uint16_t((uint32_t(ca[J]) + cb[J] + 1u) >> 1) : std::max(ca[J], cb[J]);
        }
        int k0 = rows_, k1 = -1;
        for (int j = u0; j <= u1; ++j) {
            uint32_t c = 0;
            if (j >= n0 && j <= n1) {
                const int J = j / kOvJ;
                const uint16_t a = ov.prof_[size_t(J)];
                if (j % kOvJ) {
                    const uint16_t b = ov.prof_[size_t(J) + 1];
                    c = (a && b) ? (uint32_t(a) + b + 1u) >> 1 : std::max(a, b);
                } else {
                    c = a;
                }
            }
            if (c) {
                if (cap[j]) {
                    const int diff = int(c) - int(cap[j]);

                    const int distance = diff > 0 ? 4 * diff : -diff;
                    if (distance < 1024)
                        c = uint32_t(int(c) - diff * std::min(512, 1024 - distance) / 768);
                }
                const uint32_t lim = uint32_t(std::max(cap[j], own[j].body)) + (cap[j] ? riseQ : edgeQ);
                if (c > lim) {
                    c = lim;
                    ++ov.held_;
                }
                k0 = std::min(k0, j);
                k1 = j;
            }
            cap[j] = uint16_t(c);
            col[j].body = std::max(own[j].body, uint16_t(c));
        }
        ov.capLo_[size_t(i)] = int16_t(k1 >= k0 ? k0 : 1);
        ov.capHi_[size_t(i)] = int16_t(k1 >= k0 ? k1 : 0);
        const int r0 = std::max(0, u0 - kWin), r1 = std::min(rows_ - 1, u1 + kWin);
        const int b0 = std::max(0, r0 - kWin), b1 = std::min(rows_ - 1, r1 + kWin);

        int16_t* bd = ov.body_.data() + padN;
        int16_t* m = ov.m8_.data() + padN;
        for (int j = b0 - padN; j < b0; ++j) bd[j] = 0;
        for (int j = b0; j <= b1; ++j) bd[j] = int16_t(std::min<uint32_t>((uint32_t(col[j].body) + 1u) >> 1, 32767u));
        for (int j = b1 + 1; j <= b1 + padN; ++j) bd[j] = 0;
        ov.cnt_[size_t(b0)] = 0;
        for (int j = b0; j < b1; ++j) ov.cnt_[size_t(j) + 1] = ov.cnt_[size_t(j)] + (std::abs(int(col[j + 1].body) - int(col[j].body)) > step ? 1u : 0u);
        const int ma = r0 - kWin, mb = r1 + 6;
        for (int j = ma; j <= mb; ++j) m[j] = std::max(bd[j], bd[j + 1]);
        for (int j = ma; j <= mb - 2; ++j) m[j] = std::max(m[j], m[j + 2]);
        for (int j = ma; j <= mb - 6; ++j) m[j] = std::max(m[j], m[j + 4]);
        int16_t* top = ov.top_.data();
        for (int j = r0; j <= r1; ++j) {
            const int w0 = std::max(0, j - kWin), w1 = std::min(rows_ - 1, j + kWin);
            const int16_t mx = std::max(m[j - kWin], m[j + kWin - 7]);
            const bool led = ov.cnt_[size_t(w1)] != ov.cnt_[size_t(w0)];
            col[j].hi = uint16_t((uint32_t(mx) << 1) | (led ? 1u : 0u));
            top[j] = std::max(top[j], mx);
        }
        g0 = std::min(g0, r0);
        g1 = std::max(g1, r1);
    }
    for (int j = std::max(0, g0 - 1); j <= g1; ++j) {
        const float t2 = float(std::max(ov.top_[size_t(j)], ov.top_[size_t(std::min(j + 1, rows_ - 1))])) * (2.0f * kUnit);
        ov.rowMax_[size_t(j)] = std::max(rowMax_[size_t(j)], t2);
        maxR = std::max(maxR, t2);
    }
    ov.maxR_ = maxR;
}

float TorsoShell::overlayDepth(const Frame& f, const V3& p, uint8_t& hint) const {
    const Overlay* ov = f.ov;
    if (!ov || ov->shellId_ != id_ || !f.ok || !ov->drawn_) return 0.0f;
    float t;
    V3 rel;
    if (!locate(f, p, hint, t, rel)) return 0.0f;
    const Seg& g = f.seg[hint];
    const int azC = nAz_ / kOvI, rowsC = (rows_ + kOvJ - 1) / kOvJ + 1;
    const float v = (g.h0 + g.dh * t - hBase_) * invDh_ / float(kOvJ);
    if (v < 0.0f) return 0.0f;
    int j = int(v);
    if (j > rowsC - 2) return 0.0f;
    const float fv = v - float(j);
    const V3 X = g.x0 + g.dx * t, Y = g.y0 + g.dy * t;
    const float u = (torso_detail::fastAtan2(dot(rel, Y), dot(rel, X)) + kPi) * azScale_ / float(kOvI);
    int i = int(u);
    const float fu = u - float(i);
    if (i >= azC) i -= azC;
    if (i < 0 || i >= azC) i = 0;
    const int i1 = i + 1 == azC ? 0 : i + 1;
    const uint16_t* a = &ov->rawC_[size_t(i) * size_t(rowsC) + size_t(j)];
    const uint16_t* b = &ov->rawC_[size_t(i1) * size_t(rowsC) + size_t(j)];
    if (!a[0] || !a[1] || !b[0] || !b[1]) return 0.0f;
    const float R0 = float(a[0]) * (1.0f - fu) + float(b[0]) * fu, R1 = float(a[1]) * (1.0f - fu) + float(b[1]) * fu;
    return ((R0 + (R1 - R0) * fv) * kUnit - ov->pad_) * f.s - len(rel);
}

V3 TorsoShell::toWorld(const Frame& f, float h, float th, float r) const {
    int s = 0;
    while (s + 2 < nNodes_ && h > node_[s + 1].h) ++s;
    const Seg& g = f.seg[s];
    const float t = g.dh > 1e-6f ? (h - g.h0) / g.dh : 0.0f;
    const V3 c = g.o + g.e * t;
    const V3 X = g.x0 + g.dx * t, Y = g.y0 + g.dy * t;
    const V3 N = g.m0 * (1.0f - t) + g.m1 * t;
    V3 d = X * std::cos(th) + Y * std::sin(th);
    const float nn = dot(N, N);
    if (nn > 1e-12f) d -= N * (dot(d, N) / nn);
    const float dl = len(d);
    return dl > 1e-6f ? c + d * (r / dl) : c;
}

}
