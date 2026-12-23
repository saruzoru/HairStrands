// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "strand_sim.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace hs {
class PadField {
public:
    static constexpr int kB = 8;
    struct Info { uint32_t tris = 0, blocks = 0, inside = 0; float ms = 0.0f; size_t bytes = 0; };

    void clear() {
        blk_.clear();
        val_.clear();
        nx_ = ny_ = nz_ = 0;
    }
    bool on() const { return !blk_.empty(); }
    size_t bytes() const { return blk_.size() * 4 + val_.size(); }
    float band() const { return band_; }
    float cell() const { return cell_; }
    V3 lo() const { return lo_; }
    V3 hi() const { return lo_ + V3{float(nx_ - 1), float(ny_ - 1), float(nz_ - 1)} * cell_; }

    template <class Tri>
    void build(const std::vector<Tri>& tris, const std::vector<uint32_t>& piece, V3 lo, V3 hi, float cell, float band, Info& info);

    inline bool sample(const V3& p, float& d, V3& g) const {
        const float ux = (p.x - lo_.x) * inv_, uy = (p.y - lo_.y) * inv_, uz = (p.z - lo_.z) * inv_;
        if (!(ux >= 0.0f) || !(uy >= 0.0f) || !(uz >= 0.0f)) return false;
        const int i = int(ux), j = int(uy), k = int(uz);
        if (i >= nx_ - 1 || j >= ny_ - 1 || k >= nz_ - 1) return false;
        const float fx = ux - float(i), fy = uy - float(j), fz = uz - float(k);
        float c[8];
        if (((i & 7) != 7) & ((j & 7) != 7) & ((k & 7) != 7)) {
            const int32_t bl = blk_[(size_t(k >> 3) * size_t(by_) + size_t(j >> 3)) * size_t(bx_) + size_t(i >> 3)];
            if (bl == -1) return false;
            if (bl == -2) {
                d = -band_;
                g = V3{0.0f, 0.0f, 0.0f};
                return true;
            }
            const int8_t* v = &val_[size_t(bl) * 512u + size_t(((k & 7) * kB + (j & 7)) * kB + (i & 7))];
            for (int n = 0; n < 8; ++n) c[n] = float(v[((n >> 2) & 1) * kB * kB + ((n >> 1) & 1) * kB + (n & 1)]) * q_;
        } else {
            int nFar = 0;
            for (int n = 0; n < 8; ++n) {
                const int a = i + (n & 1), b = j + ((n >> 1) & 1), e = k + ((n >> 2) & 1);
                const int32_t bl = blk_[(size_t(e >> 3) * size_t(by_) + size_t(b >> 3)) * size_t(bx_) + size_t(a >> 3)];
                if (bl >= 0) c[n] = float(val_[size_t(bl) * 512u + size_t(((e & 7) * kB + (b & 7)) * kB + (a & 7))]) * q_;
                else if (bl == -1) { c[n] = band_; ++nFar; }
                else c[n] = -band_;
            }
            if (nFar == 8) return false;
        }
        const float gx0 = 1.0f - fx, gy0 = 1.0f - fy, gz0 = 1.0f - fz;
        const float x00 = c[0] * gx0 + c[1] * fx, x10 = c[2] * gx0 + c[3] * fx, x01 = c[4] * gx0 + c[5] * fx, x11 = c[6] * gx0 + c[7] * fx;
        const float y0 = x00 * gy0 + x10 * fy, y1 = x01 * gy0 + x11 * fy;
        d = y0 * gz0 + y1 * fz;
        const float dx0 = (c[1] - c[0]) * gy0 + (c[3] - c[2]) * fy, dx1 = (c[5] - c[4]) * gy0 + (c[7] - c[6]) * fy;
        g = V3{(dx0 * gz0 + dx1 * fz) * inv_, ((x10 - x00) * gz0 + (x11 - x01) * fz) * inv_, (y1 - y0) * inv_};
        return true;
    }

private:
    V3 lo_{};
    float inv_ = 0.0f, cell_ = 0.0f, band_ = 0.0f, q_ = 0.0f;
    int nx_ = 0, ny_ = 0, nz_ = 0;
    int bx_ = 0, by_ = 0, bz_ = 0;
    std::vector<int32_t> blk_;
    std::vector<int8_t> val_;
};

namespace pad_detail {
inline V3 cross3(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 closestOnTri(const V3& p, const V3& a, const V3& b, const V3& c) {
    const V3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;
    const V3 bp = p - b;
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return a + ab * (d1 / (d1 - d3));
    const V3 cp = p - c;
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return a + ac * (d2 / (d2 - d6));
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    const float den = 1.0f / (va + vb + vc);
    return a + ab * (vb * den) + ac * (vc * den);
}
}

template <class Tri>
void PadField::build(const std::vector<Tri>& tris, const std::vector<uint32_t>& piece, V3 lo, V3 hi, float cell, float band, Info& info) {
    const auto t0 = std::chrono::steady_clock::now();
    clear();
    info = Info{};
    if (!(cell > 0.05f) || !(band > cell) || !(hi.x > lo.x) || !(hi.y > lo.y) || !(hi.z > lo.z) || piece.size() != tris.size()) return;
    cell_ = cell;
    inv_ = 1.0f / cell;
    band_ = band;
    q_ = band / 127.0f;
    lo_ = lo;
    nx_ = int(std::ceil((hi.x - lo.x) * inv_)) + 2;
    ny_ = int(std::ceil((hi.y - lo.y) * inv_)) + 2;
    nz_ = int(std::ceil((hi.z - lo.z) * inv_)) + 2;
    if (size_t(nx_) * size_t(ny_) * size_t(nz_) > 64u * 1024u * 1024u) { clear(); return; }
    bx_ = (nx_ + kB - 1) / kB;
    by_ = (ny_ + kB - 1) / kB;
    bz_ = (nz_ + kB - 1) / kB;
    const size_t nBlk = size_t(bx_) * size_t(by_) * size_t(bz_);
    std::vector<int32_t> slot(nBlk, -1);
    std::vector<float> dist;
    auto bIndex = [&](int i, int j, int k) { return (size_t(k >> 3) * size_t(by_) + size_t(j >> 3)) * size_t(bx_) + size_t(i >> 3); };
    auto local = [&](int i, int j, int k) { return size_t(((k & 7) * kB + (j & 7)) * kB + (i & 7)); };
    const V3 boxLo = lo_, boxHi = lo_ + V3{float(nx_ - 1), float(ny_ - 1), float(nz_ - 1)} * cell_;

    for (const Tri& t : tris) {
        const V3 tl{std::min(t.a.x, std::min(t.b.x, t.c.x)) - band, std::min(t.a.y, std::min(t.b.y, t.c.y)) - band,
                    std::min(t.a.z, std::min(t.b.z, t.c.z)) - band};
        const V3 th{std::max(t.a.x, std::max(t.b.x, t.c.x)) + band, std::max(t.a.y, std::max(t.b.y, t.c.y)) + band,
                    std::max(t.a.z, std::max(t.b.z, t.c.z)) + band};
        if (!finite(tl) || !finite(th) || th.x < boxLo.x || tl.x > boxHi.x || th.y < boxLo.y || tl.y > boxHi.y || th.z < boxLo.z || tl.z > boxHi.z) continue;
        const V3 nrm = pad_detail::cross3(t.b - t.a, t.c - t.a);
        const float nl = len(nrm);
        const V3 un = nl > 1e-12f ? nrm * (1.0f / nl) : V3{0.0f, 0.0f, 0.0f};

        const V3 sc = (t.a + t.b + t.c) * (1.0f / 3.0f);
        const float sr = std::sqrt(std::max(dot(t.a - sc, t.a - sc), std::max(dot(t.b - sc, t.b - sc), dot(t.c - sc, t.c - sc)))) + band;
        const float sr2 = sr * sr;
        ++info.tris;
        const int i0 = std::max(0, int(std::ceil((tl.x - lo_.x) * inv_))), i1 = std::min(nx_ - 1, int(std::floor((th.x - lo_.x) * inv_)));
        const int j0 = std::max(0, int(std::ceil((tl.y - lo_.y) * inv_))), j1 = std::min(ny_ - 1, int(std::floor((th.y - lo_.y) * inv_)));
        const int k0 = std::max(0, int(std::ceil((tl.z - lo_.z) * inv_))), k1 = std::min(nz_ - 1, int(std::floor((th.z - lo_.z) * inv_)));

        for (int k = k0; k <= k1; ++k) {
            const float pz = lo_.z + float(k) * cell_, dz = pz - sc.z;
            if (dz * dz >= sr2) continue;
            for (int j = j0; j <= j1; ++j) {
                const float py = lo_.y + float(j) * cell_, dy = py - sc.y;
                const float rem = sr2 - dz * dz - dy * dy;
                if (rem <= 0.0f) continue;
                const float hw = std::sqrt(rem);
                float xa = sc.x - hw, xb = sc.x + hw;
                if (nl > 1e-12f) {
                    const float c = un.y * (py - t.a.y) + un.z * (pz - t.a.z) - un.x * t.a.x;
                    if (std::fabs(un.x) > 1e-6f) {
                        float s0 = (-band - c) / un.x, s1 = (band - c) / un.x;
                        if (s0 > s1) std::swap(s0, s1);
                        xa = std::max(xa, s0);
                        xb = std::min(xb, s1);
                    } else if (std::fabs(c) >= band) {
                        continue;
                    }
                }
                const int ia = std::max(i0, int(std::ceil((xa - lo_.x) * inv_))), ib = std::min(i1, int(std::floor((xb - lo_.x) * inv_)));
                for (int i = ia; i <= ib; ++i) {
                    const V3 p{lo_.x + float(i) * cell_, py, pz};
                    const V3 q = pad_detail::closestOnTri(p, t.a, t.b, t.c) - p;
                    const float d2 = dot(q, q);
                    if (!(d2 < band * band)) continue;
                    const size_t b = bIndex(i, j, k);
                    if (slot[b] < 0) {
                        slot[b] = int32_t(dist.size() / 512u);
                        dist.resize(dist.size() + 512u, band * band);
                    }
                    float& v = dist[size_t(slot[b]) * 512u + local(i, j, k)];
                    v = std::min(v, d2);
                }
            }
        }
    }

    const float jx = 0.01234f * cell_, jy = 0.03711f * cell_;
    std::vector<std::vector<std::pair<float, uint32_t>>> col(size_t(nx_) * size_t(ny_));
    for (size_t ti = 0; ti < tris.size(); ++ti) {
        const Tri& t = tris[ti];
        const float minx = std::min(t.a.x, std::min(t.b.x, t.c.x)), maxx = std::max(t.a.x, std::max(t.b.x, t.c.x));
        const float miny = std::min(t.a.y, std::min(t.b.y, t.c.y)), maxy = std::max(t.a.y, std::max(t.b.y, t.c.y));
        const float maxz = std::max(t.a.z, std::max(t.b.z, t.c.z));
        if (!std::isfinite(minx + maxx + miny + maxy + maxz)) continue;
        const int i0 = std::max(0, int(std::ceil((minx - jx - lo_.x) * inv_))), i1 = std::min(nx_ - 1, int(std::floor((maxx - jx - lo_.x) * inv_)));
        const int j0 = std::max(0, int(std::ceil((miny - jy - lo_.y) * inv_))), j1 = std::min(ny_ - 1, int(std::floor((maxy - jy - lo_.y) * inv_)));
        if (i0 > i1 || j0 > j1) continue;
        const float ax = t.b.x - t.a.x, ay = t.b.y - t.a.y, bxv = t.c.x - t.a.x, byv = t.c.y - t.a.y;
        const float det = ax * byv - ay * bxv;
        if (std::fabs(det) < 1e-10f) continue;
        const float idet = 1.0f / det;
        for (int j = j0; j <= j1; ++j)
            for (int i = i0; i <= i1; ++i) {
                const float px = lo_.x + float(i) * cell_ + jx - t.a.x, py = lo_.y + float(j) * cell_ + jy - t.a.y;
                const float u = (px * byv - py * bxv) * idet, v = (ax * py - ay * px) * idet;
                if (u < 0.0f || v < 0.0f || u + v > 1.0f) continue;
                col[size_t(j) * size_t(nx_) + size_t(i)].emplace_back(t.a.z + (t.b.z - t.a.z) * u + (t.c.z - t.a.z) * v, piece[ti]);
            }
    }

    std::vector<std::vector<float>> span(col.size());
    for (size_t c = 0; c < col.size(); ++c) {
        auto& cr = col[c];
        if (cr.empty()) continue;
        std::sort(cr.begin(), cr.end(), [](const auto& a, const auto& b) { return a.second != b.second ? a.second < b.second : a.first > b.first; });
        for (size_t k = 0; k < cr.size();) {
            size_t e = k;
            while (e < cr.size() && cr[e].second == cr[k].second) ++e;
            for (size_t m = k; m + 1 < e; m += 2) {
                span[c].push_back(cr[m].first);
                span[c].push_back(cr[m + 1].first);
            }
            k = e;
        }
        cr.clear();
        cr.shrink_to_fit();
    }

    blk_.assign(nBlk, -1);
    uint32_t used = 0;
    for (size_t b = 0; b < nBlk; ++b)
        if (slot[b] >= 0) blk_[b] = int32_t(used++);
    val_.assign(size_t(used) * 512u, 0);
    auto insideAt = [&](int i, int j, float z) {
        const std::vector<float>& c = span[size_t(j) * size_t(nx_) + size_t(i)];
        for (size_t k = 0; k + 1 < c.size(); k += 2)
            if (z < c[k] && z > c[k + 1]) return true;
        return false;
    };
    for (int bk = 0; bk < bz_; ++bk)
        for (int bj = 0; bj < by_; ++bj)
            for (int bi = 0; bi < bx_; ++bi) {
                const size_t b = (size_t(bk) * size_t(by_) + size_t(bj)) * size_t(bx_) + size_t(bi);
                if (slot[b] < 0) {
                    const int i = std::min(bi * kB + kB / 2, nx_ - 1), j = std::min(bj * kB + kB / 2, ny_ - 1), k = std::min(bk * kB + kB / 2, nz_ - 1);
                    if (insideAt(i, j, lo_.z + float(k) * cell_)) { blk_[b] = -2; ++info.inside; }
                    continue;
                }
                const float* src = &dist[size_t(slot[b]) * 512u];
                int8_t* dst = &val_[size_t(blk_[b]) * 512u];
                for (int k = bk * kB; k < std::min(bk * kB + kB, nz_); ++k)
                    for (int j = bj * kB; j < std::min(bj * kB + kB, ny_); ++j)
                        for (int i = bi * kB; i < std::min(bi * kB + kB, nx_); ++i) {
                            const size_t l = local(i, j, k);
                            const float dl = std::sqrt(src[l]);
                            const float s = insideAt(i, j, lo_.z + float(k) * cell_) ? -dl : dl;
                            dst[l] = int8_t(std::lround(std::clamp(s / band_, -1.0f, 1.0f) * 127.0f));
                        }
            }
    info.blocks = used;
    info.bytes = bytes();
    info.ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}
