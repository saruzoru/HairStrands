// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "head_sdf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace hs {
namespace {
inline V3 crossV(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline V3 minV(const V3& a, const V3& b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline V3 maxV(const V3& a, const V3& b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
inline V3 unitOr0(const V3& a) { const float l = len(a); return l > 1e-20f ? a * (1.0f / l) : V3{}; }

inline float halfToFloat(uint16_t h) {
    uint32_t bits = ((uint32_t(h) & 0x7FFFu) << 13) + 0x38000000u;
    bits |= (uint32_t(h) & 0x8000u) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t floatToHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t e = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t m = x & 0x7FFFFFu;
    if (e <= 0) return uint16_t(sign);
    if (e >= 31) return uint16_t(sign | 0x7BFFu);
    uint32_t h = (uint32_t(e) << 10) | (m >> 13);
    if (m & 0x1000u) ++h;
    if (h > 0x7BFFu) h = 0x7BFFu;
    return uint16_t(sign | h);
}

inline V3 closestOnTri(const V3& p, const V3& a, const V3& b, const V3& c, int& feat) {
    const V3 ab = b - a, ac = c - a, ap = p - a;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) { feat = 1; return a; }
    const V3 bp = p - b;
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) { feat = 2; return b; }
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) { feat = 4; return a + ab * (d1 / (d1 - d3)); }
    const V3 cp = p - c;
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) { feat = 3; return c; }
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) { feat = 6; return a + ac * (d2 / (d2 - d6)); }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        feat = 5;
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    const float den = va + vb + vc;
    if (!(std::fabs(den) > 1e-30f)) { feat = 1; return a; }
    feat = 0;
    return a + ab * (vb / den) + ac * (vc / den);
}

inline float boxDist2(const V3& p, const V3& lo, const V3& hi) {
    const float dx = std::max({lo.x - p.x, 0.0f, p.x - hi.x});
    const float dy = std::max({lo.y - p.y, 0.0f, p.y - hi.y});
    const float dz = std::max({lo.z - p.z, 0.0f, p.z - hi.z});
    return dx * dx + dy * dy + dz * dz;
}

inline uint64_t edgeKey(uint32_t a, uint32_t b) { return a < b ? (uint64_t(a) << 32) | b : (uint64_t(b) << 32) | a; }

}

bool SdfMesh::build(const std::vector<SdfTri>& tris, SdfInfo& info, const std::vector<uint8_t>* ear) {
    v_.clear(); idx_.clear(); tri_.clear(); fn_.clear(); en_.clear(); vn_.clear(); nodes_.clear();
    ear_.clear(); earCount_ = 0; earSide_[0] = earSide_[1] = false;
    const bool earIn = ear && ear->size() == tris.size();
    std::vector<uint8_t> earK;
    info.trisIn = uint32_t(tris.size());
    if (tris.empty()) { info.err = "no triangles"; return false; }

    constexpr float kCell = 1e-3f, kEps2 = 2e-4f * 2e-4f;
    std::unordered_map<uint64_t, uint32_t> cellHead;
    cellHead.reserve(tris.size() * 2);
    std::vector<uint32_t> chain;
    auto cellHash = [](int64_t x, int64_t y, int64_t z) {
        return uint64_t(x) * 0x9E3779B97F4A7C15ull ^ uint64_t(y) * 0xC2B2AE3D27D4EB4Full ^ uint64_t(z) * 0x165667B19E3779F9ull;
    };
    auto weld = [&](const V3& p) -> int64_t {
        if (!finite(p) || std::fabs(p.x) > 1e5f || std::fabs(p.y) > 1e5f || std::fabs(p.z) > 1e5f) return -1;
        const int64_t cx = int64_t(std::floor(p.x / kCell)), cy = int64_t(std::floor(p.y / kCell)), cz = int64_t(std::floor(p.z / kCell));
        for (int64_t dz = -1; dz <= 1; ++dz)
            for (int64_t dy = -1; dy <= 1; ++dy)
                for (int64_t dx = -1; dx <= 1; ++dx) {
                    auto it = cellHead.find(cellHash(cx + dx, cy + dy, cz + dz));
                    for (uint32_t k = it == cellHead.end() ? ~0u : it->second; k != ~0u; k = chain[k]) {
                        const V3 d = v_[k] - p;
                        if (dot(d, d) <= kEps2) return int64_t(k);
                    }
                }
        const uint32_t id = uint32_t(v_.size());
        v_.push_back(p);
        const uint64_t key = cellHash(cx, cy, cz);
        auto it = cellHead.find(key);
        chain.push_back(it == cellHead.end() ? ~0u : it->second);
        cellHead[key] = id;
        return int64_t(id);
    };
    std::unordered_set<uint64_t> seen;
    seen.reserve(tris.size() * 2);
    for (size_t ti = 0; ti < tris.size(); ++ti) {
        const SdfTri& t = tris[ti];
        const int64_t a = weld(t.a), b = weld(t.b), c = weld(t.c);
        if (a < 0 || b < 0 || c < 0 || a == b || b == c || a == c) continue;
        const V3 n = crossV(v_[size_t(b)] - v_[size_t(a)], v_[size_t(c)] - v_[size_t(a)]);
        if (!(dot(n, n) > 1e-14f)) continue;
        uint32_t s[3] = {uint32_t(a), uint32_t(b), uint32_t(c)};
        std::sort(s, s + 3);
        if (s[2] >= (1u << 21)) continue;
        if (!seen.insert((uint64_t(s[0]) << 42) | (uint64_t(s[1]) << 21) | s[2]).second) continue;
        idx_.push_back(uint32_t(a)); idx_.push_back(uint32_t(b)); idx_.push_back(uint32_t(c));
        earK.push_back(earIn && (*ear)[ti] ? uint8_t(1) : uint8_t(0));
    }
    size_t T = idx_.size() / 3;
    info.tris = uint32_t(T);
    info.verts = uint32_t(v_.size());
    if (T < 4) { info.err = "fewer than 4 usable triangles"; return false; }

    struct Edge { uint32_t t[2] = {0, 0}; int8_t dir[2] = {0, 0}; uint32_t count = 0; V3 nsum{}; };
    std::unordered_map<uint64_t, Edge> edges;
    edges.reserve(T * 2);
    for (size_t t = 0; t < T; ++t)
        for (int k = 0; k < 3; ++k) {
            const uint32_t u = idx_[t * 3 + k], w = idx_[t * 3 + (k + 1) % 3];
            Edge& e = edges[edgeKey(u, w)];
            if (e.count < 2) { e.t[e.count] = uint32_t(t); e.dir[e.count] = u < w ? 1 : -1; }
            ++e.count;
        }

    std::vector<int8_t> flip(T, 0);
    std::vector<int32_t> piece(T, -1);
    std::vector<uint32_t> queue;
    std::vector<std::vector<uint32_t>> pieces;
    auto triEdgeDir = [&](uint32_t t, uint64_t key) -> int {
        for (int k = 0; k < 3; ++k) {
            const uint32_t u = idx_[t * 3 + k], w = idx_[t * 3 + (k + 1) % 3];
            if (edgeKey(u, w) == key) return (u < w ? 1 : -1) * (flip[t] ? -1 : 1);
        }
        return 0;
    };
    for (size_t s = 0; s < T; ++s) {
        if (piece[s] >= 0) continue;
        const int32_t pid = int32_t(pieces.size());
        pieces.emplace_back();
        queue.assign(1, uint32_t(s));
        piece[s] = pid;
        for (size_t qi = 0; qi < queue.size(); ++qi) {
            const uint32_t t = queue[qi];
            pieces.back().push_back(t);
            for (int k = 0; k < 3; ++k) {
                const uint64_t key = edgeKey(idx_[t * 3 + k], idx_[t * 3 + (k + 1) % 3]);
                const Edge& e = edges[key];
                if (e.count != 2) continue;
                const uint32_t nb = e.t[0] == t ? e.t[1] : e.t[0];
                if (piece[nb] >= 0) continue;
                const int dirT = triEdgeDir(t, key);
                const int dirN = e.t[0] == t ? e.dir[1] : e.dir[0];
                flip[nb] = int8_t(dirN == dirT ? 1 : 0);
                piece[nb] = pid;
                queue.push_back(nb);
            }
        }
    }
    auto corner = [&](uint32_t t, int k) -> const V3& {
        const int kk = flip[t] ? (k == 1 ? 2 : (k == 2 ? 1 : 0)) : k;
        return v_[idx_[t * 3 + kk]];
    };
    for (const auto& pc : pieces) {
        V3 c0{};
        for (uint32_t t : pc) c0 += (corner(t, 0) + corner(t, 1) + corner(t, 2)) * (1.0f / 3.0f);
        c0 *= 1.0f / float(pc.size());
        double vol = 0.0;
        for (uint32_t t : pc) vol += double(dot(corner(t, 0) - c0, crossV(corner(t, 1) - c0, corner(t, 2) - c0)));
        if (vol < 0.0) for (uint32_t t : pc) flip[t] = int8_t(flip[t] ^ 1);
    }
    info.pieces = uint32_t(pieces.size());
    info.rewound = 0;
    for (size_t t = 0; t < T; ++t) {
        if (!flip[t]) continue;
        std::swap(idx_[t * 3 + 1], idx_[t * 3 + 2]);
        ++info.rewound;
    }

    {
        size_t largest = 0;
        for (size_t k = 1; k < pieces.size(); ++k)
            if (pieces[k].size() > pieces[largest].size()) largest = k;
        std::vector<uint8_t> keep(T, 1);
        for (size_t k = 0; k < pieces.size(); ++k) {
            if (k == largest) continue;
            std::unordered_set<uint64_t> es;
            size_t open = 0;
            for (uint32_t t : pieces[k])
                for (int q = 0; q < 3; ++q) {
                    const uint64_t key = edgeKey(idx_[t * 3 + q], idx_[t * 3 + (q + 1) % 3]);
                    if (es.insert(key).second && edges[key].count == 1) ++open;
                }
            if (open * 4 > es.size()) {
                for (uint32_t t : pieces[k]) keep[t] = 0;
                ++info.droppedPieces;
                info.droppedTris += uint32_t(pieces[k].size());
            }
        }
        if (info.droppedTris) {
            std::vector<uint32_t> kept;
            std::vector<uint8_t> keptE;
            kept.reserve(idx_.size());
            for (size_t t = 0; t < T; ++t)
                if (keep[t]) {
                    kept.insert(kept.end(), {idx_[t * 3], idx_[t * 3 + 1], idx_[t * 3 + 2]});
                    keptE.push_back(earK[t]);
                }
            idx_.swap(kept);
            earK.swap(keptE);
        }
    }

    {
        std::unordered_map<uint64_t, uint32_t> cnt;
        const size_t T1 = idx_.size() / 3;
        cnt.reserve(T1 * 2);
        for (size_t t = 0; t < T1; ++t)
            for (int k = 0; k < 3; ++k) ++cnt[edgeKey(idx_[t * 3 + k], idx_[t * 3 + (k + 1) % 3])];
        std::unordered_map<uint32_t, std::vector<uint32_t>> out;
        for (size_t t = 0; t < T1; ++t)
            for (int k = 0; k < 3; ++k) {
                const uint32_t u = idx_[t * 3 + k], w = idx_[t * 3 + (k + 1) % 3];
                if (cnt[edgeKey(u, w)] == 1) { out[u].push_back(w); ++info.openEdges; }
            }
        std::vector<uint32_t> loop;
        for (auto& [start, list] : out) {
            while (!list.empty()) {
                loop.assign(1, start);
                uint32_t cur = list.back();
                list.pop_back();
                bool closed = false;
                for (size_t guard = 0; guard < 100000; ++guard) {
                    if (cur == start) { closed = true; break; }
                    auto it = out.find(cur);
                    if (it == out.end() || it->second.empty()) break;
                    loop.push_back(cur);
                    const uint32_t nxt = it->second.back();
                    it->second.pop_back();
                    cur = nxt;
                }
                if (!closed || loop.size() < 3) { info.openAfter += uint32_t(loop.size()); continue; }
                V3 c{};
                for (uint32_t q : loop) c += v_[q];
                c *= 1.0f / float(loop.size());
                const uint32_t ci = uint32_t(v_.size());
                v_.push_back(c);
                for (size_t q = 0; q < loop.size(); ++q) {
                    const uint32_t u = loop[q], w = loop[(q + 1) % loop.size()];
                    idx_.insert(idx_.end(), {w, u, ci});
                    earK.push_back(0);
                }
                ++info.caps;
            }
        }
    }
    const size_t T2 = idx_.size() / 3;
    T = T2;
    edges.clear();
    for (size_t t = 0; t < T; ++t)
        for (int k = 0; k < 3; ++k) ++edges[edgeKey(idx_[t * 3 + k], idx_[t * 3 + (k + 1) % 3])].count;

    fn_.resize(T);
    vn_.assign(v_.size(), V3{});
    for (size_t t = 0; t < T; ++t) {
        const V3& a = v_[idx_[t * 3]];
        const V3& b = v_[idx_[t * 3 + 1]];
        const V3& c = v_[idx_[t * 3 + 2]];
        const V3 n = unitOr0(crossV(b - a, c - a));
        fn_[t] = n;
        const V3* P[3] = {&a, &b, &c};
        for (int k = 0; k < 3; ++k) {
            const V3 e1 = unitOr0(*P[(k + 1) % 3] - *P[k]), e2 = unitOr0(*P[(k + 2) % 3] - *P[k]);
            const float ang = std::acos(std::clamp(dot(e1, e2), -1.0f, 1.0f));
            vn_[idx_[t * 3 + k]] += n * ang;
        }
        for (int k = 0; k < 3; ++k) edges[edgeKey(idx_[t * 3 + k], idx_[t * 3 + (k + 1) % 3])].nsum += n;
    }
    en_.resize(T * 3);
    info.nonManifold = 0;
    for (size_t t = 0; t < T; ++t)
        for (int k = 0; k < 3; ++k) en_[t * 3 + k] = edges[edgeKey(idx_[t * 3 + k], idx_[t * 3 + (k + 1) % 3])].nsum;
    for (const auto& kv : edges)
        if (kv.second.count > 2) ++info.nonManifold;
    info.tris = uint32_t(T);
    info.verts = uint32_t(v_.size());

    ear_.assign(T, 0);
    if (earK.size() == T) {
        for (size_t t = 0; t < T; ++t) {
            if (!earK[t]) continue;
            const V3& a = v_[idx_[t * 3]];
            const V3& b = v_[idx_[t * 3 + 1]];
            const V3& c = v_[idx_[t * 3 + 2]];
            const float cx = (a.x + b.x + c.x) * (1.0f / 3.0f);
            const float s = fn_[t].x * (cx >= 0.0f ? 1.0f : -1.0f);
            ear_[t] = s > 0.3f ? uint8_t(1) : uint8_t(2);
            ++earCount_;
            info.earOuter += ear_[t] == 1;
            const int side = cx < 0.0f ? 0 : 1;
            for (const V3* p : {&a, &b, &c}) {
                if (!earSide_[side]) { earLo_[side] = earHi_[side] = *p; earSide_[side] = true; }
                earLo_[side] = minV(earLo_[side], *p);
                earHi_[side] = maxV(earHi_[side], *p);
            }
        }
    }
    info.earTris = earCount_;

    std::vector<V3> cent(T);
    tri_.resize(T);
    for (size_t t = 0; t < T; ++t) {
        tri_[t] = uint32_t(t);
        cent[t] = (v_[idx_[t * 3]] + v_[idx_[t * 3 + 1]] + v_[idx_[t * 3 + 2]]) * (1.0f / 3.0f);
    }
    nodes_.reserve(T);
    buildNode(cent, 0, uint32_t(T), 0);
    lo_ = nodes_[0].lo;
    hi_ = nodes_[0].hi;
    info.lo = lo_;
    info.hi = hi_;
    return true;
}

uint32_t SdfMesh::buildNode(std::vector<V3>& cent, uint32_t first, uint32_t count, int depth) {
    const uint32_t id = uint32_t(nodes_.size());
    nodes_.push_back({});
    V3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f}, clo = lo, chi = hi;
    for (uint32_t i = first; i < first + count; ++i) {
        const uint32_t t = tri_[i];
        for (int k = 0; k < 3; ++k) { lo = minV(lo, v_[idx_[t * 3 + k]]); hi = maxV(hi, v_[idx_[t * 3 + k]]); }
        clo = minV(clo, cent[t]);
        chi = maxV(chi, cent[t]);
    }
    nodes_[id].lo = lo;
    nodes_[id].hi = hi;
    const V3 ext = chi - clo;
    const int axis = ext.x >= ext.y && ext.x >= ext.z ? 0 : (ext.y >= ext.z ? 1 : 2);
    const float extA = axis == 0 ? ext.x : (axis == 1 ? ext.y : ext.z);
    if (count <= 4 || depth >= 40 || extA < 1e-6f) {
        nodes_[id].first = first;
        nodes_[id].count = count;
        return id;
    }
    const uint32_t mid = first + count / 2;
    std::nth_element(tri_.begin() + first, tri_.begin() + mid, tri_.begin() + first + count, [&](uint32_t a, uint32_t b) {
        return axis == 0 ? cent[a].x < cent[b].x : (axis == 1 ? cent[a].y < cent[b].y : cent[a].z < cent[b].z);
    });
    const uint32_t l = buildNode(cent, first, mid - first, depth + 1);
    const uint32_t r = buildNode(cent, mid, first + count - mid, depth + 1);
    nodes_[id].left = l;
    nodes_[id].right = r;
    return id;
}

float SdfMesh::signedDistance(const V3& p, float maxDist, bool* found) const {
    V3 q, N;
    bool f = false;
    const float d = nearest(p, maxDist, q, N, f);
    if (found) *found = f;
    if (!f) return maxDist;
    return dot(p - q, N) >= 0.0f ? d : -d;
}

bool SdfMesh::signedDistanceGrad(const V3& p, float maxDist, float& d, V3& g) const {
    V3 q, N;
    bool f = false;
    const float u = nearest(p, maxDist, q, N, f);
    if (!f) return false;
    const bool outside = dot(p - q, N) >= 0.0f;
    d = outside ? u : -u;
    if (u > 1e-6f) {
        g = (p - q) * ((outside ? 1.0f : -1.0f) / u);
    } else {
        const float nl = len(N);
        if (!(nl > 1e-6f)) return false;
        g = N * (1.0f / nl);
    }
    return true;
}

bool SdfMesh::segmentEnter(const V3& a, const V3& b, float& tOut, V3& nOut) const {
    if (nodes_.empty() || !finite(a) || !finite(b)) return false;
    const V3 dir = b - a;
    float best = 2.0f;
    uint32_t bestT = ~0u;
    const V3 blo{std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
    const V3 bhi{std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
    uint32_t stack[128];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const Node& nd = nodes_[stack[--sp]];
        if (nd.hi.x < blo.x || nd.hi.y < blo.y || nd.hi.z < blo.z || nd.lo.x > bhi.x || nd.lo.y > bhi.y || nd.lo.z > bhi.z) continue;
        if (nd.count > 0) {
            for (uint32_t i = nd.first; i < nd.first + nd.count; ++i) {
                const uint32_t t = tri_[i];
                const V3& v0 = v_[idx_[t * 3]];
                const V3 e1 = v_[idx_[t * 3 + 1]] - v0, e2 = v_[idx_[t * 3 + 2]] - v0;
                if (dot(dir, fn_[t]) >= 0.0f) continue;
                const V3 pv = crossV(dir, e2);
                const float det = dot(e1, pv);
                if (std::fabs(det) < 1e-12f) continue;
                const float inv = 1.0f / det;
                const V3 tv = a - v0;
                const float u = dot(tv, pv) * inv;
                if (u < 0.0f || u > 1.0f) continue;
                const V3 qv = crossV(tv, e1);
                const float v = dot(dir, qv) * inv;
                if (v < 0.0f || u + v > 1.0f) continue;
                const float tt = dot(e2, qv) * inv;
                if (tt >= 0.0f && tt <= 1.0f && tt < best) { best = tt; bestT = t; }
            }
            continue;
        }
        if (sp + 2 > 128) continue;
        stack[sp++] = nd.left;
        stack[sp++] = nd.right;
    }
    if (bestT == ~0u) return false;
    tOut = best;
    nOut = fn_[bestT];
    return true;
}

float SdfMesh::nearest(const V3& p, float maxDist, V3& outQ, V3& outN, bool& found, uint32_t* triOut) const {
    found = false;
    if (nodes_.empty() || !finite(p)) return maxDist;
    float best2 = maxDist >= 1e18f ? std::numeric_limits<float>::infinity() : maxDist * maxDist;
    uint32_t bestT = ~0u;
    int bestF = 0;
    V3 bestQ{};
    struct Item { uint32_t node; float d2; };
    Item stack[128];
    int sp = 0;
    const float r2 = boxDist2(p, nodes_[0].lo, nodes_[0].hi);
    if (r2 < best2) stack[sp++] = {0, r2};
    while (sp > 0) {
        const Item it = stack[--sp];
        if (it.d2 >= best2) continue;
        const Node& nd = nodes_[it.node];
        if (nd.count > 0) {
            for (uint32_t i = nd.first; i < nd.first + nd.count; ++i) {
                const uint32_t t = tri_[i];
                int f = 0;
                const V3 q = closestOnTri(p, v_[idx_[t * 3]], v_[idx_[t * 3 + 1]], v_[idx_[t * 3 + 2]], f);
                const V3 d = p - q;
                const float d2 = dot(d, d);
                if (d2 < best2) { best2 = d2; bestT = t; bestF = f; bestQ = q; }
            }
            continue;
        }
        const float dl = boxDist2(p, nodes_[nd.left].lo, nodes_[nd.left].hi);
        const float dr = boxDist2(p, nodes_[nd.right].lo, nodes_[nd.right].hi);
        if (sp + 2 > 128) continue;
        if (dl <= dr) {
            if (dr < best2) stack[sp++] = {nd.right, dr};
            if (dl < best2) stack[sp++] = {nd.left, dl};
        } else {
            if (dl < best2) stack[sp++] = {nd.left, dl};
            if (dr < best2) stack[sp++] = {nd.right, dr};
        }
    }
    if (bestT == ~0u) return maxDist;
    found = true;
    outN = bestF == 0 ? fn_[bestT] : (bestF <= 3 ? vn_[idx_[bestT * 3 + bestF - 1]] : en_[bestT * 3 + bestF - 4]);
    outQ = bestQ;
    if (triOut) *triOut = bestT;
    return std::sqrt(best2);
}

bool SdfMesh::earBox(int side, V3& lo, V3& hi) const {
    if (side < 0 || side > 1 || !earSide_[side]) return false;
    lo = earLo_[side];
    hi = earHi_[side];
    return true;
}

bool SdfMesh::nearestTri(const V3& p, float maxDist, float& d, uint32_t& tri) const {
    V3 q, N;
    bool f = false;
    uint32_t t = ~0u;
    const float u = nearest(p, maxDist, q, N, f, &t);
    if (!f || t == ~0u) return false;
    d = dot(p - q, N) >= 0.0f ? u : -u;
    tri = t;
    return true;
}

template <class Fn>
void SdfMesh::crossings(const V3& a, const V3& b, Fn&& fn) const {
    if (nodes_.empty() || !finite(a) || !finite(b)) return;
    const V3 dir = b - a;
    const V3 blo{std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
    const V3 bhi{std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
    uint32_t stack[128];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const Node& nd = nodes_[stack[--sp]];
        if (nd.hi.x < blo.x || nd.hi.y < blo.y || nd.hi.z < blo.z || nd.lo.x > bhi.x || nd.lo.y > bhi.y || nd.lo.z > bhi.z) continue;
        if (nd.count > 0) {
            for (uint32_t i = nd.first; i < nd.first + nd.count; ++i) {
                const uint32_t t = tri_[i];
                const V3& v0 = v_[idx_[t * 3]];
                const V3 e1 = v_[idx_[t * 3 + 1]] - v0, e2 = v_[idx_[t * 3 + 2]] - v0;
                const V3 pv = crossV(dir, e2);
                const float det = dot(e1, pv);
                if (std::fabs(det) < 1e-12f) continue;
                const float inv = 1.0f / det;
                const V3 tv = a - v0;
                const float u = dot(tv, pv) * inv;
                if (u < 0.0f || u > 1.0f) continue;
                const V3 qv = crossV(tv, e1);
                const float v = dot(dir, qv) * inv;
                if (v < 0.0f || u + v > 1.0f) continue;
                const float tt = dot(e2, qv) * inv;
                if (tt >= 0.0f && tt <= 1.0f) fn(tt, t);
            }
            continue;
        }
        if (sp + 2 > 128) continue;
        stack[sp++] = nd.left;
        stack[sp++] = nd.right;
    }
}

bool SdfMesh::segmentCrossesEar(const V3& a, const V3& b) const {
    if (!earCount_) return false;
    bool hit = false;
    crossings(a, b, [&](float, uint32_t t) { hit |= ear_[t] != 0; });
    return hit;
}

bool SdfMesh::firstCross(const V3& a, const V3& b, float& tOut, uint32_t& triOut) const {
    float best = 2.0f;
    uint32_t bestT = ~0u;
    crossings(a, b, [&](float tt, uint32_t t) { if (tt < best) { best = tt; bestT = t; } });
    if (bestT == ~0u) return false;
    tOut = best;
    triOut = bestT;
    return true;
}

float HeadSDF::sample(const V3& p, V3* grad) const {
    const float rx = (p.x - lo_.x) * inv_, ry = (p.y - lo_.y) * inv_, rz = (p.z - lo_.z) * inv_;
    const float mx = float(nx_ - 1), my = float(ny_ - 1), mz = float(nz_ - 1);
    const float gx = std::clamp(rx, 0.0f, mx), gy = std::clamp(ry, 0.0f, my), gz = std::clamp(rz, 0.0f, mz);
    const int ix = std::min(int(gx), nx_ - 2), iy = std::min(int(gy), ny_ - 2), iz = std::min(int(gz), nz_ - 2);
    const float fx = gx - float(ix), fy = gy - float(iy), fz = gz - float(iz);
    const size_t sy = size_t(nx_), sz = size_t(nx_) * size_t(ny_);
    const uint16_t* c = &d_[size_t(iz) * sz + size_t(iy) * sy + size_t(ix)];
    const float c000 = halfToFloat(c[0]), c100 = halfToFloat(c[1]);
    const float c010 = halfToFloat(c[sy]), c110 = halfToFloat(c[sy + 1]);
    const float c001 = halfToFloat(c[sz]), c101 = halfToFloat(c[sz + 1]);
    const float c011 = halfToFloat(c[sz + sy]), c111 = halfToFloat(c[sz + sy + 1]);
    const float x00 = c000 + (c100 - c000) * fx, x10 = c010 + (c110 - c010) * fx;
    const float x01 = c001 + (c101 - c001) * fx, x11 = c011 + (c111 - c011) * fx;
    const float y0 = x00 + (x10 - x00) * fy, y1 = x01 + (x11 - x01) * fy;
    float v = y0 + (y1 - y0) * fz;
    const V3 out = V3{rx < 0.0f ? rx : (rx > mx ? rx - mx : 0.0f), ry < 0.0f ? ry : (ry > my ? ry - my : 0.0f),
                      rz < 0.0f ? rz : (rz > mz ? rz - mz : 0.0f)} * h_;
    const float ol2 = dot(out, out);
    if (grad) {
        if (ol2 > 0.0f) {
            *grad = out * (1.0f / std::sqrt(ol2));
        } else {
            const float dx = ((c100 - c000) * (1.0f - fy) + (c110 - c010) * fy) * (1.0f - fz) +
                             ((c101 - c001) * (1.0f - fy) + (c111 - c011) * fy) * fz;
            const float dy = (x10 - x00) * (1.0f - fz) + (x11 - x01) * fz;
            const float dz = y1 - y0;
            *grad = V3{dx, dy, dz} * inv_;
        }
    }
    if (ol2 > 0.0f) v += std::sqrt(ol2);
    return v;
}

float HeadSDF::distance(const V3& p) const {
    if (d_.empty()) return 1e30f;
    return sample(p, nullptr);
}

float HeadSDF::distanceGrad(const V3& p, V3& g) const {
    g = {};
    if (d_.empty()) return 1e30f;
    V3 gr;
    const float v = sample(p, &gr);
    float gl = len(gr);
    if (!(gl > 0.25f)) {
        const float e = h_;
        gr = V3{sample(p + V3{e, 0, 0}, nullptr) - sample(p - V3{e, 0, 0}, nullptr),
                sample(p + V3{0, e, 0}, nullptr) - sample(p - V3{0, e, 0}, nullptr),
                sample(p + V3{0, 0, e}, nullptr) - sample(p - V3{0, 0, e}, nullptr)} * (0.5f / e);
        gl = len(gr);
        if (!(gl > 0.05f)) return v;
    }
    g = gr * (1.0f / gl);
    return v;
}

std::shared_ptr<HeadSDF> bakeHeadSDF(const std::vector<SdfTri>& tris, const SdfOptions& o, SdfInfo& info) {
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::now();
    info = SdfInfo{};
    auto meshPtr = std::make_shared<SdfMesh>();
    SdfMesh& mesh = *meshPtr;
    if (!mesh.build(tris, info, o.ear.empty() ? nullptr : &o.ear)) {
        info.ms = std::chrono::duration<float, std::milli>(clk::now() - t0).count();
        return nullptr;
    }
    info.msMesh = std::chrono::duration<float, std::milli>(clk::now() - t0).count();
    const int res = std::clamp(o.res, 8, 256);
    const float pad = std::max(o.pad, 0.5f), band = std::max(o.band, 0.5f);
    const V3 lo = mesh.lo() - V3{pad, pad, pad}, hi = mesh.hi() + V3{pad, pad, pad};
    const V3 ext = hi - lo;
    const float maxExt = std::max({ext.x, ext.y, ext.z});
    if (!(maxExt > 1e-3f) || maxExt > 1e4f) { info.err = "mesh bounds unusable"; return nullptr; }
    auto sdf = std::make_shared<HeadSDF>();
    const float h = maxExt / float(res - 1);
    auto nodes = [&](float e) { return std::clamp(int(std::ceil(e / h - 1e-3f)) + 1, 2, res); };
    sdf->nx_ = nodes(ext.x); sdf->ny_ = nodes(ext.y); sdf->nz_ = nodes(ext.z);
    sdf->h_ = h;
    sdf->inv_ = 1.0f / h;
    sdf->band_ = band;
    sdf->pad_ = pad;
    sdf->lo_ = lo;
    sdf->hi_ = lo + V3{float(sdf->nx_ - 1) * h, float(sdf->ny_ - 1) * h, float(sdf->nz_ - 1) * h};
    const int nx = sdf->nx_, ny = sdf->ny_, nz = sdf->nz_;

    int K = 4;
    while (K > 1 && 0.5f * float(K) * h * 1.7320508f >= 0.9f * band) --K;
    const int cx = (nx - 1 + K - 1) / K + 1, cy = (ny - 1 + K - 1) / K + 1, cz = (nz - 1 + K - 1) / K + 1;

    const int nThreads = int(std::clamp(std::thread::hardware_concurrency() / 4u, 1u, 4u));

    auto slices = [&](int count, auto&& fn) {
        std::atomic<int> next{0};
        auto work = [&](int t) { for (int z = next.fetch_add(1); z < count; z = next.fetch_add(1)) fn(z, t); };
        std::vector<std::thread> th;
        if (nThreads > 1 && count >= 8) {
            try {
                th.reserve(size_t(nThreads - 1));
                for (int t = 1; t < nThreads; ++t) th.emplace_back(work, t);
            } catch (...) {
            }
        }
        work(0);
        for (auto& x : th) x.join();
    };
    std::vector<float> coarse(size_t(cx) * cy * cz);
    slices(cz, [&](int z, int) {
        for (int y = 0; y < cy; ++y)
            for (int x = 0; x < cx; ++x)
                coarse[(size_t(z) * cy + y) * cx + x] = mesh.signedDistance(lo + V3{float(x * K), float(y * K), float(z * K)} * h);
    });
    sdf->d_.resize(size_t(nx) * ny * nz);
    std::vector<uint32_t> exactPer(size_t(nThreads), 0);
    slices(nz, [&](int z, int t) {
        const int qz = std::min((z + K / 2) / K, cz - 1);
        for (int y = 0; y < ny; ++y) {
            const int qy = std::min((y + K / 2) / K, cy - 1);
            for (int x = 0; x < nx; ++x) {
                const int qx = std::min((x + K / 2) / K, cx - 1);
                const V3 p = lo + V3{float(x), float(y), float(z)} * h;
                const V3 pc = lo + V3{float(qx * K), float(qy * K), float(qz * K)} * h;
                const float dc = coarse[(size_t(qz) * cy + qy) * cx + qx];
                const float sgn = dc >= 0.0f ? 1.0f : -1.0f;
                float v = sgn * band;
                if (std::fabs(dc) - len(p - pc) <= band) {
                    bool f = false;
                    const float d = mesh.signedDistance(p, band, &f);
                    if (f) v = d;
                    ++exactPer[size_t(t)];
                }
                sdf->d_[(size_t(z) * ny + y) * nx + x] = floatToHalf(std::clamp(v, -band, band));
            }
        }
    });
    uint32_t exact = 0;
    for (uint32_t e : exactPer) exact += e;
    info.threads = uint32_t(nThreads);
    info.nx = nx; info.ny = ny; info.nz = nz;
    info.voxel = h;
    info.exactNodes = exact;
    sdf->mesh_ = std::move(meshPtr);
    info.ms = std::chrono::duration<float, std::milli>(clk::now() - t0).count();
    return sdf;
}

namespace {
struct BakeQueue {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::tuple<std::shared_ptr<SdfBakeJob>, std::vector<SdfTri>, SdfOptions>> q;
    bool started = false;
};
BakeQueue& Queue() {
    static BakeQueue* q = new BakeQueue();
    return *q;
}
void BakeLoop(BakeQueue* bq) {
    for (;;) {
        std::shared_ptr<SdfBakeJob> job;
        std::vector<SdfTri> tris;
        SdfOptions o;
        {
            std::unique_lock lk(bq->m);
            bq->cv.wait(lk, [&] { return !bq->q.empty(); });
            std::tie(job, tris, o) = std::move(bq->q.front());
            bq->q.pop_front();
        }
        if (!job) continue;
        if (job.use_count() > 1) {
            try {
                job->sdf = bakeHeadSDF(tris, o, job->info);
            } catch (...) {
                job->sdf.reset();
                job->info.err = "bake threw an exception";
            }
        } else {
            job->info.err = "abandoned";
        }
        job->done.store(true, std::memory_order_release);
    }
}
}

std::shared_ptr<SdfBakeJob> bakeHeadSDFAsync(std::vector<SdfTri> tris, const SdfOptions& o) {
    auto job = std::make_shared<SdfBakeJob>();
    BakeQueue& bq = Queue();
    {
        std::lock_guard lk(bq.m);
        bq.q.emplace_back(job, std::move(tris), o);
        if (!bq.started) {
            bq.started = true;
            std::thread(BakeLoop, &bq).detach();
        }
    }
    bq.cv.notify_one();
    return job;
}

void liftOutOfMesh(std::vector<V3>& pts, const SdfMesh& mesh, float clearance, float reach, int iters, float maxMove,
                   LiftInfo& info) {
    info = LiftInfo{};
    info.points = uint32_t(pts.size());
    if (mesh.triCount() == 0 || !(clearance > 0.0f)) return;
    float deepest = 1e30f, lowest = 1e30f;
    for (V3& p : pts) {
        if (!finite(p)) continue;
        const V3 p0 = p;
        float d = 0.0f;
        V3 g{};
        if (!mesh.signedDistanceGrad(p, reach, d, g)) continue;
        deepest = std::min(deepest, d);
        if (d < 0.0f) ++info.inside;
        bool moved = false;
        for (int it = 0; it < iters && d < clearance; ++it) {
            p = p + g * (clearance - d);
            moved = true;
            if (!mesh.signedDistanceGrad(p, reach, d, g)) break;
        }
        if (moved) {
            const float mv = len(p - p0);
            if (!finite(p) || mv > maxMove) {
                p = p0;
                ++info.skipped;
                continue;
            }
            ++info.lifted;
            info.maxMoved = std::max(info.maxMoved, mv);
        }
        lowest = std::min(lowest, d);
        if (d < clearance - 0.005f) ++info.left;
    }
    info.deepest = deepest < 1e29f ? deepest : 0.0f;
    info.lowestAfter = lowest < 1e29f ? lowest : 0.0f;
}

}
