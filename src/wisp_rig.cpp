// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "wisp_rig.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>

namespace hs {
namespace {
template <class T>
bool rd(const std::string& d, size_t& p, T& v) {
    if (p + sizeof(T) > d.size()) return false;
    std::memcpy(&v, d.data() + p, sizeof(T));
    p += sizeof(T);
    return true;
}
V3 cross(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V3 normed(const V3& a, const V3& fallback) { const float l = len(a); return l > 1e-8f ? a * (1.0f / l) : fallback; }
}

std::string wispBoneName(uint32_t w, uint32_t b) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "HS Wisp %03u %u", w, b);
    return buf;
}

bool loadWispRig(const std::string& path, WispRig& r, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "sidecar not found: " + path; return false; }
    const std::string d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t p = 0;
    if (d.size() < 16 || std::memcmp(d.data(), "HSW1", 4) != 0) { err = "not a HSW1 sidecar"; return false; }
    p = 4;
    bool ok = rd(d, p, r.wisps) && rd(d, p, r.points) && rd(d, p, r.bones);
    if (!ok || r.wisps == 0 || r.wisps > 1000 || r.points < 3 || r.points > 64 || r.bones == 0 || r.bones > 8) {
        err = "sidecar header out of range"; return false;
    }
    r.boneStart.resize(r.bones);
    for (auto& v : r.boneStart) ok &= rd(d, p, v);
    uint32_t nc = 0;
    ok &= rd(d, p, nc);
    if (!ok || nc == 0 || nc > 256) { err = "sidecar card bone count out of range"; return false; }
    r.cardBones.resize(nc);
    for (auto& s : r.cardBones) {
        uint16_t l = 0;
        if (!rd(d, p, l) || p + l > d.size()) { err = "sidecar truncated (names)"; return false; }
        s.assign(d.data() + p, l);
        p += l;
    }
    const size_t WP = size_t(r.wisps) * r.points, WB = size_t(r.wisps) * r.bones;
    r.centre.resize(WP);
    r.cardSkin.resize(WP);
    for (size_t i = 0; i < WP; ++i) {
        float c[3]; uint8_t bi[4]; float w[4];
        for (float& x : c) ok &= rd(d, p, x);
        for (uint8_t& x : bi) ok &= rd(d, p, x);
        for (float& x : w) ok &= rd(d, p, x);
        r.centre[i] = {c[0], c[1], c[2]};
        for (int k = 0; k < 4; ++k) {
            r.cardSkin[i].bone[k] = bi[k] < nc ? bi[k] : 0;
            r.cardSkin[i].w[k] = (bi[k] < nc && std::isfinite(w[k])) ? w[k] : 0.0f;
        }
    }
    r.bindR.resize(WB);
    r.bindO.resize(WB);
    for (size_t i = 0; i < WB; ++i) {
        for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) ok &= rd(d, p, r.bindR[i].m[a][b]);
        float o[3];
        for (float& x : o) ok &= rd(d, p, x);
        r.bindO[i] = {o[0], o[1], o[2]};
    }
    if (!ok || p != d.size()) { err = "sidecar size mismatch"; return false; }
    for (size_t i = 0; i < nc; ++i) if (r.cardBones[i] == "NPC Head [Head]") r.headCard = int32_t(i);
    if (r.headCard < 0) { err = "sidecar has no NPC Head [Head] card bone"; return false; }
    for (uint32_t b = 0; b < r.bones; ++b)
        if (r.boneStart[b] >= r.points || (b && r.boneStart[b] <= r.boneStart[b - 1])) { err = "sidecar bone starts invalid"; return false; }
    return true;
}

bool initWispSim(const WispRig& r, StrandSim& sim, std::string& err) {
    Layout L{r.wisps, r.points, r.wisps};
    std::vector<V3> verts(size_t(r.wisps) * r.points * 2);
    for (size_t i = 0; i < r.centre.size(); ++i) {
        verts[2 * i] = r.centre[i] - V3{0.01f, 0, 0};
        verts[2 * i + 1] = r.centre[i] + V3{0.01f, 0, 0};
    }
    return sim.init(L, verts, r.cardSkin, uint32_t(r.headCard), err);
}

void computeWispBones(const WispRig& r, const StrandSim& sim, const std::vector<M34>& mats, float drawScale,
                      std::vector<M34>& out) {
    const uint32_t P = r.points, B = r.bones;
    out.resize(size_t(r.wisps) * B);
    for (uint32_t w = 0; w < r.wisps; ++w) {
        V3 chainEnd{};
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t j0 = r.boneStart[b], j1 = (b + 1 < B) ? r.boneStart[b + 1] : P - 1;
            const V3 t0 = sim.target(w, j0), t1 = sim.target(w, j1);
            const V3 s0 = t0 + sim.offset(w, j0) * drawScale, s1 = t1 + sim.offset(w, j1) * drawScale;
            const V3 x0 = b == 0 ? s0 : chainEnd;
            const V3 x1 = x0 + normed(s1 - s0, normed(t1 - t0, {0, 0, -1})) * len(t1 - t0);
            chainEnd = x1;

            M34 M = M34::zero();
            const PointSkin& sk = r.cardSkin[size_t(w) * P + j0];
            float ws = 0;
            for (int k = 0; k < 4; ++k)
                if (sk.w[k] > 0 && sk.bone[k] < mats.size()) { M.addScaled(mats[sk.bone[k]], sk.w[k]); ws += sk.w[k]; }
            if (ws < 1e-4f) M = mats[r.headCard];

            const M3& R0 = r.bindR[size_t(w) * B + b];
            V3 col[3];
            for (int c = 0; c < 3; ++c) {
                const V3 a{R0.m[0][c], R0.m[1][c], R0.m[2][c]};
                col[c] = {M.m[0][0] * a.x + M.m[0][1] * a.y + M.m[0][2] * a.z, M.m[1][0] * a.x + M.m[1][1] * a.y + M.m[1][2] * a.z,
                          M.m[2][0] * a.x + M.m[2][1] * a.y + M.m[2][2] * a.z};
            }
            const float det = dot(col[0], cross(col[1], col[2]));
            const float sc = std::isfinite(det) && det > 1e-9f ? std::cbrt(det) : 1.0f;
            const V3 e0 = normed(col[0], {1, 0, 0});
            const V3 e1 = normed(col[1] - e0 * dot(col[1], e0), {0, 1, 0});
            const V3 e2 = cross(e0, e1);

            const V3 a = normed(t1 - t0, e0), bb = normed(x1 - x0, a);
            const V3 ax = cross(a, bb);
            const float sn = len(ax), cs = std::clamp(dot(a, bb), -1.0f, 1.0f);
            float Rm[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
            if (sn > 1e-6f) {
                const V3 k = ax * (1.0f / sn);
                const float kk[3] = {k.x, k.y, k.z};
                const float K[3][3] = {{0, -k.z, k.y}, {k.z, 0, -k.x}, {-k.y, k.x, 0}};
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) Rm[i][j] = (i == j ? cs : 0.0f) + sn * K[i][j] + (1.0f - cs) * kk[i] * kk[j];
            }
            const V3 E[3] = {e0, e1, e2};
            M34& o = out[size_t(w) * B + b];
            for (int i = 0; i < 3; ++i) {
                for (int c = 0; c < 3; ++c) {
                    const float ec[3] = {E[c].x, E[c].y, E[c].z};
                    o.m[i][c] = (Rm[i][0] * ec[0] + Rm[i][1] * ec[1] + Rm[i][2] * ec[2]) * sc;
                }
            }
            o.m[0][3] = x0.x; o.m[1][3] = x0.y; o.m[2][3] = x0.z;
        }
    }
}

}
