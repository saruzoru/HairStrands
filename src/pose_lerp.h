// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "strand_sim.h"

#include <cmath>

namespace hs {
namespace poselerp {
struct Quat { float w, x, y, z; };

inline Quat fromRot(const float r[3][3]) {
    Quat q;
    const float tr = r[0][0] + r[1][1] + r[2][2];
    if (tr > 0.0f) {
        const float s = std::sqrt(tr + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (r[2][1] - r[1][2]) / s;
        q.y = (r[0][2] - r[2][0]) / s;
        q.z = (r[1][0] - r[0][1]) / s;
    } else if (r[0][0] > r[1][1] && r[0][0] > r[2][2]) {
        const float s = std::sqrt(1.0f + r[0][0] - r[1][1] - r[2][2]) * 2.0f;
        q.w = (r[2][1] - r[1][2]) / s;
        q.x = 0.25f * s;
        q.y = (r[0][1] + r[1][0]) / s;
        q.z = (r[0][2] + r[2][0]) / s;
    } else if (r[1][1] > r[2][2]) {
        const float s = std::sqrt(1.0f + r[1][1] - r[0][0] - r[2][2]) * 2.0f;
        q.w = (r[0][2] - r[2][0]) / s;
        q.x = (r[0][1] + r[1][0]) / s;
        q.y = 0.25f * s;
        q.z = (r[1][2] + r[2][1]) / s;
    } else {
        const float s = std::sqrt(1.0f + r[2][2] - r[0][0] - r[1][1]) * 2.0f;
        q.w = (r[1][0] - r[0][1]) / s;
        q.x = (r[0][2] + r[2][0]) / s;
        q.y = (r[1][2] + r[2][1]) / s;
        q.z = 0.25f * s;
    }
    return q;
}

inline void toRot(const Quat& q, float r[3][3]) {
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z, wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    r[0][0] = 1.0f - 2.0f * (yy + zz); r[0][1] = 2.0f * (xy - wz);        r[0][2] = 2.0f * (xz + wy);
    r[1][0] = 2.0f * (xy + wz);        r[1][1] = 1.0f - 2.0f * (xx + zz); r[1][2] = 2.0f * (yz - wx);
    r[2][0] = 2.0f * (xz - wy);        r[2][1] = 2.0f * (yz + wx);        r[2][2] = 1.0f - 2.0f * (xx + yy);
}

inline bool split(const M34& m, float& s, float r[3][3]) {
    float len2[3];
    for (int c = 0; c < 3; ++c) len2[c] = m.m[0][c] * m.m[0][c] + m.m[1][c] * m.m[1][c] + m.m[2][c] * m.m[2][c];
    s = (std::sqrt(len2[0]) + std::sqrt(len2[1]) + std::sqrt(len2[2])) * (1.0f / 3.0f);
    if (!(s > 1e-6f) || !std::isfinite(s)) return false;
    for (int i = 0; i < 3; ++i) for (int c = 0; c < 3; ++c) r[i][c] = m.m[i][c] / s;
    const float det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0]) +
                      r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    return det > 0.5f && det < 1.5f;
}

}

inline M34 lerpPose(const M34& a, const M34& b, float f) {
    if (!(f < 1.0f)) return b;
    if (!(f > 0.0f)) return a;
    M34 out;
    float sa, sb, ra[3][3], rb[3][3];
    if (!poselerp::split(a, sa, ra) || !poselerp::split(b, sb, rb)) {
        for (int i = 0; i < 3; ++i) for (int c = 0; c < 4; ++c) out.m[i][c] = a.m[i][c] + (b.m[i][c] - a.m[i][c]) * f;
        return out;
    }
    poselerp::Quat qa = poselerp::fromRot(ra), qb = poselerp::fromRot(rb);
    if (qa.w * qb.w + qa.x * qb.x + qa.y * qb.y + qa.z * qb.z < 0.0f) { qb.w = -qb.w; qb.x = -qb.x; qb.y = -qb.y; qb.z = -qb.z; }
    poselerp::Quat q{qa.w + (qb.w - qa.w) * f, qa.x + (qb.x - qa.x) * f, qa.y + (qb.y - qa.y) * f, qa.z + (qb.z - qa.z) * f};
    const float ql = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (!(ql > 1e-6f)) {
        for (int i = 0; i < 3; ++i) for (int c = 0; c < 4; ++c) out.m[i][c] = a.m[i][c] + (b.m[i][c] - a.m[i][c]) * f;
        return out;
    }
    q.w /= ql; q.x /= ql; q.y /= ql; q.z /= ql;
    float r[3][3];
    poselerp::toRot(q, r);
    const float s = sa + (sb - sa) * f;
    for (int i = 0; i < 3; ++i) {
        for (int c = 0; c < 3; ++c) out.m[i][c] = r[i][c] * s;
        out.m[i][3] = a.m[i][3] + (b.m[i][3] - a.m[i][3]) * f;
    }
    return out;
}

inline V3 lerpV(const V3& a, const V3& b, float f) { return !(f < 1.0f) ? b : a + (b - a) * f; }

inline const Capsule* priorCapsule(const Capsule& now, const Capsule* from, size_t count, size_t hint) {
    auto matches = [&](const Capsule& old) {
        if (old.owner != now.owner || old.part != now.part || old.flags != now.flags) return false;
        const V3 a = old.a - now.a, b = old.b - now.b;
        return dot(a, a) < 900.0f && dot(b, b) < 900.0f && old.r > 0.0f && std::isfinite(old.r);
    };
    if (hint < count && matches(from[hint])) return from + hint;
    if (now.part)
        for (size_t i = 0; i < count; ++i)
            if (matches(from[i])) return from + i;
    return nullptr;
}

inline bool contactPoseMoved(const std::vector<Capsule>& from, const std::vector<Capsule>* now) {
    auto tracked = [](const Capsule& cap) { return cap.part && (cap.flags & (kColHand | kColExternal)); };
    size_t oldCount = 0, newCount = 0;
    for (const auto& cap : from) oldCount += tracked(cap);
    if (now) {
        for (size_t i = 0; i < now->size(); ++i) {
            const Capsule& cap = (*now)[i];
            if (!tracked(cap)) continue;
            ++newCount;
            const Capsule* old = priorCapsule(cap, from.data(), from.size(), i);
            if (!old || std::fabs(old->r - cap.r) > 0.01f) return true;
            const V3 a = old->a - cap.a, b = old->b - cap.b;
            if (dot(a, a) > 0.0004f || dot(b, b) > 0.0004f) return true;
        }
    }
    return oldCount != newCount;
}

inline Capsule lerpCapsule(const Capsule& a, const Capsule& b, float f) {
    if (!(f < 1.0f)) return b;
    Capsule c = b;
    c.a = a.a + (b.a - a.a) * f;
    c.b = a.b + (b.b - a.b) * f;
    c.r = a.r + (b.r - a.r) * f;
    return c;
}

}
