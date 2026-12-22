// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "strand_sim.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hs {
struct SdfTri { V3 a, b, c; };

struct SdfOptions {
    int res = 96;
    float pad = 3.0f;
    float band = 2.0f;

    std::vector<uint8_t> ear;
};

struct SdfInfo {
    uint32_t trisIn = 0;
    uint32_t tris = 0;
    uint32_t verts = 0;
    uint32_t openEdges = 0;
    uint32_t nonManifold = 0;
    uint32_t rewound = 0;
    uint32_t pieces = 0;
    uint32_t droppedPieces = 0;
    uint32_t droppedTris = 0;
    uint32_t caps = 0;
    uint32_t openAfter = 0;
    int nx = 0, ny = 0, nz = 0;
    float voxel = 0.0f;
    float ms = 0.0f;
    float msMesh = 0.0f;
    uint32_t exactNodes = 0;
    uint32_t threads = 1;
    V3 lo{}, hi{};
    uint32_t earTris = 0;
    uint32_t earOuter = 0;
    std::string err;
};

class SdfMesh {
public:

    bool build(const std::vector<SdfTri>& tris, SdfInfo& info, const std::vector<uint8_t>* ear = nullptr);

    float signedDistance(const V3& p, float maxDist = 1e30f, bool* found = nullptr) const;

    bool signedDistanceGrad(const V3& p, float maxDist, float& d, V3& g) const;

    bool segmentEnter(const V3& a, const V3& b, float& t, V3& n) const;
    const V3& lo() const { return lo_; }
    const V3& hi() const { return hi_; }
    size_t triCount() const { return tri_.size(); }

    const std::vector<V3>& vertices() const { return v_; }
    const std::vector<uint32_t>& indices() const { return idx_; }

    bool hasEar() const { return earCount_ > 0; }
    uint8_t earClass(uint32_t tri) const { return tri < ear_.size() ? ear_[tri] : uint8_t(0); }
    const V3& faceNormal(uint32_t tri) const { return fn_[tri]; }

    bool earBox(int side, V3& lo, V3& hi) const;

    bool nearestTri(const V3& p, float maxDist, float& d, uint32_t& tri) const;

    bool segmentCrossesEar(const V3& a, const V3& b) const;

    bool firstCross(const V3& a, const V3& b, float& t, uint32_t& tri) const;

private:
    struct Node { V3 lo, hi; uint32_t left = 0, right = 0, first = 0, count = 0; };
    std::vector<V3> v_;
    std::vector<uint32_t> idx_;
    std::vector<uint32_t> tri_;
    std::vector<V3> fn_;
    std::vector<V3> en_;
    std::vector<V3> vn_;
    std::vector<Node> nodes_;
    V3 lo_{}, hi_{};
    std::vector<uint8_t> ear_;
    uint32_t earCount_ = 0;
    V3 earLo_[2]{}, earHi_[2]{};
    bool earSide_[2]{false, false};
    uint32_t buildNode(std::vector<V3>& cent, uint32_t first, uint32_t count, int depth);
    float nearest(const V3& p, float maxDist, V3& q, V3& N, bool& found, uint32_t* triOut = nullptr) const;

    template <class Fn> void crossings(const V3& a, const V3& b, Fn&& fn) const;
};

class HeadSDF {
public:

    float distance(const V3& p) const;

    float distanceGrad(const V3& p, V3& g) const;
    bool contains(const V3& p) const {
        return p.x >= lo_.x && p.y >= lo_.y && p.z >= lo_.z && p.x <= hi_.x && p.y <= hi_.y && p.z <= hi_.z;
    }
    const V3& lo() const { return lo_; }
    const V3& hi() const { return hi_; }
    float voxel() const { return h_; }
    float band() const { return band_; }
    float pad() const { return pad_; }
    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int nz() const { return nz_; }
    size_t bytes() const { return d_.size() * sizeof(uint16_t); }
    const std::vector<uint16_t>& raw() const { return d_; }

    const SdfMesh* mesh() const { return mesh_.get(); }

private:
    friend std::shared_ptr<HeadSDF> bakeHeadSDF(const std::vector<SdfTri>& tris, const SdfOptions& o, SdfInfo& info);
    float sample(const V3& p, V3* grad) const;
    V3 lo_{}, hi_{};
    float h_ = 1.0f, inv_ = 1.0f, band_ = 3.0f, pad_ = 3.0f;
    int nx_ = 0, ny_ = 0, nz_ = 0;
    std::vector<uint16_t> d_;
    std::shared_ptr<const SdfMesh> mesh_;
};

std::shared_ptr<HeadSDF> bakeHeadSDF(const std::vector<SdfTri>& tris, const SdfOptions& o, SdfInfo& info);

struct SdfBakeJob {
    std::atomic<bool> done{false};
    std::shared_ptr<const HeadSDF> sdf;
    SdfInfo info;
};
std::shared_ptr<SdfBakeJob> bakeHeadSDFAsync(std::vector<SdfTri> tris, const SdfOptions& o = {});

struct LiftInfo {
    uint32_t points = 0;
    uint32_t inside = 0;
    uint32_t lifted = 0;
    uint32_t left = 0;
    uint32_t skipped = 0;
    float deepest = 0.0f;
    float lowestAfter = 0.0f;
    float maxMoved = 0.0f;
};
void liftOutOfMesh(std::vector<V3>& pts, const SdfMesh& mesh, float clearance, float reach, int iters, float maxMove,
                   LiftInfo& info);

constexpr float kCapClearance = 0.03f;
constexpr float kCapReach = 2.0f;
constexpr int kCapIters = 12;
constexpr float kCapMaxMove = 1.5f;

}
