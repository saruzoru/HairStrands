// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "strand_sim.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hs::layers {
struct ShapeRec {
    uint32_t firstChild = 0, childCount = 0, vertexCount = 0, triangleCount = 0;
    float rankMin = 0, rankMax = 0;
};
struct ChildRec {
    uint32_t guide[3]{};
    float weight[3]{};
    float sigma[3]{};
    float rank = 0;
    uint16_t shape = 0, flags = 0;
    uint32_t firstVertex = 0;
    uint16_t card = 0;
    float length = 0;
};
struct PointRec {
    V3 offset, halfSide, restT, restA;
    float segLen = 0;
};

constexpr uint32_t kTwistFlag = 1, kClampFlag = 2;

struct Binding {
    uint32_t K = 0, P = 0, N = 0, G = 0, P0 = 0, layer0Verts = 0, flags = 0;
    float rank0 = 0, twistLo = 0.1f, twistHi = 0.25f, clampLo = 0.8f, clampHi = 1.25f;
    std::string tag;
    float check[10]{};
    std::vector<ShapeRec> shapes;
    std::vector<ChildRec> children;
    std::vector<PointRec> points;
    size_t bytes = 0;

    bool parse(const uint8_t* data, size_t size, std::string& err);
    bool load(const std::string& path, std::string& err);

    bool matches(const std::string& liveTag, const Layout& L, uint32_t layer0Verts, const std::vector<V3>& restVerts,
                 std::string& err) const;
};

void guideCheck(const std::vector<V3>& restVerts, uint32_t strands, uint32_t points, float out[10]);

void guidesFromCentres(const std::vector<V3>& centres, const std::vector<PointSkin>& skin, const std::vector<M34>& mats,
                       uint32_t headBone, const M34& layerBone, std::vector<V3>& out);

constexpr float kRankBand = 0.05f;
float rankThreshold(float rank0, float fade);
inline float widthFactor(float rank, float threshold) {
    const float t = (threshold - rank) / kRankBand;
    return t <= 0.0f ? 0.0f : (t >= 1.0f ? 1.0f : t);
}

struct Tail {
    const float* v = nullptr;
    uint32_t points = 0;
    uint8_t code = 0;
    const uint8_t* contact = nullptr;
};
struct EvalParams {
    float s = 1.0f;
    float ws = 1.0f;
    float fade = 1.0f;
    int twist = -1;
    int clamp = -1;

    bool view = false;
    M34 bone{};
    V3 cam{};
    float focalPx = 0.0f, faceCamera = 0.0f, minPixelWidth = 0.0f;
    bool parallel = true;

    const std::vector<PointSkin>* skin = nullptr;
    const std::vector<M34>* mats = nullptr;

    const std::vector<Tail>* tails = nullptr;

    bool legacyExtrapolate = false;

    const HeadSDF* headSdf = nullptr;
    M34 sdfToSkin{};
    uint32_t headBone = 0;
    float headSdfClear = 0.08f;
    bool headSdfHideDeep = false;
};

struct ShapeOut {
    float* dyn4 = nullptr;
    const TangentRest* tanRest = nullptr;
    TangentOut tan{};
    bool snap = true;
};
struct EvalStats {
    uint32_t children = 0;
    uint32_t visible = 0;
    uint32_t clamped = 0;
    uint32_t nonFinite = 0;
    uint32_t cut = 0;
};

class Evaluator {
public:

    bool init(const Binding& b, const std::vector<V3>& restGuides, std::string& err);
    bool ready() const { return b_ != nullptr; }
    const Binding& binding() const { return *b_; }

    EvalStats run(const V3* guides, const EvalParams& p, const ShapeOut* out, V3* centresOut = nullptr,
                  const std::vector<uint32_t>* only = nullptr);

    void shift(const V3* dGuides, const ShapeOut* out, const std::vector<uint8_t>* skip, bool parallel) const;

    void childrenUsing(const std::vector<uint8_t>& strandFlag, std::vector<uint32_t>& out) const;

    bool shapeVisible(uint32_t k, float fade) const;

    uint32_t overrunChildren() const { return overrun_; }
    float overrunMax() const { return overrunMax_; }

    void fitFills(const HeadSDF* head, const M34& toSkin, const std::vector<V3>& guides,
                  const std::vector<uint8_t>& drawn);

    void setEarHide(std::vector<uint8_t> h) { earHide_ = std::move(h); }

    void setTailTrim(std::shared_ptr<const std::vector<uint8_t>> cut) { std::atomic_store(&tailTrim_, std::move(cut)); }
    const std::vector<uint8_t>& earHide() const { return earHide_; }

    void centresFor(const V3* guides, std::vector<V3>& out);

    void drawnPoints(std::vector<uint8_t>& out) const;

private:
    struct Seat {
        uint32_t end = 0;
        float t = 0;
        V3 sample(const V3* g) const { return g[end - 1] + (g[end] - g[end - 1]) * t; }
    };
    std::vector<Seat> seats_;
    std::vector<uint8_t> earHide_;
    std::shared_ptr<const std::vector<uint8_t>> tailTrim_;
    const Binding* b_ = nullptr;
    std::vector<V3> tau_;
    std::vector<V3> restTn_;
    std::vector<uint32_t> order_;
    std::vector<uint8_t> gone_;
    std::vector<uint8_t> jEnd_;
    std::vector<V3> restG_;
    std::vector<V3> restC_;
    std::vector<uint32_t> useOff_, useChild_;
    uint32_t overrun_ = 0;
    float overrunMax_ = 0.0f;
};

void childSkin(const Binding& b, const std::vector<PointSkin>& pointSkin, std::vector<PointSkin>& out);

void guidesForStrands(const std::vector<V3>& centres, const std::vector<PointSkin>& skin, const std::vector<M34>& mats,
                      uint32_t headBone, const M34& bone, const std::vector<uint32_t>& strands, uint32_t P0, std::vector<V3>& io);

struct FollowScratch {
    std::vector<V3> guidesNow, dG;
    std::vector<uint8_t> changed, skip;
    std::vector<uint32_t> redo, strands;
};
struct FollowStats {
    bool ran = false;
    uint32_t changedStrands = 0;
    uint32_t redone = 0;
    float maxMove = 0.0f;
};

FollowStats follow(Evaluator& ev, const std::vector<V3>& runCentres, const std::vector<V3>& runGuides,
                   const std::vector<V3>& drawn, const std::vector<PointSkin>& skin, const std::vector<M34>& runMats,
                   const M34& runBone, const std::vector<M34>& mats, const M34& bone, uint32_t headBone, bool fixBones,
                   const EvalParams& p, const ShapeOut* out, uint32_t pointsPerStrand, FollowScratch& s);

}
