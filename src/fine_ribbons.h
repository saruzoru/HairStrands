// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "strand_sim.h"

#include <emmintrin.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace hs {
struct FineIn {
    uint32_t strands = 0, points = 0;
    const float* dyn = nullptr;
    const uint8_t* bytes = nullptr;
    size_t stride = 8;
    const float* uv = nullptr;
    const uint32_t* col = nullptr;
    const std::vector<PointSkin>* skin = nullptr;
    const std::vector<uint8_t>* from = nullptr;
    const std::vector<uint8_t>* reversed = nullptr;
    const std::vector<M34>* mats = nullptr;
    M34 bone;
    float dt = 0.0f;
    uint32_t turn = 0, turns = 1;
    bool parallel = false;
    void (*each)(void*, uint32_t) = nullptr;
    void* user = nullptr;
    bool on = false;

    const std::vector<uint8_t>* split = nullptr;
    const std::vector<V3>* centre = nullptr;
};

class FineRibbons {
public:
    static constexpr float kEnter = 10.0f, kLeave = 7.0f;
    static constexpr float kHold = 0.75f;
    static constexpr float kEase = 0.25f;
    static constexpr float kSwap = 1.2f;
    static constexpr float kSplit = 0.5f, kSplitAt = 14.0f;
    static constexpr size_t kQuarter = 4;
    static constexpr uint8_t kWait = 3;

    bool init(uint32_t ribbons, uint32_t points);
    void reset();

    void update(const FineIn& in, uint32_t most);

    void collapse(float* dyn) const;
    void collapse(uint32_t k, float* dyn) const;
    static bool bytesNow(uint32_t k, uint32_t turn, uint32_t turns) { return (k / 16 + turn) % turns == 0; }

    uint32_t ribbons() const { return uint32_t(rib_.size()); }
    uint32_t points() const { return points_; }
    uint32_t used() const { return used_; }
    uint32_t shown() const { return shown_; }
    int32_t strandOf(uint32_t k) const { return rib_[k].strand; }
    const std::vector<uint32_t>& asks() const { return asks_; }
    bool drawn(uint32_t k) const { return rib_[k].strand >= 0 && rib_[k].age >= kWait; }
    const std::vector<float>& verts() const { return out_; }
    const std::vector<uint8_t>& tangents() const { return nbt_; }
    const std::vector<float>& uv() const { return uv_; }
    const std::vector<uint32_t>& colours() const { return col_; }

    void settle(const std::vector<float>& now, std::vector<float>& was, const std::vector<int32_t>& id, const std::vector<int32_t>& idWas) const {
        if (was.size() != now.size() || id.size() != idWas.size()) return;
        const size_t n = size_t(points_) * 8;
        for (size_t k = 0; k < id.size() && (k + 1) * n <= now.size(); ++k)
            if (id[k] != idWas[k]) std::memcpy(&was[k * n], &now[k * n], n * 4);
    }
    std::vector<uint8_t>& dirty() { return dirty_; }
    uint32_t version() const { return version_; }

private:
    struct Rib {
        int32_t strand = -1;
        uint8_t to = 0, age = 0;
        bool leaving = false;
        float w = 0.0f, calm = 0.0f, turn = 0.0f, since = 0.0f;
        uint8_t sub[64] = {};
    };
    void build(const FineIn& in, uint32_t k);
    void split(Rib& r, const float* turns) const;
    static float left(const Rib& r, const float* turns);
    bool measure(const FineIn& in, size_t strand, size_t rim, size_t& to, float* turns, float& most, bool whole = true) const;
    void clear(size_t k);
    struct Look { float turn; uint8_t to, can; };
    std::vector<Look> look_;
    std::vector<float> turns_;
    std::vector<uint32_t> runs_;
    struct Rel { __m128 col[4]; };
    std::vector<Rel> rel_;
    std::vector<float> turn_;
    uint32_t tick_ = 0;
    bool on_ = false;
    std::vector<uint32_t> work_, asks_;
    std::vector<Rib> rib_;
    std::vector<int32_t> of_;
    std::vector<float> out_, uv_;
    std::vector<uint8_t> nbt_, dirty_;
    std::vector<uint32_t> col_;
    std::vector<std::pair<float, uint32_t>> wait_;
    uint32_t points_ = 0, used_ = 0, shown_ = 0, version_ = 0, pointsIn_ = 0;
};

}
