// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "split_draw.h"
#include "split_sim.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hs::split {
struct Page {
    uint32_t ribbons = 0, points = 0;
    std::vector<float> verts;
    std::vector<uint8_t> nbt;
    std::vector<float> uv;
    std::vector<uint32_t> col;
    std::vector<uint8_t> dirty;
    std::vector<int32_t> strand;
    uint32_t drawn = 0;
    uint32_t version = 0;
    void init(uint32_t ribbonsIn, uint32_t pointsIn);
};

class SplitHair {
public:
    static constexpr uint32_t kMostPages = 4;
    static constexpr uint8_t kWait = 3;

    struct See {
        int parts = 2;
        Sliders sliders;
        Sight sight;
        bool shown = true;
        const std::vector<uint8_t>* cuts = nullptr;
        const std::vector<uint8_t>* whole = nullptr;
    };
    struct Look2 {
        const std::vector<float>* uv = nullptr;
        const std::vector<uint32_t>* col = nullptr;
        const std::vector<uint32_t>* colOne = nullptr;
    };

    void init(const StrandSim& sim, const M34& skinToHead, const HangMarks* marks, bool atOnce);
    void setPages(std::vector<std::shared_ptr<Page>> pages);
    uint32_t pagesWanted() const { return wanted_; }
    size_t pages() const { return pages_.size(); }

    void added(uint32_t serial, bool settled, const std::vector<Hang*>& hangs);
    void frame(StrandSim& sim, const See& see, float seconds);
    void write(StrandSim& sim, const std::vector<M34>& mats, float* dyn, const WriteGuard* guard, const TangentOut* tan,
               const ViewInput* view, V3* layerCentres, float* copy);

    const V3* centreOf(size_t part) const;
    V3* moveOf(size_t part);
    void showAdded(size_t part, bool visible);

    void fill(const StrandSim& sim, const std::vector<M34>& mats, const M34& bone, const std::vector<M34>& addedBone,
              const Look2& main, const std::vector<Look2>& addedLook, bool parallel);
    void queue(StrandSim& sim);

    void stepMain(StrandSim& sim, const std::vector<M34>& mats, float dt, const Params& p, const FrameInput& in);
    void stepAdded(size_t part, Hang& hang, const StrandSim& sim, const std::vector<M34>& mats, float dt, const Params& sp,
                   const HangParams& p, const FrameInput& in, const HangPose& pose);
    const RibbonHand* hand(size_t part);
    void written(size_t part, const Hang& hang, const HangPose& pose, const layers::ShapeOut& out);
    void finish(const StrandSim& sim, float seconds);

    void leave(StrandSim& sim);
    bool open() const { return opening_.open > 0 || main_.drawing.entries() > 0 || strips_ > 0; }
    bool done() const { return off_ > 0.5f && !open(); }
    bool isSplit(size_t strand) const { const auto& t = main_.drawing.handed.turn; return handed_ && strand < t.size() && t[strand].row != 255; }
    const std::vector<uint8_t>& split() const { return split_; }
    const std::vector<V3>* centres() const { return handed_ ? &main_.drawing.handed.centre : nullptr; }
    uint32_t strips() const { return strips_; }
    uint32_t opened() const { return opening_.open; }
    uint32_t without() const { return without_; }
    double planMs() const { return planMs_; }
    std::string stats() const;
    enum { kDrawMain, kDrawAdded, kFillMain, kFillAdded, kBegin, kSideMain, kSideCopy, kEnd, kSpent };
    double spent[kSpent]{};
    const SplitSim& moving() const { return moving_; }

    bool placeOf(int part, uint32_t c, uint32_t i, uint32_t& page, uint32_t& firstVertex, uint32_t& rows, uint32_t& fork) const;
    const std::vector<RibbonTurn>& turns(int part) const { return part < 0 ? main_.drawing.handed.turn : added_[size_t(part)]->drawing.handed.turn; }
    Look look;

private:
    struct Cell { uint16_t page = 0, ribbon = 0; uint8_t row = 0, rows = 0; };
    struct Holds { uint8_t fork = kWhole, end = 0, age = 0; bool uv = false, was = false; };
    struct Kind {
        Carriers now, next;
        PartNumbers numbers, nextNumbers;
        WidthsInUse widths;
        Forks forks;
        PartsDrawing drawing;
        std::vector<uint8_t> draws;
        uint32_t made = 0, length = ~0u, uvSeen = ~0u;
        std::vector<Holds> holds;
        std::vector<Cell> cells;
        uint32_t cellParts = 0;

        Hang* hang = nullptr;
        RibbonsWrite write;
        RibbonHand hand;
        Light light;
        std::vector<V3> move;
        bool busy = false, lit = false, written = false, fresh = false, visible = false, fed = false;
    };
    void sizes(Kind& k);
    void seat(Kind& k, uint8_t* may, bool main);
    void free(Kind& k, uint32_t c);
    bool take(Kind& k, uint32_t c, uint32_t parts);
    void fillKind(Kind& k, const StrandSim* sim, uint32_t rows, const M34* rel, size_t bones, const Look2& look, bool parallel, bool centres);
    void plan(const StrandSim& sim);
    void drop();

    std::vector<std::shared_ptr<Page>> pages_;
    std::vector<std::vector<uint32_t>> used_;
    std::vector<uint8_t> full_;
    std::vector<size_t> hint_;
    uint32_t wanted_ = 1, turn_ = 0, strips_ = 0, without_ = 0;

    M34 skinToHead_{};
    const HangMarks* marks_ = nullptr;
    std::vector<V3> kept_;
    Sliders sliders_;
    Opening opening_;
    Kind main_;
    std::vector<std::unique_ptr<Kind>> added_;
    uint32_t serial_ = 0;
    bool settled_ = true, unseen_ = true, handed_ = false, shown_ = false;
    int parts_ = 0;
    float off_ = 0.0f, real_ = 0.0f;
    MainWrite mainWrite_;
    std::vector<uint8_t> may_, none_, split_;
    bool few_ = false;
    SplitSim moving_;
    uint32_t movingParts_ = 0;
    size_t copies_ = 0;
    std::vector<uint32_t> given_;
    std::vector<const Hang*> hangs_;
    struct Wish {
        int parts = 0;
        uint32_t serial = 0, fix = 0;
        size_t added = 0;
        bool helmet = false;
        bool operator==(const Wish&) const = default;
    } wish_;
    bool asked_ = false, planned_ = false;
    float sinceAsk_ = 0.0f;
    double planMs_ = 0.0;
};

}
