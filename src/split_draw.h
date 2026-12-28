// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "backend.h"
#include "kernel/split_draw.hlsli"
#include "layers.h"
#include "split_rules.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace hs::split {
struct Handed {
	std::vector<V3>         own, side, centre, curl;
	std::vector<RibbonTurn> turn;
	void                    resize(size_t strands, size_t points);
	RibbonHand              main() { return { own.data(), side.data(), nullptr, nullptr, nullptr, turn.data() }; }
	RibbonHand              ribbons() { return { own.data(), side.data(), centre.data(), nullptr, curl.data(), turn.data() }; }
};

struct MainWrite {
	std::vector<M34>   bones;
	uint32_t           head = 0;
	V3                 cam{};
	float              face = 0.0f, minHalf = 0.0f;
	float              ahead = 0.0f;
	float              aheadMost = 0.0f;
	bool               light = false;
	bool               waves = false;
	std::vector<float> scale;
	std::vector<V3>    wave;

	void read(const StrandSim& sim, const std::vector<M34>& mats, const ViewInput* view, const TangentOut* tan, const Carriers& plan);
};

struct RibbonsWrite {
	M34   bone;
	V3    cam{};
	float face = 0.0f, minHalf = 0.0f;
	bool  light = false;
	void  read(const Hang& hang, const HangPose& pose, const layers::ShapeOut& out);
};

struct Ways {
	const V3*    now = nullptr;
	const V3*    last = nullptr;
	const float* back = nullptr;
	bool         whole = false;
};

struct Light {
	const TangentRest* rest = nullptr;
	const uint8_t*     bytes = nullptr;
	size_t             stride = 8;
	const float*       dyn = nullptr;
	bool               snap = true;
};

struct Strip {
	std::vector<float>   dyn;
	std::vector<uint8_t> bytes;
	std::vector<uint8_t> dirty;
};

class PartsDrawing {
public:
	Handed handed;

	bool tables(const Carriers& plan, const PartNumbers& numbers, const Look& look, const StrandSim* main);

	void draw(const MainWrite& w, const Opening& opening, float realSeconds, const Ways* ways = nullptr, const Light* light = nullptr);

	void draw(const RibbonsWrite& w, const V3* move, const Opening& opening, float realSeconds, const Ways* ways = nullptr, const Light* light = nullptr);

	uint32_t firstRow(size_t c) const { return from_[c]; }
	size_t   rowAt(size_t c) const { return at_[c]; }
	size_t   rows() const { return at_.empty() ? 0 : at_.back(); }

	Strip    strip[kMaxParts];
	const float* corners(size_t i, size_t c, size_t row) const { return &strip[i].dyn[(at_[c] + row - from_[c]) * 8]; }
	size_t   entries() const { return splitOpen_.size(); }
	uint32_t wrong() const { return wrong_; }

	const hsk::split_draw_tables&        views() const { return views_; }
	const std::vector<hsk::split_open>&  open() const { return splitOpen_; }
	const std::vector<hsk::split_keep>&  kept() const { return keep_; }

private:
	struct Piece { uint32_t from, to; };
	void list(const Opening& opening, const std::vector<float>* scale);
	template <class Before>
	void run(const Light* light, bool lit, Before before);
	void store(uint32_t c, uint32_t i, const hsk::float3* low, const hsk::float3* high);
	void shine(uint32_t c, uint32_t i, const Light& light, const hsk::split_drawer& d, const hsk::float3* across, bool ownSide, bool eye);
	void layOnRibbon(uint32_t c, const M3* toSkin, bool spread);

	uint32_t              n_ = 0, points_ = 0, parts_ = 0, planned_ = 0, wrong_ = 0;
	std::vector<uint8_t>  from_;
	std::vector<size_t>   at_;
	std::vector<uint32_t> strand_;
	std::vector<float>    beside_, off_;
	std::vector<Piece>    pieces_;
	std::vector<uint8_t>  was_;
	std::vector<hsk::split_keep> keep_;

	Versions                     versions_;
	hsk::split_draw_tables       views_;
	hsk::split_set               splitSet_{};
	std::vector<hsk::split_open> splitOpen_;
	std::vector<hsk::split_plan> splitPlan_;
	std::vector<hsk::split_skin> splitSkin_;
	std::vector<float>           splitT_, splitWet_, splitPhase_, splitRadius_, splitShare_, ones_;
	std::vector<V3>              splitAxis_, splitSpread_;
	std::vector<V3>              rest_;
	hsk::hs_view<hsk::hs_m34>    splitBone_;
	hsk::hs_view<hsk::float3>    curl_, move_, splitD_, splitDLast_;
	hsk::hs_view<float>          splitBack_;
};

class Forks {
public:

	bool step(const Carriers& plan, const Opening& opening, const uint8_t* draws, const WidthsInUse& widths);
	const std::shared_ptr<const ForkTable>& table() const { return table_; }

private:
	std::shared_ptr<const ForkTable>  table_;
	std::shared_ptr<const ForkWidths> of_;
	std::vector<uint8_t>              row_;
	uint32_t                          widths_ = 0;
};

}
