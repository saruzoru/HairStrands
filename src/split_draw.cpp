// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "split_draw.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <execution>

void hsk::split_drawer::split_view(const split_set& set, const RibbonTurn& from, uint first, uint last)
{
	const uint n = last - first + 1, b = set.bones != 0u ? first : 0u, each = set.bones != 0u ? 1u : 0u;
	bool       okay[HS_POINTS];
	for (uint j = 0; j < (each != 0u ? n : 1u); ++j) okay[j] = pOkay[b + j] != 0u;
	static_assert(sizeof(hs::V3) == sizeof(float3) && sizeof(hs::M34) == sizeof(hs_m34) && sizeof(hs::M3) == sizeof(split_m33) &&
		sizeof(hs::RibbonTurn) == sizeof(RibbonTurn) && sizeof(hs::PointSkin) == sizeof(split_skin));
	hs::viewRibbon(n, reinterpret_cast<const hs::V3*>(pMid + first), reinterpret_cast<hs::V3*>(pWide + first), reinterpret_cast<const hs::M34*>(pBone + b),
		reinterpret_cast<const hs::M3*>(pInv + b), okay, each, { set.cam.x, set.cam.y, set.cam.z }, set.face, set.minHalf,
		reinterpret_cast<hs::V3*>(pEye + first), nullptr, reinterpret_cast<const hs::RibbonTurn*>(&from));
}

namespace hs::split {
namespace {
constexpr float  kCloseRate = 2.5f;
constexpr size_t kPiece = 48;

V3 cross(const V3& a, const V3& b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
V3 flush(const V3& a) { return { hsk::hs_flush(a.x), hsk::hs_flush(a.y), hsk::hs_flush(a.z) }; }
void flush(M34& m) { for (auto& row : m.m) for (float& v : row) v = hsk::hs_flush(v); }
template <class T>
hsk::hs_view<hsk::float3> rowsOf(const T* p, size_t n) { return { reinterpret_cast<const hsk::float3*>(p), p ? n : 0 }; }
void flushed(std::vector<float>& to, const std::vector<float>& from)
{
	to.resize(from.size());
	for (size_t i = 0; i < from.size(); ++i) to[i] = hsk::hs_flush(from[i]);
}

}

void Handed::resize(size_t strands, size_t points)
{
	for (auto* v : { &own, &side, &centre, &curl }) v->assign(strands * points, V3{});
	turn.assign(strands, RibbonTurn{});
}

void MainWrite::read(const StrandSim& sim, const std::vector<M34>& mats, const ViewInput* view, const TangentOut* tan, const Carriers& plan)
{
	head = sim.headBone();
	bones.assign(mats.begin(), mats.end());
	for (M34& m : bones) flush(m);

	cam = {};
	face = minHalf = 0.0f;
	if (view && view->mats && view->mats->size() > head && finite(view->cam) && view->focalPx > 1.0f && view->focalPx < 1e6f) {
		cam = flush(view->cam);
		face = hsk::hs_flush(view->faceCamera > 0.0f ? std::min(view->faceCamera, 1.0f) : 0.0f);
		minHalf = hsk::hs_flush((view->minPixelWidth > 0.0f && view->minPixelWidth < 64.0f) ? 0.5f * view->minPixelWidth / view->focalPx : 0.0f);
	}
	light = tan && tan->ownSide && (face > 0.0f || minHalf > 0.0f);
	ahead = hsk::hs_flush(sim.drawnAhead());
	aheadMost = StrandSim::drawnAheadMost();
	scale.resize(plan.n);
	for (uint32_t s = 0; s < plan.n; ++s) scale[s] = hsk::hs_flush(sim.drawnScale(s));
	waves = sim.drawsWaves();
	if (!waves) return;
	wave.resize(size_t(plan.n) * plan.rows);
	std::for_each(std::execution::par, plan.strand.begin(), plan.strand.end(), [&](const uint32_t& of) {
		const size_t s = size_t(&of - plan.strand.data());
		if (plan.fork[s] == kWhole) return;
		const hsk::hs_flush_scope scope;
		for (uint32_t j = plan.fork[s]; j <= plan.end[s]; ++j) wave[s * plan.rows + j] = sim.drawnWave(uint32_t(s), j);
	});
}

void RibbonsWrite::read(const Hang& hang, const HangPose& now, const layers::ShapeOut& out)
{
	const HangPose pose = hang.drawnPose(now);
	bone = pose.shapeBone;
	bone.m[0][3] = bone.m[1][3] = bone.m[2][3] = 0.0f;
	cam = {};
	face = minHalf = 0.0f;
	M3 inv;
	if (pose.view && finite(pose.cam) && pose.focalPx > 1.0f && pose.focalPx < 1e6f && invertLinear(bone, inv)) {
		face = hsk::hs_flush(pose.faceCamera > 0.0f ? std::min(pose.faceCamera, 1.0f) : 0.0f);
		minHalf = hsk::hs_flush((pose.minPixelWidth > 0.0f && pose.minPixelWidth < 64.0f) ? 0.5f * pose.minPixelWidth / pose.focalPx : 0.0f);
		cam = flush(pose.cam - V3{ pose.shapeBone.m[0][3], pose.shapeBone.m[1][3], pose.shapeBone.m[2][3] });
	}
	flush(bone);
	light = out.tan.ownSide && (face > 0.0f || minHalf > 0.0f);
}

bool PartsDrawing::tables(const Carriers& c, const PartNumbers& u, const Look& look, const StrandSim* main)
{
	const hsk::hs_flush_scope scope;
	const size_t              cells = size_t(c.n) * c.rows, own = size_t(c.n) * c.parts;
	bool                      again = n_ != c.n || points_ != c.rows || parts_ != c.parts;
	for (uint32_t i = 0; i < c.n && !again; ++i) again = c.fork[i] != kWhole && c.fork[i] < from_[i];
	if (again) {
		n_ = c.n; points_ = c.rows; parts_ = c.parts;
		from_.resize(n_);
		at_.assign(size_t(n_) + 1, 0);
		for (uint32_t i = 0; i < n_; ++i) {
			from_[i] = uint8_t(std::min<uint32_t>(c.held[i] + (main ? (c.held[i] + 2u < c.end[i] ? 1u : 0u) : 4u), points_ ? points_ - 1 : 0));
			at_[i + 1] = at_[i] + (points_ - from_[i]);
		}
		for (uint32_t k = 0; k < kMaxParts; ++k) {
			strip[k].dyn.assign(k < parts_ ? rows() * 8 : 0, 0.0f);
			strip[k].bytes.assign(k < parts_ ? rows() * 16 : 0, 0);
			strip[k].dirty.assign(k < parts_ ? n_ : 0, 0);
		}
		handed.resize(n_, points_);
		was_.assign(n_, 0);
		keep_.assign(own, hsk::split_keep{});
		splitOpen_.clear();
		splitOpen_.reserve(own);
		pieces_.clear();
		pieces_.reserve(own);
		ones_.assign(own, 1.0f);
		rest_.assign(main ? 0 : own * points_, V3{});
	}
	if (again || planned_ != c.planned) {
		planned_ = c.planned;
		strand_ = c.strand;
		splitPlan_.resize(n_);
		const std::vector<uint8_t>* deep = main && main->deepHidden().size() == cells ? &main->deepHidden() : nullptr;
		for (uint32_t i = 0; i < n_; ++i) {
			const uint32_t e = c.end[i];
			splitPlan_[i] = { c.fork[i], e, deep && e + 1 < points_ && (*deep)[size_t(i) * points_ + e + 1] ? 1u : 0u };
		}
		flushed(splitT_, c.t);
		splitWet_.resize(cells);
		for (size_t i = 0; i < cells; ++i) splitWet_[i] = hsk::hs_flush(std::pow(c.along[i], 1.4f));
		flushed(splitPhase_, u.curlPhase);
		flushed(splitRadius_, u.curlRadius);
		if (main) {
			splitSpread_.resize(c.spread.size());
			for (size_t i = 0; i < c.spread.size(); ++i) splitSpread_[i] = flush(c.spread[i]);
			splitSkin_.resize(cells);
			std::memcpy(splitSkin_.data(), main->pointSkin().data(), cells * sizeof(PointSkin));
			for (hsk::split_skin& s : splitSkin_) for (float* w : { &s.w0, &s.w1, &s.w2, &s.w3 }) *w = hsk::hs_flush(*w);
			splitAxis_.assign(cells, V3{});
			for (uint32_t s = 0; s < n_; ++s) {
				if (c.fork[s] == kWhole) continue;
				for (uint32_t j = c.fork[s]; j <= c.end[s]; ++j) {
					const StrandSim::WetJoin w = main->wetJoin(s, j);
					const V3                 T = cross(w.curlA, w.curlB);
					const float              l = len(T);
					if (w.ok && l > 1e-6f) splitAxis_[size_t(s) * points_ + j] = flush(T * (1.0f / l));
				}
			}
		}
	}
	flushed(splitShare_, c.share);
	if (!main) {
		flushed(beside_, c.side);
		flushed(off_, c.depth);
	}
	splitSet_.apart = hsk::hs_flush(look.apart);
	splitSet_.least = hsk::hs_flush(look.minPixels / 0.75f);
	splitSet_.most = hsk::hs_flush(look.allMost / float(parts_));
	splitSet_.curlPhase = hsk::hs_flush(look.curlPhase);
	splitSet_.curlRadius = hsk::hs_flush(look.curlRadius);
	splitSet_.parts = parts_;
	splitSet_.points = points_;
	return again;
}

void PartsDrawing::list(const Opening& opening, const std::vector<float>* scale)
{
	splitOpen_.clear();
	pieces_.clear();
	for (uint32_t c = 0; c < n_; ++c) {
		const uint32_t fork = splitPlan_[c].fork, row = handed.turn[c].row;
		wrong_ += row != 255 && row != fork;
		if (row == 255 || fork == kWhole) {
			if (was_[c]) {
				const auto* mid = reinterpret_cast<const hsk::float3*>(&handed.centre[size_t(c) * points_]);
				for (uint32_t i = 0; i < parts_; ++i) store(c, i, mid, mid);
				was_[c] = 0;
			}
			continue;
		}
		const uint32_t s = strand_[c], from = uint32_t(splitOpen_.size());
		const float    open = s < opening.f.size() ? hsk::hs_flush(opening.f[s]) : 0.0f, apart = s < opening.m.size() ? hsk::hs_flush(opening.m[s]) : 0.0f;
		for (uint32_t k = 0; k < parts_; ++k) {
			if (second(parts_, k) && !(apart > 0.0f)) continue;
			const uint32_t strips = k + 1 < parts_ && second(parts_, k + 1) && !(apart > 0.0f) ? 2u : 1u;
			splitOpen_.push_back({ c, k, strips, was_[c] ? 0u : 1u, open, apart, scale ? (*scale)[c] : 1.0f });
		}
		was_[c] = 1;
		if (pieces_.empty() || pieces_.back().to - pieces_.back().from >= kPiece) pieces_.push_back({ from, from });
		pieces_.back().to = uint32_t(splitOpen_.size());
	}
}

void PartsDrawing::draw(const MainWrite& w, const Opening& opening, float seconds, const Ways* ways, const Light* light)
{
	list(opening, &w.scale);
	const size_t own = size_t(n_) * parts_, cells = size_t(n_) * points_;
	splitSet_.cam = { w.cam.x, w.cam.y, w.cam.z };
	splitSet_.face = w.face;
	splitSet_.minHalf = w.minHalf;
	splitSet_.ahead = ways ? w.ahead : 0.0f;
	splitSet_.aheadMost = w.aheadMost;
	splitSet_.closeStep = hsk::hs_flush(kCloseRate * std::max(seconds, 0.0f));
	splitSet_.bones = uint32_t(w.bones.size());
	splitSet_.head = w.head;
	splitSet_.waves = w.waves ? 1u : 0u;
	splitSet_.moved = 0u;
	splitBone_ = { reinterpret_cast<const hsk::hs_m34*>(w.bones.data()), w.bones.size() };
	curl_ = rowsOf(w.wave.data(), w.waves ? cells : 0);
	move_ = {};
	splitD_ = rowsOf(ways ? ways->now : splitSpread_.data(), own * points_);
	splitDLast_ = rowsOf(ways ? ways->last : splitSpread_.data(), own * points_);
	splitBack_ = { ways && ways->back ? ways->back : ones_.data(), own };
	run(light, w.light, [](uint32_t) {});
}

void PartsDrawing::draw(const RibbonsWrite& w, const V3* move, const Opening& opening, float seconds, const Ways* ways, const Light* light)
{
	list(opening, nullptr);
	const size_t own = size_t(n_) * parts_, cells = size_t(n_) * points_;
	splitSet_.cam = { w.cam.x, w.cam.y, w.cam.z };
	splitSet_.face = w.face;
	splitSet_.minHalf = w.minHalf;
	splitSet_.ahead = splitSet_.aheadMost = 0.0f;
	splitSet_.closeStep = hsk::hs_flush(kCloseRate * std::max(seconds, 0.0f));
	splitSet_.bones = splitSet_.head = splitSet_.waves = 0u;
	splitSet_.moved = move ? 1u : 0u;
	splitBone_ = { reinterpret_cast<const hsk::hs_m34*>(&w.bone), 1 };
	curl_ = {};
	move_ = rowsOf(move, cells);
	splitD_ = splitDLast_ = rowsOf(rest_.data(), own * points_);
	splitBack_ = { ways && ways->back && !ways->whole ? ways->back : ones_.data(), own };
	M3         toSkin;
	const bool turned = invertLinear(w.bone, toSkin);
	run(light, w.light, [&](uint32_t c) {
		layOnRibbon(c, turned ? &toSkin : nullptr, !(ways && ways->whole));
		if (!ways) return;
		for (size_t k = size_t(c) * parts_, p = k; p < k + parts_; ++p)
			for (size_t j = splitPlan_[c].fork + 1u; j <= splitPlan_[c].end; ++j) rest_[p * points_ + j] += ways->now[p * points_ + j];
	});
}

void PartsDrawing::layOnRibbon(uint32_t c, const M3* toSkin, bool spread)
{
	const size_t   i0 = size_t(c) * points_;
	const uint32_t f = splitPlan_[c].fork, e = splitPlan_[c].end;
	const V3 *     C = &handed.centre[i0], *own = &handed.own[i0], *curl = &handed.curl[i0];
	V3             wave[HS_POINTS], line[HS_POINTS], A{}, B{}, T{};
	bool           waves = false;
	for (uint32_t j = f - 1; j <= e; ++j) {
		wave[j] = toSkin ? toSkin->mul(curl[j]) : V3{};
		line[j] = C[j] - wave[j];
		waves |= dot(wave[j], wave[j]) > 0.0f;
	}
	for (uint32_t j = f; j <= e; ++j) {
		const uint32_t down = std::min(j + 1, e);
		const float    hl = len(own[j]);
		if (hl >= 1e-4f) A = own[j] * (1.0f / hl);
		const V3    b = cross(C[down] - C[j - 1], A);
		const float bl = len(b);
		if (bl > 1e-6f) B = b * (1.0f / bl);
		const V3    along = line[down] - line[j - 1];
		const float al = len(along);
		if (al > 1e-6f) T = along * (1.0f / al);
		if (j == f) continue;
		for (uint32_t k = 0; k < parts_; ++k) {
			const size_t p = size_t(c) * parts_ + k, q = p * points_ + j;
			V3           d = spread ? A * beside_[q] + B * off_[q] : V3{};
			if (waves) {
				const float turns = splitSet_.curlPhase * splitPhase_[p] * splitT_[i0 + j], grow = 1.0f - splitSet_.curlRadius * splitRadius_[p] * splitT_[i0 + j];
				d += (wave[j] * hsk::hs_sin_turns(turns + 0.25f) + cross(T, wave[j]) * hsk::hs_sin_turns(turns)) * grow - wave[j];
			}
			rest_[q] = d;
		}
	}
}

template <class Before>
void PartsDrawing::run(const Light* light, bool lit, Before before)
{
	const auto &turn_ = handed.turn;
	const auto &own_ = handed.own, &side_ = handed.side, &centre_ = handed.centre;
	hsk::split_draw_tables& t = views_;
	t = {};
	Pass pass(nullptr, versions_, "split_draw");
#include "kernel/hs_pass_begin.inc"
#include "kernel/split_draw_tables.inc"
#include "kernel/hs_pass_end.inc"
	const bool ownSide = lit && splitSet_.face > 0.0f;
	std::for_each(std::execution::par, pieces_.begin(), pieces_.end(), [&](const Piece& piece) {
		const hsk::hs_flush_scope scope;
		hsk::split_drawer         d;
		uint32_t                  has = ~0u;
		for (uint32_t at = piece.from; at < piece.to; ++at) {
			const hsk::split_open& one = splitOpen_[at];
			const uint32_t         c = one.strand, p = c * parts_ + one.part;
			if (c != has) {
				before(c);
				d.split_bones(t, c);
				has = c;
			}
			hsk::split_keep& keep = keep_[p];
			d.split_part(t, at, keep);
			const uint32_t i = hsk::split_other(parts_, one.part, keep.turned);
			store(c, i, d.pLow, d.pHigh);
			if (light) shine(c, i, *light, d, d.pAcross, ownSide, lit);
			if (one.strips < 2) continue;

			keep_[p + 1] = keep;
			const uint32_t i2 = hsk::split_other(parts_, one.part + 1, keep.turned);
			store(c, i2, d.pLow2, d.pHigh2);
			if (light) shine(c, i2, *light, d, d.pAcross2, ownSide, lit);
		}
	});
}

void PartsDrawing::store(uint32_t c, uint32_t i, const hsk::float3* low, const hsk::float3* high)
{
	float* v = &strip[i].dyn[at_[c] * 8];
	for (uint32_t j = from_[c]; j < points_; ++j, v += 8) {
		v[0] = low[j].x; v[1] = low[j].y; v[2] = low[j].z;
		v[4] = high[j].x; v[5] = high[j].y; v[6] = high[j].z;
	}
}

void PartsDrawing::shine(uint32_t c, uint32_t i, const Light& light, const hsk::split_drawer& d, const hsk::float3* across, bool ownSide, bool eye)
{
	const uint32_t f = splitPlan_[c].fork, b = from_[c];
	const size_t   i0 = size_t(c) * points_;
	uint8_t*       bytes = &strip[i].bytes[at_[c] * 16];
	float*         dyn = &strip[i].dyn[at_[c] * 8];
	uint8_t        row8[HS_POINTS * 16]{};
	float          rowW[HS_POINTS * 8]{};
	std::memcpy(row8 + size_t(b) * 16, bytes, size_t(points_ - b) * 16);
	hsk::float3 half[HS_POINTS];
	for (uint32_t j = f + 1; j < points_; ++j) half[j] = across[j];
	TangentOut out;
	out.bytes = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(row8) - i0 * 16);
	packStrandTangents(*light.rest, c, reinterpret_cast<const V3*>(d.pMid), reinterpret_cast<const V3*>(half), light.snap, out,
		reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(rowW) - i0 * 32), ownSide ? &handed.own[i0] : nullptr, eye ? reinterpret_cast<const V3*>(d.pEye) : nullptr);

	uint8_t last[16], changed = 0;
	float   lastW[2];
	for (size_t e = 0; e < 2; ++e) {
		std::memcpy(last + e * 8, light.bytes + ((i0 + f) * 2 + e) * light.stride, 8);
		lastW[e] = light.dyn[((i0 + f) * 2 + e) * 4 + 3];
	}
	for (uint32_t j = b; j < points_; ++j, bytes += 16, dyn += 8) {
		if (j > f && hsk::hs_dot(half[j], half[j]) >= 2.5e-13f) {
			std::memcpy(last, row8 + size_t(j) * 16, 16);
			lastW[0] = rowW[j * 8 + 3];
			lastW[1] = rowW[j * 8 + 7];
		}
		dyn[3] = lastW[0];
		dyn[7] = lastW[1];
		if (std::memcmp(bytes, last, 16) == 0) continue;
		changed |= 1;
		for (int q = 0; q < 16; ++q) if (std::abs(int(bytes[q]) - int(last[q])) > 40) changed |= 2;
		std::memcpy(bytes, last, 16);
	}
	if (changed) strip[i].dirty[c] |= changed & 2 ? 2 : 1;
}

bool Forks::step(const Carriers& c, const Opening& opening, const uint8_t* draws, const WidthsInUse& widths)
{
	bool again = !table_ || row_.size() != c.n;
	row_.resize(c.n);
	for (uint32_t i = 0; i < c.n; ++i) {
		const uint32_t s = c.strand[i];
		const bool     splits = c.fork[i] != kWhole && (!draws || draws[i]) && s < opening.f.size() && hsk::hs_flush(opening.f[s]) > 0.0f;
		const uint8_t  row = splits ? c.fork[i] : uint8_t(255);
		again |= row_[i] != row;
		row_[i] = row;
	}
	if (!of_ || widths_ != widths.revision) {
		auto made = std::make_shared<ForkWidths>();
		flushed(made->of, widths.of);
		of_ = std::move(made);
		widths_ = widths.revision;
		again = true;
	}
	if (!again) return false;
	auto made = std::make_shared<ForkTable>();
	made->row = row_;
	made->widths = of_;
	table_ = std::move(made);
	return true;
}

}
