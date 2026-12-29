// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "split_sim.h"

#include "split_draw.h"
#include "strand_hang.h"
#include "strand_sim.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <execution>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>

namespace hs {
void StrandSim::changed()
{
	static std::atomic<uint64_t> last{ 0 };
	version_ = ++last;
}

void StrandSim::follow(const StrandSim& main, const SplitPart& part)
{
	static constexpr std::vector<V3> StrandSim::* kRows[] = { &StrandSim::t_, &StrandSim::tPrev_, &StrandSim::tPrev2_, &StrandSim::o_, &StrandSim::oPrev_, &StrandSim::accF_, &StrandSim::shakeAt_,
		&StrandSim::shakeBy_ };
	static constexpr std::vector<float> StrandSim::* kAllow[] = { &StrandSim::handAllow_, &StrandSim::bodyAllow_ };
	static constexpr std::vector<V3> StrandSim::* kGuides[] = { &StrandSim::gT_, &StrandSim::gTPrev_, &StrandSim::gTPrev2_, &StrandSim::gAcc_, &StrandSim::gD_, &StrandSim::gDPrev_, &StrandSim::gX_,
		&StrandSim::gTFrom_, &StrandSim::gDrape_ };
	constexpr size_t nRows = std::size(kRows), nAllow = std::size(kAllow), kO = 3, kOPrev = 4, kShakeAt = 6;
	const size_t     S = main.layout_.strands, P = main.layout_.points, N = S * P;

	std::shared_ptr<Own> own = own_;
	const bool missed = !own || own->was.size() != S || layout_.points != P || calls_ != main.calls_;
	const bool whole = missed || version_ != main.version_;
	if (!own) own = std::make_shared<Own>();
	if (missed) {
		own->was.assign(S, 255);
		own->fresh.assign(S, 0);
	}
	std::vector<V3>      rows[nRows];
	std::vector<float>   allow[nAllow];
	std::vector<uint8_t> shake;
	if (whole) {
		if (!missed) {
			for (size_t a = 0; a < nRows; ++a) rows[a] = std::move(this->*kRows[a]);
			for (size_t a = 0; a < nAllow; ++a) allow[a] = std::move(this->*kAllow[a]);
			shake = std::move(shakeN_);
		}
		*this = main;
		stepCols_ = nullptr;
		clearSdfProbe();
		own_ = own;
	} else {
		needReset_ = main.needReset_;
		pendingKick_ = main.pendingKick_;
		tailTrim_ = std::atomic_load(&main.tailTrim_);
		wkS_ = main.wkS_;
		waterK_ = main.waterK_;
		submerged_ = main.submerged_;
		sLo_ = main.sLo_;
		sHi_ = main.sHi_;
		shellSide_ = main.shellSide_;
		gHangState_ = main.gHangState_;
		for (const auto g : kGuides) this->*g = main.*g;
	}

	own->part = part;
	own->more = false;
	own->open.clear();
	own->lock.assign(lockSeed_.size(), 0);
	const auto lockOf = [&](size_t s) { return s < lock_.size() ? lock_[s] : -1; };
	for (size_t s = 0; s < S; ++s) {
		if (part.fork[s] == 255) continue;
		own->open.push_back(s);
		if (lockOf(s) >= 0) own->lock[size_t(lockOf(s))] = 1;
	}
	for (size_t s = 0; s < S; ++s) {
		const uint8_t f = part.fork[s];
		const bool    open = f != 255, stays = open && own->was[s] == f;
		own->was[s] = f;
		own->fresh[s] = open && (!stays || own->fresh[s]);
		const size_t b = s * P, below = b + f + 1, e = b + P;
		V3           by{};
		if (whole) {
			if (!stays) continue;
			if (rows[kO].size() == N) by = rows[kO][b + f] - o_[b + f];
			for (size_t a = 0; a < nRows; ++a) {
				auto& to = this->*kRows[a];
				if (rows[a].size() == N && to.size() == N) std::copy(rows[a].begin() + below, rows[a].begin() + e, to.begin() + below);
			}
			for (size_t a = 0; a < nAllow; ++a) {
				auto& to = this->*kAllow[a];
				if (allow[a].size() == N && to.size() == N) std::copy(allow[a].begin() + below, allow[a].begin() + e, to.begin() + below);
			}
			if (shake.size() == N && shakeN_.size() == N) std::copy(shake.begin() + below, shake.begin() + e, shakeN_.begin() + below);
		} else {
			if (!open && (lockOf(s) < 0 || !own->lock[size_t(lockOf(s))])) continue;
			if (stays) by = o_[b + f] - main.o_[b + f];
			const size_t to = stays ? below : e;
			for (const auto a : kRows) if ((this->*a).size() == N) std::copy((main.*a).begin() + b, (main.*a).begin() + to, (this->*a).begin() + b);
			for (const auto a : kAllow) if ((this->*a).size() == N) std::copy((main.*a).begin() + b, (main.*a).begin() + to, (this->*a).begin() + b);
			if (shakeN_.size() == N) std::copy(main.shakeN_.begin() + b, main.shakeN_.begin() + to, shakeN_.begin() + b);
		}
		if (by.x == 0.0f && by.y == 0.0f && by.z == 0.0f) continue;
		for (const size_t a : { kO, kOPrev, kShakeAt }) {
			auto& to = this->*kRows[a];
			if (to.size() == N) for (size_t i = below; i < e; ++i) to[i] -= by;
		}
	}
}

const std::vector<size_t>& StrandSim::ownStrands(bool leads)
{
	Own& own = *own_;
	own.first.clear();
	own.after.clear();
	own.run.assign(layout_.strands, 0);
	const auto take = [&](size_t s) {
		const int32_t lead = leads ? lead_[s] : -1;
		if (lead >= 0) own.after.push_back(s);
		const size_t r = lead >= 0 ? size_t(lead) : s;
		if (own.run[r]) return;
		own.run[r] = 1;
		own.first.push_back(r);
	};
	if (!own.more) for (const size_t s : own.open) take(s);
	else for (size_t s = 0; s < layout_.strands; ++s) if (own.part.fork[s] != 255 || (s < lock_.size() && lock_[s] >= 0 && own.lock[size_t(lock_[s])])) take(s);
	return own.first;
}

void StrandSim::ownWaves(size_t s, double seconds, const Params& p, float* seven) const
{
	const SplitPart& a = own_->part;
	const size_t     at = s * a.stride * 4;
	const double     gusts = double(p.gustSpeed) * seconds;
	for (size_t w = 0; w < 4; ++w) {
		const double turns = double(a.freq[at + w]) * (1.0 / 65536.0) * gusts + double(a.phase[at + w]);
		const double was = double(kGustRate[w] * noise_[s].f[w]) * gusts;
		seven[w] = waveVals_[s * 7 + w] + std::clamp(p.windOwn, 0.0f, 0.2f) * (1.0f - p.windShake()) * (std::sin(6.2831853f * float(turns - std::floor(turns))) -
			std::sin(6.2831853f * float(was - std::floor(was)) + noise_[s].ph[w]));
	}
	for (size_t w = 4; w < 7; ++w) seven[w] = waveVals_[s * 7 + w];
}

void StrandSim::ownSpread(const std::vector<M34>& mats, bool reset, bool parallel)
{
	Own&      own = *own_;
	const V3* spread = own.part.spread;
	if (!spread) return;
	const size_t P = layout_.points;
	const auto   lay = [&](size_t s) {
		const V3*  to = spread + s * own.part.stride * P;
		const bool past = own.fresh[s] && !reset;
		own.fresh[s] = 0;
		for (size_t j = size_t(own.part.fork[s]) + 1; j < P; ++j) {
			const size_t i = s * P + j;
			M34          m = M34::zero();
			float        sum = 0.0f;
			if (j >= headRows_[s]) {
				const PointSkin& sk = skin_[i];
				for (int k = 0; k < 4; ++k) {
					if (sk.w[k] <= 0.0f || sk.bone[k] >= mats.size()) continue;
					m.addScaled(mats[sk.bone[k]], sk.w[k]);
					sum += sk.w[k];
				}
			}
			if (sum < 1e-4f) m = mats[headBone_];
			const V3 by = m.point(to[j]) - V3{ m.m[0][3], m.m[1][3], m.m[2][3] };
			tBone_[i] += by;
			if (!past) continue;
			t_[i] += by;
			tPrev_[i] += by;
			tPrev2_[i] += by;
		}
	};
	if (parallel) std::for_each(std::execution::par, own.open.begin(), own.open.end(), lay);
	else std::for_each(own.open.begin(), own.open.end(), lay);
}

void StrandSim::wayFrom(const StrandSim& main, uint32_t s, uint32_t fork, V3* now, V3* last) const
{
	const size_t P = layout_.points, b = size_t(s) * P, f = b + fork;
	const V3     atNow = o_[f] - main.o_[f], atLast = oPrev_[f] - main.oPrev_[f];
	for (size_t j = 0; j < P; ++j) {
		now[j] = last[j] = V3{};
		if (j <= fork) continue;
		const size_t i = b + j;
		const V3     card = t_[i] - main.t_[i];
		now[j] = main.inv_[i].mul(card + (o_[i] - main.o_[i] - atNow));
		last[j] = main.inv_[i].mul(card + (oPrev_[i] - main.oPrev_[i] - atLast));
	}
}

}

namespace hs::split {
namespace {
constexpr float kDeep = 0.3f;
constexpr float kPatience = 1.0f;
constexpr float kCaught = 0.3f;
constexpr float kStill = 1.8f;
constexpr float kReturn = 0.3f;

constexpr float kKeep = 0.3f;
constexpr float kStride = 0.75f;
constexpr float kFollow = 0.025f;
constexpr float kSettle = 0.3f;
constexpr float kFastest = 36.0f;
constexpr float kLonger = 1.8f, kSlack = 0.2f;
constexpr float kMore = 2.0f;
constexpr float kDip = 0.1f;

template <class F>
void each(const std::vector<uint32_t>& list, F f) { std::for_each(std::execution::par, list.begin(), list.end(), f); }

void count(std::vector<uint32_t>& list, size_t n)
{
	if (list.size() == n) return;
	list.resize(n);
	std::iota(list.begin(), list.end(), 0u);
}

bool across(const std::vector<Capsule>& body, const V3& a, const V3& b)
{
	const V3 way = b - a;
	if (!(dot(way, way) > 4.0f * kDeep * kDeep)) return false;
	const auto depth = [&](const V3& p) {
		float most = -1e30f;
		for (const Capsule& c : body) {
			const V3    d = c.b - c.a;
			const float l = dot(d, d), t = l > 1e-9f ? std::clamp(dot(p - c.a, d) / l, 0.0f, 1.0f) : 0.0f;
			most = std::max(most, c.r - len(p - (c.a + d * t)));
		}
		return most;
	};
	const float mid = depth(a + way * 0.5f) - kDeep;
	return mid > 0.0f && mid > depth(a) && mid > depth(b);
}

struct Return
{
	float   behind = 0.0f;
	V3      way{};
	float   drawn = 1.0f;
	uint8_t stage = 0;

	bool step(bool isAcross, float seconds)
	{
		if (stage == 0) {
			behind = isAcross ? behind + seconds : 0.0f;
			if (behind < kPatience) return false;
			stage = 1;
			return true;
		}
		if (stage == 1) {
			drawn = std::max(0.0f, drawn - seconds / kReturn);
			if (drawn <= 0.0f) stage = 2;
		} else {
			stage = 3;
			drawn = std::min(1.0f, drawn + seconds / kReturn);
			if (drawn >= 1.0f) *this = Return{};
		}
		return false;
	}
};

}

V3 turnedBy(const M34& m, const V3& v) { return m.point(v) - V3{ m.m[0][3], m.m[1][3], m.m[2][3] }; }

struct Beside
{
	struct Near { V3 a, ab; float inv, r; };
	Near     near[64];
	uint32_t n = 0;

	static float axis(const Near& c, const V3& p, V3& out)
	{
		out = p - (c.a + c.ab * std::clamp(dot(p - c.a, c.ab) * c.inv, 0.0f, 1.0f));
		return len(out);
	}
	void find(const std::vector<Capsule>& bodies, const V3* strand, uint32_t from, uint32_t to, float reach)
	{
		n = 0;
		const V3 mid = strand[(from + to) / 2];
		float    far = 0.0f;
		for (uint32_t j = from; j <= to; ++j) far = std::max(far, len(strand[j] - mid));
		for (const Capsule& b : bodies) {
			const V3    d = b.b - b.a;
			const float l = dot(d, d);
			const Near  c{ b.a, d, l > 1e-9f ? 1.0f / l : 0.0f, b.r + kKeep };
			V3          v;
			if (n < std::size(near) && b.r > 0.0f && axis(c, mid, v) < c.r + far + reach) near[n++] = c;
		}
	}

	struct Row
	{
		const Near* c[16];
		float       least[16];
		uint32_t    n = 0;
	};
	void row(const V3& strand, float reach, Row& out) const
	{
		out.n = 0;
		for (uint32_t i = 0; i < n && out.n < std::size(out.c); ++i) {
			V3          v;
			const float d = axis(near[i], strand, v);
			if (d > near[i].r + reach) continue;
			out.c[out.n] = &near[i];
			out.least[out.n++] = std::min(near[i].r, d);
		}
	}
	static bool out(const Row& row, V3& p, float less = 0.0f)
	{
		for (int round = 0; round < 6; ++round) {
			bool hit = false;
			for (uint32_t i = 0; i < row.n; ++i) {
				V3          v;
				const float d = axis(*row.c[i], p, v), least = row.least[i] - less;
				if (d >= least - 1e-3f || d < 1e-4f) continue;
				p += v * ((least - d) / d);
				hit = true;
			}
			if (!hit) return true;
		}
		return false;
	}

	static void hold(const Row& row, const V3& strand, V3& p)
	{
		if (!row.n || out(row, p)) return;
		for (int step = 0; step < 6; ++step) {
			p = strand + (p - strand) * 0.6f;
			if (out(row, p)) return;
		}
		p = strand;
	}
};

struct SplitSim::Impl
{
	struct Who
	{
		uint32_t              n = 0, rows = 0, revision = 0;
		std::vector<uint32_t> strand, list;
		std::vector<uint8_t>  fork, end;
		std::vector<float>    kScale, iScale, phase;
		std::vector<uint32_t> freq;

		bool take(const Carriers* c, const PartNumbers* u, uint32_t parts)
		{
			const size_t own = c ? size_t(c->n) * c->parts : 0;
			if (!c || !u || parts < 2 || c->parts != parts || own * c->rows == 0 || c->rows > HS_POINTS || c->strand.size() != c->n || c->fork.size() != c->n || c->end.size() != c->n ||
				u->kScale.size() != own || u->iScale.size() != own || u->freq.size() != own * 4 || u->phase.size() != own * 4) {
				n = revision = 0;
				return false;
			}
			if (revision && revision == c->revision && n == c->n && rows == c->rows) return false;
			n = c->n;
			rows = c->rows;
			revision = c->revision;
			strand = c->strand;
			fork = c->fork;
			end = c->end;
			kScale = u->kScale;
			iScale = u->iScale;
			phase = u->phase;
			freq = u->freq;
			count(list, n);
			return true;
		}
	};

	struct Strip
	{
		Who                who;
		std::vector<V3>      now;
		std::vector<float>   back;
		std::vector<float>   side, depth;
		std::vector<V3>      goes, off;
		std::vector<uint8_t> has;
	};

	struct Ribbons
	{
		Hang                 hang;
		std::vector<uint8_t> fork;
		std::vector<uint8_t> given;
		uint32_t             open = 0;
		std::vector<Return>  chain;
		std::vector<uint8_t> busy;
		std::vector<V3>      centre;
		std::vector<uint8_t> drawn;
		M34                  bone{};
	};

	void drawn(Strip& s, size_t a, uint32_t c, const Handed& hand, const M34& bone, const M3& toSkin, float seconds, bool contact)
	{
		const size_t   rows = s.who.rows, i0 = size_t(c) * rows;
		const uint32_t f = s.who.fork[c], e = s.who.end[c];
		const V3 *     its = &hand.centre[i0], *own = &hand.own[i0];
		const bool     spread = !s.side.empty();
		V3             strand[HS_POINTS], A[HS_POINTS], B[HS_POINTS], a0{}, b0{};
		for (uint32_t j = f; j <= e; ++j) {
			strand[j] = bone.point(its[j]);
			if (!spread) continue;
			const float hl = len(own[j]);
			if (hl >= 1e-4f) a0 = own[j] * (1.0f / hl);
			const V3    t = its[std::min(j + 1, e)] - its[j - 1], b{ t.y * a0.z - t.z * a0.y, t.z * a0.x - t.x * a0.z, t.x * a0.y - t.y * a0.x };
			const float bl = len(b);
			if (bl > 1e-6f) b0 = b * (1.0f / bl);
			A[j] = turnedBy(bone, a0);
			B[j] = turnedBy(bone, b0);
		}
		Hang::RibbonRest rest;
		const float*     arc = hangs[a]->ribbonRest(c, rest) ? rest.arc : nullptr;
		Beside           bodies;
		if (contact) {
			float reach = 0.0f;
			for (size_t k = 0; k < parts; ++k) {
				const size_t   p = size_t(c) * parts + k, q = p * rows;
				const V3*      line = k && copy[k - 1]->added[a]->open && copy[k - 1]->added[a]->given[c] != 255 && copy[k - 1]->added[a]->drawn[c] ? &copy[k - 1]->added[a]->centre[i0] : nullptr;
				for (uint32_t j = f + 1; j <= e; ++j) {
					float way = line ? len(line[j] - its[j] - (line[f] - its[f])) : 0.0f;
					if (spread) way += std::fabs(s.side[q + j]) + std::fabs(s.depth[q + j]);
					if (s.has[p]) way = std::max({ way, len(s.off[q + j]), len(s.goes[q + j]) });
					if (way < 1e6f) reach = std::max(reach, way);
				}
			}
			bodies.find(solid, strand, f, e, reach + kMore);
		}
		const float most = kFastest * seconds;
		for (size_t k = 0; k < parts; ++k) {
			const size_t p = size_t(c) * parts + k;
			V3 *         now = &s.now[p * rows], *goes = &s.goes[p * rows], *off = &s.off[p * rows];
			const V3*    mine = nullptr;
			if (k) {
				const Ribbons& x = *copy[k - 1]->added[a];
				if (!x.open || x.fork[c] == 255) { s.has[p] = 0; continue; }
				if (x.given[c] != 255) {
					if (!x.drawn[c]) continue;
					mine = &x.centre[i0];
				} else
					s.has[p] = 0;
			}

			const bool  comes = s.back[p] < 1.0f;
			const V3    at = mine ? mine[f] - its[f] : V3{};
			Beside::Row row[HS_POINTS], middle;
			float       reaches[HS_POINTS];
			row[f].n = 0;
			float       wide = 0.0f;
			for (uint32_t j = f + 1; j < rows; ++j) {
				now[j] = V3{};
				if (j > e) continue;
				V3 way = mine ? turnedBy(bone, mine[j] - its[j] - at) : V3{};
				if (!finite(way)) way = V3{};
				const V3 by = spread ? A[j] * s.side[p * rows + j] + B[j] * s.depth[p * rows + j] : V3{};
				wide = std::max({ wide, len(way) + len(by), s.has[p] ? std::max(len(off[j]), len(goes[j])) : 0.0f });
				Beside::Row& near = row[j];
				near.n = 0;
				if (contact) bodies.row(strand[j], reaches[j] = wide + 0.5f, near);
				V3 to = strand[j] + way;
				if (near.n) {
					Beside::out(near, to);
					const int steps = std::clamp(int(std::ceil(len(by) / kStride)), 1, 12);
					for (int i = 0; i < steps; ++i) {
						to += by * (1.0f / float(steps));
						Beside::out(near, to);
					}
				} else
					to += by;
				V3 go = (to - strand[j]) * s.back[p];
				if (s.has[p]) {
					V3          step = go - goes[j];
					const float slow = comes ? 0.0f : std::max(1.0f - len(step) / kSettle, 0.0f);
					step = step * (seconds / (seconds + kFollow + (kSettle - kFollow) * slow));
					const float l = len(step);
					if (l > most) step = step * (most / l);
					go = goes[j] + step;
				}
				goes[j] = finite(go) ? go : V3{};
			}

			V3 above = strand[f];
			for (uint32_t j = f + 1; j <= e; ++j) {
				Beside::Row&       near = row[j];
				const float        longest = kLonger * std::max(arc ? arc[j] - arc[j - 1] : 0.0f, len(strand[j] - strand[j - 1])) + kSlack;
				V3                 go = goes[j];
				if (s.has[p]) {
					const V3    step = go - off[j];
					const float l = len(step);
					if (l > most) go = off[j] + step * (most / l);
				}
				V3       end = strand[j] + go;
				if (comes) near.n = 0;
				const V3 half = (strand[j - 1] + strand[j]) * 0.5f;
				bool     ready = false;
				for (int round = 0; round < 8; ++round) {
					const V3    piece = end - above;
					const float l = len(piece);
					if (l > longest) end = above + piece * (longest / l);
					if (contact && !comes && len(end - strand[j]) > reaches[j]) bodies.row(strand[j], reaches[j] = len(end - strand[j]) + kMore, near);
					if (!near.n) break;
					Beside::hold(near, strand[j], end);
					V3       mid = (above + end) * 0.5f;
					const V3 was = mid;
					if (!ready) bodies.row(half, len(mid - half) + kMore, middle);
					ready = true;
					Beside::out(middle, mid, kDip);
					const V3 by = mid - was;
					if (!(dot(by, by) > 1e-6f)) break;
					end += by * 2.0f;
					Beside::hold(near, strand[j], end);
				}
				off[j] = end - strand[j];
				now[j] = toSkin.mul(off[j]);
				above = end;
			}
			s.has[p] = 1;
		}
	}
	struct Copy
	{
		StrandSim                             sim;
		std::vector<uint8_t>                  fork, given;
		std::vector<Return>                   strand;
		uint32_t                              open = 0;
		std::vector<std::unique_ptr<Ribbons>> added;
	};
	uint32_t                            parts = 0;
	Who                                 who;
	std::vector<V3>                     spread;
	std::vector<V3>                     now, last;
	std::vector<float>                  back;
	std::vector<std::unique_ptr<Copy>>  copy;
	std::vector<uint32_t>               sides;
	std::vector<std::unique_ptr<Strip>> added;
	std::vector<const Hang*>            hangs;
	std::vector<Capsule>                body;
	std::vector<Capsule>                solid;
	std::atomic<uint32_t>               turned{ 0 };

	size_t cell(size_t c, size_t k) const { return (c * parts + k) * who.rows; }
	void   atRest(size_t c, size_t k, bool asMain)
	{
		const size_t q = cell(c, k);
		for (size_t j = 0; j < who.rows; ++j) now[q + j] = last[q + j] = asMain ? V3{} : spread[q + j];
	}
	SplitPart own(size_t i, bool asMain) const
	{
		SplitPart p;
		p.fork = copy[i]->given.data();
		p.stride = parts;
		if (asMain) return p;
		p.kScale = &who.kScale[i + 1];
		p.iScale = &who.iScale[i + 1];
		p.freq = &who.freq[(i + 1) * 4];
		p.phase = &who.phase[(i + 1) * 4];
		p.spread = &spread[cell(0, i + 1)];
		return p;
	}
	SplitPart ownRibbons(size_t i, size_t a, bool asMain) const
	{
		SplitPart p;
		p.fork = copy[i]->added[a]->given.data();
		p.stride = parts;
		if (asMain) return p;
		p.iScale = &added[a]->who.iScale[i + 1];
		p.phase = &added[a]->who.phase[(i + 1) * 4];
		return p;
	}

	template <class F>
	uint32_t choose(size_t i, const Who& of, const Opening& opening, const uint8_t* draws, std::vector<uint8_t>& fork, F opened) const
	{
		const bool follows = second(parts, uint32_t(i) + 1);
		uint32_t   open = 0;
		if (fork.size() != of.n) fork.assign(of.n, 255);
		for (uint32_t c = 0; c < of.n; ++c) {
			const uint8_t f = of.fork[c], was = fork[c];
			const bool    runs = f != kWhole && f != 0 && uint32_t(f) + 1 < of.rows && (!draws || draws[c]) && (follows ? opening.runsSecond(of.strand[c]) : opening.runs(of.strand[c]));
			fork[c] = runs ? f : uint8_t(255);
			open += runs;
			if (runs && was == 255) opened(c);
		}
		return open;
	}
};

SplitSim::SplitSim() : d_(std::make_unique<Impl>()) {}
SplitSim::~SplitSim() = default;
SplitSim::SplitSim(SplitSim&&) noexcept = default;
SplitSim& SplitSim::operator=(SplitSim&&) noexcept = default;

void SplitSim::attach(int parts)
{
	d_ = std::make_unique<Impl>();
	if (parts < 2 || parts > int(kMaxParts)) return;
	d_->parts = uint32_t(parts);
	for (int i = 1; i < parts; ++i) d_->copy.push_back(std::make_unique<Impl::Copy>());
	count(d_->sides, d_->copy.size());
}

void SplitSim::plan(const Carriers& strands, const PartNumbers& numbers, const std::vector<Added>& added, const Look&)
{
	Impl& d = *d_;
	if (d.who.take(strands.spread.size() == size_t(strands.n) * strands.parts * strands.rows ? &strands : nullptr, &numbers, d.parts)) {
		const size_t parts = size_t(d.who.n) * d.parts, cells = parts * d.who.rows;
		d.spread = strands.spread;
		if (d.now.size() != cells || d.back.size() != parts) {
			d.now.assign(cells, V3{});
			d.last.assign(cells, V3{});
			d.back.assign(parts, 1.0f);
		}
		each(d.who.list, [&](uint32_t c) {
			const size_t e = d.who.fork[c] == kWhole ? d.who.rows : d.who.end[c];
			for (size_t k = 0; k < d.parts; ++k) {
				V3* s = &d.spread[d.cell(c, k)];
				for (size_t j = 0; j < d.who.rows; ++j) s[j] = j > e ? s[e] : V3{ hsk::hs_flush(s[j].x), hsk::hs_flush(s[j].y), hsk::hs_flush(s[j].z) };
			}
			d.atRest(c, 0, asMain);
		});
	}
	while (d.added.size() < added.size()) d.added.push_back(std::make_unique<Impl::Strip>());
	for (auto& c : d.copy) while (c->added.size() < d.added.size()) c->added.push_back(std::make_unique<Impl::Ribbons>());
	for (size_t a = 0; a < d.added.size(); ++a) {
		Impl::Strip& s = *d.added[a];
		if (!s.who.take(a < added.size() ? added[a].plan : nullptr, a < added.size() ? added[a].numbers : nullptr, d.parts)) continue;
		const size_t parts = size_t(s.who.n) * d.parts, cells = parts * s.who.rows;
		s.side = added[a].plan->side;
		s.depth = added[a].plan->depth;
		if (asMain || s.side.size() != cells || s.depth.size() != cells) s.side.clear();
		if (s.now.size() == cells && s.back.size() == parts) continue;
		s.now.assign(cells, V3{});
		s.goes.assign(cells, V3{});
		s.off.assign(cells, V3{});
		s.back.assign(parts, 1.0f);
		s.has.assign(parts, 0);
	}
}

void SplitSim::open(const Opening& now, const uint8_t* draws, const std::vector<const uint8_t*>& addedDraws)
{
	Impl& d = *d_;
	for (size_t i = 0; i < d.copy.size(); ++i) {
		Impl::Copy& c = *d.copy[i];
		c.strand.resize(d.who.n);
		c.open = d.choose(i, d.who, now, draws, c.fork, [&](uint32_t s) {
			c.strand[s] = Return{};
			d.back[size_t(s) * d.parts + i + 1] = 1.0f;
			d.atRest(s, i + 1, asMain);
		});
		for (size_t a = 0; a < c.added.size(); ++a) {
			Impl::Strip&   s = *d.added[a];
			Impl::Ribbons& r = *c.added[a];
			r.open = d.choose(i, s.who, now, a < addedDraws.size() ? addedDraws[a] : nullptr, r.fork, [&](uint32_t k) {
				const size_t own = size_t(k) * d.parts + i + 1;
				s.back[own] = 1.0f;
				s.has[own] = 0;
				std::fill_n(&s.now[own * s.who.rows], s.who.rows, V3{});
			});
			if (!r.open) r.chain.clear();
		}
	}
}

size_t SplitSim::copies() const
{
	for (const auto& c : d_->copy) {
		if (c->open) return d_->copy.size();
		for (const auto& a : c->added) if (a->open) return d_->copy.size();
	}
	return 0;
}

void SplitSim::begin(const StrandSim& main, const std::vector<const Hang*>& added)
{
	Impl& d = *d_;
	d.hangs = added;
	d.hangs.resize(d.added.size(), nullptr);
	each(d.sides, [&](uint32_t i) {
		Impl::Copy& c = *d.copy[i];
		if (main.layout().strands != d.who.n || main.layout().points != d.who.rows) c.open = 0;
		if (c.open) {
			c.given = c.fork;
			for (size_t s = 0; s < c.given.size(); ++s) if (c.strand[s].stage == 2) c.given[s] = 255;
			c.sim.follow(main, d.own(i, asMain));
		}
		for (size_t a = 0; a < c.added.size(); ++a) {
			Impl::Ribbons&   r = *c.added[a];
			const Impl::Who& who = d.added[a]->who;
			const Hang*      from = d.hangs[a];
			if (!from || from->strands() != who.n || from->points() != who.rows) r.open = 0;
			if (!r.open) continue;
			const uint32_t chains = from->stats().chains;
			r.chain.resize(chains);
			r.busy.assign(chains, 0);
			r.given = r.fork;
			for (uint32_t k = 0; k < who.n; ++k) {
				uint32_t       on[4];
				const uint32_t n = r.fork[k] == 255 ? 0 : from->chainsOf(k, on);
				for (uint32_t x = 0; x < n; ++x) {
					r.busy[on[x]] = 1;
					if (r.chain[on[x]].stage == 2) r.given[k] = 255;
				}
			}
			for (uint32_t x = 0; x < chains; ++x) if (!r.busy[x]) r.chain[x] = Return{};
			r.hang.follow(*from, d.ownRibbons(i, a, asMain));
		}
	});
}

void SplitSim::step(size_t copy, const std::vector<M34>& mats, float dt, const Params& p, const FrameInput& in)
{
	if (copy < d_->copy.size() && d_->copy[copy]->open) d_->copy[copy]->sim.step(mats, dt, p, in);
}

void SplitSim::stepHang(size_t copy, size_t part, const StrandSim& main, const std::vector<M34>& mats, float dt, const Params& sp, const HangParams& p, const FrameInput& in, const HangPose& pose)
{
	if (copy >= d_->copy.size() || part >= d_->copy[copy]->added.size()) return;
	Impl::Ribbons& r = *d_->copy[copy]->added[part];
	if (!r.open) return;
	r.hang.step(main, mats, dt, sp, p, in, pose);
	if (main.stepPlan().mode == StepPlan::kNone) return;
	r.centre.resize(size_t(r.hang.strands()) * r.hang.points());
	r.drawn.resize(r.hang.strands());
	r.hang.drawnLines(pose, r.given.data(), r.centre.data(), r.drawn.data());
	r.bone = r.hang.drawnPose(pose).shapeBone;
}

void SplitSim::end(const StrandSim& main, const std::vector<const Handed*>& handed, float seconds)
{
	Impl&      d = *d_;
	const bool stepped = main.stepPlan().mode != StepPlan::kNone;
	d.body.clear();
	d.solid.clear();
	if (stepped && main.stepColliders()) {
		d.solid = *main.stepColliders();
		for (const Capsule& c : d.solid) if (!(c.flags & (kColHand | kColExternal | kColOwnHead))) d.body.push_back(c);
	}
	bool open = false;
	for (const auto& c : d.copy) open |= c->open > 0;
	if (open)
		each(d.who.list, [&](uint32_t s) {
			const hsk::hs_flush_scope scope;
			const uint32_t            e = d.who.end[s];
			for (size_t i = 0; i < d.copy.size(); ++i) {
				Impl::Copy& c = *d.copy[i];
				if (!c.open || c.fork[s] == 255) continue;
				Return&      r = c.strand[s];
				const size_t q = d.cell(s, i + 1);
				bool         behind = r.behind > 0.0f;
				if (c.given[s] == 255) {
					d.atRest(s, i + 1, asMain);
					behind = false;
				} else if (stepped) {
					c.sim.wayFrom(main, s, c.given[s], &d.now[q], &d.last[q]);
					for (size_t j = 0; j < d.who.rows; ++j) if (!finite(d.now[q + j]) || !finite(d.last[q + j])) { d.atRest(s, i + 1, asMain); break; }
					behind = across(d.body, main.target(s, e) + main.offset(s, e), c.sim.target(s, e) + c.sim.offset(s, e));
				}
				if (r.step(behind, seconds)) ++d.turned;
				d.back[size_t(s) * d.parts + i + 1] = r.drawn;
			}
		});
	for (size_t a = 0; a < d.added.size(); ++a) {
		Impl::Strip& s = *d.added[a];
		const size_t rows = s.who.rows;
		const size_t cells = size_t(s.who.n) * rows;
		const bool   lines = a < handed.size() && handed[a] && handed[a]->centre.size() == cells && handed[a]->own.size() == cells;
		M34          bone;
		open = false;
		for (const auto& c : d.copy) {
			Impl::Ribbons& x = *c->added[a];
			if (!x.open) continue;
			open = true;
			bone = x.bone;
			for (uint32_t k = 0; k < x.chain.size(); ++k)
				if (x.busy[k]) {
					Return& r = x.chain[k];
					bool    behind = r.behind > 0.0f;
					if (stepped) {
						const V3 strand = d.hangs[a]->chainEnd(k), part = x.hang.chainEnd(k), way = part - strand;

						const float free = kCaught + x.hang.partFree(k);
						const bool  caught = dot(way, way) > free * free && len(way - r.way) < kStill * seconds;
						r.way = way;
						behind = !stays && (caught || across(d.body, strand, part));
					}
					if (r.step(behind, seconds)) ++d.turned;
				}
		}
		M3 toSkin;
		if (open && (!stepped || !invertLinear(bone, toSkin))) bone.m[0][0] = std::numeric_limits<float>::quiet_NaN();
		if (open)
			each(s.who.list, [&](uint32_t c) {
				const hsk::hs_flush_scope scope;
				bool                      parted = false;
				uint32_t                  on[4];
				const uint32_t            n = d.hangs[a]->chainsOf(c, on);
				for (size_t i = 0; i < d.copy.size(); ++i) {
					Impl::Ribbons& x = *d.copy[i]->added[a];
					if (!x.open || x.fork[c] == 255) continue;
					parted = true;
					float back = 1.0f;
					for (uint32_t k = 0; k < n; ++k) back = std::min(back, x.chain[on[k]].drawn);
					s.back[size_t(c) * d.parts + i + 1] = back;
				}

				if (!parted || !stepped || !lines || !(handed[a]->turn[c].share > 0.0f) || !finite(turnedBy(bone, V3{ 1.0f, 1.0f, 1.0f }))) return;
				d.drawn(s, a, c, *handed[a], bone, toSkin, seconds, !through);
			});
	}
}

Ways SplitSim::strands() const
{
	for (const auto& c : d_->copy) if (c->open) return { d_->now.data(), d_->last.data(), d_->back.data() };
	return { nullptr, nullptr, nullptr };
}

Ways SplitSim::ribbons(size_t part) const
{
	if (part < d_->added.size())
		for (const auto& c : d_->copy) if (c->added[part]->open) return { d_->added[part]->now.data(), d_->added[part]->now.data(), d_->added[part]->back.data(), true };
	return { nullptr, nullptr, nullptr };
}

const StrandSim* SplitSim::solver(size_t copy) const { return copy < d_->copy.size() && d_->copy[copy]->open ? &d_->copy[copy]->sim : nullptr; }
const Hang*      SplitSim::hanging(size_t copy, size_t part) const
{
	return copy < d_->copy.size() && part < d_->copy[copy]->added.size() && d_->copy[copy]->added[part]->open ? &d_->copy[copy]->added[part]->hang : nullptr;
}
uint32_t SplitSim::turnedBack() const { return d_->turned; }

}
