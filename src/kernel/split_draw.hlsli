// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#ifndef SPLIT_DRAW_HLSLI
#define SPLIT_DRAW_HLSLI
#include "hs_tables.hlsli"
#include "ribbon_turn.hlsli"
#ifdef __cplusplus
namespace hsk {
#endif

struct split_set
{
	float3 cam;
	float  face;
	float  minHalf;
	float  least;
	float  most;
	float  apart;
	float  ahead;
	float  aheadMost;
	float  closeStep;
	float  curlPhase;
	float  curlRadius;
	uint   parts, points;
	uint   bones;
	uint   head;
	uint   waves;
	uint   moved;
};
struct split_plan
{
	uint fork, end;
	uint folded;
};
struct split_open
{
	uint  strand, part;
	uint  strips;
	uint  fresh;
	float open;
	float apart;
	float scale;
};
struct split_skin
{
	uint  bone01, bone23;
	float w0, w1, w2, w3;
};
struct split_m33 { float3 x, y, z; };
struct split_keep
{
	float3 side;
	float  close;
	uint   turned;
};
struct split_strip { float low, high; };

HS_FN uint split_other(uint parts, uint i, uint turned) { return turned != 0u ? parts - 1u - i : i; }

#ifdef __cplusplus
static_assert(sizeof(split_set) == 76 && sizeof(split_plan) == 12 && sizeof(split_open) == 28 && sizeof(split_skin) == 24 && sizeof(split_m33) == 36);
struct split_draw_tables
{
#include "split_draw_tables.inc"
};

#define SPLIT_OWN
struct split_drawer
{
#else
#include "split_draw_tables.inc"
#define SPLIT_OWN static
#endif

SPLIT_OWN hs_m34    pBone[HS_POINTS];
SPLIT_OWN split_m33 pInv[HS_POINTS];
SPLIT_OWN uint      pOkay[HS_POINTS];
SPLIT_OWN float3    pMid[HS_POINTS];
SPLIT_OWN float3    pWide[HS_POINTS];
SPLIT_OWN float3    pEye[HS_POINTS];
SPLIT_OWN float3    pLow[HS_POINTS];
SPLIT_OWN float3    pHigh[HS_POINTS];
SPLIT_OWN float3    pLow2[HS_POINTS];
SPLIT_OWN float3    pHigh2[HS_POINTS];
SPLIT_OWN float3    pAcross[HS_POINTS];
SPLIT_OWN float3    pAcross2[HS_POINTS];

#if defined(__cplusplus) && !defined(SPLIT_VIEW_COPY)
void split_view(HS_IN(split_set) set, HS_IN(RibbonTurn) from, uint first, uint last);
#else
#include "split_view.hlsli"
#endif

HS_FN float3 split_unit(float3 v)
{
	float  l = hs_length(v);
	float3 u = float3(0.0f, 0.0f, 0.0f);
	if (l > 1e-6f) u = v * hs_div(1.0f, l);
	return u;
}

HS_FN hs_m34 split_bone(HS_TABLES HS_IN(split_set) set, uint at)
{
	split_skin s = HS_READ(splitSkin_, at);
	uint       from[4], k;
	float      w[4], sum = 0.0f;
	from[0] = s.bone01 & 65535u; from[1] = s.bone01 >> 16u; from[2] = s.bone23 & 65535u; from[3] = s.bone23 >> 16u;
	w[0] = s.w0; w[1] = s.w1; w[2] = s.w2; w[3] = s.w3;
	hs_m34 m;
	m.x = float3(0.0f, 0.0f, 0.0f); m.tx = 0.0f;
	m.y = float3(0.0f, 0.0f, 0.0f); m.ty = 0.0f;
	m.z = float3(0.0f, 0.0f, 0.0f); m.tz = 0.0f;
	HS_LOOP for (k = 0u; k < 4u; ++k)
	{
		if (!(w[k] <= 0.0f || from[k] >= set.bones))
		{
			hs_add_scaled(m, HS_READ(splitBone_, from[k]), w[k]);
			sum = sum + w[k];
		}
	}
	if (!(sum >= 1e-4f)) { HS_MARK(0); m = HS_READ(splitBone_, set.head); }
	return m;
}

HS_FN bool split_invert(HS_IN(hs_m34) a, HS_INOUT(split_m33) r)
{
	float c00 = a.y.y * a.z.z - a.y.z * a.z.y, c01 = a.y.z * a.z.x - a.y.x * a.z.z, c02 = a.y.x * a.z.y - a.y.y * a.z.x;
	float det = a.x.x * c00 + a.x.y * c01 + a.x.z * c02;
	bool  ok = !hs_bad(det) && !(hs_abs(det) < 1e-8f);
	if (ok)
	{
		float k = hs_div(1.0f, det);
		r.x = float3(c00 * k, (a.x.z * a.z.y - a.x.y * a.z.z) * k, (a.x.y * a.y.z - a.x.z * a.y.y) * k);
		r.y = float3(c01 * k, (a.x.x * a.z.z - a.x.z * a.z.x) * k, (a.x.z * a.y.x - a.x.x * a.y.z) * k);
		r.z = float3(c02 * k, (a.x.y * a.z.x - a.x.x * a.z.y) * k, (a.x.x * a.y.y - a.x.y * a.y.x) * k);
	}
	else { HS_MARK(1); }
	return ok;
}

HS_FN void split_bones(HS_TABLES uint strand)
{
	split_set  set = HS_READ(splitSet_, 0);
	split_plan plan = HS_READ(splitPlan_, strand);
	bool       mixed = set.bones != 0u;
	uint       first = 0u, last = 0u, j;
	if (mixed)
	{
		first = plan.fork - 1u;
		last = plan.end + 1u < set.points ? plan.end + 1u : plan.end;
	}
	HS_LOOP for (j = first; j <= last; ++j)
	{
		hs_m34 m = HS_READ(splitBone_, 0);
		if (mixed) m = split_bone(HS_PASS set, strand * set.points + j);
		split_m33 r;
		r.x = float3(0.0f, 0.0f, 0.0f);
		r.y = float3(0.0f, 0.0f, 0.0f);
		r.z = float3(0.0f, 0.0f, 0.0f);
		uint ok = 0u;
		if (split_invert(m, r)) ok = 1u;
		pBone[j] = m;
		pInv[j] = r;
		pOkay[j] = ok;
	}
}

HS_FN float3 split_place(uint from, uint to, float3 v)
{
	float3 r = v;
	if (pOkay[to] != 0u)
	{
		float3 way = hs_point(pBone[from], v) - hs_point(pBone[to], v);
		float3 d = float3(hs_dot(pInv[to].x, way), hs_dot(pInv[to].y, way), hs_dot(pInv[to].z, way));
		if (hs_finite(d))
		{
			if (hs_dot(d, d) < 4096.0f) r = v + d;
			else { HS_MARK(2); }
		}
	}
	return r;
}

HS_FN float3 split_wave(float3 w, float3 T, float turns, float grow)
{
	return (w * hs_sin_turns(turns + 0.25f) + hs_cross(T, w) * hs_sin_turns(turns)) * grow - w;
}

HS_FN float3 split_way(HS_TABLES HS_IN(split_set) set, HS_IN(split_open) one, uint k, uint j)
{
	uint   p = one.strand * set.parts + k, i = p * set.points + j;
	float3 d = HS_READ(splitD_, i);
	if (set.ahead > 0.0f)
	{
		float3 m = (d - HS_READ(splitDLast_, i)) * set.ahead;
		float  l = hs_length(m);
		if (l > set.aheadMost) { HS_MARK(3); m = m * hs_div(set.aheadMost, l); }
		d = d + m;
	}
	if (set.bones != 0u)
	{
		float3 rest = HS_READ(splitSpread_, i);
		d = rest + (d - rest) * one.scale;
		if (set.waves != 0u)
		{
			HS_MARK(4);
			uint  c = one.strand * set.points + j;
			float t = HS_READ(splitT_, c);
			d = d + split_wave(HS_READ(curl_, c), HS_READ(splitAxis_, c), set.curlPhase * HS_READ(splitPhase_, p) * t,
				1.0f - set.curlRadius * HS_READ(splitRadius_, p) * t);
		}
	}
	return d * HS_READ(splitBack_, p);
}

HS_FN void split_contacts(uint fork, uint end, float open) {}

HS_FN float split_slot(uint parts, uint slot) { return hs_div(hs_float((int)(2u * slot + 1u)), hs_float((int)(2u * parts))) - 0.5f; }

HS_FN float split_least(float h, float least)
{
	float r = 0.0f;
	if (h > 0.0f) r = hs_max(h, least);
	return r;
}

HS_FN split_strip split_edges(HS_TABLES HS_IN(split_set) set, HS_IN(split_open) one, uint turned, uint slot, uint j, float whole, float atFork,
	float least, float open)
{
	uint  n = set.parts, part = split_other(n, slot, turned), i;
	float h[4];
	h[0] = 0.0f; h[1] = 0.0f; h[2] = 0.0f; h[3] = 0.0f;
	HS_LOOP for (i = 0u; i < n; ++i) h[i] = whole * HS_READ(splitShare_, (one.strand * n + split_other(n, i, turned)) * set.points + j);

	split_strip s;
	s.low = -whole;
	HS_LOOP for (i = 0u; i < slot; ++i) s.low = s.low + 2.0f * h[i];
	s.high = s.low + 2.0f * h[slot];
	if (slot + 1u == n && h[slot] > 0.0f) s.high = whole;

	float t = HS_READ(splitT_, one.strand * set.points + j), wide = 2.0f * atFork * (1.0f + set.apart * t);
	float z = split_slot(n, slot) * wide, r = split_least(h[slot], least);
	float low = z - r, high = z + r;
	if (n > 2u && (part | 1u) < n)
	{
		uint  other = split_other(n, part ^ 1u, turned), a = slot < other ? slot : other;
		float r0 = split_least(h[a], least), r1 = split_least(h[a + 1u], least);
		float g0 = (split_slot(n, a) * wide + split_slot(n, a + 1u) * wide) * 0.5f - r0 - r1, g1 = g0 + 2.0f * r0;
		float gLow = g0, gHigh = g1;
		if (slot != a) { HS_MARK(5); gLow = g1; gHigh = g1 + 2.0f * r1; }
		low = gLow + one.apart * (low - gLow);
		high = gHigh + one.apart * (high - gHigh);
	}
	s.low = s.low + open * (low - s.low);
	s.high = s.high + open * (high - s.high);
	return s;
}

HS_FN void split_part(HS_TABLES uint at, HS_INOUT(split_keep) keep)
{
	split_set  set = HS_READ(splitSet_, 0);
	split_open one = HS_READ(splitOpen_, at);
	split_plan plan = HS_READ(splitPlan_, one.strand);
	RibbonTurn turn = HS_READ(turn_, one.strand);
	uint       i0 = one.strand * set.points, f = plan.fork, e = plan.end, first = f - 1u, last = e + 1u < set.points ? e + 1u : e, j;
	uint       lead = set.parts > 2u ? one.part & ~1u : one.part;
	uint       each = set.bones != 0u ? 1u : 0u;
	float3     none = float3(0.0f, 0.0f, 0.0f), sideFork = HS_READ(side_, i0 + f);

	float3 side = turn.side;
	if (!(hs_dot(side, side) > 0.5f))
	{
		HS_MARK(6);
		side = none;
		if (one.fresh == 0u) side = keep.side;
		if (!(hs_dot(side, side) > 0.5f)) { HS_MARK(7); side = split_unit(hs_turn(pBone[f * each], sideFork)); }
	}
	if (one.fresh != 0u)
	{
		keep.close = turn.close;
		keep.turned = 0u;
	}
	else
	{
		keep.close = keep.close + hs_clamp(turn.close - keep.close, -set.closeStep, set.closeStep);
		if (hs_dot(side, keep.side) < 0.0f) { HS_MARK(8); keep.turned = 1u - keep.turned; }
	}
	keep.side = side;
	turn.side = side;

	float3 d = none;
	HS_LOOP for (j = 0u; j < set.points; ++j)
	{
		float3 p = HS_READ(centre_, i0 + j);
		if (j > f)
		{
			if (j <= e)
			{
				d = split_way(HS_PASS set, one, lead, j);
				if (lead != one.part)
				{
					HS_MARK(9);
					float3 own = split_way(HS_PASS set, one, one.part, j);
					d = d + (own - d) * one.apart;
				}
				d = d * (one.open * (1.0f - hs_min(keep.close * HS_READ(splitWet_, i0 + j), 1.0f)));
				if (!hs_finite(d)) { HS_MARK(10); d = none; }
			}
			p = p + d;
			if (j > e && plan.folded != 0u) { HS_MARK(11); p = pMid[e]; }
		}
		pMid[j] = p;
		pWide[j] = HS_READ(own_, i0 + j);
		pEye[j] = none;
	}
	if (set.bones != 0u) split_contacts(f, e, one.open);

	pWide[first] = none;
	if (set.face > 0.0f || set.minHalf > 0.0f) split_view(set, turn, first, last);

	float3 u = split_unit(sideFork);
	float  atFork = hs_length(sideFork);
	uint   slot = split_other(set.parts, one.part, keep.turned), slot2 = split_other(set.parts, one.part + one.strips - 1u, keep.turned);
	HS_LOOP for (j = 0u; j < set.points; ++j)
	{
		float3 mid = pMid[j], low = mid, high = mid, low2 = mid, high2 = mid, across = none, across2 = none;
		if (j >= f)
		{
			float3 way = sideFork, by = none;
			float  whole = 1.0f, least = 0.0f, open = 0.0f;
			if (set.moved != 0u) by = HS_READ(move_, i0 + j);
			if (j > f)
			{
				float s2 = hs_dot(pWide[j], pWide[j]);
				if (s2 > 1e-12f) u = pWide[j] * hs_div(1.0f, hs_sqrt(s2));
				else { HS_MARK(12); }
				way = u;
				whole = hs_length(HS_READ(side_, i0 + j));
				open = one.open * (1.0f - hs_min(keep.close * HS_READ(splitWet_, i0 + (j < e ? j : e)), 1.0f));
				if (set.minHalf > 0.0f && j <= last)
				{
					float size = hs_length(hs_turn(pBone[j * each], u));
					if (size > 1e-6f) least = hs_div(set.least * set.minHalf * hs_length(set.cam - hs_point(pBone[j * each], mid)), size);
				}
				least = hs_min(least, set.most * whole);
			}
			split_strip s = split_edges(HS_PASS set, one, keep.turned, slot, j, whole, atFork, least, open);
			low = mid + way * s.low + by;
			high = mid + way * s.high + by;
			if (s.high > s.low) across = way * whole;
			low2 = low;
			high2 = high;
			if (one.strips > 1u)
			{
				HS_MARK(13);
				s = split_edges(HS_PASS set, one, keep.turned, slot2, j, whole, atFork, least, open);
				low2 = mid + way * s.low + by;
				high2 = mid + way * s.high + by;
				if (s.high > s.low) across2 = way * whole;
			}
		}
		pLow[j] = low;
		pHigh[j] = high;
		pLow2[j] = low2;
		pHigh2[j] = high2;
		pAcross[j] = across;
		pAcross2[j] = across2;
	}

	float3 on = (pLow[f] + pHigh[f]) * 0.5f, on2 = (pLow2[f] + pHigh2[f]) * 0.5f;
	if (set.bones != 0u)
	{
		on = split_place(f, first, on);
		on2 = split_place(f, first, on2);
	}
	pLow[first] = on;
	pHigh[first] = on;
	pLow2[first] = on2;
	pHigh2[first] = on2;
}

#ifdef __cplusplus
};
}
#endif
#endif
