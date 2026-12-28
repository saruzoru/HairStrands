// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "split_draw.hlsli"
#include "hs_state.hlsli"

cbuffer starts
{
	uint count, points;
#include "split_draw_state.inc"
};
RWByteAddressBuffer split_draw_state;

[numthreads(32, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (id.x >= count) return;
	HS_COUNT;
	split_open one = splitOpen_[id.x];
	uint       parts = splitSet_[0].parts, p = one.strand * parts + one.part, k, j;
	split_keep keep;
	keep.side = HS_GET3(split_draw_state, splitSide_, p);
	keep.close = HS_GET(split_draw_state, splitClose_, p);
	keep.turned = HS_GETU(split_draw_state, splitTurned_, p);
	split_bones(one.strand);
	split_part(id.x, keep);

	uint a = (one.strand * parts + split_other(parts, one.part, keep.turned)) * points;
	uint b = (one.strand * parts + split_other(parts, one.part + one.strips - 1u, keep.turned)) * points;
	[loop] for (k = 0u; k < one.strips; ++k)
	{
		HS_PUT3(split_draw_state, splitSide_, p + k, keep.side);
		HS_PUT(split_draw_state, splitClose_, p + k, keep.close);
		HS_PUTU(split_draw_state, splitTurned_, p + k, keep.turned);
	}
	[loop] for (j = 0u; j < points; ++j)
	{
		HS_PUT3(split_draw_state, splitLow_, a + j, pLow[j]);
		HS_PUT3(split_draw_state, splitHigh_, a + j, pHigh[j]);
		HS_PUT3(split_draw_state, splitMid_, a + j, pMid[j]);
		HS_PUT3(split_draw_state, splitAcross_, a + j, pAcross[j]);
		HS_PUT3(split_draw_state, splitEye_, a + j, pEye[j]);
		if (one.strips > 1u)
		{
			HS_PUT3(split_draw_state, splitLow_, b + j, pLow2[j]);
			HS_PUT3(split_draw_state, splitHigh_, b + j, pHigh2[j]);
			HS_PUT3(split_draw_state, splitMid_, b + j, pMid[j]);
			HS_PUT3(split_draw_state, splitAcross_, b + j, pAcross2[j]);
			HS_PUT3(split_draw_state, splitEye_, b + j, pEye[j]);
		}
	}
}
