// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#ifndef RIBBON_TURN_HLSLI
#define RIBBON_TURN_HLSLI
#include "hs_exact.hlsli"
#ifdef __cplusplus
namespace hsk {
#endif

struct RibbonTurn
{
	float3 side;
	float  sure;
	float  widen;
	float  share;
	uint   row;
	float  close;
};

#ifdef __cplusplus
static_assert(sizeof(RibbonTurn) == 32);
}
#endif
#endif
