// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#ifndef HS_STATE_HLSLI
#define HS_STATE_HLSLI

#define HS_KEPT(T, name) uint name##at;
#define HS_KEPT8(name) uint name##at;

#define HS_GET(buffer, name, i) asfloat(buffer.Load(name##at + (i) * 4u))
#define HS_GET3(buffer, name, i) asfloat(buffer.Load3(name##at + (i) * 12u))
#define HS_GETU(buffer, name, i) buffer.Load(name##at + (i) * 4u)
#define HS_GETI(buffer, name, i) asint(buffer.Load(name##at + (i) * 4u))
#define HS_PUT(buffer, name, i, v) buffer.Store(name##at + (i) * 4u, asuint(v))
#define HS_PUT3(buffer, name, i, v) buffer.Store3(name##at + (i) * 12u, asuint(v))
#define HS_PUTU(buffer, name, i, v) buffer.Store(name##at + (i) * 4u, v)
#define HS_PUTI(buffer, name, i, v) buffer.Store(name##at + (i) * 4u, asuint(v))

RWByteAddressBuffer counted;
#define HS_COUNT counted.InterlockedAdd(0u, 1u)

#endif
