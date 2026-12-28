// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#ifndef HS_TABLES_HLSLI
#define HS_TABLES_HLSLI
#include "hs_exact.hlsli"

#ifdef __cplusplus
#include <cstddef>
#include <cstdio>
#include <cstdlib>
namespace hsk {
template <class T>
struct hs_view
{
	const T*    p = nullptr;
	std::size_t n = 0;
	const T& operator[](std::size_t i) const
	{
#ifdef HS_CHECK_TABLES
		if (i >= n) {
			std::fprintf(stderr, "FAIL: a kernel read element %zu of a table of %zu\n", i, n);
			std::abort();
		}
#endif
		return p[i];
	}
};
}
#define HS_TABLE(T, name) hsk::hs_view<T> name;
#define HS_TABLE8(name) hsk::hs_view<std::uint8_t> name;
#define HS_TABLE16(name) hsk::hs_view<std::uint16_t> name;
#define HS_STATE(T, name) hsk::hs_view<T> name;
#define HS_READ8(name, i) static_cast<hsk::uint>(hs_t.name[i])
#define HS_READ16(name, i) static_cast<hsk::uint>(hs_t.name[i])
#else
#define HS_TABLE(T, name) StructuredBuffer<T> name;
#define HS_TABLE8(name) StructuredBuffer<uint> name;
#define HS_TABLE16(name) StructuredBuffer<uint> name;
#define HS_STATE(T, name) Buffer<T> name;
#define HS_READ8(name, i) ((name[(i) >> 2u] >> (((i) & 3u) * 8u)) & 255u)
#define HS_READ16(name, i) ((name[(i) >> 1u] >> (((i) & 1u) * 16u)) & 65535u)
#endif
#endif
