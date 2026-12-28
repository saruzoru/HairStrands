// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hs::trace {
inline std::FILE* File()
{
	static std::FILE* const f = [] {
		std::FILE*  out = nullptr;
		char*       name = nullptr;
		std::size_t n = 0;
		if (_dupenv_s(&name, &n, "HS_TRACE") == 0 && name && *name && fopen_s(&out, name, "wb") != 0) out = nullptr;
		std::free(name);
		return out;
	}();
	return f;
}

inline std::uint64_t Sum(const void* data, std::size_t bytes, std::uint64_t h = 0xcbf29ce484222325ull)
{
	const auto* p = static_cast<const unsigned char*>(data);
	if (!p) return 0;
	for (; bytes >= 8; bytes -= 8, p += 8) {
		std::uint64_t w;
		std::memcpy(&w, p, 8);
		h = (h ^ w) * 0x100000001b3ull;
		h ^= h >> 29;
	}
	for (; bytes; --bytes) h = (h ^ *p++) * 0x100000001b3ull;
	return h;
}

template <class T>
std::uint64_t Sum(const T& v) { return Sum(v.data(), v.size() * sizeof(v[0])); }

inline std::uint64_t SumTangents(const std::uint8_t* bytes, std::size_t stride, std::size_t n)
{
	if (!bytes) return 0;
	std::uint64_t h = 0xcbf29ce484222325ull;
	for (std::size_t v = 0; v < n; ++v) h = Sum(bytes + v * stride, 8, h);
	return h;
}

template <class... H>
void Line(const char* what, H... sums)
{
	char  text[200];
	int   at = std::snprintf(text, sizeof text, "%s", what);
	((at += std::snprintf(text + at, sizeof text - at, " %016llx", static_cast<unsigned long long>(sums))), ...);
	std::fprintf(File(), "%s\n", text);
}

template <class F>
struct AtExit
{
	F f;
	explicit AtExit(F g) : f(g) {}
	~AtExit() { if (File()) f(); }
	AtExit(const AtExit&) = delete;
	AtExit& operator=(const AtExit&) = delete;
};

}
