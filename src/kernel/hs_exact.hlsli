// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#ifndef HS_EXACT_HLSLI
#define HS_EXACT_HLSLI

#ifndef HS_POINTS
#define HS_POINTS 64
#endif

#ifndef HS_MARK
#define HS_MARK(n)
#endif

#ifdef __cplusplus

#include <bit>
#include <cmath>
#include <cstdint>
#include <xmmintrin.h>

namespace hsk {
using uint = std::uint32_t;

struct float3
{
	float x = 0.0f, y = 0.0f, z = 0.0f;
	float3() = default;
	constexpr float3(float ax, float ay, float az) : x(ax), y(ay), z(az) {}
};
inline float3 operator+(float3 a, float3 b) { return { a.x + b.x, a.y + b.y, a.z + b.z }; }
inline float3 operator-(float3 a, float3 b) { return { a.x - b.x, a.y - b.y, a.z - b.z }; }
inline float3 operator*(float3 a, float s) { return { a.x * s, a.y * s, a.z * s }; }
inline float3 operator-(float3 a) { return { -a.x, -a.y, -a.z }; }
inline float3& operator+=(float3& a, float3 b) { return a = a + b; }
inline float3& operator-=(float3& a, float3 b) { return a = a - b; }
inline float3& operator*=(float3& a, float s) { return a = a * s; }

inline uint  asuint(float v) { return std::bit_cast<uint>(v); }
inline float asfloat(uint v) { return std::bit_cast<float>(v); }

struct hs_flush_scope
{
	unsigned old;
	hs_flush_scope() : old(_mm_getcsr()) { _mm_setcsr(old | 0x8040u); }
	~hs_flush_scope() { _mm_setcsr(old); }
	hs_flush_scope(const hs_flush_scope&) = delete;
	hs_flush_scope& operator=(const hs_flush_scope&) = delete;
};

#define HS_FN inline
#define HS_INOUT(T) T&
#define HS_IN(T) const T&
#define HS_ARRAY(T, name, n) T (&name)[n]
#define HS_IN_ARRAY(T, name, n) const T (&name)[n]
#define HS_LOOP
#define HS_TABLES const auto& hs_t,
#define HS_PASS hs_t,
#define HS_READ(name, i) hs_t.name[i]

HS_FN float hs_div(float a, float b) { return a / b; }
HS_FN float hs_sqrt(float a) { return std::sqrt(a); }
HS_FN float hs_floor(float a)
{
	if (!(asfloat(asuint(a) & 0x7fffffffu) < 8388608.0f)) return a;
	float t = static_cast<float>(static_cast<int>(a));
	if (a < t) t = t - 1.0f;
	return asfloat(asuint(t) | (asuint(a) & 0x80000000u));
}
HS_FN int   hs_trunc(float a)
{
	if (a != a) return 0;
	if (a >= 2147483648.0f) return 2147483647;
	if (a <= -2147483648.0f) return -2147483647 - 1;
	return static_cast<int>(a);
}
HS_FN float hs_float(int a) { return static_cast<float>(a); }
HS_FN float hs_pick(bool c, float a, float b) { return c ? a : b; }
HS_FN float hs_from_zero(float x) { return 0.0f + x; }

#else

#define HS_FN
#define HS_INOUT(T) inout T
#define HS_IN(T) T
#define HS_ARRAY(T, name, n) inout T name[n]
#define HS_IN_ARRAY(T, name, n) in T name[n]
#define HS_LOOP [loop]
#define HS_TABLES
#define HS_PASS
#define HS_READ(name, i) name[i]

float hs_div(float a, float b)
{
	uint ua = asuint(a), ub = asuint(b);
	int  ea = (int)((ua >> 23) & 255u), eb = (int)((ub >> 23) & 255u);
	uint sgn = (ua ^ ub) & 0x80000000u;
	float res;
	[branch] if (ea == 255 || eb == 255 || eb == 0 || ea == 0)
	{
		bool none = (ea == 255 && (ua & 0x7fffffu) != 0u) || (eb == 255 && (ub & 0x7fffffu) != 0u) || (ea == 255 && eb == 255) || (ea == 0 && eb == 0);
		res = asfloat(none ? 0x7fc00000u : ((ea == 255 || eb == 0) ? (sgn | 0x7f800000u) : sgn));
	}
	else
	{
		uint  A = (ua & 0x7fffffu) | 0x800000u, B = (ub & 0x7fffffu) | 0x800000u;
		uint  lt = A < B ? 1u : 0u;
		float f = asfloat((ua & 0x7fffffu) | 0x3f800000u) / asfloat((ub & 0x7fffffu) | 0x3f800000u);
		uint  q = (uint)(f * (lt != 0u ? 16777216.0f : 8388608.0f));
		int   r = (int)((A << (23u + lt)) - q * B);
		int   iB = (int)B;
		int   n;
		n = (2 * r > iB ? 1 : 0) - (2 * r < -iB ? 1 : 0);
		q += (uint)n; r -= n * iB;
		n = (2 * r > iB ? 1 : 0) - (2 * r < -iB ? 1 : 0);
		q += (uint)n; r -= n * iB;
		n = (2 * r > iB ? 1 : 0) - (2 * r < -iB ? 1 : 0);
		q += (uint)n;
		int e = ea - eb - (int)lt + 127;
		uint bits = sgn;
		if (e >= 255) bits |= 0x7f800000u;
		else if (e > 0) bits |= ((uint)e << 23) | (q & 0x7fffffu);
		res = asfloat(bits);
	}
	return res;
}

float hs_sqrt(float a)
{
	uint u = asuint(a);
	int  e = (int)((u >> 23) & 255u);
	float res;
	[branch] if (e == 255 || (u >> 31) != 0u || e == 0) res = asfloat(e == 0 ? (u & 0x80000000u) : (u == 0x7f800000u ? u : 0x7fc00000u));
	else
	{
		uint  M = (u & 0x7fffffu) | 0x800000u;
		uint  odd = (uint)(e + 1) & 1u;
		uint  sh = 23u + odd;
		float f = asfloat((u & 0x7fffffu) | (odd != 0u ? 0x40000000u : 0x3f800000u));
		uint  s = (uint)(sqrt(f) * 8388608.0f);
		int   r = (int)((M << sh) - s * s);
		int   n, is;
		is = (int)s; n = (r > is ? 1 : 0) - (r <= -is ? 1 : 0);
		r -= n * (2 * is) + n * n; s += (uint)n;
		is = (int)s; n = (r > is ? 1 : 0) - (r <= -is ? 1 : 0);
		r -= n * (2 * is) + n * n; s += (uint)n;
		is = (int)s; n = (r > is ? 1 : 0) - (r <= -is ? 1 : 0);
		s += (uint)n;
		int E = ((e - 150 - (int)sh) >> 1) + 150;
		res = asfloat(((uint)E << 23) | (s & 0x7fffffu));
	}
	return res;
}

float hs_floor(float a) { return floor(a); }
int   hs_trunc(float a) { return (int)a; }
float hs_float(int a) { return (float)a; }
float hs_pick(bool c, float a, float b)
{
	uint m = c ? 0xffffffffu : 0u;
	return asfloat((asuint(a) & m) | (asuint(b) & ~m));
}
float hs_from_zero(float x)
{
	uint u = asuint(x);
	return asfloat((u & 0x7f800000u) == 0u ? 0u : u);
}

#endif

HS_FN float hs_min(float a, float b) { return hs_pick(b < a, b, a); }
HS_FN float hs_max(float a, float b) { return hs_pick(a < b, b, a); }
HS_FN float hs_clamp(float v, float lo, float hi) { return hs_pick(v < lo, lo, hs_pick(hi < v, hi, v)); }

HS_FN float hs_flush(float a) { return asfloat((asuint(a) & 0x7f800000u) == 0u ? (asuint(a) & 0x80000000u) : asuint(a)); }
HS_FN float hs_abs(float a) { return asfloat(asuint(a) & 0x7fffffffu); }
HS_FN bool  hs_bad(float a) { return (asuint(a) & 0x7f800000u) == 0x7f800000u; }

HS_FN float hs_half(uint h) { return asfloat((((h & 0x7fffu) << 13) + 0x38000000u) | ((h & 0x8000u) << 16)); }

HS_FN float  hs_dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HS_FN float3 hs_cross(float3 a, float3 b) { return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
HS_FN float  hs_length(float3 a) { return hs_sqrt(hs_dot(a, a)); }
HS_FN bool   hs_finite(float3 a) { return !(hs_bad(a.x) || hs_bad(a.y) || hs_bad(a.z)); }

struct hs_m34
{
	float3 x; float tx;
	float3 y; float ty;
	float3 z; float tz;
};
HS_FN float3 hs_point(hs_m34 m, float3 p)
{
	return float3(m.x.x * p.x + m.x.y * p.y + m.x.z * p.z + m.tx, m.y.x * p.x + m.y.y * p.y + m.y.z * p.z + m.ty,
		m.z.x * p.x + m.z.y * p.y + m.z.z * p.z + m.tz);
}
HS_FN float3 hs_turn(hs_m34 m, float3 v)
{
	return float3(m.x.x * v.x + m.x.y * v.y + m.x.z * v.z, m.y.x * v.x + m.y.y * v.y + m.y.z * v.z,
		m.z.x * v.x + m.z.y * v.y + m.z.z * v.z);
}
HS_FN void hs_add_scaled(HS_INOUT(hs_m34) m, hs_m34 o, float w)
{
	m.x = m.x + o.x * w; m.tx = m.tx + o.tx * w;
	m.y = m.y + o.y * w; m.ty = m.ty + o.ty * w;
	m.z = m.z + o.z * w; m.tz = m.tz + o.tz * w;
}
HS_FN float hs_mul34_one(float s, float3 row, float b0, float b1, float b2)
{
	s = s + row.x * b0;
	s = s + row.y * b1;
	return s + row.z * b2;
}
HS_FN float hs_mul33_one(float3 row, float b0, float b1, float b2)
{
	float s = hs_from_zero(row.x * b0);
	s = s + row.y * b1;
	return s + row.z * b2;
}
HS_FN hs_m34 hs_mul34(hs_m34 a, hs_m34 b)
{
	hs_m34 r;
	r.x = float3(hs_mul33_one(a.x, b.x.x, b.y.x, b.z.x), hs_mul33_one(a.x, b.x.y, b.y.y, b.z.y), hs_mul33_one(a.x, b.x.z, b.y.z, b.z.z));
	r.y = float3(hs_mul33_one(a.y, b.x.x, b.y.x, b.z.x), hs_mul33_one(a.y, b.x.y, b.y.y, b.z.y), hs_mul33_one(a.y, b.x.z, b.y.z, b.z.z));
	r.z = float3(hs_mul33_one(a.z, b.x.x, b.y.x, b.z.x), hs_mul33_one(a.z, b.x.y, b.y.y, b.z.y), hs_mul33_one(a.z, b.x.z, b.y.z, b.z.z));
	r.tx = hs_mul34_one(a.tx, a.x, b.tx, b.ty, b.tz);
	r.ty = hs_mul34_one(a.ty, a.y, b.tx, b.ty, b.tz);
	r.tz = hs_mul34_one(a.tz, a.z, b.tx, b.ty, b.tz);
	return r;
}

HS_FN float hs_sin_turns(float t)
{
	float f = t - hs_floor(t + 0.5f);
	float s = 1.0f;
	if (f < 0.0f) { f = -f; s = -1.0f; }
	if (f > 0.25f) f = 0.5f - f;
	float z = f * f;
	float p = -15.09464257682298f + z * 3.819952584848281f;
	p = 42.05869394489765f + z * p;
	p = -76.70585975306136f + z * p;
	p = 81.60524927607504f + z * p;
	p = -41.34170224039976f + z * p;
	p = 6.283185307179586f + z * p;
	return s * (f * p);
}

HS_FN float hs_turns(float a)
{
	float k = hs_floor(a * 0.15915494309189535f + 0.5f);
	return ((a - k * 6.28125f) - k * 0.0019353071795864769f) * 0.15915494309189535f;
}
HS_FN float hs_sin(float a) { return hs_sin_turns(hs_turns(a)); }
HS_FN float hs_cos(float a) { return hs_sin_turns(hs_turns(a) + 0.25f); }

HS_FN float hs_exp(float x)
{
	if (x > 88.0f) x = 88.0f;
	if (x < -87.0f) return 0.0f;
	float k = hs_floor(x * 1.44269504088896341f + 0.5f);
	float r = x - k * 0.693359375f;
	r = r - k * -2.12194440e-4f;
	float y = 1.9875691500e-4f;
	y = y * r + 1.3981999507e-3f;
	y = y * r + 8.3334519073e-3f;
	y = y * r + 4.1665795894e-2f;
	y = y * r + 1.6666665459e-1f;
	y = y * r + 5.0000001201e-1f;
	y = y * (r * r) + r;
	y = y + 1.0f;
	return y * asfloat((uint)(hs_trunc(k) + 127) << 23);
}

HS_FN float hs_log(float x)
{
	uint u = asuint(x);
	if (!(x > 0.0f) || (u >> 23) == 0u) return -87.0f;
	int   e = (int)(u >> 23) - 126;
	float m = asfloat((u & 0x7fffffu) | 0x3f000000u);
	if (m < 0.707106781186547524f) { e = e - 1; m = m + m; }
	m = m - 1.0f;
	float z = m * m;
	float y = 7.0376836292e-2f;
	y = y * m + -1.1514610310e-1f;
	y = y * m + 1.1676998740e-1f;
	y = y * m + -1.2420140846e-1f;
	y = y * m + 1.4249322787e-1f;
	y = y * m + -1.6668057665e-1f;
	y = y * m + 2.0000714765e-1f;
	y = y * m + -2.4999993993e-1f;
	y = y * m + 3.3333331174e-1f;
	y = y * m * z;
	float fe = hs_float(e);
	y = y + fe * -2.12194440e-4f;
	y = y - 0.5f * z;
	return (m + y) + fe * 0.693359375f;
}

HS_FN float hs_pow(float a, float b) { return a > 0.0f ? hs_exp(b * hs_log(a)) : 0.0f; }

HS_FN float hs_acos(float x)
{
	float a = hs_abs(x);
	a = hs_pick(a > 1.0f, 1.0f, a);
	bool  outer = a > 0.5f;
	float z = outer ? 0.5f * (1.0f - a) : a * a;
	float s = outer ? hs_sqrt(z) : a;
	float p = 4.2163199048e-2f;
	p = p * z + 2.4181311049e-2f;
	p = p * z + 4.5470025998e-2f;
	p = p * z + 7.4953002686e-2f;
	p = p * z + 1.6666752422e-1f;
	p = p * z * s + s;
	if (outer)
	{
		p = p + p;
		return x < 0.0f ? 3.14159265358979324f - p : p;
	}
	return x < 0.0f ? 1.57079632679489662f + p : 1.57079632679489662f - p;
}

HS_FN float hs_atan2(float y, float x)
{
	float ax = hs_abs(x), ay = hs_abs(y);
	bool  steep = ay > ax;
	float hi = hs_pick(steep, ay, ax), lo = hs_pick(steep, ax, ay);
	if (!(hi > 0.0f)) return 0.0f;
	float t = hs_div(lo, hi), base = 0.0f;
	if (t > 0.414213562373095049f) { t = hs_div(t - 1.0f, t + 1.0f); base = 0.785398163397448310f; }
	float z = t * t;
	float p = 8.05374449538e-2f;
	p = p * z + -1.38776856032e-1f;
	p = p * z + 1.99777106478e-1f;
	p = p * z + -3.33329491539e-1f;
	p = p * z * t + t;
	p = base + p;
	if (steep) p = 1.57079632679489662f - p;
	if (x < 0.0f) p = 3.14159265358979324f - p;
	return y < 0.0f ? -p : p;
}

#ifdef __cplusplus
}
#endif
#endif
