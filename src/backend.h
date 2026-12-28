// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "kernel/hs_tables.hlsli"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace hs {
struct Kept
{
	enum class Type : std::uint8_t { kFloat, kFloat3, kInt, kUint, kByte };
	const char* name;
	void*       data;
	std::size_t count;
	Type        type;
};

template <class T, class U>
Kept keptArray(const char* name, std::vector<U>& a)
{
	static_assert(std::is_trivially_copyable_v<U> && sizeof(U) % sizeof(T) == 0);
	static_assert(std::is_same_v<T, float> || std::is_same_v<T, hsk::float3> || std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::uint32_t>);
	constexpr auto type = std::is_same_v<T, float> ? Kept::Type::kFloat : std::is_same_v<T, hsk::float3> ? Kept::Type::kFloat3
		: std::is_same_v<T, std::int32_t> ? Kept::Type::kInt : Kept::Type::kUint;
	return { name, a.data(), a.size() * (sizeof(U) / sizeof(T)), type };
}
template <class U>
Kept keptBytes(const char* name, std::vector<U>& a)
{
	static_assert(sizeof(U) == 1);
	return { name, a.data(), a.size(), Kept::Type::kByte };
}

class Versions
{
public:
	template <class T>
	void touch(const T& member) { of_[&member] = ++last_; }
	template <class T>
	void          number(const T& table, std::uint32_t own) { of_[&table] = own; }
	std::uint32_t of(const void* member) const
	{
		const auto it = of_.find(member);
		return it == of_.end() ? 0u : it->second;
	}

private:
	std::unordered_map<const void*, std::uint32_t> of_;
	std::uint32_t                                  last_ = 0;
};

class Card
{
public:
	virtual ~Card() = default;

	virtual void layout(const char* buffer, std::span<const Kept> arrays) = 0;
	virtual void fill(const char* array, std::uint32_t bits) = 0;
	virtual void copy(const char* to, const char* from) = 0;
	virtual void load(const char* array, const void* data) = 0;

	virtual void table(const char* name, const void* data, std::size_t count, std::size_t stride, std::uint32_t version) = 0;
	virtual void number(const char* name, std::uint32_t value) = 0;
	virtual void run(const char* shader, std::uint32_t count, std::uint32_t points) = 0;

	virtual void finish(const char* call, std::span<const Kept> arrays) = 0;

	virtual bool late(const char* array, void* out, std::size_t bytes) = 0;
};

template <class T, class U>
hsk::hs_view<T> viewOf(const std::vector<U>& a)
{
	static_assert(std::is_trivially_copyable_v<U> && sizeof(U) % sizeof(T) == 0);
	return { reinterpret_cast<const T*>(a.data()), a.size() * (sizeof(U) / sizeof(T)) };
}
template <class T, class U, std::size_t N>
hsk::hs_view<T> viewOf(const std::array<U, N>& a)
{
	static_assert(std::is_trivially_copyable_v<U> && sizeof(U) % sizeof(T) == 0);
	return { reinterpret_cast<const T*>(a.data()), N * (sizeof(U) / sizeof(T)) };
}
template <class T>
hsk::hs_view<T> viewOf(const hsk::hs_view<T>& a) { return a; }
template <class T>
hsk::hs_view<T> viewOf(const T& one) { return { &one, 1 }; }

class Pass
{
public:
	Pass(Card* card, const Versions& versions, const char* shader) : card_(card), versions_(versions), shader_(shader) {}

	template <class T, class S>
	void table(hsk::hs_view<T>& view, const S& source, const char* name)
	{
		view = viewOf<T>(source);
		if (card_) card_->table(name, view.p, view.n, sizeof(T), versions_.of(&source));
	}

	template <class T, class S>
	void state(hsk::hs_view<T>& view, const S& source) { view = viewOf<T>(source); }
	void number(const char* name, std::uint32_t value)
	{
		if (card_) card_->number(name, value);
	}

	bool run(std::size_t count, std::size_t points)
	{
		if (!card_) return false;
		card_->run(shader_, static_cast<std::uint32_t>(count), static_cast<std::uint32_t>(points));
		return true;
	}

private:
	Card*           card_;
	const Versions& versions_;
	const char*     shader_;
};

template <class T, class U>
T (&own(std::vector<U>& a, std::size_t first))[HS_POINTS]
{
	static_assert(std::is_trivially_copyable_v<U> && sizeof(U) % sizeof(T) == 0);
	return *reinterpret_cast<T(*)[HS_POINTS]>(reinterpret_cast<T*>(a.data()) + first);
}

}
