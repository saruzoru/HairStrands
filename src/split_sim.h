// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "split_rules.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace hs::split {
struct Handed;
struct Ways;

class SplitSim {
public:
	SplitSim();
	~SplitSim();
	SplitSim(SplitSim&&) noexcept;
	SplitSim& operator=(SplitSim&&) noexcept;

	void attach(int parts);

	struct Added {
		const Carriers*    plan = nullptr;
		const PartNumbers* numbers = nullptr;
	};
	void plan(const Carriers& strands, const PartNumbers& numbers, const std::vector<Added>& added, const Look& look);

	void open(const Opening& now, const uint8_t* draws, const std::vector<const uint8_t*>& addedDraws);

	size_t copies() const;

	void begin(const StrandSim& main, const std::vector<const Hang*>& added);
	void step(size_t copy, const std::vector<M34>& mats, float dt, const Params& p, const FrameInput& in);

	void stepHang(size_t copy, size_t part, const StrandSim& main, const std::vector<M34>& mats, float dt, const Params& sp,
	              const HangParams& p, const FrameInput& in, const HangPose& pose);

	void end(const StrandSim& main, const std::vector<const Handed*>& handed, float seconds);

	Ways strands() const;
	Ways ribbons(size_t part) const;

	bool             asMain = false;
	const StrandSim* solver(size_t copy) const;
	const Hang*      hanging(size_t copy, size_t part) const;
	bool             through = false;
	bool             stays = false;
	uint32_t         turnedBack() const;

private:
	struct Impl;
	std::unique_ptr<Impl> d_;
};

}
