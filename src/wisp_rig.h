// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "strand_sim.h"

#include <string>
#include <vector>

namespace hs {
struct WispRig {
    uint32_t wisps = 0, points = 0, bones = 0;
    std::vector<uint32_t> boneStart;
    std::vector<std::string> cardBones;
    std::vector<V3> centre;
    std::vector<PointSkin> cardSkin;
    std::vector<M3> bindR;
    std::vector<V3> bindO;
    int32_t headCard = -1;
};

bool loadWispRig(const std::string& path, WispRig& out, std::string& err);
std::string wispBoneName(uint32_t wisp, uint32_t bone);

bool initWispSim(const WispRig& rig, StrandSim& sim, std::string& err);

void computeWispBones(const WispRig& rig, const StrandSim& sim, const std::vector<M34>& cardMats, float drawScale,
                      std::vector<M34>& out);

}
