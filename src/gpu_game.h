// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "gpu_fibers.h"
#include "strand_sim.h"
namespace hs { class Hang; }
namespace hsp::gpu {
struct Wearer;
struct Handle {
    std::shared_ptr<Wearer> ref;
    bool blocked=false;
    void Clear();
};
struct Mesh {
    RE::BSDynamicTriShape* shape;
    uint32_t actor, strands, samples, head;
    const std::vector<RE::NiPointer<RE::NiAVObject>>& bones;
    const std::vector<RE::NiTransform>& bind;
    const std::vector<hs::PointSkin>& weights;
    const std::vector<uint8_t>& bytes;
    const std::vector<uint8_t>& normal;
    bool extension=false;
    bool attributesChanged=false;
    const hs::StrandSim* sim=nullptr;
    uint32_t mapping=0;
    const hs::Hang* growth=nullptr;
};
bool GetOverlay(uintptr_t key,ID3D11DeviceContext*,uint32_t strands,uint32_t samples,uint32_t bones,bool motion,Overlay&);
void Install();
void Options(bool enabled,bool npcs);
void ResetMotion();
void RenderThread();
void SavePose(Handle&, const std::vector<hs::M34>& matrices, float hold);
bool Update(Handle&,const Mesh&,Style);
}
