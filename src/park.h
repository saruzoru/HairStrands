// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "RE/Skyrim.h"

#include <cstring>

namespace hsp {
inline RE::NiNode* ParkNode() {
    static RE::NiNode* park = [] {
        auto* n = RE::NiNode::Create(0);
        if (n) {
            n->IncRefCount();
            n->name = RE::BSFixedString("HairStrands parked bone");
            n->local.scale = 0.0f;
            n->world.scale = 0.0f;
        }
        return n;
    }();
    return park;
}

inline bool OwnBoneTransforms(RE::NiSkinInstance* skin, const RE::NiSkinInstance* proto, std::uint32_t nb, bool alsoShared = false) {
    if (!skin || !skin->boneWorldTransforms || nb == 0) return false;
    const bool shared = alsoShared || (proto && proto->boneWorldTransforms == skin->boneWorldTransforms);
    if (!shared) return false;
    auto** own = static_cast<const RE::NiTransform**>(RE::calloc(nb, sizeof(RE::NiTransform*)));
    if (!own) return false;
    for (std::uint32_t b = 0; b < nb; ++b) own[b] = skin->boneWorldTransforms[b];
    skin->boneWorldTransforms = own;
    return true;
}

inline void ParkSkinBones(RE::BSGeometry* g) {
    auto* park = ParkNode();
    if (!g || !park) return;
    auto* skin = g->GetGeometryRuntimeData().skinInstance.get();
    if (!skin || !skin->skinData || !skin->bones || !skin->boneWorldTransforms) return;
    const std::uint32_t nb = skin->skinData->GetBoneCount();
    for (std::uint32_t b = 0; b < nb; ++b) {
        skin->bones[b] = park;
        skin->boneWorldTransforms[b] = &park->world;
    }
    skin->rootParent = park;
}

inline int StripSmpData(RE::NiAVObject* o, int depth = 0) {
    if (!o || depth > 16) return 0;
    int n = 0;
    for (int i = int(o->GetExtraDataSize()) - 1; i >= 0; --i) {
        auto* x = o->GetExtraDataAt(std::uint16_t(i));
        const char* nm = x ? x->name.c_str() : nullptr;
        if (nm && (std::strcmp(nm, "HDT Skinned Mesh Physics Object") == 0 || std::strcmp(nm, "HDT Havok Path") == 0)) {
            o->RemoveExtraDataAt(std::uint16_t(i));
            ++n;
        }
    }
    if (auto* node = o->AsNode())
        for (auto& c : node->GetChildren()) n += StripSmpData(c.get(), depth + 1);
    return n;
}

}
