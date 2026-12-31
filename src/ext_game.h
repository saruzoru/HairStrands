// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "layers_game.h"
#include "shell_game.h"
#include "strand_hang.h"
#include "fine_ribbons.h"
#include "split_hair.h"

#include <memory>
#include <string>
#include <vector>

namespace hsp::report { struct Shape; }
namespace hsp::gpu { struct Style; }

namespace hsp::ext {
struct Set;

struct SetDeleter { void operator()(Set* s) const; };
using SetPtr = std::unique_ptr<Set, SetDeleter>;

struct AttachIn {
    RE::Actor* actor = nullptr;
    RE::BSDynamicTriShape* layer0 = nullptr;
    std::string model, name;
    RE::NiAVObject* headNode = nullptr;
    std::uint32_t headIdx = 0;
    bool player = false;
    const hs::StrandSim* sim = nullptr;
    hs::M34 skinToHead{};
    const float* uv = nullptr;
    const std::uint16_t* strandCard = nullptr;
    hs::HangParams params;
    const hs::HangMarks* marks = nullptr;
    const std::uint32_t* col = nullptr;

    std::uint32_t parts = 1;

    bool attachAll = false;
    bool fine = false;
    std::shared_ptr<hs::split::Page> page;
};

const hs::HangMarks* MarksFor(const std::string& name);

SetPtr TryAttach(const AttachIn& in, std::string& why, bool* final = nullptr);

bool PartsPending(const Set& s);

void AttachMore(Set& s, const AttachIn& in);

std::uint32_t PartsAsked(const Set& s);

bool LivelyAsked(const Set& s);

void Detach(SetPtr s, const std::string& why, bool safePoint, bool preserveWarm = false);
void ClearWarmCache();

bool Alive(const Set& s);

bool RigidTie(const Set& s);
bool HasDrape(const Set& s);

void WriteDrape(const Set& s, const hs::StrandSim& sim, float* mesh);

bool Maintain(Set& s, RE::Actor* actor, const hs::StrandSim& sim, const hs::HangParams& p);

bool MaintainShell(Set& s, RE::Actor* actor, bool safe);

void Prepare(Set& s, layers::D3D d3d);

const hs::HangPose* TiePose(const Set& s);

void Run(Set& s, const hs::StrandSim& sim, const std::vector<hs::M34>& mats, float dt, const hs::Params& p,
         const hs::FrameInput& in, hs::split::SplitHair* split = nullptr);

void Present(Set& s, layers::D3D d3d, hs::split::SplitHair* split = nullptr);

void UpdateGpu(Set& s, bool enabled, hsp::gpu::Style style, const hs::StrandSim* parent=nullptr);

void Pace(Set& s, bool paced, double time, double want, bool cut, bool parallel);
void Place(Set& s, double want);

void SubmitMotion(Set& s, bool workerBusy);

std::uint32_t SubmitCoat(Set& s, const hs::StrandSim& sim, float wet, const float tint[3], const float hue[3], const float head[3]);

bool Bounds(const Set& s, hs::V3& lo, hs::V3& hi);

std::uint32_t ParentCuts(const Set& s, std::uint32_t strands, std::vector<std::uint8_t>& out);

std::uint32_t TipCount(const Set& s);

bool TipOf(const Set& s, std::uint32_t pick, hs::V3& tip, hs::V3& above);

void Tails(const Set& s, std::uint32_t strands, std::vector<hs::layers::Tail>& out);
float LengthNow(const Set& s);
void ResetSim(Set& s);

void ReportParts(const Set& s, std::vector<hsp::report::Shape>& out);

struct FineFrame {
    const hs::StrandSim* sim = nullptr;
    float* dyn = nullptr;
    float* was = nullptr;
    float* copy = nullptr;
    const hs::TangentOut* tan = nullptr;
    const float* uv = nullptr;
    const std::uint32_t* col = nullptr;
    const std::vector<hs::M34>* mats = nullptr;
    float dt = 0.0f, wet = 0.0f;
    std::uint32_t most = 0;
    bool parallel = true;
    bool on = false;
    const std::vector<std::uint8_t>* split = nullptr;
    const std::vector<hs::V3>* centre = nullptr;
};
SetPtr TryAttachFine(AttachIn in, std::string& why, bool* final = nullptr);

void PresentFine(Set& s, RE::Actor* actor, const FineFrame& f, layers::D3D d3d);

bool MaintainFine(Set& s, RE::Actor* actor);
std::uint32_t FineShown(const Set& s);

bool FineSame(const Set& s, const float* dyn, const float* held, std::uint32_t points);

SetPtr TryAttachStrips(AttachIn in, std::string& why, bool* final = nullptr);
bool AddStrips(Set& s, AttachIn in, std::string& why, bool* final = nullptr);
std::vector<std::shared_ptr<hs::split::Page>> Pages(const Set& s);
hs::M34 StripBone(const Set& s);

bool PrepareStrips(Set& s, RE::Actor* actor, float wet, layers::D3D d3d);
bool StripsDead(const Set& s);
void PresentStrips(Set& s, bool shown, layers::D3D d3d);
void HideStrips(Set& s, RE::Actor* actor);

std::uint32_t Serial(const Set& s);
bool Settled(const Set& s);
std::vector<hs::Hang*> Hangs(Set& s);
bool AddedShown(const Set& s, std::size_t part);
hs::M34 AddedBone(const Set& s, std::size_t part);
hs::split::SplitHair::Look2 AddedLook(const Set& s, std::size_t part);
void FineWhole(const Set& s, std::vector<std::uint8_t>& whole);

void FlushDeferred();
void SetSafePoint(bool safe);

}
