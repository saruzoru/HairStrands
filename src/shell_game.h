// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "shoulder_pose.h"
#include "torso_shell.h"

#include <cstdint>
#include <memory>
#include <string>

namespace hsp::shell {
struct Actor;
struct ActorDeleter { void operator()(Actor* a) const; };
using ActorPtr = std::unique_ptr<Actor, ActorDeleter>;

bool Maintain(ActorPtr& a, RE::Actor* actor, bool on, bool safe, bool shown, const std::string& label);

std::shared_ptr<const hs::TorsoShell> Current(const Actor& a);

bool FillPose(Actor& a, hs::M34* bones, hs::GearBox* gear, std::uint32_t& gearCount, hs::Capsule (&sleeves)[4], hs::shoulder::Follow& shoulders);

const char* StateName(const Actor& a);

}
