// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "tan_handoff.h"

#include <d3d11.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace hsp::tangpu {
void Flush();

void Drain(hs::tanq::Queue& q);

std::shared_ptr<hs::tanq::Queue> Open(ID3D11Buffer* target);

std::shared_ptr<hs::tanq::Readback> RequestReadback(ID3D11Buffer* vb);

bool ReadBack(ID3D11Buffer* vb, std::vector<std::uint8_t>& out, std::string& why);

void NotePath(bool queued, unsigned long updateTid, unsigned long renderTid);

std::string StatsText();

}
