// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once
#include "npc_portrait_mesh.h"
#include <functional>
namespace hsp::portrait {
using TextureData = std::shared_ptr<const Texture>;
using ReadBytes = std::function<bool(std::size_t, std::span<std::uint8_t>)>;
TextureData ReadDDS(std::size_t size, const ReadBytes& read);
TextureData FromDDS(std::span<const std::uint8_t> data);
bool AttachTextures(Mesh& mesh, const std::function<TextureData(const std::string&)>& load);
}
