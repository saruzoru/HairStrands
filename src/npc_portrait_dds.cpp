// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "npc_portrait_dds.h"
#include <DirectXMath.h>
#include <DirectXPackedVector.h>
#include <algorithm>
#include <cstring>
#include <limits>

namespace DirectX {
void D3DXDecodeBC1(XMVECTOR*,const std::uint8_t*) noexcept;
void D3DXDecodeBC2(XMVECTOR*,const std::uint8_t*) noexcept;
void D3DXDecodeBC3(XMVECTOR*,const std::uint8_t*) noexcept;
void D3DXDecodeBC4U(XMVECTOR*,const std::uint8_t*) noexcept;
void D3DXDecodeBC5U(XMVECTOR*,const std::uint8_t*) noexcept;
void D3DXDecodeBC7(XMVECTOR*,const std::uint8_t*) noexcept;
}

#ifdef _MSC_VER
#pragma comment(linker, "/include:HSImageLibraryNotice")
#endif
extern "C" const char HSImageLibraryNotice[]=R"license(DirectXTex
MIT License

    Copyright (c) Microsoft Corporation.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE
)license";

namespace hsp::portrait {
namespace {
using namespace DirectX;
using Decode = void(*)(XMVECTOR*,const std::uint8_t*) noexcept;
struct Format {
    Decode decode{};
    unsigned unit{};
    bool bgra{},opaque{},mono{};
    std::size_t pitch(unsigned w) const { return unit*std::size_t(decode ? (w+3)/4 : w); }
    std::size_t size(unsigned w,unsigned h) const { return pitch(w)*(decode ? (h+3)/4 : h); }
};
constexpr unsigned Code(char a,char b,char c,char d) {
    return unsigned(a)|(unsigned(b)<<8)|(unsigned(c)<<16)|(unsigned(d)<<24);
}
Format dxgi(unsigned fmt) {
    switch (fmt) {
    case 27: case 28: case 29: return {nullptr,4};
    case 61: return {nullptr,1,false,true,true};
    case 70: case 71: case 72: return {D3DXDecodeBC1,8};
    case 73: case 74: case 75: return {D3DXDecodeBC2,16};
    case 76: case 77: case 78: return {D3DXDecodeBC3,16};
    case 79: case 80: return {D3DXDecodeBC4U,8,false,true,true};
    case 82: case 83: return {D3DXDecodeBC5U,16};
    case 87: case 90: case 91: return {nullptr,4,true};
    case 88: case 92: case 93: return {nullptr,4,true,true};
    case 97: case 98: case 99: return {D3DXDecodeBC7,16};
    default: return {};
    }
}
Format GetFormat(const std::uint32_t* h) {
    if (h[20]&4) {
        switch (h[21]) {
        case Code('D','X','T','1'): return dxgi(71);
        case Code('D','X','T','3'): return dxgi(74);
        case Code('D','X','T','5'): return dxgi(77);
        case Code('A','T','I','1'): case Code('B','C','4','U'): return dxgi(80);
        case Code('A','T','I','2'): case Code('B','C','5','U'): return dxgi(83);
        case Code('D','X','1','0'): return h[33]==3 && h[35]==1 && !(h[34]&4) ? dxgi(h[32]) : Format{};
        default: return {};
        }
    }
    if (h[22]==8 && h[23]==255) return dxgi(61);
    const bool rgb=h[23]==255 && h[25]==0x00ff0000;
    const bool bgr=h[25]==255 && h[23]==0x00ff0000;
    if ((!rgb && !bgr) || h[24]!=0xff00 || (h[22]!=32 && h[22]!=24)) return {};
    return {nullptr,h[22]/8,bgr,h[22]!=32 || h[26]!=0xff000000};
}
}

TextureData ReadDDS(std::size_t size,const ReadBytes& read) {
    std::uint32_t h[37]{};
    if (size<128 || size>512u*1024*1024 || !read(0,{reinterpret_cast<std::uint8_t*>(h),std::min(size,sizeof(h))})) return {};
    if (h[0]!=Code('D','D','S',' ') || h[1]!=124 || h[19]!=32 || (h[28]&0xfe00) || h[6]>1) return {};
    unsigned width=h[4],height=h[3],levels=std::max(h[7],1u);
    if (!width || !height || std::max(width,height)>16384 || levels>16) return {};
    auto fmt=GetFormat(h);
    if (!fmt.unit) return {};
    std::size_t at=h[21]==Code('D','X','1','0')?148:128;
    while (levels>1 && (width>512 || height>512)) {
        at+=fmt.size(width,height);
        width=std::max(1u,width/2); height=std::max(1u,height/2); --levels;
    }
    const auto bytes=fmt.size(width,height);
    if (at>size || bytes>size-at || bytes>20u*1024*1024) return {};
    std::vector<std::uint8_t> source(bytes);
    if (!read(at,source)) return {};
    unsigned step=1;
    while (step*512<std::max(width,height)) step*=2;
    auto tex=std::make_shared<Texture>();
    tex->width=int((width+step-1)/step);
    tex->height=int((height+step-1)/step);
    tex->rgba.resize(tex->width*tex->height);
    using namespace DirectX;
    using namespace DirectX::PackedVector;
    const std::size_t row=fmt.pitch(width);
    const auto side=fmt.decode ? 4u : 1u;
    for (unsigned y=0;y<height;y+=std::max(step,side)) {
        for (unsigned x=0;x<width;x+=std::max(step,side)) {
            const auto* src=source.data()+y/side*row+x/side*fmt.unit;
            XMVECTOR pixels[16];
            if (fmt.decode) fmt.decode(pixels,src);
            for (unsigned j=0;j<side && y+j<height;j+=step) for (unsigned i=0;i<side && x+i<width;i+=step) {
                std::uint32_t v=0;
                if (fmt.decode) {
                    XMUBYTEN4 q{};
                    XMStoreUByteN4(&q,pixels[4*j+i]);
                    v=q.v;
                } else {
                    std::memcpy(&v,src,fmt.unit);
                    if (fmt.bgra) v=(v&0xff00ff00u)|((v&255)<<16)|((v>>16)&255);
                }
                if (fmt.mono) v=(v&255)*0x010101u;
                if (fmt.opaque) v|=0xff000000u;
                tex->rgba[(y+j)/step*tex->width+(x+i)/step]=v;
            }
        }
    }
    return tex;
}

TextureData FromDDS(std::span<const std::uint8_t> data) {
    return ReadDDS(data.size(),[data](std::size_t at,std::span<std::uint8_t> dst){
        if (at>data.size() || dst.size()>data.size()-at) return false;
        std::memcpy(dst.data(),data.data()+at,dst.size());
        return true;
    });
}

bool AttachTextures(Mesh& mesh,const std::function<TextureData(const std::string&)>& load) {
    bool skin=false,eyes=false;
    auto get=[&](const std::string& s){return s.empty()?TextureData{}:load(s);};
    for (auto& a:mesh.surfaces) {
        if (a.uv.empty() || a.uv.size()!=a.vertices.size() || (a.kind==Surface::Hair && !mesh.guides.empty()) || a.kind==Surface::Other) continue;
        a.diffuse=get(a.paths[0]);
        if (a.kind==Surface::Skin) {
            if (a.paths[1].find("_msn")!=std::string::npos || a.paths[1].find("_MSN")!=std::string::npos)
                a.normal=get(a.paths[1]);
            a.detail=get(a.paths[3]);
            a.tint=get(a.paths[6]);
            skin |= bool(a.diffuse);
        }
        if (a.kind==Surface::Eye) eyes |= bool(a.diffuse);
    }
    return skin && eyes;
}
}
