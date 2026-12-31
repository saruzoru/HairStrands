// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "npc_portrait_mesh.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <iterator>
#include <new>
#include <string_view>
#include <system_error>
#include <utility>

namespace hsp::portrait {
namespace {
using Bytes = std::span<const std::uint8_t>;
using Text = std::string_view;
using Index = std::uint32_t;
using Tri = std::array<Index, 3>;
constexpr std::size_t kBytes = 32u * 1024 * 1024;
constexpr std::size_t kVertices = 140000, kTriangles = 260000, kSurfaces = 48;
constexpr std::size_t kGuides = 8192, kSamples = 65536;
static_assert(std::endian::native == std::endian::little);
struct Invalid {};
void require(bool ok) { if (!ok) throw Invalid{}; }

struct Reader {
    Bytes data;
    Bytes take(std::size_t count) {
        require(count <= data.size());
        const auto r = data.first(count);
        data = data.subspan(count);
        return r;
    }
    template<class T> T number() {
        T x{};
        const auto b = take(sizeof x);
        std::memcpy(&x, b.data(), sizeof x);
        return x;
    }
    Index u32() { return number<Index>(); }
    Index u16() { return number<std::uint16_t>(); }
    Index u8() { return number<std::uint8_t>(); }
    Index amount(Index limit) {
        const auto v = u32();
        require(v <= limit);
        return v;
    }
    float scalar() {
        const auto f = number<float>();
        require(std::isfinite(f) && std::abs(f)<100000.f);
        return f;
    }
    Point point() { return {scalar(), scalar(), scalar()}; }
    Text string() {
        const auto b = take(amount(4096));
        return {reinterpret_cast<const char*>(b.data()), b.size()};
    }
};

struct Block { Text type; Bytes data; };
struct Nif {
    std::vector<Text> names;
    std::vector<Block> blocks;
    explicit Nif(Bytes bytes) {
        require(!bytes.empty() && bytes.size() <= kBytes);
        Reader r{bytes};
        constexpr Text magic = "Gamebryo File Format, Version 20.2.0.7\n";
        const auto prefix = r.take(magic.size());
        require(std::memcmp(prefix.data(),magic.data(),prefix.size())==0);
        require(r.u32()==0x14020007 && r.u8()==1 && r.u32()==12);
        const auto count=r.amount(4096);
        require(count && r.u32()==100);
        for (int i=0;i<3;++i) r.take(r.u8());
        const auto types=r.u16();
        require(types>0 && types<=512);
        std::vector<Text> table(types);
        for (auto& t:table) t=r.string();
        blocks.resize(count);
        for (auto& b:blocks) {
            const auto index=r.u16() & 0x7FFFu;
            require(index<table.size());
            b.type=table[index];
        }
        std::vector<Index> sizes(count);
        for (auto& z:sizes) z=r.amount(Index(kBytes));
        names.resize(r.amount(16384));
        r.amount(4096);
        for (auto& name:names) name=r.string();
        r.take(4u*r.amount(4096));
        for (Index i=0;i<count;++i) blocks[i].data=r.take(sizes[i]);
        const auto roots=r.amount(count);
        require(roots>0);
        for (Index i=0;i<roots;++i) require(r.u32()<count);
        require(r.data.empty());
    }
    const Block& block(Index i) const {
        require(i<blocks.size());
        return blocks[i];
    }
    Reader reader(Index i,Text type) const {
        const auto& b=block(i);
        require(b.type==type);
        return {b.data};
    }
    Text name(Index i) const {
        if (i==0xffffffffu) return {};
        require(i<names.size());
        return names[i];
    }
};

Point sub(Point a,Point b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
Point add(Point a,Point b) { return {a.x+b.x,a.y+b.y,a.z+b.z}; }
Point mul(Point a,float f) { return {a.x*f,a.y*f,a.z*f}; }
Point cross(Point a,Point b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
float dot(Point a,Point b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
struct Binding {
    Point rows[3], shift;
    float scale;
    Point transform(Point p) const {
        const Point q=add(shift,mul({dot(rows[0],p),dot(rows[1],p),dot(rows[2],p)},scale));
        require(dot(q,q)<512.f*512.f);
        return q;
    }
};

Binding headBind(const Nif& f,Index skin,Index& partition) {
    const auto& b=f.block(skin);
    require(b.type=="BSDismemberSkinInstance" || b.type=="NiSkinInstance");
    Reader inst{b.data};
    auto data=f.reader(inst.u32(),"NiSkinData");
    partition=inst.u32();
    inst.u32();
    const auto count=inst.amount(256);
    data.take(52);
    require(count && count==data.u32());
    const bool weights=data.u8()!=0;
    for (Index i=0;i<count;++i) {
        const auto& node=f.block(inst.u32());
        Reader n{node.data};
        const auto name=f.name(n.u32());
        if (name=="NPC Head [Head]") {
            Binding m{};
            for (auto& row:m.rows) {
                row=data.point();
                require(dot(row,row)>0.25f && dot(row,row)<4.f);
            }
            m.shift=data.point();
            m.scale=data.scalar();
            require(m.scale>0.001f && m.scale<100.f);
            return m;
        }
        data.take(68);
        const auto pairs=data.u16();
        if (weights) data.take(6u*pairs);
    }
    throw Invalid{};
}

struct Budget {
    std::size_t vertices=kVertices, triangles=kTriangles, samples=kSamples;
    void charge(std::size_t& available,std::size_t used) {
        require(used<=available);
        available-=used;
    }
};

std::string texturePath(Text raw) {
    if (raw.empty() || raw.size()>512) return {};
    if (raw.back()=='\0') raw.remove_suffix(1);
    if (raw.empty()) return {};
    std::string path(raw);
    for (char& c:path) {
        if (c=='/') c='\\';
        if (static_cast<unsigned char>(c)<32 || c==':' || c=='*' || c=='?' || c=='"' || c=='<' || c=='>' || c=='|') return {};
    }
    std::string lower(path);
    for (char& c:lower) if (c>='A' && c<='Z') c=char(c+('a'-'A'));
    if (!lower.ends_with(".dds")) return {};
    std::size_t start=lower.starts_with("data\\") ? 5u : 0u;
    if (Text(lower).substr(start).starts_with("textures\\")) start+=9;
    for (std::size_t at=start;at<path.size();) {
        const auto end=path.find('\\',at);
        const Text component=Text(path).substr(at,end==path.npos?Text::npos:end-at);
        if (component.empty() || component.back()=='.' || component.back()==' ') return {};
        if (end==path.npos) break;
        at=end+1;
    }
    return "textures\\"+path.substr(start);
}

struct UVMap {
    float u{},v{},su{1},sv{1};
};

UVMap material(const Nif& f,Index shader,Surface& surface,Index& kind) {
    if (shader==0xffffffffu) return {};
    try {
        auto r=f.reader(shader,"BSLightingShaderProperty");
        kind=r.u32();
        r.u32();
        r.take(r.amount(64)*4u);
        r.take(12);
        const UVMap transform{r.scalar(),r.scalar(),r.scalar(),r.scalar()};
        const auto ref=r.u32();
        if (ref==0xffffffffu) return transform;
        auto textures=f.reader(ref,"BSShaderTextureSet");
        const auto count=textures.amount(32);
        std::array<std::string,9> paths;
        for (Index i=0;i<count;++i) {
            const auto path=textures.string();
            if (i<paths.size()) paths[i]=texturePath(path);
        }
        surface.paths=std::move(paths);
        return transform;
    } catch (const Invalid&) {
        return {};
    }
}

float halfUV(Index bits) {
    const auto sign=(bits&0x8000u)<<16;
    const auto exponent=(bits>>10)&31u, mantissa=bits&1023u;
    if (exponent==0) return float(mantissa)*(sign ? -0x1p-24f : 0x1p-24f);
    if (exponent==31) throw Invalid{};
    return std::bit_cast<float>(sign|((exponent+112u)<<23)|(mantissa<<13));
}

void readUV(Surface& s,Bytes vb,std::uint64_t desc,Index stride,Index skip,Index nv,const UVMap& m) {
    const Index offset=Index((desc>>8)&15u)*4;
    if (((desc>>44)&2u)==0 || offset+4>stride) return;
    try {
        s.uv.reserve(nv-skip);
        for (Index i=skip;i<nv;++i) {
            Reader r{vb.subspan(std::size_t(i)*stride+offset,4)};
            const float u=halfUV(r.u16())*m.su+m.u;
            const float v=halfUV(r.u16())*m.sv+m.v;
            require(std::abs(u)<=4096.f && std::abs(v)<=4096.f);
            s.uv.push_back({u,v});
        }
    } catch (const Invalid&) {
        s.uv.clear();
    }
}

Surface::Kind category(Text n,Index shader) {
    std::string s(n);
    for (char& c:s) if (c>='A' && c<='Z') c=char(c+('a'-'A'));
    auto has=[&](Text part) { return s.find(part)!=s.npos; };
    if (has("lash")) return Surface::Other;
    if (shader==16 || has("eyes")) return Surface::Eye;
    if (has("brow")) return Surface::Brow;
    if (has("beard") || has("moustache") || has("mustache") || has("facialhair")) return Surface::Beard;
    if (has("mouth") || has("teeth") || has("tongue")) return Surface::Mouth;
    if (has("eye")) return Surface::Eye;
    if (has("hair") || has("scalp") || shader==6) return Surface::Hair;
    if (has("head") || has("face") || shader==4 || shader==5) return Surface::Skin;
    return Surface::Other;
}
Index field(Text layout,Text key) {
    for (std::size_t i=0;i<layout.size();) {
        auto stop=layout.find(';',i);
        if (stop==layout.npos) stop=layout.size();
        const auto word=layout.substr(i,stop-i);
        if (word.starts_with(key)) {
            Index n=0;
            const char* end=word.data()+word.size();
            const auto result=std::from_chars(word.data()+key.size(),end,n);
            require(result.ec==std::errc{} && result.ptr==end);
            return n;
        }
        i=stop+1;
    }
    return 0;
}

void normalise(Surface& s) {
    s.normals.resize(s.vertices.size());
    for (const auto& tri:s.triangles) {
        const auto a=s.vertices[tri[0]],b=s.vertices[tri[1]],c=s.vertices[tri[2]];
        const Point n=cross(sub(b,a),sub(c,a));
        for (const auto i:tri) s.normals[i]=add(s.normals[i],n);
    }
    for (auto& n:s.normals) {
        const float d=dot(n,n);
        n=d>1.e-16f ? mul(n,1.f/std::sqrt(d)) : Point{};
    }
}

void triangles(Reader& r,Index parts,Index nv,std::uint64_t desc,Index skip,Surface& s,Budget& budget) {
    for (Index i=0;i<parts;++i) {
        const Index v=r.u16(), t=r.u16(), bones=r.u16(), strips=r.u16(), weights=r.u16();
        require(v<=nv && bones<=256 && strips==0 && weights<=4);
        budget.charge(budget.triangles,t);
        r.take(2u*bones);
        if (r.u8()) r.take(v*2u);
        if (r.u8()) r.take(v*weights*4u);
        if (r.u8()) r.take(t*6u);
        if (r.u8()) r.take(v*weights);
        r.take(2);
        require(r.number<std::uint64_t>()==desc);
        for (Index j=0;j<t;++j) {
            const Tri face{r.u16(),r.u16(),r.u16()};
            require(face[0]<nv && face[1]<nv && face[2]<nv);
            if (face[0]>=skip && face[1]>=skip && face[2]>=skip)
                s.triangles.push_back({face[0]-skip,face[1]-skip,face[2]-skip});
        }
    }
    require(r.data.empty());
}

bool shape(const Nif& f,const Block& b,bool hair,Mesh& dst,Budget& budget) {
    Reader r{b.data};
    const auto name=f.name(r.u32());
    const auto ext=r.amount(64);
    Text layout;
    for (Index i=0;i<ext;++i) {
        const auto& e=f.block(r.u32());
        if (e.type!="NiStringExtraData") continue;
        Reader fieldReader{e.data};
        if (f.name(fieldReader.u32())=="HairStrands") layout=f.name(fieldReader.u32());
    }
    if (hair && !layout.starts_with("v1;")) return false;
    r.take(8+56+16);
    const auto skin=r.u32(),shader=r.u32();
    r.u32();
    if (skin==0xffffffffu) return false;
    Index shaderKind=0;
    Surface s;
    const auto uvMap=material(f,shader,s,shaderKind);
    s.name=name;
    s.kind=hair?Surface::Hair:category(name,shaderKind);
    if (!hair && s.kind==Surface::Other) return false;
    const auto desc=r.number<std::uint64_t>();
    r.u16();
    const auto nv=r.u16();
    require(nv && r.u32()==0 && r.u32()==0 && r.u32()==16u*nv);
    budget.charge(budget.vertices,nv);
    Index part=0;
    const auto world=headBind(f,skin,part);
    auto pr=f.reader(part,"NiSkinPartition");
    const auto np=pr.amount(128),size=pr.u32(),stride=pr.u32();
    require(np>0 && stride>=4 && stride<=128 && size==nv*stride && pr.number<std::uint64_t>()==desc);
    const auto vb=pr.take(size);
    const auto colorOffset=Index((desc>>24)&15u)*4;
    const bool color=((desc>>44)&32u)!=0 && colorOffset+4<=stride;
    Index skip=0;
    if (hair) {
        const auto strands=field(layout,"strands="),points=field(layout,"points=");
        require(strands>0 && strands<=kGuides && points>=2 && points<=64);
        skip=strands*points*2;
        require(skip<=nv && field(layout,"extra=")==nv-skip);
        budget.charge(budget.samples,strands*points);
        dst.guides.resize(strands);
        for (auto& guide:dst.guides) {
            guide.points.reserve(points);
            for (Index j=0;j<points;++j) {
                const auto a=r.point(); r.take(4);
                const auto c=r.point(); r.take(4);
                guide.points.push_back(world.transform(mul(add(a,c),.5f)));
            }
        }
        s.name+=" [cap]";
    }
    readUV(s,vb,desc,stride,skip,nv,uvMap);
    s.vertices.reserve(nv-skip);
    if (color) s.colors.reserve(nv-skip);
    for (Index i=skip;i<nv;++i) {
        s.vertices.push_back(world.transform(r.point()));
        r.take(4);
        if (color) {
            Reader channel{vb.subspan(std::size_t(i)*stride+colorOffset,4)};
            s.colors.push_back(channel.u32());
        }
    }
    require(r.data.empty());
    triangles(pr,np,nv,desc,skip,s,budget);
    if (!s.triangles.empty()) {
        normalise(s);
        dst.surfaces.push_back(std::move(s));
    }
    return true;
}

bool load(Bytes data,bool hair,Mesh& out) {
    try {
        const Nif nif(data);
        Mesh tmp;
        Budget budget;
        std::size_t examined=0;
        for (const auto& b:nif.blocks) {
            if (b.type!="BSDynamicTriShape") continue;
            require(++examined<=kSurfaces);
            if (shape(nif,b,hair,tmp,budget) && hair) break;
        }
        if (hair) {
            require(!tmp.guides.empty() && out.guides.empty());
        } else {
            require(std::any_of(tmp.surfaces.begin(),tmp.surfaces.end(),[](const Surface& s) {
                return s.kind==Surface::Skin && s.vertices.size()>=64;
            }));
        }
        require(out.surfaces.size()<=kSurfaces-tmp.surfaces.size());
        out.surfaces.reserve(out.surfaces.size()+tmp.surfaces.size());
        if (hair) out.guides=std::move(tmp.guides);
        std::move(tmp.surfaces.begin(),tmp.surfaces.end(),std::back_inserter(out.surfaces));
        return true;
    } catch (const Invalid&) {
        return false;
    } catch (const std::bad_alloc&) {
        return false;
    }
}
}
bool LoadFace(std::span<const std::uint8_t> data,Mesh& out) { return load(data,false,out); }
bool LoadHair(std::span<const std::uint8_t> data,Mesh& out) { return load(data,true,out); }
}
