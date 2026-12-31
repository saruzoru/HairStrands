// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#pragma once

#include "npc_portrait.h"
#include "npc_portrait_mesh.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <vector>

namespace hsp::portrait::draw {
using P = Point;
using RGB = P;
inline P operator+(P a, P b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline P operator-(P a, P b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline P operator*(P a, float b) { return {a.x * b, a.y * b, a.z * b}; }
inline P Mix(P a, P b, float t) { return a + (b - a) * t; }
inline float Dot(P a, P b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline P Cross(P a, P b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
inline P Unit(P p) {
    const float n = Dot(p, p);
    return n > 1e-10f && std::isfinite(n) ? p * (1.f / std::sqrt(n)) : P{};
}
inline float Sat(float v) { return std::clamp(v, 0.f, 1.f); }
inline float Clean(float v) { return std::isfinite(v) ? Sat(v) : 0.f; }
inline float Soft(float v) {
    v = Sat(v);
    return v*v*(3.f - 2.f*v);
}
inline float Sq(float f) { return f*f; }
inline float Random(std::uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return float((v ^ (v >> 16)) & 65535u) / 65535.f;
}
inline bool InRange(P p) {
    return std::abs(p.x) < 96.f && std::abs(p.y) < 96.f && std::abs(p.z) < 96.f;
}
inline std::uint32_t Pack(RGB c) {
    const auto byte = [](float f) { return static_cast<std::uint32_t>(std::clamp(f + .5f, 0.f, 255.f)); };
    return 0xff000000u | byte(c.x) | byte(c.y) << 8 | byte(c.z) << 16;
}
inline RGB Unpack(std::uint32_t c) {
    return {float(c & 255), float((c >> 8) & 255), float((c >> 16) & 255)};
}
struct Settings {
    std::array<float, 5> style{};
    std::array<float, 3> hair{}, skin{};
    int angle{}, width{};
    static constexpr int height = 448;
    bool operator==(const Settings&) const = default;
    static Settings From(const View& v, float aspect) {
        Settings a;
        for (std::size_t i = 0; i < a.style.size(); ++i)
            a.style[i] = std::round(Clean(v.style[i]) * 200.f) * .005f;
        for (std::size_t i = 0; i < a.hair.size(); ++i) {
            a.hair[i] = Clean(v.hairTint[i]);
            a.skin[i] = Clean(v.skinTint[i]);
        }
        a.angle = std::isfinite(v.yaw) ? int(std::round(std::remainder(v.yaw, 360.f))) : 0;
        a.width = 8 * int(std::round(std::clamp(aspect, .375f, 1.25f) * float(height / 8)));
        return a;
    }
};
struct Bitmap {
    int width{}, height{};
    std::vector<std::uint32_t> rgba;
    std::vector<float> depth;
};
using UV = std::array<float,2>;
struct Vertex {
    P at, normal;
    RGB color;
    UV uv{};
};

inline RGB Product(RGB a, RGB b) { return {a.x*b.x,a.y*b.y,a.z*b.z}; }
inline float Value(RGB p) { return .299f*p.x+.587f*p.y+.114f*p.z; }
inline const Texture* Valid(const std::shared_ptr<const Texture>& t) {
    if (!t || t->width < 1 || t->height < 1 || t->width>16384 || t->height>16384) return nullptr;
    return std::size_t(t->width)*t->height==t->rgba.size() ? t.get() : nullptr;
}
inline bool HasAlbedo(const Surface& a) {
    if (!Valid(a.diffuse) || a.uv.size()!=a.vertices.size() || a.triangles.empty()) return false;
    float u0=4096, u1=-4096, v0=4096, v1=-4096;
    for (auto uv:a.uv) {
        if (!(std::abs(uv[0])<4096.f && std::abs(uv[1])<4096.f)) return false;
        u0=std::min(u0,uv[0]); u1=std::max(u1,uv[0]);
        v0=std::min(v0,uv[1]); v1=std::max(v1,uv[1]);
    }
    return u1-u0>.00001f && v1-v0>.00001f;
}
struct Sample {
    RGB rgb;
    float alpha;
};

inline Sample Read(const Texture& t,float u,float v) {
    const float x=(u-std::floor(u))*float(t.width)-.5f;
    const float y=(v-std::floor(v))*float(t.height)-.5f;
    const int ix=int(std::floor(x)), iy=int(std::floor(y));
    const int x0=ix<0 ? t.width-1 : ix;
    const int x1=x0+1==t.width ? 0 : x0+1;
    const int y0=iy<0 ? t.height-1 : iy;
    const int y1=y0+1==t.height ? 0 : y0+1;
    const float fx=x-float(ix), fy=y-float(iy);
    const auto a=t.rgba[y0*t.width+x0], b=t.rgba[y0*t.width+x1];
    const auto c=t.rgba[y1*t.width+x0], d=t.rgba[y1*t.width+x1];
    const float upper=float(a>>24)*(1.f-fx)+float(b>>24)*fx;
    const float lower=float(c>>24)*(1.f-fx)+float(d>>24)*fx;
    return {Mix(Mix(Unpack(a),Unpack(b),fx),Mix(Unpack(c),Unpack(d),fx),fy),
            (upper+(lower-upper)*fy)*(1.f/255.f)};
}
inline P Decode(RGB rgb) {
    return Unit(rgb*(2.f/255.f)-P{1,1,1});
}
struct Material {
    Surface::Kind kind{};
    const Texture *diffuse{}, *normal{}, *detail{}, *tint{};
    std::array<int,3> order{0,1,2};
    P sign{1,1,1};
    explicit Material(const Surface& surface) : kind(surface.kind) {
        if (!HasAlbedo(surface)) return;
        diffuse=surface.diffuse.get();
        if (kind!=Surface::Skin) return;
        tint=Valid(surface.tint);
        detail=Valid(surface.detail);
        normal=Valid(surface.normal);
        if (!normal || surface.normals.size()!=surface.vertices.size()) { normal=nullptr; return; }

        float corr[3][3]{};
        int count=0;
        const auto stride=std::max<std::size_t>(1,surface.vertices.size()/160);
        for (std::size_t i=0; i<surface.vertices.size(); i+=stride) {
            const auto uv=surface.uv[i];
            const auto n=Unit(surface.normals[i]), m=Decode(Read(*normal,uv[0],uv[1]).rgb);
            const float a[]={n.x,n.y,n.z}, b[]={m.x,m.y,m.z};
            for (int j=0;j<3;++j) for (int k=0;k<3;++k) corr[j][k]+=a[j]*b[k];
            ++count;
        }
        float best=0;
        std::array<int,3> axes{0,1,2};
        do {
            const float x=corr[0][axes[0]], y=corr[1][axes[1]], z=corr[2][axes[2]];
            const float score=std::abs(x)+std::abs(y)+std::abs(z);
            if (score>best) {
                order=axes;
                best=score;
                sign={x<0?-1.f:1.f,y<0?-1.f:1.f,z<0?-1.f:1.f};
            }
        } while (std::next_permutation(axes.begin(),axes.end()));
        if (best < .48f*float(count)) normal=nullptr;
    }
    P Normal(float u,float v,P mesh) const {
        if (!normal) return mesh;
        const auto q=Decode(Read(*normal,u,v).rgb);
        const float a[]={q.x,q.y,q.z};
        const auto n=Product(sign,{a[order[0]],a[order[1]],a[order[2]]});
        const float match=Soft((Dot(n,mesh)-.05f)*2.f);
        return Unit(Mix(mesh,n,.54f*match));
    }
};
struct Ring {
    float z, y, xRadius, yRadius;
};
struct Canvas {
    const Settings& input;
    Bitmap& out;
    const int w, h;
    const float c, s;
    float scale{}, top{};
    RGB hair, skin;
    std::size_t triangleBudget = 9'000'000, lineBudget = 2'400'000;
    bool exhausted = false;
    explicit Canvas(const Settings& a, Bitmap& b) :
        input(a), out(b), w(a.width), h(a.height),
        c(std::cos(float(a.angle) * .01745329252f)), s(std::sin(float(a.angle) * .01745329252f)) {
        hair = RGB{a.hair[0], a.hair[1], a.hair[2]} * 218.f + RGB{14.f, 12.f, 11.f};
        skin = RGB{a.skin[0], a.skin[1], a.skin[2]} * 212.f + RGB{25.f, 20.f, 18.f};
        if (Dot(skin, skin) < 4700.f) skin = {174.f, 136.f, 113.f};
    }

    P Rotate(P p) const {
        const float d = s*p.x + c*p.y;
        return {s*p.y - c*p.x, .07f*d - .99755f*p.z, .99755f*d + .07f*p.z};
    }
    P Screen(P p) const {
        const P q = Rotate(p);
        return {w*.5f + q.x*scale, (top + q.y)*scale, q.z};
    }
    void Clear(float crown, float base, float radius) {
        top = std::max(14.5f, crown + 2.f);
        const float rest = std::min(-12.f, base - 3.f);
        const float lower = rest + std::min(0.f, -48.f - rest) * input.style[0];
        scale = std::min(float(h) / (top - lower), float(w) * .47f / std::max(9.f, radius));
        top += std::max(0.f, float(h)/scale - (top - lower)) * .5f;
        out.width = w;
        out.height = h;
        out.rgba.resize(std::size_t(w) * h);
        out.depth.assign(std::size_t(w) * h, -1000.f);
        for (int y = 0; y < h; ++y) {
            const float fy = float(y) / float(h);
            const float vert = Sq((fy - .31f) * 1.23f);
            for (int x = 0; x < w; ++x) {
                const float fx = float(x) / float(w);
                const float bloom = Sq(Sat(1.f - vert - Sq((fx-.43f)*1.35f)));
                auto bg = RGB{15, 19, 25} + RGB{49, 55, 58} * bloom + RGB{10, 7, 3} * (1.f - fy);
                if (x == 0 || y == 0 || x == w-1 || y == h-1) bg = {110, 99, 80};
                out.rgba[y*w+x] = Pack(bg);
            }
        }
    }
    RGB Lit(RGB base, P normal, float fill = 0.f) const {
        const auto n = Rotate(normal);
        const float light = Sat(.18f + .82f * Dot(n, {-.56f,-.65f,.51f}));
        const float rim = Sq(Sat(Dot(n, {.86f,-.34f,-.37f})));
        const float bounce = Sat(n.y) * .08f + fill;
        return base * (.38f + .70f*light + bounce) + RGB{9, 12, 19} + RGB{43, 53, 62}*rim;
    }
    Sample Paint(const Material& material, P n, float u, float v, float ao) const {
        auto src=Read(*material.diffuse,u,v);
        const auto kind=material.kind;
        const bool face=kind==Surface::Skin, eye=kind==Surface::Eye;
        const bool fibers=kind==Surface::Brow || kind==Surface::Beard || kind==Surface::Hair;
        const bool lashes=eye && v<.33f;
        if (face) src.alpha=1.f;
        else {
            if (lashes || kind==Surface::Brow || kind==Surface::Beard) {
                const auto& d=*material.diffuse;
                const float du=.78f/float(d.width), dv=.61f/float(d.height);
                const auto a=Read(d,u+du,v+dv), b=Read(d,u-du,v-dv);
                src.rgb=src.rgb*.5f+(a.rgb+b.rgb)*.25f;
                src.alpha=src.alpha*.5f+(a.alpha+b.alpha)*.25f;
            }
            src.alpha=Soft((src.alpha-.11f)*1.20f);
            if (lashes) src.alpha*=.80f;
            if (src.alpha<=.01f) return src;
        }
        n=Rotate(material.Normal(u,v,Unit(n)));
        const float key=Sat(.25f+.75f*Dot(n,{-.48f,-.59f,.65f}));
        const float side=Sq(Sat(Dot(n,{.89f,-.28f,-.35f})));
        const float bounce=Sat(n.y)*.08f;
        const float halfLight=Sat(Dot(n,{-.264f,-.325f,.908f}));
        const float gloss=Sq(Sq(Sq(Sq(halfLight))));
        const float fill=.61f+.45f*key+bounce;
        RGB color;
        if (face) {
            const auto raw=material.tint ? Read(*material.tint,u,v).rgb : skin;
            const auto tint=Mix(raw,skin,.16f);

            color=Product(src.rgb,tint)*(2.48f/255.f);
            if (material.detail) {
                const auto detail=Read(*material.detail,u,v).rgb;
                color=color*std::clamp(1.f+(Value(detail)-65.f)*.004f,.85f,1.12f);
            }
            const float shadow=Sat((145.f-Value(raw))*.01f);
            color=Mix(color,skin,.095f);
            color=color*(ao*fill)+RGB{12,10,10}+RGB{14,17,21}*side+RGB{6,5,4}*Sq(gloss);
            color=color+RGB{11,1,1}*shadow;
        } else if (fibers) {
            const float value=Value(src.rgb);
            const auto tex=Mix(src.rgb,{value,value,value},.78f);
            color=Product(tex,hair+RGB{22,21,20})*(.0084f*(.65f+.38f*key))+
                  RGB{8,8,9}+RGB{10,12,16}*side;
        } else if (eye) {
            const float gleam=Sq(Sq(Sq(gloss)))*.40f;
            color=lashes ? src.rgb*.82f+RGB{28,22,20} :
                src.rgb*(.92f+.22f*key)+RGB{9,8,8}+RGB{91,96,103}*gleam;
        } else {
            color=src.rgb*(.60f+.26f*key);
        }
        return {color,src.alpha};
    }
    void Triangle(const Vertex& a, const Vertex& b, const Vertex& v, const Material* material=nullptr) {
        const auto& p = a.at;
        const P u = b.at-p, t = v.at-p;
        const float det = u.x*t.y - u.y*t.x;
        if (std::abs(det) < .00001f) return;
        if (material && material->kind==Surface::Skin && det>0.f &&
            Rotate(a.normal+b.normal+v.normal).z<0.f) return;
        const int x0 = std::max(0, int(std::floor(std::min({p.x,b.at.x,v.at.x}))));
        const int x1 = std::min(w-1, int(std::ceil(std::max({p.x,b.at.x,v.at.x}))));
        const int y0 = std::max(0, int(std::floor(std::min({p.y,b.at.y,v.at.y}))));
        const int y1 = std::min(h-1, int(std::ceil(std::max({p.y,b.at.y,v.at.y}))));
        if (x0 > x1 || y0 > y1) return;
        const std::size_t work = std::size_t(x1 - x0 + 1) * (y1 - y0 + 1);
        if (work > triangleBudget) { exhausted = true; return; }
        triangleBudget -= work;
        const float inv = 1.f / det;
        const auto dc = b.color - a.color, ec = v.color - a.color;
        for (int y = y0; y <= y1; ++y) {
            const float dy = y + .5f - p.y;
            for (int x = x0; x <= x1; ++x) {
                const float dx = x + .5f - p.x;
                const float l = inv * (dx*t.y - dy*t.x), m = inv * (dy*u.x - dx*u.y);
                if (l < -.00001f || m < -.00001f || l+m > 1.00001f) continue;
                const int k = y*w+x;
                const float z = p.z + u.z*l + t.z*m;
                if (z < out.depth[k]) continue;
                auto rgb = a.color + dc*l + ec*m;
                if (material) {
                    const float f=1.f-l-m;
                    const float su=a.uv[0]*f+b.uv[0]*l+v.uv[0]*m;
                    const float sv=a.uv[1]*f+b.uv[1]*l+v.uv[1]*m;
                    const auto pixel=Paint(*material,a.normal*f+b.normal*l+v.normal*m,su,sv,rgb.x);
                    if (pixel.alpha<=.01f) continue;
                    rgb=pixel.alpha>=.999f ? pixel.rgb : Mix(Unpack(out.rgba[k]),pixel.rgb,pixel.alpha);
                }
                out.rgba[k] = Pack(rgb);
                out.depth[k] = z;
            }
        }
    }
    void FallbackHead() {
        constexpr Ring rings[] = {
            {10.9f,1,.3f,.3f},{10.25f,1,3.4f,3.9f},{8.6f,1,5.2f,5.6f},{6.3f,1,6.15f,6.95f},
            {3.f,1.4f,6.15f,7.2f},{.8f,1.9f,5.85f,6.8f},{-2.8f,3.1f,4.7f,5.2f},
            {-4.7f,4.4f,2.8f,3.4f},{-5.5f,5.5f,.6f,1.f}};
        constexpr int count = int(std::size(rings));
        constexpr int slices = 40;
        std::array<Vertex, slices> last{}, row{};
        for (int j=0; j<count; ++j) {
            const auto& r = rings[j];
            const auto& a = rings[j ? j-1 : 0];
            const auto& b = rings[std::min(j+1, count-1)];
            for (int i=0; i<slices; ++i) {
                const float q = float(i) * (6.2831853f / slices), x=std::sin(q), y=std::cos(q);
                const P p{r.xRadius*x, r.y + r.yRadius*y, r.z};
                const float dz = ((b.xRadius-a.xRadius)*x*x + (b.yRadius-a.yRadius)*y*y + (b.y-a.y)*y)
                               / std::max(.1f, a.z-b.z);
                const auto n = Unit({x, y*r.xRadius/r.yRadius, dz});
                row[i] = {Screen(p), p, Lit(skin, n)};
            }
            if (j) for (int i=0; i<slices; ++i) {
                const int next = (i+1)%slices;
                Triangle(last[i], row[i], row[next]);
                Triangle(last[i], last[next], row[next]);
            }
            last = row;
        }
    }
    void SurfaceMesh(const Surface& a) {
        const auto size = a.vertices.size();
        if (!size || a.triangles.empty()) return;
        const bool supplied = a.normals.size() == size;
        std::vector<P> normals(supplied ? 0 : size);
        if (!supplied) {
            for (const auto& t : a.triangles) {
                const auto i=t[0], j=t[1], k=t[2];
                if (i>=size || j>=size || k>=size) continue;
                const auto n = Cross(a.vertices[j]-a.vertices[i], a.vertices[k]-a.vertices[i]);
                normals[i] = normals[i]+n;
                normals[j] = normals[j]+n;
                normals[k] = normals[k]+n;
            }
        }
        const auto& source = supplied ? a.normals : normals;
        const Material material(a);
        const bool textured=material.diffuse!=nullptr;
        if (!textured && (a.kind!=Surface::Hair || !a.name.ends_with(" [cap]"))) return;
        float orient = 0;
        for (std::size_t i=0; i<size; ++i) orient += Dot(source[i], a.vertices[i] - P{0,2,2});
        std::vector<Vertex> verts(size);
        for (std::size_t i=0; i<size; ++i) {
            auto n = Unit(source[i]);
            if (orient < 0 && a.kind!=Surface::Eye && a.kind!=Surface::Brow) n = n * -1.f;
            auto p=a.vertices[i];
            float tuck=0.f;
            if (a.kind==Surface::Skin && p.z < -4.8f) {
                tuck=Soft((-p.z-4.8f)/3.25f);
                const float radius=std::sqrt(Sq(p.x)+Sq(p.y));
                const float factor=1.f-tuck*Sat(1.f-4.25f/std::max(.1f,radius));
                p.x*=factor;
                p.y*=factor;
            }
            const auto xyz=Screen(p);
            if (textured) {
                const float occlusion=a.colors.size()==size ? .88f+.12f*Value(Unpack(a.colors[i]))/255.f : 1.f;
                verts[i]={xyz,n,{occlusion*(1.f-.20f*tuck),0,0},a.uv[i]};
            } else verts[i]={xyz,n,Lit(hair*.70f,n)};
        }
        const int passes=a.kind==Surface::Eye ? 2 : 1;
        for (int pass=0; pass<passes; ++pass) for (const auto& t : a.triangles) {
            if (exhausted) break;
            if (t[0]>=size || t[1]>=size || t[2]>=size) continue;
            if (passes==2) {
                const bool strip=(a.uv[t[0]][1]+a.uv[t[1]][1]+a.uv[t[2]][1])<.99f;
                if (strip!=(pass==1)) continue;
            }
            Triangle(verts[t[0]],verts[t[1]],verts[t[2]],textured ? &material : nullptr);
        }
    }
    void Stroke(P a, P b, RGB color, float diameter) {
        const auto d = b-a;
        const bool wide = std::abs(d.x)>=std::abs(d.y);
        const float extent = wide ? std::abs(d.x) : std::abs(d.y);
        const int steps = std::max(1,int(std::ceil(extent)));
        if (std::size_t(steps)>lineBudget) { exhausted = true; return; }
        lineBudget -= steps;
        const auto half = std::clamp(.5f*diameter*scale,.08f,1.7f);
        const int reach = half<1.f ? 1 : 2;
        const auto packed = Pack(color);
        for (int i=0; i<steps; ++i) {
            const P sample = a + d * ((float(i)+.5f)/float(steps));
            if (sample.x < 0 || sample.x >= w || sample.y < 0 || sample.y >= h) continue;
            const int x0=int(sample.x), y0=int(sample.y);
            const float center = wide ? sample.y : sample.x;
            for (int k=-reach; k<=reach; ++k) {
                const int x = x0 + (wide?0:k), y = y0 + (wide?k:0);
                if (x<0 || x>=w || y<0 || y>=h) continue;
                const auto index = y*w+x;
                if (sample.z < out.depth[index]) continue;
                const float offset = std::abs(float(wide?y:x)+.5f-center);
                const float coverage = std::min(2.f*half,half+.5f-offset);
                if (coverage <= 0.f) continue;
                out.rgba[index] = coverage >= .999f ? packed : Pack(Mix(Unpack(out.rgba[index]),color,coverage));
                if (coverage >= .38f) out.depth[index] = sample.z;
            }
        }
    }
    RGB StrandColor(P at, P direction, float pigment, float u, float grease) const {
        const auto n = Unit({at.x,at.y-1.f,std::max(0.f,at.z-1.f)});
        const auto norm = Rotate(n);
        const float key = Sat(.48f+.52f*Dot(norm, {-.71f,-.49f,.48f}));
        const float band = Dot(Rotate(Unit(direction)), {-.28f,-.36f,.89f}) + .09f;
        const float glint = Sq(Sat(1.f - Sq(band) * (10.f + 19.f*grease)));
        const float light = .48f+.58f*key+.14f*Soft(3.f*u);
        const float rim = Sq(Sat(norm.x-.1f*norm.y));
        return hair*(light*pigment*(1.f-.36f*grease)) + RGB{1,.91f,.74f} *
               (glint*(23.f+31.f*grease)*(.62f+.38f*key)) + RGB{20,24,32}*rim;
    }
    void Strand(const Guide& guide, std::uint32_t id, float weight) {
        const auto& p = guide.points;
        const auto [length,variation,taper,curl,grease] = input.style;
        const auto root = p.front(), tip = p.back();
        const auto drop = root.z - tip.z;
        const auto endDir = Unit(tip - p[(p.size()-1)*2/3]);
        const auto lock = std::uint32_t((int(tip.x+100.f)*257 + int(tip.y+100.f)));
        const float random = Random(id+19);
        const float tone = .73f+.44f*Random(id+283)+.12f*Random(lock);
        const float phase = 6.2831853f * (.78f*Random(lock+31) + .22f*Random(id+57));
        const bool face = tip.y>5.f && std::abs(tip.x)<4.6f;
        const bool hang = !face && tip.z < 3.f && drop > 2.f && (endDir.z<-.36f || tip.z<-.5f);
        const float r = .6f*random*std::sqrt(random)+.4f*Random(lock+119);
        const float extra = hang ? length * std::max(0.f,tip.z + 43.f + (random-.5f)*3.f) *
                                   (1.f-.85f*variation*r) : 0.f;
        const float radius = weight*(.15f + .08f*Random(id+907));
        const float wave = curl*(1.f-.28f*grease);
        auto at = root;
        for (std::size_t j=1; j<p.size(); ++j) {
            const float u = float(j)/float(p.size()-1);
            P q = p[j];
            if (wave > 0.f) {
                const float a = phase + u * (4.f+.28f*std::max(0.f,drop));
                const float m = wave * (hang ? .65f : .32f) * u*u;
                q.x += m*std::cos(a);
                q.y += m*std::sin(a);
            }
            const float width = radius * (extra>.1f ? 1.f : 1.f-.77f*Soft((u-.65f)/.35f));
            Stroke(Screen(at),Screen(q),StrandColor(q,q-at,tone,u,grease),width);
            at=q;
        }
        if (extra < .04f || exhausted) return;
        const float side = tip.y > 1.f ? 1.f : -1.f;
        const float width = weight*.25f * (.76f+.45f*random);
        const float start = .88f-.73f*taper;
        const int n = std::clamp(int(std::ceil(extra*(.42f+wave*.9f))),3,52);
        const P attach = at;
        const float lockWave = .35f+.36f*Random(lock+14);
        for (int k=1; k<=n; ++k) {
            const float u=float(k)/float(n), d=extra*u;
            const float waveIn=Soft(d/3.f), angle=phase + d*(.53f+.52f*curl);
            const float curlRadius=wave*waveIn*(.58f+.66f*lockWave);
            P q = attach;
            q.z -= d;
            q.x += endDir.x*std::min(d,2.5f) + lockWave*waveIn*std::sin(.19f*d+phase) + curlRadius*std::cos(angle);
            q.y += endDir.y*std::min(d,2.5f) + curlRadius*std::sin(angle);
            const float shoulder = Soft((-q.z-4.2f)/10.f);
            const float contour = 4.35f + shoulder*(4.57f - .8f*Soft((-q.z-24.f)/11.f));
            const float clearance = contour*std::sqrt(Sat(1.f-Sq(q.x/(4.4f+12.6f*shoulder))));
            const float rest = std::max(side*q.y, clearance + .37f*random + .3f*curlRadius);
            q.y += (side*rest-q.y)*Soft(d/2.4f);
            const float thin = Sat((u-start)/(1.f-start));
            const float diameter = width*(1.f-(.70f+.25f*taper)*thin);
            Stroke(Screen(at),Screen(q),StrandColor(q,q-at,tone,1.f,grease),diameter);
            at=q;
        }
    }
};

inline bool Render(const Mesh& mesh, const Settings& settings, Bitmap& out) {
    if (settings.width<168 || settings.width>560 || mesh.surfaces.size()>128 || mesh.guides.size()>16384)
        return false;
    Canvas canvas(settings,out);
    std::size_t verts=0, faces=0, samples=0;
    bool skin=false, cap=false, geometry=false, faceTexture=false, eyes=false;
    float crown=10.f, base=0.f, radius=8.f;
    const auto include=[&](P p) {
        crown=std::max(crown,p.z);
        base=std::min(base,p.z);
        radius=std::max(radius,std::sqrt(Sq(p.x)+Sq(p.y)));
    };
    for (const auto& g:mesh.guides) {
        if (g.points.size()<2 || g.points.size()>128 || (samples+=g.points.size())>300000) return false;
        for (const auto& p:g.points) {
            if (!InRange(p)) return false;
            include(p);
        }
    }
    const auto skip=[&](const Surface& a) {
        return a.kind==Surface::Hair && !mesh.guides.empty() && !a.name.ends_with(" [cap]");
    };
    for (const auto& a:mesh.surfaces) {
        if (skip(a) || a.triangles.empty() || a.vertices.empty()) continue;
        if (a.vertices.size()>120000 || a.triangles.size()>180000 ||
            (verts+=a.vertices.size())>160000 || (faces+=a.triangles.size())>240000) return false;
        for (const auto& p:a.vertices) {
            if (!InRange(p)) return false;
            if (a.kind==Surface::Hair) include(p);
        }
        skin |= a.kind==Surface::Skin;
        if (a.kind==Surface::Skin) faceTexture |= HasAlbedo(a);
        if (a.kind==Surface::Eye) eyes |= HasAlbedo(a);
        cap |= a.kind==Surface::Hair;
        geometry=true;
    }
    if ((!geometry && mesh.guides.empty()) || (!skin && !cap && mesh.guides.empty())) return false;
    const bool prepared=faceTexture && eyes;
    if (!prepared) canvas.skin={141.f,137.f,128.f};
    canvas.Clear(crown,base,radius);
    if (!prepared) canvas.FallbackHead();

    for (auto kind : {Surface::Skin, Surface::Mouth, Surface::Eye, Surface::Brow, Surface::Beard, Surface::Hair}) {
        if (!prepared && kind!=Surface::Hair) continue;
        for (const auto& a:mesh.surfaces) {
            if (a.kind==kind && !skip(a)) canvas.SurfaceMesh(a);
            if (canvas.exhausted) return false;
        }
    }

    const auto count=mesh.guides.size();
    const auto n=std::min<std::size_t>(count,1248);
    const float weight=n ? std::min(1.36f,std::sqrt(float(count)/float(n))) : 1.f;
    for (std::size_t i=0; i<n; ++i) {
        const auto first=i*count/n, end=(i+1)*count/n;
        const auto index=first + (std::size_t(Random(std::uint32_t(i)+521)*65535.f) % (end-first));
        canvas.Strand(mesh.guides[index],static_cast<std::uint32_t>(index),weight);
        if (canvas.exhausted) return false;
    }
    return true;
}
}
