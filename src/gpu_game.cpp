// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "pch.h"
#include "gpu_game.h"
#include "gpu_indices.h"
#include "gpu_material.h"
#include "gpu_pose.h"
#include "strand_hang.h"
#include "render.h"
#include <DirectXPackedVector.h>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <cstring>
#include <utility>

namespace hsp::gpu {
namespace {
using Native=RE::BSGraphics::TriShape;
using Context=ID3D11DeviceContext;
constexpr unsigned mainHeads=4,playerEnd=mainHeads+6,maxHeads=playerEnd+12;
std::atomic<RE::BSGeometry*> keys[maxHeads]{};
std::weak_ptr<Wearer> owners[maxHeads];
std::atomic<unsigned> activeSlots=0;
std::mutex registry;
std::atomic<bool> enabled=false, includeNpcs=false, resetMotion=false;
std::atomic<DWORD> tid=0;
bool installed=false;
struct Portion {
    Native* owner{};
    Filter ib;
};
struct Bound {
    ID3D11Buffer* vertex[2]{};
    UINT stride[2]{},offset[2]{};
    ID3D11Buffer* indexBuffer{};
    UINT byteStart{};
    DXGI_FORMAT format{};
    D3D11_PRIMITIVE_TOPOLOGY topology{};
    explicit Bound(Context* c) {
        c->IAGetVertexBuffers(0,2,vertex,stride,offset);
        c->IAGetIndexBuffer(&indexBuffer,&format,&byteStart);
        c->IAGetPrimitiveTopology(&topology);
    }
    ~Bound(){
        for(auto* b:vertex)if(b)b->Release();
        if(indexBuffer)indexBuffer->Release();
    }
    int slot() const {
        if(format!=DXGI_FORMAT_R16_UINT||byteStart!=0||topology!=D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST||
           !vertex[0]||!vertex[1])return -1;
        if(stride[0]==28 && stride[1]==16)return 0;
        if(stride[1]==28 && stride[0]==16)return 1;
        return -1;
    }
    void draw(Context* c,const Geometry& g,int slot,ScopedStrandMaterial& slots)const{
        ID3D11Buffer* b[2]{};
        b[slot]=g.attributes.Get(); b[1-slot]=g.positions.Get();
        const UINT zero[2]{};
        c->IASetVertexBuffers(0,2,b,stride,zero);
        c->IASetIndexBuffer(g.indices.Get(),DXGI_FORMAT_R32_UINT,0);
        const UINT scalp=slots.applied?g.scalpIndices:0;
        const UINT first=g.indexCount-scalp;
        if(first)c->DrawIndexed(first,0,0);
        if(scalp){
            slots.restore();
            c->DrawIndexed(scalp,first,0);
        }
        c->IASetVertexBuffers(0,2,vertex,stride,offset);
        c->IASetIndexBuffer(indexBuffer,format,byteStart);
    }
};
Joint rows(const RE::NiTransform& t){
    Joint j{};
    for(int r=0;r<3;r++)for(int k=0;k<3;k++)j.m[r][k]=t.rotate.entry[r][k]*t.scale;
    j.m[0][3]=t.translate.x;j.m[1][3]=t.translate.y;j.m[2][3]=t.translate.z;
    for(auto& v:j.m)for(auto f:v)if(!std::isfinite(f))throw std::runtime_error("invalid bone matrix");
    return j;
}
RE::NiPoint3 local(const RE::NiTransform& t,const RE::NiPoint3& q){
    const auto p=q-t.translate;
    return t.rotate.Transpose()*p*(1.f/t.scale);
}
float halfNumber(const uint8_t* p){
    uint16_t f;
    memcpy(&f,p,sizeof(f));
    return DirectX::PackedVector::XMConvertHalfToFloat(f);
}
RE::NiPoint3 sunVector(const RE::NiTransform& head,uint32_t* chroma){
    auto* sky=RE::Sky::GetSingleton();
    if(!sky || sky->mode.get()!=RE::Sky::Mode::kFull || !sky->sun || !sky->sun->light)return {};
    auto& sun=*sky->sun->light;
    const auto& c=sun.GetLightRuntimeData().diffuse;
    const float l=.2126f*c.red+.7152f*c.green+.0722f*c.blue;
    const auto dir=sun.GetWorldDirection();
    const float length=dir.Length();
    if(!(l>0 && l<1e5f && length>1e-5f && length<100.f))return {};
    if(chroma){
        const float peak=std::max({c.red,c.green,c.blue});
        if(peak>1e-5f && peak<1e5f){
            const auto channel=[peak](float x){return uint32_t(255.f*std::clamp(x/peak,0.f,1.f)+.5f);};
            *chroma=channel(c.red)|(channel(c.green)<<8)|(channel(c.blue)<<16);
        }
    }
    return head.rotate.Transpose()*(dir*(-std::min(1.f,l*2.f)/length));
}

RE::NiPoint3 sceneKey(const RE::BSRenderPass& pass,const RE::NiPoint3& at){
    if(!pass.sceneLights || !pass.numLights || pass.numLights>8)return {};
    auto* sky=RE::Sky::GetSingleton();
    const bool exterior=sky && sky->mode.get()==RE::Sky::Mode::kFull;
    RE::NiPoint3 sum{};
    float weight=0.f;
    for(unsigned i=0;i<pass.numLights;++i){
        auto* src=pass.sceneLights[i];
        if(!src||!src->light||src->ambientLight)continue;
        auto* lamp=src->light.get();
        const auto& data=lamp->GetLightRuntimeData();
        const auto& c=data.diffuse;
        float l=(.2126f*c.red+.7152f*c.green+.0722f*c.blue)*data.fade;
        if(!(l>.001f&&l<1e5f))continue;
        RE::NiPoint3 dir{};
        if(src->pointLight){
            dir=lamp->world.translate-at;
            const float range=std::max({data.radius.x,data.radius.y,data.radius.z});
            const float d=dir.Length();
            if(!(range>d && range<1e6f && d>.01f))continue;
            const float a=1.f-(d/range)*(d/range);
            l*=a*a;
            dir/=d;
        }else{
            if(exterior)continue;
            auto* directional=netimmerse_cast<RE::NiDirectionalLight*>(lamp);
            if(!directional)continue;
            dir=directional->GetWorldDirection();
            const float d=dir.Length();
            if(!(d>1e-5f && d<100.f))continue;
            dir/=-d;
        }
        const float w=std::min(1.f,1.5f*l);
        sum+=dir*w;
        weight+=w;
    }
    return sum/std::max(1.f,weight);
}
}

struct Wearer {
    RE::NiPointer<RE::BSDynamicTriShape> shape;
    RE::NiPointer<RE::NiSkinPartition> partition;
    std::vector<RE::NiPointer<RE::NiAVObject>> bones;
    std::vector<RE::NiTransform> bind;
    std::vector<Seed> seeds;
    std::vector<Joint> matrices;
    std::vector<Joint> solved;
    std::vector<hs::V3> pivot;
    float holdPose=0.f;
    std::vector<float> pose;
    std::vector<Portion> parts;
    std::mutex dataLock;
    std::vector<uint8_t> pendingBytes,drawBytes;
    std::atomic<float> wet=0;
    std::atomic<float> flyaway=.10f, messiness=.71f, coarseness=.55f;
    std::atomic<float> grain=1.f, lengthWaves=1.f, sheen=1.f;
    std::atomic<float> highlight=1.f, luster=1.f, rimLight=1.f;
    RE::NiPoint3 passLight{};
    unsigned passLightFrame=0;
    std::atomic<bool> joined=false,requestMap=false,adaptive=true;
    bool extension=false,wetDraw=false,knownDraw=false;
    uint32_t fitRevision=0;
    std::atomic<bool> failed=false,verified=false,armed=false;
    bool initialized=false,seenLight=false,seenAux[3]{};
    bool probed[3]{};
    bool notedMiss=false;
    uint32_t actor=0,strands=0,samples=0,head=0,slot=0,scalpGuides=0;
    uint32_t frame=0,pendingMapping=0,drawMapping=0;
    bool cached=false,lit=false,seenMotion=false,seenCoat=false,overlayFailure[2]{};
    Detail last{};
    Style style;
    Fibers fibers;
    StrandMaterial strandMap;
    AtlasPigment pigment;
    using View=ID3D11ShaderResourceView;
    ComPtr<View> nativeColor,nativeNormal,litDiffuse;
    bool mapWanted=false,mapActive=false,mapRejected=false,mapFailed=false,reportedMap=false;
    bool packedHairTint=false,reportedFlow=false,reportedSun=false;
    struct Live {
        View* color{};
        View* normal{};
        bool hairTint=false,identity=false;
        View* flow{};
        bool compatible()const{return color&&hairTint&&identity;}
    };
    Live liveMaterial(bool lightingDraw=false)const{
        auto* prop=netimmerse_cast<RE::BSLightingShaderProperty*>(shape->GetGeometryRuntimeData().shaderProperty.get());
        if(!prop||!prop->material)return {};
        auto* mat=static_cast<RE::BSLightingShaderMaterialBase*>(prop->material);
        const auto view=[](RE::NiSourceTexture* src)->View* {
            return src&&src->rendererTexture?reinterpret_cast<View*>(src->rendererTexture->resourceView):nullptr;
        };
        const auto& shift=mat->texCoordOffset[0];
        const auto& scale=mat->texCoordScale[0];
        Live live{view(mat->diffuseTexture.get()),view(mat->normalTexture.get()),
                  mat->GetFeature()==RE::BSShaderMaterial::Feature::kHairTint,
                  shift.x==0.f&&shift.y==0.f&&scale.x==1.f&&scale.y==1.f};
        if(lightingDraw && live.compatible() && render::CommunityShadersLoaded() &&
           prop->flags.all(RE::BSShaderProperty::EShaderPropertyFlag::kBackLighting)){
            if(auto* back=mat->specularBackLightingTexture.get()){
                const auto* name=back->name.c_str();
                const auto len=name?std::strlen(name):0;
                if(len>=9 && _stricmp(name+len-9,"_flow.dds")==0)live.flow=view(back);
            }
        }
        return live;
    }

    bool bindLighting(Context* c,ScopedStrandMaterial& slots,bool draw) {
        const auto live=liveMaterial(draw&&mapActive);
        if(!mapWanted||!live.compatible()||!slots.matches(live.color,live.normal,true))
            mapRejected=true;
        if(!mapRejected&&pigment.source.Get()!=live.color){
            strandMap={};
            reportedMap=false;
        }
        if(!mapRejected&&!strandMap.color){
            const auto state=pigment.sample(c,live.color);
            if(state==AtlasPigment::State::pending)mapRejected=true;
            else if(state!=AtlasPigment::State::available||!strandMap.init(c,pigment.rgb,render::CommunityShadersLoaded())){
                mapRejected=mapFailed=true;
                spdlog::warn("GPU hair: strand texture unavailable for {:08X}, keeping original material",actor);
            }
        }
        if(mapRejected){
            nativeColor.Reset();
            nativeNormal.Reset();
        }else{
            nativeColor=live.color;
            nativeNormal=live.normal;
        }
        if(!draw)return true;
        if(mapActive&&!mapRejected&&slots.apply(&strandMap,live.color,live.normal,true)){
            if(live.flow && slots.useFiberAxis(strandMap,live.flow) && !reportedFlow){
                reportedFlow=true;
                spdlog::info("GPU hair: using strand direction instead of the atlas flow map for {:08X}, {}",actor,
                             extension?"extension":"base");
            }
            return true;
        }
        if(mapActive||packedHairTint!=live.hairTint){
            if(!fibers.RepackAtlas(c,live.hairTint))return false;
            mapActive=false;
            packedHairTint=live.hairTint;
        }
        return true;
    }
    bool player()const{return actor==0x14;}
    void fail(const std::string& why){
        armed=false;
        if(!failed.exchange(true))spdlog::warn("GPU hair: {:08X} back to Classic ({})",actor,why);
    }
    void configure(const Mesh& m){
        actor=m.actor;strands=m.strands;samples=m.samples;head=m.head;
        extension=m.extension;
        fitRevision=m.sim?m.sim->helmetRevision():0;
        shape=RE::NiPointer<RE::BSDynamicTriShape>(m.shape);
        auto* skin=shape->GetGeometryRuntimeData().skinInstance.get();
        if(!skin||!skin->skinPartition||!skin->skinPartition->numPartitions||skin->skinPartition->numPartitions>32)
            throw std::runtime_error("missing or unsupported partition set");
        partition=skin->skinPartition;
        const auto size=size_t(strands)*samples;
        if(!size||size>32767||samples<2||samples>64||(extension?(m.bones.size()!=1||head!=0):m.weights.size()!=size)||m.bytes.size()<size*56||
            m.bones.size()!=m.bind.size()||head>=m.bones.size()||head>255||m.bones.size()>512)
            throw std::runtime_error("invalid strand layout");
        bones=m.bones;bind=m.bind;
        for(auto& bone:bones)if(!bone)throw std::runtime_error("missing skin bone");
        if(!(bind[head].scale>.001f))throw std::runtime_error("invalid head binding");
        for(UINT a=0;a<partition->numPartitions;a++){
            auto& part=partition->partitions[a];
            auto* rd=part.buffData;
            if(!rd||!rd->vertexBuffer||!rd->indexBuffer||!part.triangles||!part.bones||
               head>=part.numBones||part.bones[head]!=head)
                throw std::runtime_error("no common head carrier in skin partitions");
            auto vd=rd->vertexDesc;
            const UINT shift=vd.GetSize()>=28?vd.GetSize()-28:255;
            using namespace RE::BSGraphics;
            if(!vd.HasFlag(Vertex::VF_SKINNED)||!vd.HasFlag(Vertex::VF_UV)||!vd.HasFlag(Vertex::VF_COLORS)||
               vd.GetAttributeOffset(Vertex::VA_TEXCOORD0)!=shift||
               vd.GetAttributeOffset(Vertex::VA_NORMAL)!=shift+4||
               vd.GetAttributeOffset(Vertex::VA_BINORMAL)!=shift+8||
               vd.GetAttributeOffset(Vertex::VA_COLOR)!=shift+12||
               vd.GetAttributeOffset(Vertex::VA_SKINNING)!=shift+16)
                throw std::runtime_error("unsupported native attribute layout");
        }
        seeds.resize(size);matrices.resize(bones.size());pose.resize(size*8);
        if(player()&&!extension){
            solved.resize(bones.size());
            for(const auto& b:bind) {
                const auto p=b.Invert().translate;
                pivot.push_back({p.x,p.y,p.z});
            }
        }
        if(extension){
            pendingMapping=m.mapping;
            pendingBytes.assign(m.bytes.begin(),m.bytes.begin()+size*56);
            drawBytes.reserve(size*56);
            for(auto& seed:seeds)seed.weights[0]=1;

            if(m.sim&&m.growth&&m.growth->strands()==strands&&m.sim->layout().points>1){
                const auto& layout=m.sim->layout();
                for(uint32_t s=0;s<strands;s++){
                    const auto id=m.growth->parentOf(s),at=m.growth->startOf(s);
                    if(id<0||at<0||uint32_t(id)>=layout.strands||uint32_t(at)>=layout.points)continue;
                    const auto w=m.sim->wetJoin(id,at);
                    const float group=w.ok?std::sin(w.curlPh):0.f;
                    const float coverage=m.sim->strandPatch(id);
                    for(uint32_t j=0;j<samples;j++){
                        auto& a=seeds[size_t(s)*samples+j];
                        a.patch=coverage;
                        a.wisp[0]=float(id+1);
                        a.wisp[1]=float(at)/float(layout.points-1);
                        a.wisp[2]=float(layout.points-1);
                        a.wisp[3]=group;
                    }
                }
            }
            return;
        }
        const auto* signs=m.sim&&m.sim->tangentRest().sign.size()>=2*size ? m.sim->tangentRest().sign.data() : nullptr;
        for(size_t i=0;i<size;i++){
            auto& o=seeds[i];const auto& ps=m.weights[i];
            float sum=0;
            for(unsigned a=0;a<4;a++)if(ps.w[a]>0&&ps.bone[a]<bones.size()){
                o.joint[a]=ps.bone[a];o.weights[a]=ps.w[a];sum+=ps.w[a];
            }
            if(sum>1e-5f){for(float& v:o.weights)v/=sum;}
            else{o.joint[0]=head;o.weights[0]=1;}
            auto* uv=m.bytes.data()+i*56;
            for(unsigned a=0;a<4;a++){
                float v=halfNumber(uv+(a/2)*28+(a%2)*2);
                if(!(std::fabs(v)<16.f))throw std::runtime_error("invalid strand coordinates");
                o.uv[a]=v;
            }
            const auto* n=m.normal.size()>=size*16?m.normal.data()+i*16:uv+4;
            for(int a=0;a<3;a++)o.normal[a]=n[a]/127.5f-1.f;
            if(signs){
                const unsigned a=signs[2*i], b=signs[2*i+1];
                const auto positive=[](unsigned x){return (x^(x>>1))&1u;};
                o.normal[3]=float(positive(a)|(positive(b)<<1)|(((a^b)&1u)<<2));
            }
            memcpy(&o.color[0],uv+12,4);
            memcpy(&o.color[1],uv+40,4);
            if(m.sim){
                o.spread=m.sim->helmetSpread(uint32_t(i/samples),uint32_t(i%samples));
                o.patch=m.sim->strandPatch(uint32_t(i/samples));
                const auto w=m.sim->wetJoin(uint32_t(i/samples),uint32_t(i%samples));
                if(w.ok){
                    const auto offset=m.sim->dryWispOffset(uint32_t(i/samples),uint32_t(i%samples));
                    o.wisp[0]=offset.x;o.wisp[1]=offset.y;o.wisp[2]=offset.z;
                    o.wisp[3]=std::sin(w.curlPh);
                }
            }
        }
        if(m.sim)scalpGuides=ScalpGroups(seeds,samples,rows(bind[head]),m.sim->restCenters());
    }
    bool matches() const {
        auto* skin=shape->GetGeometryRuntimeData().skinInstance.get();
        if(!skin||skin->skinPartition.get()!=partition.get()||partition->numPartitions!=parts.size())return false;
        for(unsigned a=0;a<parts.size();a++){
            auto* rd=partition->partitions[a].buffData;
            if(!rd||rd!=parts[a].owner||reinterpret_cast<ID3D11Buffer*>(rd->indexBuffer)!=parts[a].ib.source.Get())return false;
        }
        return true;
    }
    bool prepare(Context* c,const RE::BSRenderPass* lighting) {
        auto* gfx=RE::BSGraphics::State::GetSingleton();
        auto* cam=RE::Main::WorldRootCamera();
        if(!cam||!gfx)return false;
        const auto now=gfx->GetFrameCount();
        const auto amount=[](const std::atomic<float>& x){
            const float y=x.load(std::memory_order_relaxed);
            return y>0.f?std::min(2.f,y):0.f;
        };
        const float soft=amount(sheen), band=amount(highlight), streak=amount(luster), rim=amount(rimLight);
        const bool reflective=soft+band+streak+rim>0.f;

        if(lighting&&reflective&&(!cached||passLightFrame!=now)){
            passLight=sceneKey(*lighting,bones[head]->world.translate);
            passLightFrame=now;
        }
        if(cached&&now==frame)return true;
        if(!initialized){
            std::string why;
            auto* skin=shape->GetGeometryRuntimeData().skinInstance.get();
            if(!skin||skin->skinPartition.get()!=partition.get())return false;
            const uint32_t vertexCount=shape->GetTrishapeRuntimeData().vertexCount;
            uint32_t retained=0,replaced=0;
            parts.resize(partition->numPartitions);
            for(unsigned a=0;a<parts.size();a++){
                auto& src=partition->partitions[a];auto& part=parts[a];
                part.owner=src.buffData;
                for(unsigned b=0;b<a;b++)if(parts[b].owner==part.owner){fail("overlapping partition descriptors");return false;}
                if(!part.owner||!BuildFilter(c,reinterpret_cast<ID3D11Buffer*>(part.owner->indexBuffer),src.triangles,vertexCount,
                                               strands*samples*2,part.ib,why)){fail(why);return false;}
                retained+=part.ib.kept;replaced+=part.ib.removed;
            }
            if(replaced!=2*strands*(samples-1)){fail("triangle count does not match the guides");return false;}
            if(!fibers.Init(c,seeds,UINT(bones.size()),why)){fail(why);return false;}
            initialized=true;
            spdlog::info("GPU hair: {:08X}, {} guides, {} partitions, {} strand triangles, {} retained triangles",
                actor,strands,parts.size(),replaced,retained);
        }
        const auto h=bones[head]->world;
        if(!(h.scale>.01f&&h.scale<100.f))return false;
        const auto eye=local(h,cam->world.translate);
        const float d=eye.Length();
        if(!(d>.1f&&d<10000.f))return false;
        float focal=render::RenderFocalPx();
        if(!(focal>1&&focal<100000))focal=1024;
        auto current=style;
        current.adaptive=adaptive.load(std::memory_order_relaxed);
        auto detail=Quality(current,samples,player(),d,last);
        if(extension){
            detail.followers=std::min(detail.followers,style.fine||style.page||!player()||d>76.f?1u:2u);
            detail.points=style.smooth&&!style.page&&samples<24?(samples-1)*2+1:samples;
        }
        Params p{strands,samples,strands*(detail.followers+1),detail.points,detail.followers,style.taper,style.density,head,
            {eye.x,eye.y,eye.z},std::clamp(d/focal,0.001f,0.5f),{0,0,1},extension?.070f:.05f,rows(bind[head].Invert())};
        p.wet=wet.load(std::memory_order_relaxed);
        p.flyaway=flyaway.load(std::memory_order_relaxed);
        p.messiness=messiness.load(std::memory_order_relaxed);
        p.coarseness=coarseness.load(std::memory_order_relaxed);
        p.lengthWaves=lengthWaves.load(std::memory_order_relaxed);
        p.helmet=style.helmet;
        p.extension=extension?(style.page?3u:style.fine?2u:1u):0u;
        p.joined=extension||joined.load(std::memory_order_relaxed);
        const auto live=liveMaterial();
        mapWanted=requestMap.load(std::memory_order_relaxed);
        if(!mapWanted||pigment.source.Get()!=live.color){
            if(mapFailed)pigment={};
            mapFailed=reportedMap=false;
        }
        mapRejected=mapFailed;
        mapActive=mapWanted&&!mapFailed&&live.compatible()&&nativeColor.Get()==live.color&&
                  nativeNormal.Get()==live.normal&&strandMap.color&&strandMap.normal;
        p.material=mapActive;
        if(mapActive){
            p.scalpGuides=scalpGuides;
            p.grain=grain.load(std::memory_order_relaxed);
            p.atlasMean=(.2126f*pigment.rgb[0]+.7152f*pigment.rgb[1]+.0722f*pigment.rgb[2])/255.f;
        }
        packedHairTint=live.hairTint;
        if(p.density&&!live.hairTint)p.density=2;
        auto* chroma=reflective && p.material && render::CommunityShadersLoaded()?&p.sunChroma:nullptr;
        const auto light=(p.density||p.material||reflective)?sunVector(h,chroma):RE::NiPoint3{};
        if(p.density||p.material){
            p.light[0]=light.x;p.light[1]=light.y;p.light[2]=light.z;
        }else p.light[0]=p.light[1]=p.light[2]=0.f;
        if(reflective){
            auto key=light;
            if(now-passLightFrame<=1u)
                key+=(h.rotate.Transpose()*passLight)*(1.f-.88f*light.Length());
            p.keyLight[0]=key.x;p.keyLight[1]=key.y;p.keyLight[2]=key.z;
            p.sheen=soft;p.highlight=band;p.luster=streak;p.rimLight=rim;
            if(p.sunChroma && !reportedSun && player() && !extension){
                reportedSun=true;
                spdlog::info("GPU hair: directional reflection RGB {}/{}/{}, strength {:.2f}",
                             p.sunChroma&255u,(p.sunChroma>>8)&255u,(p.sunChroma>>16)&255u,light.Length());
            }
        }
        for(unsigned b=0;b<bones.size();b++){
            auto rel=bones[b]->world;
            rel.translate=local(h,rel.translate);
            rel.rotate=h.rotate.Transpose()*rel.rotate;
            rel.scale/=h.scale;
            matrices[b]=rows(rel*bind[b]);
        }
        {
            auto& dyn=shape->GetDynamicTrishapeRuntimeData();
            RE::BSSpinLockGuard guard(dyn.lock);
            if(!dyn.dynamicData||dyn.dataSize<pose.size()*sizeof(float))return false;
            memcpy(pose.data(),dyn.dynamicData,pose.size()*sizeof(float));
            if(holdPose>0.f && solved.size()==matrices.size() && pivot.size()==matrices.size()) {
                for(size_t b=0;b<matrices.size();++b)if(b!=head)
                    matrices[b]=FollowSolvedPose(matrices[b],solved[b],pivot[b],holdPose);
            }
        }
        std::string why;
        bool reset=!cached||!lit||frame+1u!=now;
        if(extension){
            drawBytes.clear();
            std::lock_guard guard(dataLock);
            if(!pendingBytes.empty()){
                reset|=drawMapping!=pendingMapping;
                drawMapping=pendingMapping;
                drawBytes.swap(pendingBytes);
            }
        }
        if(!fibers.Generate(c,p,pose.data(),matrices.data(),why,drawBytes.empty()?nullptr:drawBytes.data(),reset,
                            p.grain>0.f?nativeColor.Get():nullptr)){fail(why);return false;}
        cached=true;lit=false;frame=now;last=detail;
        litDiffuse.Reset();
        return true;
    }
};

namespace {
struct Pass {
    std::shared_ptr<Wearer> owner;
    Context* ctx{};
    RE::BSRenderPass* game{};
    bool masked=false;
    unsigned kind=0;
    void restore(){
        if(!masked||!owner)return;
        for(auto& part:owner->parts){
            auto& slot=part.owner->indexBuffer;
            if(reinterpret_cast<ID3D11Buffer*>(slot)==part.ib.replacement.Get())
                slot=reinterpret_cast<REX::W32::ID3D11Buffer*>(part.ib.source.Get());
        }
        masked=false;
    }
    void discard(){
        restore();
        owner.reset();game=nullptr;ctx=nullptr;
    }
    void begin(RE::BSRenderPass* pass,std::shared_ptr<Wearer> x,Context* c,unsigned path) {
        owner=std::move(x);ctx=c;game=pass;kind=path;
        masked=owner->armed.load()&&owner->probed[kind];
        if(masked)for(auto& part:owner->parts)
            part.owner->indexBuffer=reinterpret_cast<REX::W32::ID3D11Buffer*>(part.ib.replacement.Get());
    }
    void finish(RE::BSRenderPass* pass){
        if(!owner)return;
        const bool draw=masked;
        restore();
        auto w=std::move(owner);
        const bool lighting=kind==0;
        if(pass!=game&&pass&&pass->geometry!=w->shape.get())return;
        Bound saved(ctx);
        bool ours=false;
        for(const auto& p:w->parts)if(saved.indexBuffer==(draw?p.ib.replacement.Get():p.ib.source.Get())){ours=true;break;}
        if(!ours){
            if(lighting&&!w->notedMiss){
                w->notedMiss=true;
                spdlog::info("GPU hair: no matching index buffer in this pass for {:08X} (strides {}/{})",
                             w->actor,saved.stride[0],saved.stride[1]);
            }
            return;
        }
        const int which=saved.slot();
        if(which<0){
            if(lighting)w->fail(std::format("unexpected native input, stride {}/{}, ib {} offset {} topology {}",
                             saved.stride[0],saved.stride[1],int(saved.format),saved.byteStart,int(saved.topology)));
            return;
        }
        if(!draw){
            if(lighting&&w->mapWanted){
                ScopedStrandMaterial slots(ctx);
                w->bindLighting(ctx,slots,false);
            }
            w->probed[kind]=true;
            if(lighting&&!w->verified.exchange(true))
                spdlog::info("GPU hair: native streams verified for {:08X}, position slot {}, attribute slot {}",w->actor,1-which,which);
            return;
        }
        const auto& geo=w->fibers.Get();
        {
            ScopedStrandMaterial material(ctx,lighting||w->mapActive);
            if(lighting){
                if(!w->bindLighting(ctx,material,true)){
                    w->fail("could not restore strand atlas");
                    return;
                }
            }else if(w->mapActive){
                material.apply(&w->strandMap,w->nativeColor.Get(),nullptr,false);
            }
            const bool applied=material.applied;
            saved.draw(ctx,geo,which,material);
            if(lighting){
                if(applied)w->litDiffuse=w->strandMap.color;
                else w->litDiffuse=material.texture2D();
            }
            if(lighting&&applied&&!w->reportedMap){
                w->reportedMap=true;
                spdlog::info("GPU hair: strand texture active {:08X}, {}, normal map {}, pigment {:.1f}/{:.1f}/{:.1f}, grain {:.2f}",w->actor,
                             w->extension?"extension":"base",material.normalApplied,
                             w->pigment.rgb[0],w->pigment.rgb[1],w->pigment.rgb[2],w->grain.load());
                if(!w->extension)spdlog::info("GPU hair: scalp atlas {:08X}, {} of {} guides",w->actor,w->scalpGuides,w->strands);
            }
        }
        if(lighting){
            w->lit=true;
            const bool wet=w->wet.load(std::memory_order_relaxed)>.01f;
            if(!w->knownDraw||wet!=w->wetDraw){
                spdlog::info("GPU hair: active {:08X}, {}, helmet {}, wet {}",w->actor,
                              w->style.page?"split":w->style.fine?"fine":w->extension?"extension":"base",w->style.helmet,wet);
                w->knownDraw=true;w->wetDraw=wet;
            }
        }
        if(lighting&&!w->seenLight){
            w->seenLight=true;
            spdlog::info("GPU hair: first lighting draw {:08X}, {} followers, {} samples, {} vertices, {} triangles, density {}",
                w->actor,w->last.followers,w->last.points,geo.vertices,geo.indexCount/3,w->style.density);
        }
        if(!lighting&&!w->seenAux[kind]){
            w->seenAux[kind]=true;
            spdlog::info("GPU hair: native auxiliary draw {:08X}, {}, {}",w->actor,
                kind==1?"utility":"effect",w->style.page?"split":w->style.fine?"fine":w->extension?"extension":"base");
        }
    }
};
thread_local Pass pending;
thread_local bool occupied=false;
std::shared_ptr<Wearer> match(RE::BSGeometry* shape){
    for(unsigned mask=activeSlots.load(std::memory_order_acquire);mask;mask&=mask-1){
        const unsigned i=std::countr_zero(mask);
        if(keys[i].load(std::memory_order_acquire)!=shape)continue;
        std::lock_guard guard(registry);
        auto w=owners[i].lock();
        if(w&&w->shape.get()==shape&&keys[i].load()==shape)return w;
    }
    return {};
}
void before(RE::BSRenderPass* pass,unsigned kind) noexcept {
    if(occupied){pending.discard();occupied=false;}
    if(!enabled.load(std::memory_order_relaxed)||!pass||!pass->geometry)return;
    auto w=match(pass->geometry);
    if(!w||w->failed||(!w->player()&&!includeNpcs.load())||GetCurrentThreadId()!=tid.load())return;
    auto* renderer=RE::BSGraphics::Renderer::GetSingleton();
    if(!renderer)return;
    auto* c=reinterpret_cast<Context*>(renderer->GetRuntimeData().context);
    if(!c)return;
    try {
        if(!w->prepare(c,kind==0?pass:nullptr))return;
        if(!w->matches()){w->fail("skin buffers changed");return;}
        pending.begin(pass,w,c,kind);
        occupied=true;
    } catch(const std::exception& e){pending.discard();w->fail(e.what());}
}
void after(RE::BSRenderPass* pass) noexcept {
    if(!occupied)return;
    occupied=false;
    try{pending.finish(pass);}catch(...){pending.discard();}
}
using Draw=void(*)(RE::BSShader*,RE::BSRenderPass*,uint32_t);
template<unsigned Kind>
struct Shader {
    inline static Draw start=nullptr,stop=nullptr;
    static void open(RE::BSShader* shader,RE::BSRenderPass* pass,uint32_t flags){
        start(shader,pass,flags);
        before(pass,Kind);
    }
    static void close(RE::BSShader* shader,RE::BSRenderPass* pass,uint32_t flags){
        after(pass);
        stop(shader,pass,flags);
    }
    static void attach(REL::Relocation<uintptr_t>& table){
        start=reinterpret_cast<Draw>(table.write_vfunc(6,open));
        stop=reinterpret_cast<Draw>(table.write_vfunc(7,close));
    }
};
}
bool GetOverlay(uintptr_t key,Context* c,uint32_t strands,uint32_t samples,uint32_t bones,bool motion,Overlay& out){
    out={};
    if(!key||!enabled.load(std::memory_order_relaxed)||GetCurrentThreadId()!=tid.load())return false;
    auto w=match(reinterpret_cast<RE::BSGeometry*>(key));
    if(!w||!w->lit||!w->litDiffuse||!w->armed||w->failed||(!w->player()&&!includeNpcs.load())||
       w->strands!=strands||w->samples!=samples||w->head>=bones||w->bones.size()!=bones)return false;
    auto* gfx=RE::BSGraphics::State::GetSingleton();
    if(!gfx||w->frame!=gfx->GetFrameCount())return false;
    const char* pass=motion?"motion":"coat";
    if(!w->fibers.ReadOverlay(c,motion,out)){
        if(!std::exchange(w->overlayFailure[motion],true))
            spdlog::warn("GPU hair: {:08X} {} views unavailable, using guides",w->actor,pass);
        return false;
    }
    out.diffuse=w->litDiffuse;
    if(out.scalpIndices)out.scalpDiffuse=w->nativeColor;
    bool& seen=motion?w->seenMotion:w->seenCoat;
    if(!seen&&(!motion||out.previous)){
        seen=true;
        spdlog::info("GPU hair: {:08X} {} streams ready, {} ({} triangles)",w->actor,pass,
                     w->style.page?"split":w->style.fine?"fine":w->extension?"extension":"base",out.indexCount/3);
    }
    return true;
}
void Install(){
    if(installed||REL::Module::IsVR()||GetModuleHandleW(L"StrandHair.dll"))return;
    REL::Relocation<uintptr_t> lighting{RE::VTABLE_BSLightingShader[0]},utility{RE::VTABLE_BSUtilityShader[0]},effect{RE::VTABLE_BSEffectShader[0]};
    for(auto base:{lighting.address(),utility.address(),effect.address()}){
        if(!base||!reinterpret_cast<uintptr_t*>(base)[6]||!reinterpret_cast<uintptr_t*>(base)[7])return;
    }
    Shader<0>::attach(lighting);
    Shader<1>::attach(utility);
    Shader<2>::attach(effect);
    installed=true;
    spdlog::info("GPU hair: native lighting, utility and effects hooks ready");
}
void Options(bool on,bool npcs){
    includeNpcs.store(npcs);
    const auto old=enabled.exchange(on&&installed);
    if(old!=enabled.load()||on&&!installed)
        spdlog::info("GPU hair: {}",enabled.load()?"GPU selected":on?"unavailable, using Classic":"Classic selected");
}
void ResetMotion(){resetMotion.store(true,std::memory_order_release);}

void SavePose(Handle& h,const std::vector<hs::M34>& mats,float hold){
    auto* w=h.ref.get();
    if(!w)return;
    w->holdPose=0.f;
    if(!(hold>0.f)||w->extension||!w->player()||w->solved.size()!=mats.size()||w->head>=mats.size())return;
    const auto& head=mats[w->head];
    hs::M3 inverse;
    if(!hs::invertLinear(head,inverse))return;
    hs::M34 origin{};
    const auto basis=rows(w->bind[w->head]);
    memcpy(origin.m,basis.m,sizeof(origin.m));
    hs::M34 toSkin{};
    for(unsigned r=0;r<3;++r)for(unsigned k=0;k<3;++k)toSkin.m[r][k]=inverse.m[r][k];
    const auto toHead=origin*toSkin;
    for(size_t i=0;i<mats.size();++i){
        auto local=mats[i];
        for(unsigned k=0;k<3;++k)local.m[k][3]-=head.m[k][3];
        const auto rel=toHead*local;
        for(const auto& row:rel.m)for(float x:row)if(!std::isfinite(x))return;
        memcpy(w->solved[i].m,rel.m,sizeof(rel.m));
    }
    w->holdPose=std::min(1.f,hold);
}
void RenderThread(){
    tid.store(GetCurrentThreadId(),std::memory_order_release);
    if(!resetMotion.load(std::memory_order_acquire)||!resetMotion.exchange(false))return;
    std::lock_guard guard(registry);
    for(auto& owner:owners)if(auto w=owner.lock())w->fibers.ReleaseHistory();
}
void Handle::Clear(){
    if(ref){
        ref->armed=false;
        std::lock_guard guard(registry);
        const auto i=ref->slot;
        if(owners[i].lock()==ref){
            activeSlots.fetch_and(~(1u<<i),std::memory_order_release);
            keys[i].store(nullptr,std::memory_order_release);
            owners[i].reset();
        }
        ref.reset();
    }
    blocked=false;
}
bool Update(Handle& h,const Mesh& m,Style style) {
    if(!enabled.load()||(m.actor!=0x14&&!includeNpcs.load())){h.Clear();return false;}
    if(h.blocked)return false;
    if(h.ref){
        const auto& w=*h.ref;
        if(w.actor!=m.actor||w.head!=m.head||w.bones!=m.bones||m.shape!=w.shape.get()||w.style.followers!=style.followers||w.style.smooth!=style.smooth||
           w.strands!=m.strands||w.samples!=m.samples||w.extension!=m.extension||w.style.helmet!=style.helmet||
           w.style.fine!=style.fine||w.style.page!=style.page||w.fitRevision!=(m.sim?m.sim->helmetRevision():0)||
           w.style.taper!=style.taper||w.style.density!=style.density)h.Clear();
    }
    if(!h.ref){
        const bool player=m.actor==0x14;
        unsigned slot=m.extension?(player?mainHeads:playerEnd):(player?0u:1u);
        const unsigned end=m.extension?(player?playerEnd:maxHeads):(player?1u:mainHeads);
        while(slot<end&&keys[slot].load())++slot;
        if(slot>=end)return false;
        try {
            auto w=std::make_shared<Wearer>();
            w->slot=slot;w->style=style;
            w->configure(m);
            std::lock_guard guard(registry);
            if(!owners[slot].expired())return false;
            owners[slot]=w;h.ref=w;
            w->wet.store(style.wet);
            w->flyaway.store(style.flyaway);
            w->messiness.store(style.messiness);
            w->coarseness.store(style.coarseness);
            w->grain.store(style.grain);
            w->lengthWaves.store(style.lengthWaves);
            w->sheen.store(style.sheen);
            w->highlight.store(style.highlight);
            w->luster.store(style.luster);
            w->rimLight.store(style.rimLight);
            w->joined.store(style.joined);
            w->adaptive.store(style.adaptive);
            w->requestMap.store(style.material);
            keys[slot].store(m.shape,std::memory_order_release);
            activeSlots.fetch_or(1u<<slot,std::memory_order_release);
            spdlog::info("GPU hair: inspecting {:08X} for native strand drawing",m.actor);
        }catch(const std::exception& e){
            h.blocked=true;
            spdlog::warn("GPU hair: {:08X} uses Classic ({})",m.actor,e.what());
            return false;
        }
    }else if(m.extension&&m.attributesChanged){
        const size_t n=size_t(m.strands)*m.samples*56;
        if(m.bytes.size()<n){h.Clear();return false;}
        std::lock_guard guard(h.ref->dataLock);
        h.ref->pendingMapping=m.mapping;
        h.ref->pendingBytes.assign(m.bytes.begin(),m.bytes.begin()+n);
    }
    h.ref->wet.store(style.wet,std::memory_order_relaxed);
    h.ref->flyaway.store(style.flyaway,std::memory_order_relaxed);
    h.ref->messiness.store(style.messiness,std::memory_order_relaxed);
    h.ref->coarseness.store(style.coarseness,std::memory_order_relaxed);
    h.ref->grain.store(style.grain,std::memory_order_relaxed);
    h.ref->lengthWaves.store(style.lengthWaves,std::memory_order_relaxed);
    h.ref->sheen.store(style.sheen,std::memory_order_relaxed);
    h.ref->highlight.store(style.highlight,std::memory_order_relaxed);
    h.ref->luster.store(style.luster,std::memory_order_relaxed);
    h.ref->rimLight.store(style.rimLight,std::memory_order_relaxed);
    h.ref->joined.store(style.joined,std::memory_order_relaxed);
    h.ref->adaptive.store(style.adaptive,std::memory_order_relaxed);
    h.ref->requestMap.store(style.material,std::memory_order_relaxed);
    if(h.ref->failed){h.Clear();h.blocked=true;return false;}
    h.ref->armed.store(h.ref->verified.load());
    return h.ref->armed;
}
}
