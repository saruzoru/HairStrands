// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Saruzoru

#include "gpu_fibers.h"
#include "gpu_shaders.h"
#include <d3dcompiler.h>
#include <d3d11_1.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace hsp::gpu {
namespace {
using Ctx=ID3D11DeviceContext;
using Dev=ID3D11Device;
using Buffer=ComPtr<ID3D11Buffer>;
using CS=ComPtr<ID3D11ComputeShader>;
using SRV=ComPtr<ID3D11ShaderResourceView>;
using UAV=ComPtr<ID3D11UnorderedAccessView>;

void check(HRESULT r,const char* what) {
    if(FAILED(r)) throw std::runtime_error(std::string(what)+" (HRESULT "+std::to_string(r)+")");
}
struct Work {
    Buffer buffer;
    SRV read;
    UAV write;
};
Buffer make(Dev* d,UINT bytes,UINT flags,UINT stride=0,const void* data=nullptr,bool raw=false) {
    D3D11_BUFFER_DESC b{};
    b.ByteWidth=bytes;
    b.BindFlags=flags;
    b.StructureByteStride=stride;
    if(stride)b.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    if(raw)b.MiscFlags=D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    b.Usage=data?D3D11_USAGE_IMMUTABLE:D3D11_USAGE_DEFAULT;
    D3D11_SUBRESOURCE_DATA init{data,0,0};
    Buffer out;
    check(d->CreateBuffer(&b,data?&init:nullptr,&out),"allocate GPU hair buffer");
    return out;
}
Work work(Dev* d,UINT n,UINT stride,bool rw=false,const void* data=nullptr) {
    Work x;
    x.buffer=make(d,n*stride,D3D11_BIND_SHADER_RESOURCE|(rw?D3D11_BIND_UNORDERED_ACCESS:0),stride,data);
    check(d->CreateShaderResourceView(x.buffer.Get(),nullptr,&x.read),"create strand input");
    if(rw) check(d->CreateUnorderedAccessView(x.buffer.Get(),nullptr,&x.write),"create strand output");
    return x;
}
void raw(Dev* d,UINT bytes,UINT bind,Buffer& buffer,UAV& rw) {
    buffer=make(d,bytes,bind|D3D11_BIND_UNORDERED_ACCESS,0,nullptr,true);
    D3D11_UNORDERED_ACCESS_VIEW_DESC v{};
    v.Format=DXGI_FORMAT_R32_TYPELESS;
    v.ViewDimension=D3D11_UAV_DIMENSION_BUFFER;
    v.Buffer.NumElements=bytes/4;
    v.Buffer.Flags=D3D11_BUFFER_UAV_FLAG_RAW;
    check(d->CreateUnorderedAccessView(buffer.Get(),&v,&rw),"create native geometry output");
}
Work field(Dev* d,DXGI_FORMAT format){
    D3D11_TEXTURE3D_DESC t{};
    t.Width=t.Height=t.Depth=80;t.MipLevels=1;t.Format=format;
    t.BindFlags=D3D11_BIND_UNORDERED_ACCESS|D3D11_BIND_SHADER_RESOURCE;
    Work o;
    ComPtr<ID3D11Texture3D> v;
    check(d->CreateTexture3D(&t,nullptr,&v),"allocate density grid");
    check(d->CreateShaderResourceView(v.Get(),nullptr,&o.read),"create grid input");
    check(d->CreateUnorderedAccessView(v.Get(),nullptr,&o.write),"create grid output");
    return o;
}
CS compile(Dev* d,const char* entry,const char* source=kFibers,size_t size=sizeof(kFibers)-1) {
    ComPtr<ID3DBlob> code,error;
    HRESULT r=D3DCompile(source,size,nullptr,nullptr,nullptr,entry,"cs_5_0",D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&code,&error);
    if(FAILED(r)&&error) throw std::runtime_error(std::string(entry)+" "+static_cast<const char*>(error->GetBufferPointer()));
    check(r,"compile hair shader");
    CS cs;
    check(d->CreateComputeShader(code->GetBufferPointer(),code->GetBufferSize(),nullptr,&cs),"create hair shader");
    return cs;
}
struct Kernels {
    ComPtr<Dev> device;
    CS skin,build,accumulate,resolve,pack,pigment;
    std::once_flag measure;
    ComPtr<ID3D11SamplerState> linear;
    explicit Kernels(Dev* d):device(d),skin(compile(d,"Skin")),build(compile(d,"Build")),accumulate(compile(d,"Accumulate")),
                              resolve(compile(d,"Resolve")),pack(compile(d,"Pack")) {
        D3D11_SAMPLER_DESC s{};
        s.AddressU=s.AddressV=s.AddressW=D3D11_TEXTURE_ADDRESS_CLAMP;
        s.ComparisonFunc=D3D11_COMPARISON_NEVER;s.Filter=D3D11_FILTER_MIN_MAG_MIP_LINEAR;
        s.MaxLOD=D3D11_FLOAT32_MAX;s.MaxAnisotropy=1;
        check(d->CreateSamplerState(&s,&linear),"create hair sampler");
    }
};
std::shared_ptr<Kernels> kernels(Dev* d){
    static std::mutex lock;
    static std::shared_ptr<Kernels> k;
    std::lock_guard guard(lock);
    if(!k||k->device.Get()!=d)k=std::make_shared<Kernels>(d);
    return k;
}
struct SaveCompute {
    Ctx* c;
    ID3D11ComputeShader* shader{};
    ID3D11ClassInstance* instances[D3D11_SHADER_MAX_INTERFACES]{};
    UINT classes=D3D11_SHADER_MAX_INTERFACES;
    ID3D11Buffer* cb{};
    ID3D11SamplerState* sampler{};
    ID3D11ShaderResourceView* in[9]{};
    ID3D11UnorderedAccessView* out[7]{};
    ComPtr<ID3D11DeviceContext1> ctx1;
    UINT first=0,length=0;
    explicit SaveCompute(Ctx* p):c(p){
        c->CSGetShader(&shader,instances,&classes);
        c->QueryInterface(IID_PPV_ARGS(ctx1.GetAddressOf()));
        if(ctx1)ctx1->CSGetConstantBuffers1(0,1,&cb,&first,&length);
        else c->CSGetConstantBuffers(0,1,&cb);
        c->CSGetSamplers(0,1,&sampler);
        c->CSGetShaderResources(0,9,in);
        c->CSGetUnorderedAccessViews(0,7,out);
    }
    ~SaveCompute(){
        ID3D11UnorderedAccessView* empty[7]{};
        c->CSSetUnorderedAccessViews(0,7,empty,nullptr);
        c->CSSetShaderResources(0,9,in);
        c->CSSetUnorderedAccessViews(0,7,out,nullptr);
        c->CSSetSamplers(0,1,&sampler);
        if(ctx1 && cb && length)ctx1->CSSetConstantBuffers1(0,1,&cb,&first,&length);
        else c->CSSetConstantBuffers(0,1,&cb);
        c->CSSetShader(shader,instances,classes);
        if(shader)shader->Release();
        if(cb)cb->Release();
        if(sampler)sampler->Release();
        for(UINT i=0;i<classes;i++)if(instances[i])instances[i]->Release();
        for(auto* v:in)if(v)v->Release();
        for(auto* v:out)if(v)v->Release();
    }
};
SRV typed(Dev* d,ID3D11Buffer* buffer,DXGI_FORMAT fmt,UINT count){
    D3D11_SHADER_RESOURCE_VIEW_DESC v{};
    v.Format=fmt;
    v.ViewDimension=D3D11_SRV_DIMENSION_BUFFER;
    v.Buffer.NumElements=count;
    SRV view;
    check(d->CreateShaderResourceView(buffer,&v,&view),"create expanded strand view");
    return view;
}
struct Output {
    unsigned capacity=0;
    Work ribbons;
    Geometry g;
    UAV pos,attrs,idx;
    static constexpr UINT streams=D3D11_BIND_VERTEX_BUFFER|D3D11_BIND_SHADER_RESOURCE;
    SRV posView,attrView;
    Work previous;
    bool retain=false,paired=false,viewsFailed=false,historyFailed=false;
    Params last{};
    void reserve(Dev* d,unsigned n){
        if(capacity>=n)return;
        Output o;
        o.ribbons=work(d,n,64,true);
        raw(d,n*32,streams,o.g.positions,o.pos);
        raw(d,n*56,streams,o.g.attributes,o.attrs);
        raw(d,n*24,D3D11_BIND_INDEX_BUFFER,o.g.indices,o.idx);
        o.capacity=n;
        *this=std::move(o);
    }
    void advance(const Params& p,bool reset){
        paired=retain&&!reset&&last.strands==p.strands&&last.samples==p.samples&&last.points==p.points&&
               last.followers==p.followers&&last.carrier==p.carrier&&last.joined==p.joined&&
               last.extension==p.extension&&last.helmet==p.helmet&&last.taper==p.taper&&last.material==p.material&&
               last.flyaway==p.flyaway&&last.messiness==p.messiness&&last.coarseness==p.coarseness&&
               last.lengthWaves==p.lengthWaves;
        if(paired){
            g.positions.Swap(previous.buffer);
            pos.Swap(previous.write);
            posView.Swap(previous.read);
        }else if(!retain)previous={};
        retain=false;
        last=p;
    }
};
}

constexpr char kPigment[] = R"(
Texture2D<float4> atlas : register(t0);
RWStructuredBuffer<float4> total : register(u0);
groupshared float4 partial[256];
[numthreads(16,16,1)]
void Pigment(uint3 thread : SV_GroupThreadID, uint index : SV_GroupIndex) {
    uint w, h;
    atlas.GetDimensions(w,h);
    float4 sum = 0;
    [loop] for(uint i=0;i<64;i++){
        uint2 cell=thread.xy+uint2(i%8,i/8)*16;
        uint key=(cell.x+128*cell.y)*747796405u+2891336453u;
        key=((key>>((key>>28)+4u))^key)*277803737u;
        float2 jitter=(float2(key&65535u,key>>16)+0.5)/65536.0;
        uint2 p=min(uint2(w-1,h-1),uint2((float2(cell)+jitter)*float2(w,h)/128.0));
        float4 value=saturate(atlas.Load(int3(p,0)));
        float coverage=value.a*smoothstep(.10,.72,value.a);
        sum+=float4(value.rgb,1)*coverage;
    }
    partial[index]=sum;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for(uint stride=128;stride>0;stride>>=1) {
        if(index<stride)partial[index]+=partial[index+stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if(index==0)total[0]=partial[0];
}
)";
AtlasPigment::State AtlasPigment::sample(Ctx* c,ID3D11ShaderResourceView* view) noexcept try {
    if(!c||!view||c->GetType()!=D3D11_DEVICE_CONTEXT_IMMEDIATE)return State::unavailable;
    if(source.Get()!=view){
        state=State::unavailable;
        source=view;
        staging.Reset();
        rgb={};
        D3D11_SHADER_RESOURCE_VIEW_DESC desc{};
        view->GetDesc(&desc);
        if(desc.ViewDimension!=D3D11_SRV_DIMENSION_TEXTURE2D)return state;
        ComPtr<Dev> d,other;
        c->GetDevice(&d);
        view->GetDevice(&other);
        if(!d||other.Get()!=d.Get())return state;

        switch(desc.Format){
        case DXGI_FORMAT_BC1_UNORM: case DXGI_FORMAT_BC1_UNORM_SRGB:
        case DXGI_FORMAT_BC2_UNORM: case DXGI_FORMAT_BC2_UNORM_SRGB:
        case DXGI_FORMAT_BC3_UNORM: case DXGI_FORMAT_BC3_UNORM_SRGB:
        case DXGI_FORMAT_BC7_UNORM: case DXGI_FORMAT_BC7_UNORM_SRGB:
        case DXGI_FORMAT_BC6H_UF16: case DXGI_FORMAT_BC6H_SF16:
        case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
        case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
        case DXGI_FORMAT_B8G8R8X8_UNORM: case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
        case DXGI_FORMAT_R10G10B10A2_UNORM: case DXGI_FORMAT_R16G16B16A16_UNORM:
        case DXGI_FORMAT_R16G16B16A16_FLOAT: case DXGI_FORMAT_R32G32B32A32_FLOAT:
        case DXGI_FORMAT_B5G6R5_UNORM: case DXGI_FORMAT_B5G5R5A1_UNORM:
        case DXGI_FORMAT_B4G4R4A4_UNORM: break;
        default:return state;
        }
        UINT support=0;
        constexpr UINT need=D3D11_FORMAT_SUPPORT_SHADER_LOAD|D3D11_FORMAT_SUPPORT_SHADER_SAMPLE;
        if(FAILED(d->CheckFormatSupport(desc.Format,&support))||(support&need)!=need)return state;
        auto k=kernels(d.Get());
        std::call_once(k->measure,[&]{k->pigment=compile(d.Get(),"Pigment",kPigment,sizeof(kPigment)-1);});
        auto sum=work(d.Get(),1,16,true);
        D3D11_BUFFER_DESC b{};
        b.ByteWidth=16;b.Usage=D3D11_USAGE_STAGING;b.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        check(d->CreateBuffer(&b,nullptr,&staging),"allocate pigment readback");
        {
            SaveCompute save(c);
            c->CSSetShader(k->pigment.Get(),nullptr,0);
            c->CSSetShaderResources(0,1,&view);
            c->CSSetUnorderedAccessViews(0,1,sum.write.GetAddressOf(),nullptr);
            c->Dispatch(1,1,1);
        }
        c->CopyResource(staging.Get(),sum.buffer.Get());
        return state=State::pending;
    }
    if(state!=State::pending)return state;
    D3D11_MAPPED_SUBRESOURCE map{};
    HRESULT r=c->Map(staging.Get(),0,D3D11_MAP_READ,D3D11_MAP_FLAG_DO_NOT_WAIT,&map);
    if(r==DXGI_ERROR_WAS_STILL_DRAWING)return state;
    state=State::unavailable;
    if(SUCCEEDED(r)){
        const auto* sum=static_cast<const float*>(map.pData);
        if(sum[3]>=1.f&&std::isfinite(sum[3])){
            for(unsigned j=0;j<3;j++)rgb[j]=255.f*sum[j]/sum[3];
            if(std::all_of(rgb.begin(),rgb.end(),[](float x){return std::isfinite(x);}))state=State::available;
        }
        c->Unmap(staging.Get(),0);
    }
    staging.Reset();
    return state;
} catch (...) {
    staging.Reset();
    return state=State::unavailable;
}
struct Program {
    std::shared_ptr<Kernels> k;
    ComPtr<Ctx> ctx;
    UINT inputs=0,boneCount=0;
    Buffer cb;
    Work verts,seeds,bones,posed,mass,atten,attributes;
    Output out;
    void pack(Ctx* c) const {
        ID3D11UnorderedAccessView* streams[]={out.pos.Get(),out.attrs.Get(),out.idx.Get()};
        c->CSSetUnorderedAccessViews(4,3,streams,nullptr);
        c->CSSetShader(k->pack.Get(),nullptr,0);
        c->Dispatch((out.last.count*out.last.points+63)/64,1,1);
    }
};
Fibers::Fibers()=default;
Fibers::~Fibers()=default;
const Geometry& Fibers::Get() const {return impl->out.g;}
void Fibers::ReleaseHistory(){
    if(!impl)return;
    auto& o=impl->out;
    o.retain=o.paired=o.historyFailed=false;
    o.previous={};
}
bool Fibers::ReadOverlay(Ctx* c,bool motion,Overlay& dst) {
    dst={};
    if(!impl||c!=impl->ctx.Get())return false;
    auto& o=impl->out;
    if(!o.g.vertices||o.viewsFailed||(motion&&o.historyFailed))return false;
    auto* d=impl->k->device.Get();
    try {
        if(!o.posView)o.posView=typed(d,o.g.positions.Get(),DXGI_FORMAT_R32G32B32A32_FLOAT,o.capacity*2);
        if(!o.attrView)o.attrView=typed(d,o.g.attributes.Get(),DXGI_FORMAT_R32_UINT,o.capacity*14);
        if(motion&&!o.previous.buffer){
            Work spare;
            raw(d,o.capacity*32,Output::streams,spare.buffer,spare.write);
            spare.read=typed(d,spare.buffer.Get(),DXGI_FORMAT_R32G32B32A32_FLOAT,o.capacity*2);
            o.previous=std::move(spare);
        }
    }catch(const std::exception&){
        if(!o.posView||!o.attrView)o.viewsFailed=true;
        else o.historyFailed=true;
        return false;
    }
    if(motion){
        o.retain=true;
        if(o.paired)dst.previous=o.previous.read;
    }
    dst.positions=o.posView;
    dst.attributes=o.attrView;
    dst.indices=o.g.indices;
    dst.indexCount=o.g.indexCount;
    dst.scalpIndices=o.g.scalpIndices;
    dst.points=o.last.points;
    dst.group=o.last.followers+1;
    dst.carrier=o.last.carrier;
    return true;
}
bool Fibers::Init(Ctx* c,const std::vector<Seed>& seed,unsigned nb,std::string& reason) try {
    if(!c || c->GetType()!=D3D11_DEVICE_CONTEXT_IMMEDIATE || !nb || nb>512 || seed.empty() || seed.size()>32768)
        throw std::runtime_error("unsupported hair mesh or context");
    ComPtr<Dev> dev;c->GetDevice(&dev);
    if(!dev||dev->GetFeatureLevel()<D3D_FEATURE_LEVEL_11_0)throw std::runtime_error("requires D3D feature level 11");
    auto p=std::make_unique<Program>();p->ctx=c;
    auto* d=dev.Get();
    p->k=kernels(d);
    p->inputs=UINT(seed.size());p->boneCount=nb;
    p->cb=make(d,sizeof(Params),D3D11_BIND_CONSTANT_BUFFER);
    p->verts=work(d,p->inputs*2,16);
    p->seeds=work(d,p->inputs,sizeof(Seed),false,seed.data());
    p->bones=work(d,nb,sizeof(Joint));
    p->posed=work(d,p->inputs,80,true);
    impl=std::move(p);
    return true;
} catch(const std::exception& e){ reason=e.what();return false; }
bool Fibers::Generate(Ctx* c,const Params& p,const float* xyz,const Joint* skin,std::string& reason,const uint8_t* attributes,bool resetHistory,ID3D11ShaderResourceView* atlas) try {
    if(!impl||c!=impl->ctx.Get()||!xyz||!skin||p.strands==0||p.strands>16384||p.samples<2||p.samples>64||
       p.strands*p.samples!=impl->inputs||p.points<p.samples||p.points>3*p.samples||p.followers>12||
       p.count!=p.strands*(p.followers+1)||p.count*p.points>1300000 || p.carrier>=impl->boneCount||
       p.extension>3||(p.extension==3&&p.points!=p.samples)||p.scalpGuides>p.strands||
       (p.extension && p.scalpGuides))
        throw std::runtime_error("invalid GPU strand dimensions");
    auto& x=*impl;auto& o=x.out;auto& k=*x.k;
    auto* d=k.device.Get();
    const UINT n=p.count*p.points;
    o.reserve(d,n);
    if(p.extension){
        if(!x.attributes.read){
            if(!attributes)throw std::runtime_error("missing extension attributes");
            x.attributes=work(d,x.inputs*14,4);
        }
        if(attributes)c->UpdateSubresource(x.attributes.buffer.Get(),0,nullptr,attributes,0,0);
    }
    if(p.density&&!x.mass.read) {
        auto a=field(d,DXGI_FORMAT_R32_UINT),b=field(d,DXGI_FORMAT_R32_FLOAT);
        x.mass=std::move(a);x.atten=std::move(b);
    }
    c->UpdateSubresource(x.verts.buffer.Get(),0,nullptr,xyz,0,0);
    c->UpdateSubresource(x.bones.buffer.Get(),0,nullptr,skin,0,0);
    Params constants=p;
    if(!atlas)constants.grain=0;
    c->UpdateSubresource(x.cb.Get(),0,nullptr,&constants,0,0);
    SaveCompute saved(c);
    c->CSSetConstantBuffers(0,1,x.cb.GetAddressOf());
    c->CSSetSamplers(0,1,k.linear.GetAddressOf());
    ID3D11ShaderResourceView* input[]={x.verts.read.Get(),x.seeds.read.Get(),x.bones.read.Get(),nullptr,nullptr,nullptr,nullptr,
                                     p.extension?x.attributes.read.Get():nullptr,atlas};
    c->CSSetShaderResources(0,9,input);
    auto dispatch=[&](const CS& prog,UINT slot,const Work& w,UINT nThreads,UINT inputSlot) {
        auto* rw=w.write.Get();
        c->CSSetUnorderedAccessViews(slot,1,&rw,nullptr);
        c->CSSetShader(prog.Get(),nullptr,0);
        if(nThreads)c->Dispatch((nThreads+63)/64,1,1);else c->Dispatch(20,20,20);
        rw=nullptr;c->CSSetUnorderedAccessViews(slot,1,&rw,nullptr);
        c->CSSetShaderResources(inputSlot,1,w.read.GetAddressOf());
    };
    dispatch(k.skin,0,x.posed,x.inputs,3);
    dispatch(k.build,1,o.ribbons,p.count,4);
    if(p.density){
        const UINT zero[4]{};
        c->ClearUnorderedAccessViewUint(x.mass.write.Get(),zero);
        dispatch(k.accumulate,2,x.mass,n,5);
        dispatch(k.resolve,3,x.atten,0,6);
    }
    o.advance(p,resetHistory);
    x.pack(c);
    o.g.vertices=n*2;
    o.g.indexCount=(n-p.count)*6;
    o.g.scalpIndices=p.material?p.scalpGuides*(1+p.followers/3)*(p.points-1)*6:0;
    return true;
} catch(const std::exception& e){ reason=e.what();return false; }

bool Fibers::RepackAtlas(Ctx* c,bool hairTint) noexcept {
    if(!impl||c!=impl->ctx.Get()||!impl->out.g.vertices)return false;
    auto& x=*impl;
    auto& o=x.out;
    auto& p=o.last;
    const uint32_t density=p.density?(hairTint?1u:2u):0u;
    if(!p.material&&p.density==density)return true;
    p.material=0;
    o.g.scalpIndices=0;
    p.density=density;
    SaveCompute saved(c);
    c->UpdateSubresource(x.cb.Get(),0,nullptr,&p,0,0);
    c->CSSetConstantBuffers(0,1,x.cb.GetAddressOf());
    c->CSSetSamplers(0,1,x.k->linear.GetAddressOf());
    ID3D11ShaderResourceView* input[]={nullptr,x.seeds.read.Get(),nullptr,x.posed.read.Get(),
        o.ribbons.read.Get(),nullptr,p.density?x.atten.read.Get():nullptr,nullptr,nullptr};
    c->CSSetShaderResources(0,9,input);
    x.pack(c);
    return true;
}
}
