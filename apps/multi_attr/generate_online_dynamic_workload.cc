#include "data_wrapper.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/multi_attribute_workload.h"
#include "multi_attr/online_dynamic.h"
#include "multi_attr/online_dynamic_workload.h"
#include "multi_attr/sha256.h"
#include "reader.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {
namespace fs = std::filesystem;

struct Config {
    std::string dataset, data, query, attrs, initial, remaining, split_sidecar;
    std::string reference_root, output;
    std::uint32_t n=0, attr_dim=0, query_num=0, test_count=0, validation_count=0;
    std::uint32_t query_k=0, seed=0, initial_size=0, batch_size=0;
    std::uint32_t max_batches=0;
    std::uint32_t reference_query_count=0;
};

struct VectorShape {
    std::uint32_t count=0, dim=0;
    std::uintmax_t size=0;
};

void Usage(const char *program) {
    std::cerr << "Usage: " << program
      << " -dataset NAME -N N -dataset_path DATA -query_path QUERY"
         " -attrs_path ATTR -attr_dim D -initial_labels_path INITIAL"
         " -remaining_labels_path REMAINING -split_sidecar_path SIDECAR"
         " -reference_ranges_root ROOT -output_dir OUTPUT -query_num Q"
         " -test_query_count T -validation_query_count V -query_k K"
         " -seed SEED -initial_size INITIAL_SIZE -batch_size BATCH_SIZE"
         " [-max_batches COUNT] [-reference_query_count COUNT]\n";
}

std::uint32_t U32(const std::string &text, const std::string &flag,
                  bool positive=true) {
    std::size_t parsed=0;
    const auto value=std::stoull(text,&parsed);
    if(parsed!=text.size() ||
       value>std::numeric_limits<std::uint32_t>::max() ||
       (positive&&value==0)) throw std::invalid_argument("invalid "+flag);
    return static_cast<std::uint32_t>(value);
}

Config Parse(int argc,char **argv) {
    const std::unordered_set<std::string> known{
      "-dataset","-N","-dataset_path","-query_path","-attrs_path","-attr_dim",
      "-initial_labels_path","-remaining_labels_path","-split_sidecar_path",
      "-reference_ranges_root","-output_dir","-query_num","-test_query_count",
      "-validation_query_count","-query_k","-seed","-initial_size","-batch_size",
      "-max_batches","-reference_query_count"};
    const std::unordered_set<std::string> required{
      "-dataset","-N","-dataset_path","-query_path","-attrs_path","-attr_dim",
      "-initial_labels_path","-remaining_labels_path","-split_sidecar_path",
      "-reference_ranges_root","-output_dir","-query_num","-test_query_count",
      "-validation_query_count","-query_k","-seed","-initial_size","-batch_size"};
    std::unordered_set<std::string> seen;
    Config c;
    for(int i=1;i<argc;++i){
        const std::string f=argv[i];
        if(f=="-h"||f=="--help"){Usage(argv[0]);std::exit(0);}
        if(!known.count(f)||!seen.insert(f).second||i+1>=argc)
            throw std::invalid_argument("unknown, duplicate, or valueless flag: "+f);
        const std::string v=argv[++i];
        if(f=="-dataset")c.dataset=v; else if(f=="-N")c.n=U32(v,f);
        else if(f=="-dataset_path")c.data=v; else if(f=="-query_path")c.query=v;
        else if(f=="-attrs_path")c.attrs=v; else if(f=="-attr_dim")c.attr_dim=U32(v,f);
        else if(f=="-initial_labels_path")c.initial=v;
        else if(f=="-remaining_labels_path")c.remaining=v;
        else if(f=="-split_sidecar_path")c.split_sidecar=v;
        else if(f=="-reference_ranges_root")c.reference_root=v;
        else if(f=="-output_dir")c.output=v;
        else if(f=="-query_num")c.query_num=U32(v,f);
        else if(f=="-test_query_count")c.test_count=U32(v,f);
        else if(f=="-validation_query_count")c.validation_count=U32(v,f);
        else if(f=="-query_k")c.query_k=U32(v,f);
        else if(f=="-seed")c.seed=U32(v,f,false);
        else if(f=="-initial_size")c.initial_size=U32(v,f);
        else if(f=="-batch_size")c.batch_size=U32(v,f);
        else if(f=="-max_batches")c.max_batches=U32(v,f);
        else c.reference_query_count=U32(v,f);
    }
    for(const auto&flag:required)
        if(!seen.count(flag))throw std::invalid_argument("missing flag: "+flag);
    if(c.dataset.empty()||c.attr_dim<2||
       c.test_count+c.validation_count!=c.query_num||c.initial_size>=c.n||
       (c.n-c.initial_size)%c.batch_size)
        throw std::invalid_argument("missing flags or inconsistent dimensions");
    if(c.reference_query_count==0)c.reference_query_count=c.test_count;
    if(c.reference_query_count<c.test_count)
        throw std::invalid_argument(
            "reference query count is smaller than test query count");
    return c;
}

VectorShape Inspect(const std::string &path) {
    std::ifstream in(path,std::ios::binary);
    if(!in)throw std::runtime_error("failed to open vector file: "+path);
    VectorShape s;
    in.read(reinterpret_cast<char*>(&s.count),4);
    in.read(reinterpret_cast<char*>(&s.dim),4);
    if(!in||!s.count||!s.dim)throw std::runtime_error("invalid vector header: "+path);
    std::error_code ec;s.size=fs::file_size(path,ec);
    const auto expected=8ULL+static_cast<std::uint64_t>(s.count)*s.dim*sizeof(float);
    if(ec||s.size!=expected)throw std::runtime_error("truncated/trailing vector file: "+path);
    return s;
}

std::vector<std::vector<unsigned>> Prefixes(
    const std::vector<unsigned>&initial,
    const std::vector<std::vector<unsigned>>&batches){
    std::vector<std::vector<unsigned>> out{initial};
    out.reserve(batches.size()+1);
    for(const auto&batch:batches){
        out.push_back(out.back());
        out.back().insert(out.back().end(),batch.begin(),batch.end());
    }
    return out;
}

void Run(const Config&c){
    if(fs::exists(c.output))throw std::runtime_error("output exists; refusing overwrite");
    const auto data_shape=Inspect(c.data), query_shape=Inspect(c.query);
    if(data_shape.count!=c.n||query_shape.count<c.query_num||
       data_shape.dim!=query_shape.dim)throw std::runtime_error("vector shape mismatch");
    const auto attributes=multi_attr::AttributeStore::load(c.attrs);
    if(attributes.size()!=c.n||attributes.dim()!=c.attr_dim)
        throw std::runtime_error("ATTR shape mismatch");
    for(std::uint32_t label=0;label<c.n;++label)
        if(attributes.get(label,0)!=static_cast<std::int32_t>(label))
            throw std::runtime_error("Phase 6.1 requires attr0=label");
    const auto split=multi_attr::LoadAndValidateDynamicSplitArtifact(
        c.split_sidecar,c.n,c.seed,c.initial,c.remaining);
    if(split.initial_labels.size()!=c.initial_size)
        throw std::runtime_error("split initial size mismatch");
    auto batches=multi_attr::SliceInsertionBatches(
        split.remaining_labels,c.batch_size);
    if(c.max_batches){
        if(c.max_batches>batches.size())
            throw std::runtime_error("-max_batches exceeds full schedule");
        batches.resize(c.max_batches);
    }
    const auto active_final=c.initial_size+
        static_cast<std::uint32_t>(batches.size())*c.batch_size;
    const auto schedule=multi_attr::BuildOnlineCheckpointSchedule(
        c.initial_size,c.batch_size,active_final);
    if(batches.size()!=schedule.checkpoints.size())
        throw std::runtime_error("batch schedule mismatch");

    FlatVectors<float> points,queries;
    ReadBinaryVectors(c.data,points,c.n);
    ReadBinaryVectors(c.query,queries,c.query_num);
    const auto query_split=multi_attr::BuildOnlineQuerySplit(
        query_shape.count,c.test_count,c.validation_count);
    constexpr std::array<double,3> ratio_values{0.01,0.08,0.64};
    constexpr std::array<std::uint32_t,3> offsets{0,3,6};
    std::vector<double> ratios(ratio_values.begin(),ratio_values.end());
    std::vector<std::vector<multi_attr::MultiAttributeBounds>> ranges;
    for(std::size_t r=0;r<ratios.size();++r){
        auto generated=multi_attr::GenerateRanges(
            attributes,c.query_num,c.query_k,ratios[r],c.seed+offsets[r]);
        const auto reference=fs::path(c.reference_root)/c.dataset/
            ("A"+std::to_string(c.attr_dim))/
            multi_attr::BuildWorkloadFileName(
              ratios[r],c.query_k,c.test_count,c.n,c.attr_dim,
              multi_attr::WorkloadFileKind::Ranges);
        const auto reference_with_full_count=fs::path(c.reference_root)/c.dataset/
            ("A"+std::to_string(c.attr_dim))/
            multi_attr::BuildWorkloadFileName(
              ratios[r],c.query_k,c.reference_query_count,c.n,c.attr_dim,
              multi_attr::WorkloadFileKind::Ranges);
        const auto& reference_path =
            fs::exists(reference) ? reference : reference_with_full_count;
        const auto old=multi_attr::LoadRanges(reference_path.string(),c.attr_dim);
        if(old.size()<c.test_count||
           !std::equal(old.begin(),old.begin()+c.test_count,generated.begin()))
            throw std::runtime_error("test predicates differ from Phase 5.7/5.8");
        ranges.push_back(std::move(generated));
    }

    const auto started=std::chrono::steady_clock::now();
    const auto artifact=multi_attr::BuildOnlineGroundTruthArtifact(
        points,queries,attributes,ratios,ranges,c.query_k,
        split.initial_labels,batches,query_split,active_final<c.n);
    const auto elapsed=std::chrono::duration<double,std::milli>(
        std::chrono::steady_clock::now()-started).count();

    fs::create_directories(fs::path(c.output)/"ranges");
    for(std::size_t r=0;r<ratios.size();++r){
        const auto name=multi_attr::BuildWorkloadFileName(
            ratios[r],c.query_k,c.query_num,c.n,c.attr_dim,
            multi_attr::WorkloadFileKind::Ranges);
        multi_attr::SaveRanges((fs::path(c.output)/"ranges"/name).string(),
                               ranges[r],c.attr_dim);
    }
    const auto gt=fs::path(c.output)/"online_groundtruth.odgt";
    multi_attr::SaveOnlineGroundTruth(gt.string(),artifact);
    const auto loaded=multi_attr::LoadOnlineGroundTruth(gt.string());
    const auto prefixes=Prefixes(split.initial_labels,batches);
    std::vector<multi_attr::MultiAttributeBounds> bounds;
    bounds.reserve(loaded.records.size());
    for(const auto&record:loaded.records){
        const auto pos=std::find(ratios.begin(),ratios.end(),record.range_ratio);
        if(pos==ratios.end())throw std::runtime_error("unknown ratio in ground truth");
        bounds.push_back(ranges[static_cast<std::size_t>(pos-ratios.begin())]
                               [record.query_id]);
    }
    multi_attr::ValidateOnlineGroundTruth(loaded,points,attributes,prefixes,bounds);

    std::ofstream split_json(fs::path(c.output)/"query_split.json");
    split_json<<"{\n  \"test_begin\": 0,\n  \"test_end\": "<<c.test_count
      <<",\n  \"validation_begin\": "<<c.test_count
      <<",\n  \"validation_end\": "<<c.query_num<<"\n}\n";
    std::ofstream manifest(fs::path(c.output)/"workload_manifest.json");
    manifest<<"{\n  \"format_version\": 1,\n  \"point_count\": "<<c.n
      <<",\n  \"vector_dim\": "<<data_shape.dim
      <<",\n  \"query_file_count\": "<<query_shape.count
      <<",\n  \"used_query_count\": "<<c.query_num
      <<",\n  \"active_final_size\": "<<active_final
      <<",\n  \"batch_count\": "<<batches.size()
      <<",\n  \"seed\": "<<c.seed
      <<",\n  \"dataset_sha256\": \""<<multi_attr::Sha256File(c.data)
      <<"\",\n  \"query_sha256\": \""<<multi_attr::Sha256File(c.query)
      <<"\",\n  \"attrs_sha256\": \""<<multi_attr::Sha256File(c.attrs)
      <<"\",\n  \"initial_sha256\": \""<<multi_attr::Sha256File(c.initial)
      <<"\",\n  \"remaining_sha256\": \""<<multi_attr::Sha256File(c.remaining)
      <<"\",\n  \"groundtruth_sha256\": \""<<multi_attr::Sha256File(gt.string())
      <<"\"\n}\n";
    std::cout<<std::fixed<<std::setprecision(3)
      <<"[Phase61Workload][Build] GroundTruthTimeMs="<<elapsed
      <<" PrefixCount="<<artifact.prefix_sizes.size()
      <<" QueryCount="<<artifact.query_count
      <<" RatioCount="<<artifact.ratios.size()
      <<" RecordCount="<<artifact.records.size()<<'\n';
}
} // namespace

int main(int argc,char**argv){
    try{Run(Parse(argc,argv));return 0;}
    catch(const std::exception&e){std::cerr<<"Error: "<<e.what()<<'\n';Usage(argv[0]);return 1;}
}
