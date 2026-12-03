#include "data_wrapper.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/multi_attribute_workload.h"
#include "multi_attr/online_dynamic.h"
#include "multi_attr/online_dynamic_backend.h"
#include "multi_attr/online_dynamic_workload.h"
#include "multi_attr/online_winfilter_backend.h"
#include "multi_attr/sha256.h"
#include "reader.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Bounds = multi_attr::MultiAttributeBounds;

struct Config {
    std::string method, dataset, data, query, attrs, initial, remaining;
    std::string split_sidecar, workload_dir, matched_params, output, git_commit;
    std::uint32_t n=0, attr_dim=0, query_num=0, test_count=0;
    std::uint32_t validation_count=0, query_k=0, seed=0;
    std::uint32_t initial_size=0, batch_size=0, repeat=0, repeat_seed=0;
    std::uint32_t max_batches=0;
    std::uint32_t fixed_ef=0, fixed_pool=0, warmup_count=0;
    std::uint32_t segments=4, min_cell_size=64, dsg_k=16;
    std::uint32_t dsg_ef_construction=200, dsg_ef_max=500;
    std::uint32_t hnsw_m=16, hnsw_ef_construction=200;
    std::uint32_t winfilter_min_node_size=64;
    float dsg_alpha=1.2F;
    std::optional<double> range_ratio_filter;
    bool fixed_only=false;
};

struct Budget {
    std::size_t ef=0, pool=0;
    bool target_reached=false;
};

struct QueryAggregate {
    std::size_t queries=0, incomplete=0, legacy_incomplete=0;
    std::size_t delta_scanned=0;
    double time_ms=0, recall=0, snapshot_recall=0;
    double complete=0, legacy_complete=0, candidates=0, returned=0;
    double visible=0, freshness_loss=0, new_fraction=0;
    double new_hit_sum=0;
    std::size_t new_hit_count=0;
    double delta_scan_ms=0;
    std::vector<std::size_t> candidate_counts;
    std::vector<std::size_t> touched_cell_counts;
};

void Usage(const char *program) {
    std::cerr << "Usage: " << program
      << " -method cell|hnsw|primary|winfilter-p1|winfilter-p3|winfilter-p5"
         " -dataset NAME -N N -dataset_path DATA -query_path QUERY"
         " -attrs_path ATTR -attr_dim D -initial_labels_path INITIAL"
         " -remaining_labels_path REMAINING -split_sidecar_path SIDECAR"
         " -workload_dir DIR -matched_params_path CSV -output_jsonl OUT"
         " -query_num Q -test_query_count T -validation_query_count V"
         " -query_k K -seed SEED -initial_size I -batch_size B -repeat R"
         " -repeat_seed SEED -git_commit 40_HEX"
         " -fixed_search_ef EF -fixed_candidate_pool_size POOL"
         " -warmup_query_count W -segments_per_attr S -min_cell_size C"
         " -dsg_k K -dsg_ef_construction EFC -dsg_ef_max EFMAX"
         " -dsg_alpha A -hnsw_M M -hnsw_ef_construction EFC"
         " -winfilter_min_node_size W [-max_batches COUNT]"
         " [-range_ratio_filter 0.01|0.08|0.64] [-fixed_only 0|1]\n";
}

std::uint32_t U32(const std::string &text,const std::string &flag,
                  bool positive=true) {
    if(text.empty())throw std::invalid_argument("invalid "+flag);
    std::uint64_t value=0;
    const auto parsed=std::from_chars(text.data(),text.data()+text.size(),value);
    if(parsed.ec!=std::errc{}||parsed.ptr!=text.data()+text.size()||
       value>std::numeric_limits<std::uint32_t>::max()||
       (positive&&value==0))throw std::invalid_argument("invalid "+flag);
    return static_cast<std::uint32_t>(value);
}

float PositiveFloat(const std::string &text,const std::string &flag) {
    std::size_t parsed=0;
    const auto value=std::stof(text,&parsed);
    if(parsed!=text.size()||!std::isfinite(value)||value<=0)
        throw std::invalid_argument("invalid "+flag);
    return value;
}

Config Parse(int argc,char **argv) {
    const std::unordered_set<std::string> known{
      "-method","-dataset","-N","-dataset_path","-query_path","-attrs_path",
      "-attr_dim","-initial_labels_path","-remaining_labels_path",
      "-split_sidecar_path","-workload_dir","-matched_params_path",
      "-output_jsonl","-query_num","-test_query_count",
      "-validation_query_count","-query_k","-seed","-initial_size",
      "-batch_size","-repeat","-repeat_seed","-git_commit","-fixed_search_ef",
      "-fixed_candidate_pool_size","-warmup_query_count",
      "-segments_per_attr","-min_cell_size","-dsg_k",
      "-dsg_ef_construction","-dsg_ef_max","-dsg_alpha","-hnsw_M",
      "-hnsw_ef_construction","-winfilter_min_node_size","-max_batches",
      "-range_ratio_filter","-fixed_only"};
    const std::unordered_set<std::string> required{
      "-method","-dataset","-N","-dataset_path","-query_path","-attrs_path",
      "-attr_dim","-initial_labels_path","-remaining_labels_path",
      "-split_sidecar_path","-workload_dir","-matched_params_path",
      "-output_jsonl","-query_num","-test_query_count",
      "-validation_query_count","-query_k","-seed","-initial_size",
      "-batch_size","-repeat","-repeat_seed","-git_commit","-fixed_search_ef",
      "-fixed_candidate_pool_size","-warmup_query_count",
      "-segments_per_attr","-min_cell_size","-dsg_k",
      "-dsg_ef_construction","-dsg_ef_max","-dsg_alpha","-hnsw_M",
      "-hnsw_ef_construction","-winfilter_min_node_size"};
    std::unordered_set<std::string> seen;
    std::unordered_map<std::string,std::string> values;
    for(int i=1;i<argc;++i){
        const std::string flag=argv[i];
        if(flag=="-h"||flag=="--help"){Usage(argv[0]);std::exit(0);}
        if(!known.count(flag)||!seen.insert(flag).second||i+1>=argc)
            throw std::invalid_argument(
                "unknown, duplicate, or valueless flag: "+flag);
        values[flag]=argv[++i];
    }
    for(const auto&flag:required)
        if(!seen.count(flag))throw std::invalid_argument("missing flag: "+flag);
    Config c;
    const auto s=[&](const char *key){return values.at(key);};
    c.method=s("-method");c.dataset=s("-dataset");c.data=s("-dataset_path");
    c.query=s("-query_path");c.attrs=s("-attrs_path");
    c.initial=s("-initial_labels_path");c.remaining=s("-remaining_labels_path");
    c.split_sidecar=s("-split_sidecar_path");c.workload_dir=s("-workload_dir");
    c.matched_params=s("-matched_params_path");c.output=s("-output_jsonl");
    c.n=U32(s("-N"),"-N");c.attr_dim=U32(s("-attr_dim"),"-attr_dim");
    c.query_num=U32(s("-query_num"),"-query_num");
    c.test_count=U32(s("-test_query_count"),"-test_query_count");
    c.validation_count=U32(s("-validation_query_count"),
                           "-validation_query_count");
    c.query_k=U32(s("-query_k"),"-query_k");
    c.seed=U32(s("-seed"),"-seed",false);
    c.initial_size=U32(s("-initial_size"),"-initial_size");
    c.batch_size=U32(s("-batch_size"),"-batch_size");
    c.repeat=U32(s("-repeat"),"-repeat");
    c.repeat_seed=U32(s("-repeat_seed"),"-repeat_seed",false);
    c.git_commit=s("-git_commit");
    if(c.repeat_seed!=c.seed)
        throw std::invalid_argument("-repeat_seed must equal -seed");
    if(c.git_commit.size()!=40||!std::all_of(
          c.git_commit.begin(),c.git_commit.end(),[](unsigned char value){
              return (value>='0'&&value<='9')||(value>='a'&&value<='f');
          }))
        throw std::invalid_argument("invalid -git_commit");
    c.fixed_ef=U32(s("-fixed_search_ef"),"-fixed_search_ef");
    c.fixed_pool=U32(s("-fixed_candidate_pool_size"),
                     "-fixed_candidate_pool_size");
    c.warmup_count=U32(s("-warmup_query_count"),"-warmup_query_count",false);
    c.segments=U32(s("-segments_per_attr"),"-segments_per_attr");
    c.min_cell_size=U32(s("-min_cell_size"),"-min_cell_size");
    c.dsg_k=U32(s("-dsg_k"),"-dsg_k");
    c.dsg_ef_construction=U32(s("-dsg_ef_construction"),
                              "-dsg_ef_construction");
    c.dsg_ef_max=U32(s("-dsg_ef_max"),"-dsg_ef_max");
    c.dsg_alpha=PositiveFloat(s("-dsg_alpha"),"-dsg_alpha");
    c.hnsw_m=U32(s("-hnsw_M"),"-hnsw_M");
    c.hnsw_ef_construction=U32(s("-hnsw_ef_construction"),
                               "-hnsw_ef_construction");
    c.winfilter_min_node_size=U32(s("-winfilter_min_node_size"),
                                  "-winfilter_min_node_size");
    if(seen.count("-max_batches"))
        c.max_batches=U32(s("-max_batches"),"-max_batches");
    if(seen.count("-range_ratio_filter")){
        std::size_t end=0;
        const auto ratio=std::stod(s("-range_ratio_filter"),&end);
        if(end!=s("-range_ratio_filter").size()||
           (ratio!=0.01&&ratio!=0.08&&ratio!=0.64))
            throw std::invalid_argument("invalid -range_ratio_filter");
        c.range_ratio_filter=ratio;
    }
    if(seen.count("-fixed_only")){
        const auto value=s("-fixed_only");
        if(value!="0"&&value!="1")
            throw std::invalid_argument("invalid -fixed_only");
        c.fixed_only=value=="1";
    }
    const std::unordered_set<std::string> methods{
      "cell","hnsw","primary","winfilter-p1","winfilter-p3","winfilter-p5"};
    if(!methods.count(c.method)||c.attr_dim<2||
       c.test_count+c.validation_count!=c.query_num||
       c.initial_size>=c.n||(c.n-c.initial_size)%c.batch_size||
       c.fixed_pool<c.query_k||c.fixed_ef<c.fixed_pool||
       c.warmup_count>c.validation_count)
        throw std::invalid_argument("inconsistent online method configuration");
    return c;
}

std::vector<std::string> SplitCsv(const std::string &line) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while(std::getline(stream,field,','))fields.push_back(field);
    if(!line.empty()&&line.back()==',')fields.emplace_back();
    return fields;
}

void StripCarriageReturn(std::string &line) {
    if(!line.empty()&&line.back()=='\r')line.pop_back();
}

std::string BaseMethod(const std::string &method) {
    return method.rfind("winfilter-",0)==0 ? "winfilter" : method;
}

std::map<double,Budget> LoadMatched(const Config &c) {
    std::ifstream input(c.matched_params);
    if(!input)throw std::runtime_error("failed to open matched parameter CSV");
    std::string line;
    if(!std::getline(input,line))
        throw std::runtime_error("matched parameter CSV header mismatch");
    StripCarriageReturn(line);
    if(line!="method,range_ratio,search_ef,candidate_pool_size,target_reached")
        throw std::runtime_error("matched parameter CSV header mismatch");
    std::map<double,Budget> result;
    while(std::getline(input,line)){
        StripCarriageReturn(line);
        const auto f=SplitCsv(line);
        if(f.size()!=5)throw std::runtime_error("malformed matched parameter row");
        if(f[0]!=BaseMethod(c.method))continue;
        std::size_t end=0;const auto ratio=std::stod(f[1],&end);
        if(end!=f[1].size())throw std::runtime_error("malformed ratio");
        Budget b{U32(f[2],"matched search_ef"),
                 U32(f[3],"matched candidate_pool"),false};
        if(f[4]=="true")b.target_reached=true;
        else if(f[4]!="false")throw std::runtime_error("malformed target_reached");
        if(b.pool<c.query_k||b.ef<b.pool||b.ef>6400||b.pool>10000||
           !result.emplace(ratio,b).second)
            throw std::runtime_error("illegal or duplicate matched parameters");
    }
    for(const auto ratio:{0.01,0.08,0.64})
        if(!result.count(ratio))
            throw std::runtime_error("matched parameters are incomplete");
    return result;
}

std::map<double,std::vector<Bounds>> LoadRanges(const Config &c) {
    std::map<double,std::vector<Bounds>> result;
    const auto directory=fs::path(c.workload_dir)/"ranges";
    for(const auto ratio:{0.01,0.08,0.64}){
        if(c.range_ratio_filter&&ratio!=*c.range_ratio_filter)continue;
        const auto name=multi_attr::BuildWorkloadFileName(
            ratio,c.query_k,c.query_num,c.n,c.attr_dim,
            multi_attr::WorkloadFileKind::Ranges);
        auto ranges=multi_attr::LoadRanges((directory/name).string(),c.attr_dim);
        if(ranges.size()!=c.query_num)
            throw std::runtime_error("range query count mismatch");
        result.emplace(ratio,std::move(ranges));
    }
    return result;
}

struct GtKey {
    std::uint64_t size=0;
    std::uint32_t query=0;
    int ratio=0;
    bool operator<(const GtKey&o)const{
        return std::tie(size,query,ratio)<std::tie(o.size,o.query,o.ratio);
    }
};

int RatioKey(double ratio) {
    return static_cast<int>(std::llround(ratio*100.0));
}

std::map<GtKey,const multi_attr::OnlineGroundTruthRecord*> IndexGroundTruth(
    const multi_attr::OnlineGroundTruthArtifact &artifact) {
    std::map<GtKey,const multi_attr::OnlineGroundTruthRecord*> result;
    for(const auto &record:artifact.records){
        GtKey key{record.data_size,record.query_id,RatioKey(record.range_ratio)};
        if(!result.emplace(key,&record).second)
            throw std::runtime_error("duplicate online ground-truth record");
    }
    return result;
}

std::vector<int> ToInt(const std::vector<unsigned>&labels) {
    std::vector<int> result;
    result.reserve(labels.size());
    for(const auto label:labels){
        if(label>static_cast<unsigned>(std::numeric_limits<int>::max()))
            throw std::runtime_error("label cannot be represented");
        result.push_back(static_cast<int>(label));
    }
    return result;
}

void AddMetrics(QueryAggregate &a,
                const multi_attr::OnlineBackendSearchResult &result,
                double query_time_ms,
                const multi_attr::OnlineGroundTruthRecord &current_gt,
                const multi_attr::OnlineGroundTruthRecord &snapshot_gt,
                const std::vector<int> &snapshot_results,
                const std::vector<int> &snapshot_labels,
                std::size_t snapshot_size,std::size_t current_size,
                std::size_t query_k,std::size_t delta_scanned,
                double delta_scan_ms) {
    const auto current_recall=multi_attr::RecallAtKChecked(
        current_gt.labels,result.labels,query_k);
    const auto snapshot_recall=multi_attr::RecallAtKChecked(
        snapshot_gt.labels,snapshot_results,query_k);
    const auto complete=multi_attr::ComputeCompleteness(
        result.labels.size(),current_gt.eligible_count,query_k);
    const auto freshness=multi_attr::ComputeFreshnessMetrics(
        current_gt.labels,result.labels,snapshot_labels,snapshot_size,
        current_size,snapshot_recall,current_recall);
    ++a.queries;a.time_ms+=query_time_ms;a.recall+=current_recall;
    a.snapshot_recall+=snapshot_recall;
    a.complete+=complete.eligible_aware?1.0:0.0;
    a.legacy_complete+=complete.legacy_topk?1.0:0.0;
    a.incomplete+=complete.eligible_aware?0U:1U;
    a.legacy_incomplete+=complete.legacy_topk?0U:1U;
    a.candidates+=result.candidate_count;
    a.candidate_counts.push_back(result.candidate_count);
    a.touched_cell_counts.push_back(result.touched_cells);
    a.returned+=result.labels.size();
    a.visible+=freshness.visible_data_ratio;
    a.freshness_loss+=freshness.freshness_loss;
    a.new_fraction+=freshness.current_gt_new_item_fraction;
    if(freshness.new_item_hit_ratio){
        a.new_hit_sum+=*freshness.new_item_hit_ratio;++a.new_hit_count;
    }
    a.delta_scanned+=delta_scanned;a.delta_scan_ms+=delta_scan_ms;
}

void JsonNumber(std::ostream&out,double value) {
    if(!std::isfinite(value))throw std::runtime_error("non-finite metric");
    out<<std::setprecision(12)<<value;
}

void EmitBuild(std::ostream&out,const Config&c,double build_ms,
               std::uintmax_t bytes) {
    out<<"{\"record_type\":\"build\",\"method\":\""<<c.method
       <<"\",\"repeat\":"<<c.repeat<<",\"repeat_seed\":"<<c.repeat_seed
       <<",\"git_commit\":\""<<c.git_commit
       <<"\",\"initial_size\":"<<c.initial_size
       <<",\"build_time_ms\":";JsonNumber(out,build_ms);
    out<<",\"initial_index_size_bytes\":"<<bytes<<"}\n";
}

void EmitMaintenance(std::ostream&out,const Config&c,std::size_t batch,
                     std::size_t current,std::size_t inserted,bool rebuilt,
                     double insert_ms,double rebuild_ms,double delta_ms,
                     double total_ms,std::size_t transitions,
                     std::size_t delta_size,std::size_t rebuild_count) {
    out<<"{\"record_type\":\"maintenance\",\"method\":\""<<c.method
       <<"\",\"repeat\":"<<c.repeat<<",\"repeat_seed\":"<<c.repeat_seed
       <<",\"git_commit\":\""<<c.git_commit
       <<"\",\"batch_index\":"<<batch
       <<",\"current_size\":"<<current<<",\"inserted_count\":"<<inserted
       <<",\"rebuilt\":"<<(rebuilt?"true":"false")
       <<",\"insert_time_ms\":";JsonNumber(out,insert_ms);
    out<<",\"rebuild_time_ms\":";JsonNumber(out,rebuild_ms);
    out<<",\"delta_append_time_ms\":";JsonNumber(out,delta_ms);
    out<<",\"total_maintenance_time_ms\":";JsonNumber(out,total_ms);
    out<<",\"brute_to_dsg_transition_count\":"<<transitions
       <<",\"delta_buffer_size\":"<<delta_size
       <<",\"rebuild_count\":"<<rebuild_count<<"}\n";
}

void EmitCellDiagnostics(
    std::ostream &out, const Config &c, std::size_t batch,
    std::size_t current, const multi_attr::OnlineBackendDiagnostics &diagnostics) {
    if (diagnostics.indexed_label_count != current) {
        throw std::runtime_error("Cell diagnostic indexed count mismatch");
    }
    out<<"{\"record_type\":\"cell_diagnostics\",\"method\":\""<<c.method
       <<"\",\"repeat\":"<<c.repeat<<",\"repeat_seed\":"<<c.repeat_seed
       <<",\"git_commit\":\""<<c.git_commit
       <<"\",\"batch_index\":"<<batch
       <<",\"current_size\":"<<current
       <<",\"total_cells\":"<<diagnostics.total_cells
       <<",\"non_empty_cells\":"<<diagnostics.non_empty_cells
       <<",\"dsg_cells\":"<<diagnostics.dsg_cells
       <<",\"exact_list_cells\":"<<diagnostics.exact_list_cells
       <<",\"average_cell_size\":";
    JsonNumber(out,diagnostics.average_cell_size);
    out<<",\"minimum_cell_size\":"<<diagnostics.minimum_cell_size
       <<",\"maximum_cell_size\":"<<diagnostics.maximum_cell_size
       <<",\"cell_size_p50\":";
    JsonNumber(out,diagnostics.cell_size_p50);
    out<<",\"cell_size_p90\":";
    JsonNumber(out,diagnostics.cell_size_p90);
    out<<",\"cell_size_p99\":";
    JsonNumber(out,diagnostics.cell_size_p99);
    out<<",\"brute_to_dsg_transition_count\":"
       <<diagnostics.brute_to_dsg_transition_count
       <<",\"index_size_bytes\":"<<diagnostics.index_size_bytes
       <<",\"indexed_label_count\":"<<diagnostics.indexed_label_count
       <<",\"cell_occupancy\":[";
    for(std::size_t index=0;index<diagnostics.cell_occupancy.size();++index){
        if(index)out<<",";
        const auto &cell=diagnostics.cell_occupancy[index];
        out<<"{\"cell_id\":"<<cell.cell_id
           <<",\"cell_size\":"<<cell.cell_size
           <<",\"representation\":\""<<cell.representation<<"\"}";
    }
    out<<"]}\n";
}

void EmitQuery(std::ostream&out,const Config&c,std::size_t batch,
               std::size_t current,std::size_t snapshot,double ratio,
               const std::string&budget_mode,const Budget&budget,
               const std::string&query_mode,const QueryAggregate&a) {
    if(a.queries==0||a.time_ms<=0)throw std::runtime_error("empty query aggregate");
    const auto divisor=static_cast<double>(a.queries);
    const auto candidate_distribution=
        multi_attr::SummarizeCounts(a.candidate_counts);
    out<<"{\"record_type\":\"query\",\"method\":\""<<c.method
       <<"\",\"repeat\":"<<c.repeat<<",\"repeat_seed\":"<<c.repeat_seed
       <<",\"git_commit\":\""<<c.git_commit
       <<"\",\"batch_index\":"<<batch
       <<",\"current_size\":"<<current<<",\"last_rebuilt_size\":"<<snapshot
       <<",\"range_ratio\":";JsonNumber(out,ratio);
    out<<",\"budget_mode\":\""<<budget_mode<<"\",\"query_mode\":\""
       <<query_mode<<"\",\"search_ef\":"<<budget.ef
       <<",\"candidate_pool_size\":"<<budget.pool
       <<",\"target_reached\":"<<(budget.target_reached?"true":"false")
       <<",\"query_count\":"<<a.queries<<",\"query_time_ms\":";
    JsonNumber(out,a.time_ms);out<<",\"query_qps\":";
    JsonNumber(out,divisor*1000.0/a.time_ms);
    out<<",\"current_state_recall\":";JsonNumber(out,a.recall/divisor);
    out<<",\"snapshot_index_recall\":";
    JsonNumber(out,a.snapshot_recall/divisor);
    out<<",\"complete_query_ratio\":";JsonNumber(out,a.complete/divisor);
    out<<",\"legacy_complete_query_ratio\":";
    JsonNumber(out,a.legacy_complete/divisor);
    out<<",\"incomplete_query_count\":"<<a.incomplete
       <<",\"legacy_incomplete_query_count\":"<<a.legacy_incomplete
       <<",\"avg_candidate_count\":";JsonNumber(out,a.candidates/divisor);
    out<<",\"avg_candidates\":";JsonNumber(out,candidate_distribution.mean);
    out<<",\"candidates_p50\":";JsonNumber(out,candidate_distribution.p50);
    out<<",\"candidates_p90\":";JsonNumber(out,candidate_distribution.p90);
    out<<",\"avg_touched_cells\":";
    if(c.method=="cell"){
        const auto touched_distribution=
            multi_attr::SummarizeCounts(a.touched_cell_counts);
        JsonNumber(out,touched_distribution.mean);
        out<<",\"touched_cells_p50\":";
        JsonNumber(out,touched_distribution.p50);
        out<<",\"touched_cells_p90\":";
        JsonNumber(out,touched_distribution.p90);
    }else{
        out<<"null,\"touched_cells_p50\":null,\"touched_cells_p90\":null";
    }
    out<<",\"avg_returned_count\":";JsonNumber(out,a.returned/divisor);
    out<<",\"visible_data_ratio\":";JsonNumber(out,a.visible/divisor);
    out<<",\"freshness_loss\":";JsonNumber(out,a.freshness_loss/divisor);
    out<<",\"current_gt_new_item_fraction\":";
    JsonNumber(out,a.new_fraction/divisor);
    out<<",\"new_item_hit_ratio\":";
    if(a.new_hit_count)JsonNumber(out,a.new_hit_sum/a.new_hit_count);
    else out<<"null";
    out<<",\"delta_scanned_labels\":"<<a.delta_scanned
       <<",\"delta_scan_time_ms\":";JsonNumber(out,a.delta_scan_ms);
    out<<"}\n";
}

void Run(const Config&c) {
    if(fs::exists(c.output))throw std::runtime_error("output exists; refusing overwrite");
    const auto attributes=multi_attr::AttributeStore::load(c.attrs);
    if(attributes.size()!=c.n||attributes.dim()!=c.attr_dim)
        throw std::runtime_error("ATTR shape mismatch");
    for(std::uint32_t label=0;label<c.n;++label)
        if(attributes.get(label,0)!=static_cast<std::int32_t>(label))
            throw std::runtime_error("Phase 6.1 requires attr0=label");
    const auto split=multi_attr::LoadAndValidateDynamicSplitArtifact(
        c.split_sidecar,c.n,2025U,c.initial,c.remaining);
    if(split.initial_labels.size()!=c.initial_size)
        throw std::runtime_error("initial split size mismatch");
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
        throw std::runtime_error("schedule mismatch");

    DataWrapper data(1,c.query_k,c.dataset,c.n);
    FlatVectors<float> queries;
    ReadBinaryVectors(c.data,data.nodes,c.n);
    data.data_dim=data.nodes.dim();
    ReadBinaryVectors(c.query,queries,c.query_num);
    if(queries.dim()!=data.nodes.dim())
        throw std::runtime_error("query dimension mismatch");
    const auto ranges=LoadRanges(c);
    const auto groundtruth=multi_attr::LoadOnlineGroundTruth(
        (fs::path(c.workload_dir)/"online_groundtruth.odgt").string());
    const auto gt=IndexGroundTruth(groundtruth);
    const auto matched=c.fixed_only?std::map<double,Budget>{}:LoadMatched(c);

    const fs::path final=fs::absolute(c.output);
    fs::create_directories(final.parent_path());
    const fs::path temporary=final.string()+".tmp";
    if(fs::exists(temporary))throw std::runtime_error("temporary output exists");
    std::ofstream out(temporary);
    if(!out)throw std::runtime_error("failed to create output");

    const auto scratch=final.parent_path()/
        (final.filename().string()+".scratch");
    if(fs::exists(scratch))throw std::runtime_error("scratch exists");
    fs::create_directories(scratch);

    std::unique_ptr<multi_attr::OnlineDynamicBackend> incremental;
    std::optional<multi_attr::OnlineWinFilterBackend> winfilter;
    if(c.method=="cell"||c.method=="hnsw"||c.method=="primary"){
        multi_attr::OnlineBackendOptions options;
        options.final_capacity=c.n;options.seed=c.seed;
        options.hnsw_m=c.hnsw_m;
        options.hnsw_ef_construction=c.hnsw_ef_construction;
        options.dsg_k=c.dsg_k;
        options.dsg_ef_construction=c.dsg_ef_construction;
        options.dsg_ef_max=c.dsg_ef_max;options.dsg_alpha=c.dsg_alpha;
        options.segments_per_attr=c.segments;
        options.min_cell_size=c.min_cell_size;
        options.scratch_directory=(scratch/"incremental").string();
        options.kind=c.method=="cell"?multi_attr::OnlineBackendKind::CellDsg:
          c.method=="hnsw"?multi_attr::OnlineBackendKind::HnswPostFilter:
                           multi_attr::OnlineBackendKind::PrimaryDsg;
        incremental=multi_attr::BuildOnlineDynamicBackend(
            &data,attributes,split.initial_labels,split.remaining_labels,options);
        EmitBuild(out,c,incremental->initialBuildTimeMs(),
                  incremental->initialIndexSizeBytes());
        if(c.method=="cell"){
            const auto diagnostics=incremental->diagnostics();
            if(!diagnostics)throw std::runtime_error("Cell diagnostics missing");
            EmitCellDiagnostics(out,c,0U,c.initial_size,*diagnostics);
        }
    }else{
        multi_attr::OnlineWinFilterOptions options;
        options.rebuild_period=c.method=="winfilter-p1"?1U:
                               c.method=="winfilter-p3"?3U:5U;
        options.min_node_size=c.winfilter_min_node_size;
        options.hnsw_m=c.hnsw_m;
        options.hnsw_ef_construction=c.hnsw_ef_construction;
        options.seed=c.seed;options.scratch_directory=(scratch/"winfilter").string();
        winfilter.emplace(multi_attr::OnlineWinFilterBackend::Build(
            &data,attributes,split.initial_labels,options));
        EmitBuild(out,c,winfilter->initialBuildTimeMs(),
                  winfilter->initialIndexSizeBytes());
    }

    std::vector<unsigned> active=split.initial_labels;
    auto evaluate=[&](std::size_t batch_index,std::size_t current_size){
      const std::size_t snapshot_size=winfilter?
        winfilter->snapshotLabelCount():current_size;
      const auto snapshot_labels=winfilter?
        ToInt(winfilter->snapshotLabels()):ToInt(active);
      for(const auto &[ratio,ratio_ranges]:ranges){
        std::vector<std::pair<std::string,Budget>> budgets{
          {"fixed",{c.fixed_ef,c.fixed_pool,true}}};
        if(!c.fixed_only)budgets.push_back(
          {"recall_matched",matched.at(ratio)});
        if(budgets.size()==2U&&c.repeat%2U==0U)
            std::swap(budgets[0],budgets[1]);
        for(const auto &[budget_name,budget]:budgets){
          const multi_attr::OnlineSearchParameters parameters{
              c.query_k,budget.pool,budget.ef};
          for(std::uint32_t warm=0;warm<c.warmup_count;++warm){
            const auto q=c.test_count+warm;
            if(incremental)(void)incremental->search(
                queries[q],ratio_ranges[q],parameters);
            else (void)winfilter->search(
                queries[q],ratio_ranges[q],parameters);
          }
          QueryAggregate current,stale,delta;
          for(std::uint32_t q=0;q<c.test_count;++q){
            const auto current_record=gt.at(
                {current_size,q,RatioKey(ratio)});
            const auto snapshot_record=gt.at(
                {snapshot_size,q,RatioKey(ratio)});
            if(incremental){
                const auto begin=Clock::now();
                const auto result=incremental->search(
                    queries[q],ratio_ranges[q],parameters);
                const auto end=Clock::now();
                const auto elapsed=std::chrono::duration<double,std::milli>(
                    end-begin).count();
                AddMetrics(current,result,elapsed,*current_record,
                           *snapshot_record,result.labels,snapshot_labels,
                           snapshot_size,
                           current_size,c.query_k,0U,0.0);
            }else{
                const auto result=winfilter->search(
                    queries[q],ratio_ranges[q],parameters);
                AddMetrics(stale,result.stale,result.stale_query_time_ms,
                           *current_record,*snapshot_record,
                           result.stale.labels,snapshot_labels,
                           snapshot_size,current_size,c.query_k,0U,0.0);
                AddMetrics(delta,result.delta,result.delta_query_time_ms,
                           *current_record,*snapshot_record,
                           result.stale.labels,snapshot_labels,
                           snapshot_size,current_size,c.query_k,
                           result.delta_scanned_labels,
                           result.delta_scan_time_ms);
            }
          }
          if(incremental)EmitQuery(out,c,batch_index,current_size,snapshot_size,
                                  ratio,budget_name,budget,"current",current);
          else if(c.method=="winfilter-p1")
              EmitQuery(out,c,batch_index,current_size,snapshot_size,ratio,
                        budget_name,budget,"fresh",stale);
          else{
              EmitQuery(out,c,batch_index,current_size,snapshot_size,ratio,
                        budget_name,budget,"stale",stale);
              EmitQuery(out,c,batch_index,current_size,snapshot_size,ratio,
                        budget_name,budget,"delta",delta);
          }
        }
      }
    };

    evaluate(0U,c.initial_size);
    for(std::size_t index=0;index<batches.size();++index){
        const auto batch_index=index+1U;
        const auto current_size=schedule.checkpoints[index].current_size;
        if(incremental){
            const auto result=incremental->insertBatch(batches[index]);
            EmitMaintenance(out,c,batch_index,current_size,
              result.inserted_count,false,result.maintenance_time_ms,0.0,0.0,
              result.maintenance_time_ms,result.brute_to_dsg_transitions,
              0U,0U);
            if(c.method=="cell"){
                const auto diagnostics=incremental->diagnostics();
                if(!diagnostics)
                    throw std::runtime_error("Cell diagnostics missing");
                EmitCellDiagnostics(
                    out,c,batch_index,current_size,*diagnostics);
            }
        }else{
            const auto result=winfilter->appendBatch(batches[index],batch_index);
            EmitMaintenance(out,c,batch_index,current_size,
              result.inserted_count,result.rebuilt,0.0,
              result.rebuild_time_ms,result.delta_append_time_ms,
              result.total_maintenance_time_ms,0U,
              winfilter->deltaLabelCount(),winfilter->rebuildCount());
        }
        active.insert(active.end(),batches[index].begin(),batches[index].end());
        evaluate(batch_index,current_size);
    }
    out.flush();if(!out)throw std::runtime_error("failed to write output");
    out.close();
    std::error_code cleanup_error;
    fs::remove_all(scratch,cleanup_error);
    if(cleanup_error)
        throw std::runtime_error("failed to remove method scratch directory");
    fs::rename(temporary,final);
    std::ofstream manifest(final.string()+".manifest.json");
    manifest<<"{\n  \"method\": \""<<c.method<<"\",\n  \"repeat\": "<<c.repeat
      <<",\n  \"repeat_seed\": "<<c.repeat_seed
      <<",\n  \"git_commit\": \""<<c.git_commit<<"\""
      <<",\n  \"output_sha256\": \""<<multi_attr::Sha256File(final.string())
      <<"\",\n  \"dataset_sha256\": \""<<multi_attr::Sha256File(c.data)
      <<"\",\n  \"query_sha256\": \""<<multi_attr::Sha256File(c.query)
      <<"\",\n  \"attrs_sha256\": \""<<multi_attr::Sha256File(c.attrs)
      <<"\",\n  \"initial_sha256\": \""<<multi_attr::Sha256File(c.initial)
      <<"\",\n  \"remaining_sha256\": \""<<multi_attr::Sha256File(c.remaining)
      <<"\",\n  \"groundtruth_sha256\": \""
      <<multi_attr::Sha256File(
          (fs::path(c.workload_dir)/"online_groundtruth.odgt").string())
      <<"\"\n}\n";
}

}  // namespace

int main(int argc,char **argv){
    try{Run(Parse(argc,argv));return 0;}
    catch(const std::exception&e){
        std::cerr<<"Error: "<<e.what()<<'\n';Usage(argv[0]);return 1;
    }
}
