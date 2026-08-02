#include "data_wrapper.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/multi_attribute_workload.h"
#include "multi_attr/online_dynamic.h"
#include "multi_attr/online_dynamic_backend.h"
#include "multi_attr/online_dynamic_workload.h"
#include "multi_attr/online_winfilter_backend.h"
#include "reader.h"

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
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;

struct Config {
    std::string method,dataset,data,query,attrs,workload,trials,output;
    std::uint32_t n=0,attr_dim=0,query_num=0,test_count=0;
    std::uint32_t validation_count=0,query_k=0,seed=0,warmup=0;
    std::uint32_t segments=4,min_cell=64,dsg_k=16,dsg_efc=200,dsg_efmax=500;
    std::uint32_t hnsw_m=16,hnsw_efc=200,win_min=64;
    float dsg_alpha=1.2F;
};
struct Trial {std::uint32_t ef=0,pool=0;};
struct GtKey {
    std::uint64_t size=0;std::uint32_t query=0;int ratio=0;
    bool operator<(const GtKey&o)const{
        return std::tie(size,query,ratio)<std::tie(o.size,o.query,o.ratio);
    }
};

void Usage(const char*p){
    std::cerr<<"Usage: "<<p
      <<" -method cell|hnsw|primary|winfilter -dataset NAME -N N"
        " -dataset_path DATA -query_path QUERY -attrs_path ATTR"
        " -attr_dim D -workload_dir WORKLOAD -trials_path TRIALS"
        " -output_csv OUT -query_num Q -test_query_count T"
        " -validation_query_count V -query_k K -seed SEED"
        " -warmup_query_count W -segments_per_attr S -min_cell_size C"
        " -dsg_k K -dsg_ef_construction E -dsg_ef_max E -dsg_alpha A"
        " -hnsw_M M -hnsw_ef_construction E"
        " -winfilter_min_node_size W\n";
}
std::uint32_t U32(const std::string&t,const std::string&f,bool positive=true){
    std::uint64_t v=0;const auto p=std::from_chars(t.data(),t.data()+t.size(),v);
    if(t.empty()||p.ec!=std::errc{}||p.ptr!=t.data()+t.size()||
       v>std::numeric_limits<std::uint32_t>::max()||(positive&&v==0))
        throw std::invalid_argument("invalid "+f);
    return static_cast<std::uint32_t>(v);
}
Config Parse(int argc,char**argv){
    const std::unordered_set<std::string> known{
      "-method","-dataset","-N","-dataset_path","-query_path","-attrs_path",
      "-attr_dim","-workload_dir","-trials_path","-output_csv","-query_num",
      "-test_query_count","-validation_query_count","-query_k","-seed",
      "-warmup_query_count","-segments_per_attr","-min_cell_size","-dsg_k",
      "-dsg_ef_construction","-dsg_ef_max","-dsg_alpha","-hnsw_M",
      "-hnsw_ef_construction","-winfilter_min_node_size"};
    std::unordered_set<std::string>seen;std::unordered_map<std::string,std::string>v;
    for(int i=1;i<argc;++i){const std::string f=argv[i];
      if(f=="-h"||f=="--help"){Usage(argv[0]);std::exit(0);}
      if(!known.count(f)||!seen.insert(f).second||i+1>=argc)
        throw std::invalid_argument("unknown, duplicate, or valueless flag: "+f);
      v[f]=argv[++i];}
    if(seen.size()!=known.size())throw std::invalid_argument("missing flag");
    Config c;const auto s=[&](const char*k){return v.at(k);};
    c.method=s("-method");c.dataset=s("-dataset");c.data=s("-dataset_path");
    c.query=s("-query_path");c.attrs=s("-attrs_path");
    c.workload=s("-workload_dir");c.trials=s("-trials_path");
    c.output=s("-output_csv");c.n=U32(s("-N"),"-N");
    c.attr_dim=U32(s("-attr_dim"),"-attr_dim");
    c.query_num=U32(s("-query_num"),"-query_num");
    c.test_count=U32(s("-test_query_count"),"-test_query_count");
    c.validation_count=U32(s("-validation_query_count"),"-validation_query_count");
    c.query_k=U32(s("-query_k"),"-query_k");c.seed=U32(s("-seed"),"-seed",false);
    c.warmup=U32(s("-warmup_query_count"),"-warmup_query_count",false);
    c.segments=U32(s("-segments_per_attr"),"-segments_per_attr");
    c.min_cell=U32(s("-min_cell_size"),"-min_cell_size");
    c.dsg_k=U32(s("-dsg_k"),"-dsg_k");
    c.dsg_efc=U32(s("-dsg_ef_construction"),"-dsg_ef_construction");
    c.dsg_efmax=U32(s("-dsg_ef_max"),"-dsg_ef_max");
    std::size_t pos=0;c.dsg_alpha=std::stof(s("-dsg_alpha"),&pos);
    if(pos!=s("-dsg_alpha").size()||!std::isfinite(c.dsg_alpha)||c.dsg_alpha<=0)
        throw std::invalid_argument("invalid -dsg_alpha");
    c.hnsw_m=U32(s("-hnsw_M"),"-hnsw_M");
    c.hnsw_efc=U32(s("-hnsw_ef_construction"),"-hnsw_ef_construction");
    c.win_min=U32(s("-winfilter_min_node_size"),"-winfilter_min_node_size");
    if(!std::unordered_set<std::string>{"cell","hnsw","primary","winfilter"}
           .count(c.method)||c.test_count+c.validation_count!=c.query_num||
       c.warmup>c.validation_count||c.attr_dim<2)
        throw std::invalid_argument("inconsistent tuner configuration");
    return c;
}
std::vector<std::string> Csv(const std::string&line){
    std::vector<std::string>out;std::stringstream s(line);std::string f;
    while(std::getline(s,f,','))out.push_back(f);
    return out;
}
void StripCarriageReturn(std::string &line) {
    if(!line.empty()&&line.back()=='\r')line.pop_back();
}
std::vector<Trial> LoadTrials(const Config&c){
    std::ifstream in(c.trials);std::string line;
    if(!in||!std::getline(in,line))
        throw std::runtime_error("trial CSV header mismatch");
    StripCarriageReturn(line);
    if(line!="search_ef,candidate_pool_size")
        throw std::runtime_error("trial CSV header mismatch");
    std::vector<Trial>out;std::unordered_set<std::uint64_t>seen;
    while(std::getline(in,line)){StripCarriageReturn(line);const auto f=Csv(line);
      if(f.size()!=2)throw std::runtime_error("malformed trial row");
      Trial t{U32(f[0],"trial ef"),U32(f[1],"trial pool")};
      const auto key=(static_cast<std::uint64_t>(t.ef)<<32U)|t.pool;
      if(t.ef<t.pool||t.ef>6400||t.pool>10000||t.pool<c.query_k||
         t.pool>c.n||!seen.insert(key).second)
        throw std::runtime_error("illegal or duplicate trial");
      out.push_back(t);}
    if(out.empty())throw std::runtime_error("trial list is empty");
    return out;
}
int RKey(double r){return static_cast<int>(std::llround(r*100));}
std::map<GtKey,multi_attr::OnlineGroundTruthRecord> GroundTruth(
    const Config&c){
    const auto a=multi_attr::LoadOnlineGroundTruth(
        (fs::path(c.workload)/"online_groundtruth.odgt").string());
    std::map<GtKey,multi_attr::OnlineGroundTruthRecord>out;
    for(const auto&r:a.records)if(!out.emplace(
       GtKey{r.data_size,r.query_id,RKey(r.range_ratio)},r).second)
       throw std::runtime_error("duplicate ground truth");
    return out;
}
std::map<double,std::vector<multi_attr::MultiAttributeBounds>> Ranges(
    const Config&c){
    std::map<double,std::vector<multi_attr::MultiAttributeBounds>>out;
    for(const auto ratio:{0.01,0.08,0.64}){
      const auto name=multi_attr::BuildWorkloadFileName(
        ratio,c.query_k,c.query_num,c.n,c.attr_dim,
        multi_attr::WorkloadFileKind::Ranges);
      auto rows=multi_attr::LoadRanges(
        (fs::path(c.workload)/"ranges"/name).string(),c.attr_dim);
      if(rows.size()!=c.query_num)throw std::runtime_error("range count mismatch");
      out.emplace(ratio,std::move(rows));}
    return out;
}
void Run(const Config&c){
    if(fs::exists(c.output))throw std::runtime_error("output exists");
    const auto attrs=multi_attr::AttributeStore::load(c.attrs);
    if(attrs.size()!=c.n||attrs.dim()!=c.attr_dim)
        throw std::runtime_error("ATTR mismatch");
    DataWrapper data(1,c.query_k,c.dataset,c.n);FlatVectors<float>queries;
    ReadBinaryVectors(c.data,data.nodes,c.n);data.data_dim=data.nodes.dim();
    ReadBinaryVectors(c.query,queries,c.query_num);
    if(queries.dim()!=data.nodes.dim())throw std::runtime_error("dimension mismatch");
    std::vector<unsigned>all(c.n);for(std::uint32_t i=0;i<c.n;++i)all[i]=i;
    const auto scratch=fs::absolute(c.output).parent_path()/
      (fs::path(c.output).filename().string()+".scratch");
    if(fs::exists(scratch))throw std::runtime_error("scratch exists");
    fs::create_directories(scratch);
    std::unique_ptr<multi_attr::OnlineDynamicBackend>incremental;
    std::optional<multi_attr::OnlineWinFilterBackend>win;
    if(c.method=="winfilter"){
      multi_attr::OnlineWinFilterOptions o;o.rebuild_period=1;o.min_node_size=c.win_min;
      o.hnsw_m=c.hnsw_m;o.hnsw_ef_construction=c.hnsw_efc;o.seed=c.seed;
      o.scratch_directory=(scratch/"win").string();
      win.emplace(multi_attr::OnlineWinFilterBackend::Build(&data,attrs,all,o));
    }else{
      multi_attr::OnlineBackendOptions o;o.final_capacity=c.n;o.seed=c.seed;
      o.hnsw_m=c.hnsw_m;o.hnsw_ef_construction=c.hnsw_efc;o.dsg_k=c.dsg_k;
      o.dsg_ef_construction=c.dsg_efc;o.dsg_ef_max=c.dsg_efmax;
      o.dsg_alpha=c.dsg_alpha;o.segments_per_attr=c.segments;
      o.min_cell_size=c.min_cell;o.scratch_directory=(scratch/"inc").string();
      o.kind=c.method=="cell"?multi_attr::OnlineBackendKind::CellDsg:
             c.method=="hnsw"?multi_attr::OnlineBackendKind::HnswPostFilter:
                              multi_attr::OnlineBackendKind::PrimaryDsg;
      incremental=multi_attr::BuildOnlineDynamicBackend(&data,attrs,all,{},o);
    }
    const auto ranges=Ranges(c);
    const auto gt=GroundTruth(c);
    const auto trials=LoadTrials(c);
    fs::create_directories(fs::absolute(c.output).parent_path());
    const auto temp=fs::path(c.output+".tmp");std::ofstream out(temp);
    out<<"method,range_ratio,search_ef,candidate_pool_size,trial_repeat,"
         "recall,complete_query_ratio,query_qps,query_time_ms\n";
    for(const auto ratio:{0.01,0.08,0.64})for(const auto&t:trials)
      for(std::uint32_t repetition=1;repetition<=3;++repetition){
        multi_attr::OnlineSearchParameters p{c.query_k,t.pool,t.ef};
        for(std::uint32_t w=0;w<c.warmup;++w){
          const auto q=c.test_count+w;
          if(incremental)(void)incremental->search(queries[q],ranges.at(ratio)[q],p);
          else (void)win->search(queries[q],ranges.at(ratio)[q],p);}
        double recall=0,complete=0;const auto begin=Clock::now();
        for(std::uint32_t q=c.test_count;q<c.query_num;++q){
          const auto labels=incremental?
            incremental->search(queries[q],ranges.at(ratio)[q],p).labels:
            win->search(queries[q],ranges.at(ratio)[q],p).stale.labels;
          const auto exact=gt.at({c.n,q,RKey(ratio)});
          recall+=multi_attr::RecallAtKChecked(exact.labels,labels,c.query_k);
          complete+=multi_attr::ComputeCompleteness(
            labels.size(),exact.eligible_count,c.query_k).eligible_aware?1.0:0.0;}
        const auto ms=std::chrono::duration<double,std::milli>(
          Clock::now()-begin).count();const auto count=double(c.validation_count);
        out<<c.method<<','<<ratio<<','<<t.ef<<','<<t.pool<<','<<repetition
          <<','<<std::setprecision(12)<<recall/count<<','<<complete/count
          <<','<<count*1000.0/ms<<','<<ms<<'\n';}
    out.close();fs::rename(temp,c.output);
    std::error_code ec;fs::remove_all(scratch,ec);
    if(ec)throw std::runtime_error("failed to remove tuner scratch");
}
}
int main(int argc,char**argv){try{Run(Parse(argc,argv));return 0;}
 catch(const std::exception&e){std::cerr<<"Error: "<<e.what()<<'\n';
 Usage(argv[0]);return 1;}}
