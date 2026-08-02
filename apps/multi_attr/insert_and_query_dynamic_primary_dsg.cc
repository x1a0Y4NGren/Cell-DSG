#include "base_hnsw/hnswlib.h"
#include "data_wrapper.h"
#include "dsg.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/candidate_filter.h"
#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/multi_attribute_workload.h"
#include "multi_attr/sha256.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

class ScopedCoutSilencer {
public:
    ScopedCoutSilencer() : original_(std::cout.rdbuf(discard_.rdbuf())) {}
    ~ScopedCoutSilencer() { std::cout.rdbuf(original_); }
private:
    std::ostringstream discard_; std::streambuf *original_;
};

struct Config {
    std::string dataset, dataset_path, query_path, attrs_path;
    std::string initial_path, remaining_path, split_sidecar;
    std::string index_path, sidecar_path, gt_root;
    std::uint32_t N=0, attr_dim=0, query_num=0, query_k=0;
    std::uint32_t search_ef=0, pool=0, seed=0;
};
struct Workload { double ratio=0; std::vector<multi_attr::MultiAttributeBounds> ranges; FlatVectors<int> truth; };

void Usage(const char *p) {
    std::cout << "Usage: " << p << " -dataset NAME -N N -dataset_path DATA"
              << " -query_path QUERY -attrs_path ATTR -attr_dim D"
              << " -initial_labels_path INITIAL -remaining_labels_path REMAINING"
              << " -split_sidecar_path SPLIT -index_path INDEX -sidecar_path SIDECAR"
              << " -groundtruth_root GT -query_num Q -query_k K"
              << " -search_ef EF -candidate_pool_size POOL -seed SEED\n";
}
std::uint32_t U32(const std::string&s,const std::string&f,bool positive=true){std::uint32_t v=0;auto p=std::from_chars(s.data(),s.data()+s.size(),v);if(s.empty()||p.ec!=std::errc{}||p.ptr!=s.data()+s.size()||(positive&&v==0))throw std::invalid_argument(f+" is out of range");return v;}
Config Parse(int argc,char**argv){Config c;std::unordered_set<std::string> seen;const std::unordered_set<std::string> known{"-dataset","-N","-dataset_path","-query_path","-attrs_path","-attr_dim","-initial_labels_path","-remaining_labels_path","-split_sidecar_path","-index_path","-sidecar_path","-groundtruth_root","-query_num","-query_k","-search_ef","-candidate_pool_size","-seed"};for(int i=1;i<argc;++i){std::string f=argv[i];if(f=="-h"||f=="--help"){Usage(argv[0]);std::exit(0);}if(!known.count(f)||!seen.insert(f).second||i+1>=argc)throw std::invalid_argument("unknown, duplicate, or valueless flag: "+f);std::string v=argv[++i];if(f=="-dataset")c.dataset=v;else if(f=="-N")c.N=U32(v,f);else if(f=="-dataset_path")c.dataset_path=v;else if(f=="-query_path")c.query_path=v;else if(f=="-attrs_path")c.attrs_path=v;else if(f=="-attr_dim")c.attr_dim=U32(v,f);else if(f=="-initial_labels_path")c.initial_path=v;else if(f=="-remaining_labels_path")c.remaining_path=v;else if(f=="-split_sidecar_path")c.split_sidecar=v;else if(f=="-index_path")c.index_path=v;else if(f=="-sidecar_path")c.sidecar_path=v;else if(f=="-groundtruth_root")c.gt_root=v;else if(f=="-query_num")c.query_num=U32(v,f);else if(f=="-query_k")c.query_k=U32(v,f);else if(f=="-search_ef")c.search_ef=U32(v,f);else if(f=="-candidate_pool_size")c.pool=U32(v,f);else c.seed=U32(v,f,false);}if(seen.size()!=known.size())throw std::invalid_argument("missing required flag");if(c.attr_dim<2||c.query_k>c.pool||c.pool>c.N)throw std::invalid_argument("invalid dimensions or candidate budget");return c;}

std::uint64_t U64(const std::string&s,const std::string&f){std::uint64_t v=0;auto p=std::from_chars(s.data(),s.data()+s.size(),v);if(s.empty()||p.ec!=std::errc{}||p.ptr!=s.data()+s.size())throw std::runtime_error("invalid sidecar field: "+f);return v;}
std::unordered_map<std::string,std::string> LoadSidecar(const std::string&path){const std::vector<std::string> keys{"format_version","method","N","seed","initial_count","remaining_count","initial_sha256","remaining_sha256","index_size_bytes","index_sha256"};std::ifstream in(path,std::ios::binary);if(!in)throw std::runtime_error("failed to open DSG sidecar");std::unordered_map<std::string,std::string> out;std::string line;std::size_t n=0;while(std::getline(in,line)){auto pos=line.find('=');if(pos==std::string::npos||n>=keys.size()||line.substr(0,pos)!=keys[n]||!out.emplace(line.substr(0,pos),line.substr(pos+1)).second)throw std::runtime_error("malformed DSG sidecar");++n;}if(n!=keys.size()||out["format_version"]!="1"||out["method"]!="Dynamic-Primary-DSG")throw std::runtime_error("unsupported or incomplete DSG sidecar");return out;}

std::vector<Workload> LoadWorkloads(const Config&c){std::vector<Workload> all;auto dir=std::filesystem::path(c.gt_root)/c.dataset/("A"+std::to_string(c.attr_dim));for(double ratio:DataWrapper::kRangeRatios){Workload w;w.ratio=ratio;w.ranges=multi_attr::LoadRanges((dir/multi_attr::BuildWorkloadFileName(ratio,c.query_k,c.query_num,c.N,c.attr_dim,multi_attr::WorkloadFileKind::Ranges)).string(),c.attr_dim);w.truth=multi_attr::LoadNeighbors((dir/multi_attr::BuildWorkloadFileName(ratio,c.query_k,c.query_num,c.N,c.attr_dim,multi_attr::WorkloadFileKind::Neighbors)).string(),c.query_k);if(w.ranges.size()!=c.query_num||w.truth.size()!=c.query_num)throw std::runtime_error("workload query count mismatch");all.push_back(std::move(w));}return all;}

void Run(const Config&c){
    const auto attrs=multi_attr::AttributeStore::load(c.attrs_path);if(attrs.size()!=c.N||attrs.dim()!=c.attr_dim)throw std::runtime_error("attribute shape mismatch");
    const auto split=multi_attr::LoadAndValidateDynamicSplitArtifact(c.split_sidecar,c.N,c.seed,c.initial_path,c.remaining_path);
    const auto meta=LoadSidecar(c.sidecar_path);std::error_code error;const auto partial_size=std::filesystem::file_size(c.index_path,error);
    if(error||U64(meta.at("N"),"N")!=c.N||U64(meta.at("seed"),"seed")!=c.seed||U64(meta.at("initial_count"),"initial_count")!=split.initial_labels.size()||U64(meta.at("remaining_count"),"remaining_count")!=split.remaining_labels.size()||meta.at("initial_sha256")!=multi_attr::Sha256File(c.initial_path)||meta.at("remaining_sha256")!=multi_attr::Sha256File(c.remaining_path)||U64(meta.at("index_size_bytes"),"index_size_bytes")!=partial_size||meta.at("index_sha256")!=multi_attr::Sha256File(c.index_path))throw std::runtime_error("DSG sidecar, split, or index mismatch");
    DataWrapper data(static_cast<int>(c.query_num),static_cast<int>(c.query_k),c.dataset,static_cast<int>(c.N));auto dp=c.dataset_path,qp=c.query_path;{ScopedCoutSilencer silent;data.readData(dp,qp);}if(data.nodes.size()!=c.N||data.querys.size()!=c.query_num)throw std::runtime_error("vector shape mismatch");
    const auto workloads=LoadWorkloads(c);hnswlib::L2Space space(data.data_dim);dsg::DynamicSegmentGraph index(&space,&data);index.setLoadSlackFraction(0.10);index.setQueryTopK(c.pool);index.setSearchEf(std::max(c.search_ef,c.pool));{ScopedCoutSilencer silent;index.load(c.index_path);}if(index.indexedLabels()!=split.initial_labels)throw std::runtime_error("canonical initial labels do not match partial DSG");
    std::chrono::steady_clock::time_point begin,end;{ScopedCoutSilencer silent;begin=std::chrono::steady_clock::now();for(auto label:split.remaining_labels)index.insert(label);end=std::chrono::steady_clock::now();}if(index.indexedLabels().size()!=c.N)throw std::runtime_error("post-insertion DSG label set incomplete");
    const double insert_ms=std::chrono::duration<double,std::milli>(end-begin).count();const double insert_qps=insert_ms>0?split.remaining_labels.size()*1000.0/insert_ms:0;std::cout<<std::fixed<<std::setprecision(6)<<"[DynamicPrimaryDSG][Insert] InsertTimeMs="<<insert_ms<<" InsertQPS="<<insert_qps<<" InsertedCount="<<split.remaining_labels.size()<<'\n';
    auto dist=space.get_dist_func();void*param=space.get_dist_func_param();
    for(const auto&w:workloads){double recall=0;std::uint64_t candidates=0,returned=0;std::uint32_t incomplete=0;std::chrono::steady_clock::duration elapsed{};for(std::size_t q=0;q<c.query_num;++q){auto start=std::chrono::steady_clock::now();{ScopedCoutSilencer silent;index.rangeSearch(data.querys[q],w.ranges[q][0]);}std::vector<multi_attr::ScoredCandidate> scored;scored.reserve(index.returned_nns.size());for(auto label:index.returned_nns){if(label>=c.N)throw std::runtime_error("DSG returned out-of-range label");scored.emplace_back(dist(data.querys[q],data.nodes[label],param),label);}candidates+=scored.size();auto filtered=multi_attr::FilterAndRankCandidates(attrs,w.ranges[q],scored,c.query_k);auto stop=std::chrono::steady_clock::now();elapsed+=stop-start;recall+=multi_attr::RecallAtK(w.truth[q],c.query_k,filtered.labels);returned+=filtered.labels.size();incomplete+=filtered.labels.size()<c.query_k?1U:0U;}double count=c.query_num,total=std::chrono::duration<double,std::milli>(elapsed).count();std::cout<<std::fixed<<std::setprecision(4)<<"[DynamicPrimaryDSG][Query] RangeRatio="<<w.ratio*100.0<<" QueryRecall="<<recall/count<<std::setprecision(6)<<" QueryQPS="<<(total>0?count*1000.0/total:0)<<" QueryLatencyMs="<<total/count<<" PartialIndexSizeBytes="<<partial_size<<std::setprecision(4)<<" AvgCandidateCount="<<static_cast<double>(candidates)/count<<" AvgReturnedAfterFilter="<<static_cast<double>(returned)/count<<" IncompleteQueryCount="<<incomplete<<'\n';}
}

} // namespace
int main(int argc,char**argv){try{Run(Parse(argc,argv));return 0;}catch(const std::exception&e){std::cerr<<"Error: "<<e.what()<<'\n';Usage(argv[0]);return 1;}}
