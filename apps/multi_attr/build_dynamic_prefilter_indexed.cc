#include "multi_attr/attribute_store.h"
#include "multi_attr/dynamic_attribute_range_index.h"
#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/sha256.h"
#include "reader.h"

#include <charconv>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace {
struct C { std::string dataset,data,attrs,initial,remaining,split,index,side; std::uint32_t n=0,dim=0,seed=0; };
void Usage(const char*p){std::cout<<"Usage: "<<p<<" -dataset NAME -N N -dataset_path DATA -attrs_path ATTR -attr_dim D -initial_labels_path INITIAL -remaining_labels_path REMAINING -split_sidecar_path SPLIT -index_dir DIR -sidecar_path SIDECAR -seed SEED\n";}
std::uint32_t U32(const std::string&s,const char*f,bool pos=true){std::uint32_t v=0;auto r=std::from_chars(s.data(),s.data()+s.size(),v);if(s.empty()||r.ec!=std::errc{}||r.ptr!=s.data()+s.size()||(pos&&!v))throw std::invalid_argument(std::string(f)+" is out of range");return v;}
C Parse(int ac,char**av){C c;std::unordered_set<std::string>x;const std::unordered_set<std::string> k{"-dataset","-N","-dataset_path","-attrs_path","-attr_dim","-initial_labels_path","-remaining_labels_path","-split_sidecar_path","-index_dir","-sidecar_path","-seed"};for(int i=1;i<ac;++i){std::string f=av[i];if(f=="-h"||f=="--help"){Usage(av[0]);std::exit(0);}if(!k.count(f)||!x.insert(f).second||i+1==ac)throw std::invalid_argument("unknown, duplicate, or valueless flag: "+f);auto v=std::string(av[++i]);if(f=="-dataset")c.dataset=v;else if(f=="-N")c.n=U32(v,"-N");else if(f=="-dataset_path")c.data=v;else if(f=="-attrs_path")c.attrs=v;else if(f=="-attr_dim")c.dim=U32(v,"-attr_dim");else if(f=="-initial_labels_path")c.initial=v;else if(f=="-remaining_labels_path")c.remaining=v;else if(f=="-split_sidecar_path")c.split=v;else if(f=="-index_dir")c.index=v;else if(f=="-sidecar_path")c.side=v;else c.seed=U32(v,"-seed",false);}const auto safe=[](const std::string&s){auto p=std::filesystem::path(s);return !s.empty()&&!p.is_absolute()&&s!="."&&s!=".."&&s.find('/')==std::string::npos&&s.find('\\')==std::string::npos;};if(x.size()!=k.size()||!safe(c.dataset)||c.dim<2||c.data.empty()||c.attrs.empty()||c.initial.empty()||c.remaining.empty()||c.split.empty()||c.index.empty()||c.side.empty())throw std::invalid_argument("missing required flag, unsafe dataset, or invalid dimension");return c;}
void StrictVectors(const std::string&p,std::uint32_t expected){std::ifstream in(p,std::ios::binary);std::uint32_t n=0,d=0;if(!in.read(reinterpret_cast<char*>(&n),4)||!in.read(reinterpret_cast<char*>(&d),4)||n!=expected||d==0)throw std::runtime_error("invalid vector header");auto bytes=std::uintmax_t(8)+std::uintmax_t(n)*d*sizeof(float);std::error_code e;if(std::filesystem::file_size(p,e)!=bytes||e)throw std::runtime_error("vector payload does not match header");}
std::uintmax_t DirSize(const std::filesystem::path&p){std::uintmax_t n=0;for(auto const&e:std::filesystem::recursive_directory_iterator(p))if(e.is_regular_file())n+=e.file_size();return n;}
void Run(const C&c){
  StrictVectors(c.data,c.n);FlatVectors<float> points; ReadBinaryVectors(c.data,points,c.n); if(points.size()!=c.n)throw std::runtime_error("dataset shape mismatch");
  auto attributes=multi_attr::AttributeStore::load(c.attrs);if(attributes.size()!=c.n||attributes.dim()!=c.dim)throw std::runtime_error("attribute shape mismatch");
  auto split=multi_attr::LoadAndValidateDynamicSplitArtifact(c.split,c.n,c.seed,c.initial,c.remaining);
  const auto index_path=std::filesystem::absolute(c.index).lexically_normal();const auto side_path=std::filesystem::absolute(c.side).lexically_normal();const auto inside=[&](const std::filesystem::path&a,const std::filesystem::path&b){auto ai=a.begin(),bi=b.begin();for(;ai!=a.end()&&bi!=b.end()&&*ai==*bi;++ai,++bi){}return ai==a.end();};if(index_path==side_path||inside(index_path,side_path)||inside(side_path,index_path))throw std::runtime_error("index directory and sidecar path conflict");
  std::error_code e;
  if (std::filesystem::exists(c.index,e)) throw std::runtime_error("output already exists");
  if (e) throw std::runtime_error("failed to inspect output index directory");
  e.clear();
  if (std::filesystem::exists(c.side,e)) throw std::runtime_error("output already exists");
  if (e) throw std::runtime_error("failed to inspect output sidecar");
  const auto index_parent=index_path.parent_path();
  if (!index_parent.empty()) {
    e.clear();
    if (!std::filesystem::exists(index_parent,e)) {
      if (e || !std::filesystem::create_directories(index_parent,e) || e)
        throw std::runtime_error("failed to create output index parent directory");
    } else if (e) throw std::runtime_error("failed to inspect output index parent directory");
  }
  multi_attr::DynamicAttributeRangeIndex index;auto start=std::chrono::steady_clock::now();index.build(attributes,split.initial_labels);auto stop=std::chrono::steady_clock::now();
  const multi_attr::DynamicAttributeRangeIndexPersistence id{c.n,c.dim,multi_attr::Sha256File(c.attrs),multi_attr::Sha256File(c.initial),multi_attr::Sha256File(c.remaining)};index.save(c.index,id);
  auto size=DirSize(c.index);if(!size)throw std::runtime_error("empty snapshot");std::ofstream out(c.side);if(!out)throw std::runtime_error("failed to write sidecar");out<<"format_version=1\nmethod=Dynamic-Prefiltering-Indexed\nN="<<c.n<<"\nattr_dim="<<c.dim<<"\nseed="<<c.seed<<"\ndataset_sha256="<<multi_attr::Sha256File(c.data)<<"\nattr_sha256="<<id.attr_sha256<<"\ninitial_count="<<split.initial_labels.size()<<"\nremaining_count="<<split.remaining_labels.size()<<"\ninitial_sha256="<<id.initial_sha256<<"\nremaining_sha256="<<id.remaining_sha256<<"\nsnapshot_size_bytes="<<size<<"\nmeta_sha256="<<multi_attr::Sha256File((std::filesystem::path(c.index)/"meta.bin").string())<<"\nentries_sha256="<<multi_attr::Sha256File((std::filesystem::path(c.index)/"entries.bin").string())<<'\n';out.close();if(!out)throw std::runtime_error("failed to write sidecar");
  double ms=std::chrono::duration<double,std::milli>(stop-start).count();if(ms<=0)ms=1e-6;std::cout<<std::fixed<<std::setprecision(6)<<"[DynamicPrefilterIndexed][Build] BuildTimeMs="<<ms<<" PartialIndexSizeBytes="<<size<<" InitialSize="<<split.initial_labels.size()<<" RemainingSize="<<split.remaining_labels.size()<<'\n';
}
} // namespace
int main(int ac,char**av){try{Run(Parse(ac,av));return 0;}catch(const std::exception&e){std::cerr<<"Error: "<<e.what()<<'\n';Usage(av[0]);return 1;}}
