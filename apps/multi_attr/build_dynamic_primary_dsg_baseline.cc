#include "base_hnsw/hnswlib.h"
#include "data_wrapper.h"
#include "dsg.h"
#include "multi_attr/attribute_store.h"
#include "multi_attr/dynamic_label_split.h"
#include "multi_attr/sha256.h"
#include "reader.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>

namespace {

class ScopedCoutSilencer {
public:
    ScopedCoutSilencer() : original_(std::cout.rdbuf(discard_.rdbuf())) {}
    ~ScopedCoutSilencer() { std::cout.rdbuf(original_); }
private:
    std::ostringstream discard_;
    std::streambuf *original_;
};

struct Config {
    std::string dataset, dataset_path, attrs_path, initial_path, remaining_path;
    std::string split_sidecar, index_path, sidecar_path;
    std::uint32_t N = 0, attr_dim = 0, k = 0, ef_construction = 0;
    std::uint32_t ef_max = 0, seed = 0;
    float alpha = 0.0F;
};

void Usage(const char *p) {
    std::cout << "Usage: " << p << " -dataset NAME -N N -dataset_path DATA"
              << " -attrs_path ATTR -attr_dim D -initial_labels_path INITIAL"
              << " -remaining_labels_path REMAINING -split_sidecar_path SPLIT"
              << " -index_path INDEX -sidecar_path SIDECAR -k K"
              << " -ef_construction EF -ef_max MAX -alpha A -seed SEED\n";
}

std::uint32_t U32(const std::string &s, const std::string &flag,
                  bool positive = true) {
    std::uint32_t value = 0;
    const auto parsed = std::from_chars(s.data(), s.data() + s.size(), value);
    if (s.empty() || parsed.ec != std::errc{} ||
        parsed.ptr != s.data() + s.size() || (positive && value == 0U)) {
        throw std::invalid_argument(flag + " is out of range");
    }
    return value;
}

Config Parse(int argc, char **argv) {
    Config c;
    std::unordered_set<std::string> seen;
    const std::unordered_set<std::string> known{
        "-dataset", "-N", "-dataset_path", "-attrs_path", "-attr_dim",
        "-initial_labels_path", "-remaining_labels_path",
        "-split_sidecar_path", "-index_path", "-sidecar_path", "-k",
        "-ef_construction", "-ef_max", "-alpha", "-seed"};
    for (int i = 1; i < argc; ++i) {
        const std::string f = argv[i];
        if (f == "-h" || f == "--help") { Usage(argv[0]); std::exit(0); }
        if (known.count(f) == 0U || !seen.insert(f).second || i + 1 >= argc) {
            throw std::invalid_argument("unknown, duplicate, or valueless flag: " + f);
        }
        const std::string v = argv[++i];
        if (f == "-dataset") c.dataset = v;
        else if (f == "-N") c.N = U32(v, f);
        else if (f == "-dataset_path") c.dataset_path = v;
        else if (f == "-attrs_path") c.attrs_path = v;
        else if (f == "-attr_dim") c.attr_dim = U32(v, f);
        else if (f == "-initial_labels_path") c.initial_path = v;
        else if (f == "-remaining_labels_path") c.remaining_path = v;
        else if (f == "-split_sidecar_path") c.split_sidecar = v;
        else if (f == "-index_path") c.index_path = v;
        else if (f == "-sidecar_path") c.sidecar_path = v;
        else if (f == "-k") c.k = U32(v, f);
        else if (f == "-ef_construction") c.ef_construction = U32(v, f);
        else if (f == "-ef_max") c.ef_max = U32(v, f);
        else if (f == "-alpha") {
            std::size_t used = 0; c.alpha = std::stof(v, &used);
            if (used != v.size() || !(c.alpha > 0.0F))
                throw std::invalid_argument("invalid -alpha");
        } else c.seed = U32(v, f, false);
    }
    if (seen.size() != known.size()) throw std::invalid_argument("missing required flag");
    if (c.attr_dim < 2U || c.ef_construction < c.k || c.ef_max < c.ef_construction)
        throw std::invalid_argument("invalid DSG parameters");
    return c;
}

std::filesystem::path TempSibling(const std::filesystem::path &p) {
    return p.string() + ".staging." + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
}

void Build(const Config &c) {
    const auto attrs = multi_attr::AttributeStore::load(c.attrs_path);
    if (attrs.size() != c.N || attrs.dim() != c.attr_dim)
        throw std::runtime_error("attribute shape mismatch");
    for (std::uint32_t label = 0; label < c.N; ++label)
        if (attrs.get(label, 0) != static_cast<std::int32_t>(label))
            throw std::runtime_error("attr0 must equal global label");
    const auto split = multi_attr::LoadAndValidateDynamicSplitArtifact(
        c.split_sidecar, c.N, c.seed, c.initial_path, c.remaining_path);
    DataWrapper data(1, 1, c.dataset, static_cast<int>(c.N));
    { ScopedCoutSilencer silent; ReadBinaryVectors(c.dataset_path, data.nodes, c.N); }
    if (data.nodes.size() != c.N) throw std::runtime_error("point count mismatch");
    data.data_dim = data.nodes.dim();
    hnswlib::L2Space space(data.data_dim);
    dsg::DynamicSegmentGraph index(&space, &data);
    index.M = c.k; index.ef_construction = c.ef_construction;
    index.ef_max = c.ef_max; index.alpha = c.alpha; index.random_seed = c.seed;
    std::chrono::steady_clock::time_point started, stopped;
    { ScopedCoutSilencer silent; started = std::chrono::steady_clock::now();
      index.build(split.initial_labels); stopped = std::chrono::steady_clock::now(); }

    const std::filesystem::path final_index(c.index_path), final_sidecar(c.sidecar_path);
    std::error_code error;
    if (std::filesystem::exists(final_index) || std::filesystem::exists(final_sidecar))
        throw std::runtime_error("output already exists");
    if (!final_index.parent_path().empty()) std::filesystem::create_directories(final_index.parent_path());
    if (!final_sidecar.parent_path().empty()) std::filesystem::create_directories(final_sidecar.parent_path());
    const auto staged_index = TempSibling(final_index);
    const auto staged_sidecar = TempSibling(final_sidecar);
    { ScopedCoutSilencer silent; index.save(staged_index.string()); }
    dsg::DynamicSegmentGraph loaded(&space, &data);
    { ScopedCoutSilencer silent; loaded.load(staged_index.string()); }
    if (loaded.indexedLabels() != split.initial_labels)
        throw std::runtime_error("saved DSG initial labels mismatch");
    const auto size = std::filesystem::file_size(staged_index);
    std::ofstream out(staged_sidecar, std::ios::binary | std::ios::trunc);
    out << "format_version=1\nmethod=Dynamic-Primary-DSG\nN=" << c.N
        << "\nseed=" << c.seed << "\ninitial_count=" << split.initial_labels.size()
        << "\nremaining_count=" << split.remaining_labels.size()
        << "\ninitial_sha256=" << multi_attr::Sha256File(c.initial_path)
        << "\nremaining_sha256=" << multi_attr::Sha256File(c.remaining_path)
        << "\nindex_size_bytes=" << size
        << "\nindex_sha256=" << multi_attr::Sha256File(staged_index.string()) << '\n';
    out.close(); if (!out) throw std::runtime_error("failed to write DSG sidecar");
    std::filesystem::rename(staged_index, final_index, error);
    if (error) throw std::runtime_error("failed to publish DSG index");
    std::filesystem::rename(staged_sidecar, final_sidecar, error);
    if (error) { std::filesystem::remove(final_index); throw std::runtime_error("failed to publish DSG sidecar"); }
    const double ms = std::chrono::duration<double, std::milli>(stopped - started).count();
    std::cout << std::fixed << std::setprecision(6)
              << "[DynamicPrimaryDSG][Build] BuildTimeMs=" << ms
              << " PartialIndexSizeBytes=" << size
              << " InitialSize=" << split.initial_labels.size()
              << " RemainingSize=" << split.remaining_labels.size() << '\n';
}

}  // namespace

int main(int argc, char **argv) {
    try { Build(Parse(argc, argv)); return 0; }
    catch (const std::exception &e) { std::cerr << "Error: " << e.what() << '\n'; Usage(argv[0]); return 1; }
}
