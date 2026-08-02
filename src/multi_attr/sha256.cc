#include "multi_attr/sha256.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace multi_attr {
namespace {

constexpr std::array<std::uint32_t, 64> kRoundConstants{
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU,
    0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U,
    0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U,
    0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU,
    0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U,
    0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
    0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U,
    0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U, 0x1e376c08U,
    0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU,
    0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
    0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

std::uint32_t RotateRight(std::uint32_t value, unsigned amount) {
    return (value >> amount) | (value << (32U - amount));
}

class Sha256State {
public:
    void Update(const void *data, std::size_t size) {
        if (data == nullptr && size != 0U) {
            throw std::invalid_argument("SHA-256 input is null");
        }
        const auto *bytes = static_cast<const std::uint8_t *>(data);
        total_size_ += static_cast<std::uint64_t>(size);
        while (size != 0U) {
            const std::size_t available = block_.size() - buffered_;
            const std::size_t take = size < available ? size : available;
            for (std::size_t i = 0; i < take; ++i) {
                block_[buffered_ + i] = bytes[i];
            }
            buffered_ += take;
            bytes += take;
            size -= take;
            if (buffered_ == block_.size()) {
                Compress(block_.data());
                buffered_ = 0;
            }
        }
    }

    std::string Finalize() {
        const std::uint64_t bit_size = total_size_ * 8U;
        block_[buffered_++] = 0x80U;
        if (buffered_ > 56U) {
            while (buffered_ < block_.size()) {
                block_[buffered_++] = 0U;
            }
            Compress(block_.data());
            buffered_ = 0;
        }
        while (buffered_ < 56U) {
            block_[buffered_++] = 0U;
        }
        for (unsigned i = 0; i < 8U; ++i) {
            block_[56U + i] = static_cast<std::uint8_t>(bit_size >> (56U - 8U * i));
        }
        Compress(block_.data());

        std::ostringstream output;
        output << std::hex << std::setfill('0');
        for (const auto word : state_) {
            output << std::setw(8) << word;
        }
        return output.str();
    }

private:
    void Compress(const std::uint8_t *block) {
        std::array<std::uint32_t, 64> words{};
        for (std::size_t i = 0; i < 16U; ++i) {
            const std::size_t offset = i * 4U;
            words[i] = (static_cast<std::uint32_t>(block[offset]) << 24U) |
                       (static_cast<std::uint32_t>(block[offset + 1U]) << 16U) |
                       (static_cast<std::uint32_t>(block[offset + 2U]) << 8U) |
                       static_cast<std::uint32_t>(block[offset + 3U]);
        }
        for (std::size_t i = 16U; i < words.size(); ++i) {
            const std::uint32_t s0 = RotateRight(words[i - 15U], 7U) ^
                                     RotateRight(words[i - 15U], 18U) ^
                                     (words[i - 15U] >> 3U);
            const std::uint32_t s1 = RotateRight(words[i - 2U], 17U) ^
                                     RotateRight(words[i - 2U], 19U) ^
                                     (words[i - 2U] >> 10U);
            words[i] = words[i - 16U] + s0 + words[i - 7U] + s1;
        }

        std::uint32_t a = state_[0];
        std::uint32_t b = state_[1];
        std::uint32_t c = state_[2];
        std::uint32_t d = state_[3];
        std::uint32_t e = state_[4];
        std::uint32_t f = state_[5];
        std::uint32_t g = state_[6];
        std::uint32_t h = state_[7];
        for (std::size_t i = 0; i < words.size(); ++i) {
            const std::uint32_t big_s1 =
                RotateRight(e, 6U) ^ RotateRight(e, 11U) ^ RotateRight(e, 25U);
            const std::uint32_t choice = (e & f) ^ ((~e) & g);
            const std::uint32_t temp1 =
                h + big_s1 + choice + kRoundConstants[i] + words[i];
            const std::uint32_t big_s0 =
                RotateRight(a, 2U) ^ RotateRight(a, 13U) ^ RotateRight(a, 22U);
            const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = big_s0 + majority;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<std::uint32_t, 8> state_{
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U,
    };
    std::array<std::uint8_t, 64> block_{};
    std::size_t buffered_ = 0;
    std::uint64_t total_size_ = 0;
};

}  // namespace

std::string Sha256Bytes(const void *data, std::size_t size) {
    Sha256State state;
    state.Update(data, size);
    return state.Finalize();
}

std::string Sha256File(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open file for SHA-256: " + path);
    }
    Sha256State state;
    std::array<char, 64U * 1024U> buffer{};
    while (input) {
        input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
        const auto count = input.gcount();
        if (count > 0) {
            state.Update(buffer.data(), static_cast<std::size_t>(count));
        }
    }
    if (!input.eof()) {
        throw std::runtime_error("failed to read file for SHA-256: " + path);
    }
    return state.Finalize();
}

}  // namespace multi_attr
