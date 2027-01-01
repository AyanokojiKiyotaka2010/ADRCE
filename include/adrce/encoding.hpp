#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace adrce {

enum class Encoding { Raw, Rle, BitPack, Delta, Dictionary };
inline constexpr Encoding kEncodings[] = {Encoding::Raw, Encoding::Rle, Encoding::BitPack,
                                          Encoding::Delta, Encoding::Dictionary};
constexpr std::size_t kDefaultBlock = 4096;
constexpr std::size_t kMaxBlock = std::size_t{1} << 24;

const char* to_string(Encoding e);
Encoding parse_encoding(const std::string& name);

// One independently decodable block. Which fields are used depends on the encoding:
//   Raw:        values = the data, base = block minimum, last = block maximum
//   Rle:        values = run values, lengths = run lengths
//   BitPack:    base = block minimum, words = packed (x - base)
//   Delta:      base = first value, step = smallest delta, words = packed (delta - step),
//               sorted = block is non-decreasing, last = final value
//   Dictionary: values = sorted distinct values, words = packed codes
// Differences use arithmetic modulo 2^bits, so reconstruction is exact for any input.
// A delta may therefore wrap: aggregate kernels must not treat it as a true difference.
template <class T>
struct Block {
    Encoding encoding = Encoding::Raw;
    std::uint32_t count = 0;
    std::uint8_t width = 0;  // bits per packed item, 0..64
    T base{}, step{}, last{};
    bool sorted = false;  // Delta only
    std::vector<T> values;
    std::vector<std::uint32_t> lengths;
    std::vector<std::uint64_t> words;

    // Logical size: a fixed header (tag, width, count, base, step) plus the payload.
    std::size_t encoded_bytes() const {
        const std::size_t extra = encoding == Encoding::Delta ? 1 + sizeof(T)
                                  : encoding == Encoding::Raw ? sizeof(T) : 0;
        return 6 + 2 * sizeof(T) + extra + values.size() * sizeof(T) +
               lengths.size() * sizeof(std::uint32_t) + words.size() * sizeof(std::uint64_t);
    }
};

template <class T>
struct EncodedArray {
    std::size_t count = 0;
    std::vector<Block<T>> blocks;

    std::size_t encoded_bytes() const {
        std::size_t n = 0;
        for (const auto& b : blocks) n += b.encoded_bytes();
        return n;
    }
    // In-memory footprint, including the block structs themselves.
    std::size_t memory_bytes() const {
        std::size_t n = blocks.capacity() * sizeof(Block<T>);
        for (const auto& b : blocks)
            n += b.values.capacity() * sizeof(T) + b.lengths.capacity() * sizeof(std::uint32_t) +
                 b.words.capacity() * sizeof(std::uint64_t);
        return n;
    }
};

// data.size() must be 1..kMaxBlock.
template <class T>
Block<T> encode_block(std::span<const T> data, Encoding e);

// out.size() must equal block.count.
template <class T>
void decode_block(const Block<T>& block, std::span<T> out);

template <class T>
EncodedArray<T> encode(std::span<const T> data, Encoding e, std::size_t block_size = kDefaultBlock);

template <class T>
std::vector<T> decode(const EncodedArray<T>& array);

}  // namespace adrce
