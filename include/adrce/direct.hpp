// Queries on encoded data. No kernel materializes a decoded array.
#pragma once
#include <cstdint>
#include <vector>
#include "adrce/encoding.hpp"
#include "adrce/types.hpp"

namespace adrce {

// Direct:    answered from block contents without rebuilding individual values.
// Streaming: reads every packed item, one at a time, with no decode buffer.
enum class Access { Direct, Streaming };

const char* to_string(Access a);

// Raw blocks use their min/max to answer or skip. Worst case for a block. Delta min/max is Direct only for sorted blocks.
// Predicates that cannot match a block may skip it without reading its items.
Access capability(Encoding e, Op op);

// Same result as run_scalar on the original data.
template <class T>
Result run_encoded(const EncodedArray<T>& array, const Query<T>& q);

// One bit per row.
struct Bitmap {
    std::size_t rows = 0;
    std::vector<std::uint64_t> words;
    bool test(std::size_t i) const { return (words[i / 64] >> (i % 64)) & 1; }
};

// predicate.op must be CountEqual, CountLess or CountRange.
template <class T>
Bitmap filter(const EncodedArray<T>& array, const Query<T>& predicate);

// op must be Sum, Min or Max. The bitmap must have one bit per element.
template <class T>
Result aggregate(const EncodedArray<T>& array, const Bitmap& selected, Op op);

}  // namespace adrce
