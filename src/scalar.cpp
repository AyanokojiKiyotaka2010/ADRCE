// Built with auto-vectorization off (see CMakeLists.txt) so it is a true scalar baseline.
#include <type_traits>
#include "adrce/kernels.hpp"

namespace adrce {

template <class T>
Result run_scalar(std::span<const T> d, const Query<T>& q) {
    switch (q.op) {
        case Op::Sum: {
            // 32-bit values use a 64-bit accumulator per block, which cannot overflow.
            using Acc = std::conditional_t<sizeof(T) == 4,
                std::conditional_t<std::is_signed_v<T>, std::int64_t, std::uint64_t>, i128>;
            constexpr std::size_t block = std::size_t{1} << 30;
            i128 total = 0;
            for (std::size_t i = 0; i < d.size(); i += block) {
                Acc acc = 0;
                for (T x : d.subspan(i, std::min(block, d.size() - i))) acc += x;
                total += acc;
            }
            return {true, total};
        }
        case Op::Min:
        case Op::Max: {
            if (d.empty()) return {};
            T best = d[0];
            if (q.op == Op::Min) { for (T x : d) best = x < best ? x : best; }
            else { for (T x : d) best = x > best ? x : best; }
            return {true, best};
        }
        default: {
            std::uint64_t n = 0;
            if (q.op == Op::CountEqual) { for (T x : d) n += x == q.a; }
            else if (q.op == Op::CountLess) { for (T x : d) n += x < q.a; }
            else { for (T x : d) n += x >= q.a && x <= q.b; }
            return {true, n};
        }
    }
}

template Result run_scalar(std::span<const std::int32_t>, const Query<std::int32_t>&);
template Result run_scalar(std::span<const std::uint32_t>, const Query<std::uint32_t>&);
template Result run_scalar(std::span<const std::int64_t>, const Query<std::int64_t>&);
template Result run_scalar(std::span<const std::uint64_t>, const Query<std::uint64_t>&);

}  // namespace adrce
