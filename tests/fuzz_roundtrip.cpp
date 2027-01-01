// libFuzzer target: any input must survive encode then decode in every codec.
#include <cstdlib>
#include <cstring>
#include "adrce/direct.hpp"
#include "adrce/kernels.hpp"

using namespace adrce;

template <class T>
static void check(const std::uint8_t* p, std::size_t size, std::size_t block) {
    std::vector<T> d(size / sizeof(T));
    if (!d.empty()) std::memcpy(d.data(), p, d.size() * sizeof(T));
    const T a = d.empty() ? T{} : d.front(), b = d.empty() ? T{} : d.back();
    for (Encoding e : kEncodings) {
        const auto encoded = encode<T>(d, e, block);
        if (decode(encoded) != d) std::abort();
        for (int op = 0; op < 6; ++op) {
            const Query<T> q{static_cast<Op>(op), a, b};
            if (!(run_encoded(encoded, q) == run_scalar<T>(d, q))) std::abort();
        }
    }
}

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size == 0) return 0;
    const std::size_t block = 1 + data[0];
    check<std::int32_t>(data + 1, size - 1, block);
    check<std::uint32_t>(data + 1, size - 1, block);
    check<std::int64_t>(data + 1, size - 1, block);
    check<std::uint64_t>(data + 1, size - 1, block);
    return 0;
}
