#include "adrce/kernels.hpp"

namespace adrce {

ThreadPool::ThreadPool(std::size_t threads) {
    if (threads == 0) threads = 1;
    for (std::size_t i = 0; i < threads; ++i) workers_.emplace_back([this, i] { work(i); });
}

ThreadPool::~ThreadPool() {
    { std::lock_guard lock(mutex_); stop_ = true; }
    start_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::run(const std::function<void(std::size_t)>& job) {
    std::unique_lock lock(mutex_);
    job_ = &job;
    pending_ = workers_.size();
    ++generation_;
    start_.notify_all();
    done_.wait(lock, [this] { return pending_ == 0; });
}

void ThreadPool::work(std::size_t index) {
    std::size_t seen = 0;
    for (;;) {
        std::unique_lock lock(mutex_);
        start_.wait(lock, [&] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
        const auto* job = job_;
        lock.unlock();
        (*job)(index);
        lock.lock();
        if (--pending_ == 0) done_.notify_one();
    }
}

template <class T>
Result run_parallel(std::span<const T> d, const Query<T>& q, ThreadPool& pool) {
    const bool simd = simd_available();
    std::vector<Result> parts(pool.size());
    const std::size_t base = d.size() / pool.size(), extra = d.size() % pool.size();
    pool.run([&](std::size_t i) {
        const std::size_t begin = i * base + std::min(i, extra);
        const auto chunk = d.subspan(begin, base + (i < extra ? 1 : 0));
        parts[i] = simd ? run_simd(chunk, q) : run_scalar(chunk, q);
    });
    Result r;
    if (q.op != Op::Min && q.op != Op::Max) r = {true, 0};
    for (const auto& p : parts) merge(q.op, r, p);
    return r;
}

template Result run_parallel(std::span<const std::int32_t>, const Query<std::int32_t>&, ThreadPool&);
template Result run_parallel(std::span<const std::uint32_t>, const Query<std::uint32_t>&, ThreadPool&);
template Result run_parallel(std::span<const std::int64_t>, const Query<std::int64_t>&, ThreadPool&);
template Result run_parallel(std::span<const std::uint64_t>, const Query<std::uint64_t>&, ThreadPool&);

}  // namespace adrce
