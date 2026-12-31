#pragma once
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace adrce {

// Persistent workers, so the parallel baseline does not pay thread creation per query.
// run() must not be called from several threads at once.
class ThreadPool {
public:
    explicit ThreadPool(std::size_t threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    std::size_t size() const { return workers_.size(); }
    // Calls job(i) once on each worker i and waits. job must not throw.
    void run(const std::function<void(std::size_t)>& job);

private:
    void work(std::size_t index);
    std::mutex mutex_;
    std::condition_variable start_, done_;
    const std::function<void(std::size_t)>* job_ = nullptr;
    std::size_t generation_ = 0, pending_ = 0;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};

}  // namespace adrce
