/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** ThreadPool
*/

#include "nn/ThreadPool.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>

namespace mytorch {

std::size_t ThreadPool::defaultThreadCount()
{
    const char *env = std::getenv("MYTORCH_THREADS");
    const int requested = env ? std::atoi(env) : 0;
    const unsigned cores = std::thread::hardware_concurrency();

    if (requested > 0)
        return static_cast<std::size_t>(requested);
    return cores > 0 ? cores : 1;
}

ThreadPool &ThreadPool::instance()
{
    static ThreadPool pool(defaultThreadCount());

    return pool;
}

ThreadPool::ThreadPool(std::size_t threads)
{
    for (std::size_t id = 1; id < threads; ++id)
        _workers.emplace_back(&ThreadPool::workerLoop, this, id);
}

ThreadPool::~ThreadPool()
{
    {
        std::lock_guard<std::mutex> lock(_mutex);
        _stop = true;
    }
    _wakeUp.notify_all();
    for (std::thread &worker : _workers)
        worker.join();
}

void ThreadPool::run(std::size_t count, const Task &task)
{
    count = std::min(count, size());
    if (count <= 1) {
        task(0, 1);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(_mutex);
        _job = {&task, count};
        _remaining = count - 1;
        ++_round;
    }
    _wakeUp.notify_all();
    task(0, count);
    while (_remaining != 0)
        std::this_thread::yield();
}

void ThreadPool::_spinWhileIdle(std::size_t lastRound) const
{
    const auto deadline = std::chrono::steady_clock::now() + _spinDuration;

    while (_round == lastRound && !_stop && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
}

void ThreadPool::workerLoop(std::size_t id)
{
    std::size_t lastRound = 0;

    while (true) {
        _spinWhileIdle(lastRound);

        std::unique_lock<std::mutex> lock(_mutex);
        _wakeUp.wait(lock, [&] { return _stop || _round != lastRound; });
        if (_stop)
            return;
        lastRound = _round;
        const Job job = _job;
        lock.unlock();

        if (id < job.count) {
            (*job.task)(id, job.count);
            --_remaining;
        }
    }
}

}
