/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** ThreadPool
*/

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace mytorch {

    class ThreadPool {
        public:
            using Task = std::function<void(std::size_t id, std::size_t count)>;

            static ThreadPool &instance();

            explicit ThreadPool(std::size_t threads);
            ~ThreadPool();

            ThreadPool(const ThreadPool &) = delete;
            ThreadPool &operator=(const ThreadPool &) = delete;

            std::size_t size() const { return _workers.size() + 1; }

            void run(std::size_t count, const Task &task);

        private:
            struct Job {
                const Task *task = nullptr;
                std::size_t count = 0;
            };

            static constexpr std::chrono::milliseconds _spinDuration{2};

            static std::size_t defaultThreadCount();

            void workerLoop(std::size_t id);
            void _spinWhileIdle(std::size_t lastRound) const;

            std::vector<std::thread> _workers;
            std::mutex _mutex;
            std::condition_variable _wakeUp;
            Job _job;
            std::atomic<std::size_t> _round = 0;
            std::atomic<std::size_t> _remaining = 0;
            std::atomic<bool> _stop = false;
    };

}
