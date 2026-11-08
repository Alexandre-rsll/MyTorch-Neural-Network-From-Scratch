/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Network
*/

#pragma once

#include "nn/Layer.hpp"
#include "nn/Loss.hpp"
#include "nn/Optimizer.hpp"
#include "parsing/Config.hpp"

#include <cstddef>
#include <memory>
#include <random>
#include <vector>

namespace mytorch {

    template <typename T>
    class Network : public Layer<T> {
        public:
            Network() = default;
            Network(const NetworkConfig &config, std::mt19937 &rng);

            void add(std::unique_ptr<Layer<T>> layer);
            const std::vector<std::unique_ptr<Layer<T>>> &layers() const { return _layers; }

            Tensor<T> forward(const Tensor<T> &input, bool training) override;
            Tensor<T> backward(const Tensor<T> &gradOutput) override;
            std::vector<Param<T>> params() override;

            std::vector<std::size_t> predict(const Tensor<T> &input);
            T trainStep(const Tensor<T> &input, const std::vector<std::size_t> &labels,
                Loss<T> &loss, Optimizer<T> &optimizer);

        private:
            std::vector<std::unique_ptr<Layer<T>>> _layers;
    };

}
