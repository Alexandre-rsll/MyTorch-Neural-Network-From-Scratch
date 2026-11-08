/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** OptimizerFactory
*/

#include "nn/Adam.hpp"
#include "nn/Momentum.hpp"
#include "nn/OptimizerFactory.hpp"
#include "nn/SGD.hpp"

#include <stdexcept>

namespace mytorch {

template <typename T>
std::unique_ptr<Optimizer<T>> makeOptimizer(const NetworkConfig &config)
{
    const T learningRate = static_cast<T>(config.learningRate);
    const T l2 = static_cast<T>(config.l2);

    switch (config.optimizer) {
        case OptimizerType::Sgd:
            return std::make_unique<SGD<T>>(learningRate, l2);
        case OptimizerType::Momentum:
            return std::make_unique<Momentum<T>>(learningRate, static_cast<T>(config.momentum), l2);
        case OptimizerType::Adam:
            return std::make_unique<Adam<T>>(learningRate, static_cast<T>(config.beta1),
                static_cast<T>(config.beta2), l2, static_cast<T>(config.weightDecay));
    }
    throw std::invalid_argument("optimizer: unknown optimizer");
}

template std::unique_ptr<Optimizer<float>> makeOptimizer<float>(const NetworkConfig &);
template std::unique_ptr<Optimizer<double>> makeOptimizer<double>(const NetworkConfig &);

}
