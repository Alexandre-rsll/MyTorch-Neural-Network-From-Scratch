/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** OptimizerFactory
*/

#pragma once

#include "nn/Optimizer.hpp"
#include "parsing/Config.hpp"

#include <memory>

namespace mytorch {

    template <typename T>
    std::unique_ptr<Optimizer<T>> makeOptimizer(const NetworkConfig &config);

}
