/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Init
*/

#pragma once

#include "nn/Tensor.hpp"
#include "parsing/Config.hpp"

#include <random>

namespace mytorch {

    template <typename T>
    void initWeights(Tensor<T> &weights, WeightInit method, std::mt19937 &rng);

}
