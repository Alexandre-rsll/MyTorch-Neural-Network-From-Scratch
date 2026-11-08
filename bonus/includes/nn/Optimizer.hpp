/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Optimizer
*/

#pragma once

#include "nn/Layer.hpp"

#include <vector>

namespace mytorch {

    template <typename T>
    class Optimizer {
        public:
            virtual ~Optimizer() = default;

            virtual void step(const std::vector<Param<T>> &params) = 0;
            virtual T learningRate() const = 0;
            virtual void setLearningRate(T learningRate) = 0;
    };

}
