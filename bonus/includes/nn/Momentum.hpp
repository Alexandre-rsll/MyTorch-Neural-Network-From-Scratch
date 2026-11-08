/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Momentum
*/

#pragma once

#include "nn/Optimizer.hpp"

#include <vector>

namespace mytorch {

    template <typename T>
    class Momentum : public Optimizer<T> {
        public:
            Momentum(T learningRate, T momentum, T l2 = T(0));

            void step(const std::vector<Param<T>> &params) override;
            T learningRate() const override { return _learningRate; }
            void setLearningRate(T learningRate) override;

        private:
            T _learningRate;
            T _momentum;
            T _l2;
            std::vector<std::vector<T>> _velocity;
    };

}
