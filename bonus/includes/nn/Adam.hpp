/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Adam
*/

#pragma once

#include "nn/Optimizer.hpp"

#include <cstddef>
#include <vector>

namespace mytorch {

    template <typename T>
    class Adam : public Optimizer<T> {
        public:
            Adam(T learningRate, T beta1, T beta2, T l2 = T(0), T weightDecay = T(0), T epsilon = T(1e-8));

            void step(const std::vector<Param<T>> &params) override;
            T learningRate() const override { return _learningRate; }
            void setLearningRate(T learningRate) override;

        private:
            static constexpr std::size_t _minParallelSize = 10000;

            T _learningRate;
            T _beta1;
            T _beta2;
            T _l2;
            T _weightDecay;
            T _epsilon;
            std::size_t _steps = 0;
            std::vector<std::vector<T>> _firstMoment;
            std::vector<std::vector<T>> _secondMoment;
    };

}
