/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** SGD
*/

#pragma once

#include "nn/Optimizer.hpp"

namespace mytorch {

    template <typename T>
    class SGD : public Optimizer<T> {
        public:
            explicit SGD(T learningRate, T l2 = T(0));

            void step(const std::vector<Param<T>> &params) override;

            T learningRate() const override { return _learningRate; }
            void setLearningRate(T learningRate) override;
            T l2() const { return _l2; }

        private:
            T _learningRate;
            T _l2;
    };

}
