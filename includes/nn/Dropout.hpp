/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Dropout
*/

#pragma once

#include "nn/Layer.hpp"

#include <random>

namespace mytorch {

    template <typename T>
    class Dropout : public Layer<T> {
        public:
            Dropout(T rate, unsigned seed);

            Tensor<T> forward(const Tensor<T> &input, bool training) override;
            Tensor<T> backward(const Tensor<T> &gradOutput) override;

        private:
            T _rate;
            std::mt19937 _rng;
            Tensor<T> _mask;
    };

}
