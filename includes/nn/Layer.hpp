/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Layer
*/

#pragma once

#include "nn/Tensor.hpp"

#include <vector>

namespace mytorch {

    template <typename T>
    struct Param {
        Tensor<T> *value;
        Tensor<T> *grad;
    };

    template <typename T>
    class Layer {
        public:
            virtual ~Layer() = default;

            virtual Tensor<T> forward(const Tensor<T> &input, bool training) = 0;
            virtual Tensor<T> backward(const Tensor<T> &gradOutput) = 0;
            virtual std::vector<Param<T>> params() { return {}; }
    };

}
