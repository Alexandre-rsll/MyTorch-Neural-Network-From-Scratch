/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Dense
*/

#pragma once

#include "nn/Layer.hpp"

#include <cstddef>

namespace mytorch {

    template <typename T>
    class Dense : public Layer<T> {
        public:
            Dense(std::size_t inputs, std::size_t outputs);

            Tensor<T> forward(const Tensor<T> &input, bool training) override;
            Tensor<T> backward(const Tensor<T> &gradOutput) override;
            std::vector<Param<T>> params() override;

            Tensor<T> &weights() { return _weights; }
            Tensor<T> &bias() { return _bias; }

        private:
            Tensor<T> _weights;
            Tensor<T> _bias;
            Tensor<T> _weightsGrad;
            Tensor<T> _biasGrad;
            Tensor<T> _input;
    };

}
