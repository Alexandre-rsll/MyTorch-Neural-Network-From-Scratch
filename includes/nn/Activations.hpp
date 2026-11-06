/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Activations
*/

#pragma once

#include "nn/Layer.hpp"

namespace mytorch {

    template <typename T>
    class ReLU : public Layer<T> {
        public:
            Tensor<T> forward(const Tensor<T> &input, bool training) override;
            Tensor<T> backward(const Tensor<T> &gradOutput) override;

        private:
            Tensor<T> _input;
    };

    template <typename T>
    class LeakyReLU : public Layer<T> {
        public:
            explicit LeakyReLU(T alpha = T(0.01)) : _alpha(alpha) {}

            Tensor<T> forward(const Tensor<T> &input, bool training) override;
            Tensor<T> backward(const Tensor<T> &gradOutput) override;

        private:
            T _alpha;
            Tensor<T> _input;
    };

    template <typename T>
    class Tanh : public Layer<T> {
        public:
            Tensor<T> forward(const Tensor<T> &input, bool training) override;
            Tensor<T> backward(const Tensor<T> &gradOutput) override;

        private:
            Tensor<T> _output;
    };

    template <typename T>
    class Sigmoid : public Layer<T> {
        public:
            Tensor<T> forward(const Tensor<T> &input, bool training) override;
            Tensor<T> backward(const Tensor<T> &gradOutput) override;

        private:
            Tensor<T> _output;
    };

}
