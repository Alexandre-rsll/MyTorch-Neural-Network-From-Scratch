/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Dense
*/

#pragma once

#include "nn/Layer.hpp"

#include <cstddef>
#include <vector>

namespace mytorch {

    template <typename T>
    class Dense : public Layer<T> {
        public:
            Dense(std::size_t inputs, std::size_t outputs, bool inputLayer = false);

            Tensor<T> forward(const Tensor<T> &input, bool training) override;
            Tensor<T> backward(const Tensor<T> &gradOutput) override;
            std::vector<Param<T>> params() override;

            Tensor<T> &weights() { return _weights; }
            Tensor<T> &bias() { return _bias; }

        private:
            bool collectNonZeros(const Tensor<T> &input);
            Tensor<T> sparseForward() const;
            void sparseWeightsGrad(const Tensor<T> &gradOutput);

            bool _inputLayer;
            bool _sparse = false;
            Tensor<T> _weights;
            Tensor<T> _bias;
            Tensor<T> _weightsGrad;
            Tensor<T> _biasGrad;
            Tensor<T> _input;
            std::vector<std::size_t> _rowStarts;
            std::vector<std::size_t> _columns;
            std::vector<T> _values;
    };

}
