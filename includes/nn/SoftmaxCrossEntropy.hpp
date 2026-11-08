/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** SoftmaxCrossEntropy
*/

#pragma once

#include "nn/Loss.hpp"

namespace mytorch {

    template <typename T>
    class SoftmaxCrossEntropy : public Loss<T> {
        public:
            explicit SoftmaxCrossEntropy(std::vector<T> classWeights = {});

            T forward(const Tensor<T> &output, const std::vector<std::size_t> &labels) override;
            Tensor<T> backward() const override;

        private:
            static Tensor<T> softmax(const Tensor<T> &logits, const std::vector<T> &maxima);
            T weightOf(std::size_t label) const;

            std::vector<T> _classWeights;
            Tensor<T> _probabilities;
            std::vector<std::size_t> _labels;
    };

}
