/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Loss
*/

#pragma once

#include "nn/Tensor.hpp"

#include <cstddef>
#include <vector>

namespace mytorch {

    template <typename T>
    class Loss {
        public:
            virtual ~Loss() = default;

            virtual T forward(const Tensor<T> &output, const std::vector<std::size_t> &labels) = 0;
            virtual Tensor<T> backward() const = 0;
    };

}
