/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Init
*/

#include "nn/Init.hpp"

#include <cmath>

namespace mytorch {

    template <typename T>
    void initWeights(Tensor<T> &weights, WeightInit method, std::mt19937 &rng)
    {
        const double inputs = static_cast<double>(weights.rows());

        switch (method) {
            case WeightInit::He: {
                std::normal_distribution<double> distribution(0.0, std::sqrt(2.0 / inputs));
                for (std::size_t i = 0; i < weights.size(); ++i)
                    weights[i] = static_cast<T>(distribution(rng));
                break;
            }
        }
    }

template void initWeights<float>(Tensor<float> &, WeightInit, std::mt19937 &);
template void initWeights<double>(Tensor<double> &, WeightInit, std::mt19937 &);

}
