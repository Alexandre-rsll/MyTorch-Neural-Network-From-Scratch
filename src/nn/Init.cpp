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
        const double outputs = static_cast<double>(weights.cols());
        double deviation = 0.0;

        switch (method) {
            case WeightInit::He:
                deviation = std::sqrt(2.0 / inputs);
                break;
            case WeightInit::Xavier:
                deviation = std::sqrt(2.0 / (inputs + outputs));
                break;
            case WeightInit::LeCun:
                deviation = std::sqrt(1.0 / inputs);
                break;
        }
        std::normal_distribution<double> distribution(0.0, deviation);
        for (std::size_t i = 0; i < weights.size(); ++i)
            weights[i] = static_cast<T>(distribution(rng));
    }

template void initWeights<float>(Tensor<float> &, WeightInit, std::mt19937 &);
template void initWeights<double>(Tensor<double> &, WeightInit, std::mt19937 &);

}
