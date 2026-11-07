/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** SGD
*/

#include "nn/SGD.hpp"

#include <stdexcept>
#include <string>

namespace mytorch {

template <typename T>
SGD<T>::SGD(T learningRate, T l2)
    : _learningRate(learningRate), _l2(l2)
{
    if (!(learningRate > T(0)))
        throw std::invalid_argument("SGD: learning rate must be positive, got " + std::to_string(learningRate));
    if (!(l2 >= T(0)))
        throw std::invalid_argument("SGD: l2 must be non-negative, got " + std::to_string(l2));
}

template <typename T>
void SGD<T>::step(const std::vector<Param<T>> &params)
{
    for (const Param<T> &param : params) {
        if (param.value->size() != param.grad->size())
            throw std::invalid_argument("SGD: parameter of size " + std::to_string(param.value->size())
                + " has a gradient of size " + std::to_string(param.grad->size()));
        T *w = param.value->data();
        const T *g = param.grad->data();

        for (std::size_t i = 0; i < param.value->size(); ++i)
            w[i] -= _learningRate * (g[i] + _l2 * w[i]);
    }
}

template <typename T>
void SGD<T>::setLearningRate(T learningRate)
{
    if (!(learningRate > T(0)))
        throw std::invalid_argument("SGD: learning rate must be positive, got " + std::to_string(learningRate));
    _learningRate = learningRate;
}

template class SGD<float>;
template class SGD<double>;

}
