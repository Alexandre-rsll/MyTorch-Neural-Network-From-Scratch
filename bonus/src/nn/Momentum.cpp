/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Momentum
*/

#include "nn/Momentum.hpp"

#include <stdexcept>
#include <string>

namespace mytorch {

template <typename T>
Momentum<T>::Momentum(T learningRate, T momentum, T l2)
    : _learningRate(learningRate), _momentum(momentum), _l2(l2)
{
    setLearningRate(learningRate);
    if (!(momentum >= T(0) && momentum < T(1)))
        throw std::invalid_argument("Momentum: momentum must be in [0, 1), got " + std::to_string(momentum));
    if (!(l2 >= T(0)))
        throw std::invalid_argument("Momentum: l2 must be non-negative, got " + std::to_string(l2));
}

template <typename T>
void Momentum<T>::setLearningRate(T learningRate)
{
    if (!(learningRate > T(0)))
        throw std::invalid_argument("Momentum: learning rate must be positive, got " + std::to_string(learningRate));
    _learningRate = learningRate;
}

template <typename T>
void Momentum<T>::step(const std::vector<Param<T>> &params)
{
    if (_velocity.size() != params.size()) {
        _velocity.clear();
        for (const Param<T> &param : params)
            _velocity.emplace_back(param.value->size(), T(0));
    }
    for (std::size_t p = 0; p < params.size(); ++p) {
        if (params[p].value->size() != params[p].grad->size() || _velocity[p].size() != params[p].value->size())
            throw std::invalid_argument("Momentum: parameter " + std::to_string(p) + " changed size");
        T *w = params[p].value->data();
        const T *g = params[p].grad->data();
        T *v = _velocity[p].data();

        for (std::size_t i = 0; i < _velocity[p].size(); ++i) {
            v[i] = _momentum * v[i] + g[i] + _l2 * w[i];
            w[i] -= _learningRate * v[i];
        }
    }
}

template class Momentum<float>;
template class Momentum<double>;

}
