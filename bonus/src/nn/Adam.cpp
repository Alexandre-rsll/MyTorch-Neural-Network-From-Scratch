/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Adam
*/

#include "nn/Adam.hpp"
#include "nn/ThreadPool.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace mytorch {

template <typename T>
Adam<T>::Adam(T learningRate, T beta1, T beta2, T l2, T weightDecay, T epsilon)
    : _learningRate(learningRate), _beta1(beta1), _beta2(beta2), _l2(l2), _weightDecay(weightDecay),
      _epsilon(epsilon)
{
    setLearningRate(learningRate);
    if (!(beta1 >= T(0) && beta1 < T(1)))
        throw std::invalid_argument("Adam: beta1 must be in [0, 1), got " + std::to_string(beta1));
    if (!(beta2 >= T(0) && beta2 < T(1)))
        throw std::invalid_argument("Adam: beta2 must be in [0, 1), got " + std::to_string(beta2));
    if (!(l2 >= T(0)))
        throw std::invalid_argument("Adam: l2 must be non-negative, got " + std::to_string(l2));
    if (!(weightDecay >= T(0)))
        throw std::invalid_argument("Adam: weight decay must be non-negative, got " + std::to_string(weightDecay));
    if (!(epsilon > T(0)))
        throw std::invalid_argument("Adam: epsilon must be positive, got " + std::to_string(epsilon));
}

template <typename T>
void Adam<T>::setLearningRate(T learningRate)
{
    if (!(learningRate > T(0)))
        throw std::invalid_argument("Adam: learning rate must be positive, got " + std::to_string(learningRate));
    _learningRate = learningRate;
}

template <typename T>
void Adam<T>::step(const std::vector<Param<T>> &params)
{
    if (_firstMoment.size() != params.size()) {
        _firstMoment.clear();
        _secondMoment.clear();
        _steps = 0;
        for (const Param<T> &param : params) {
            _firstMoment.emplace_back(param.value->size(), T(0));
            _secondMoment.emplace_back(param.value->size(), T(0));
        }
    }
    ++_steps;
    const T learningRate = _learningRate;
    const T beta1 = _beta1;
    const T beta2 = _beta2;
    const T l2 = _l2;
    const T weightDecay = _weightDecay;
    const T epsilon = _epsilon;
    const T correction1 = T(1) / (T(1) - std::pow(beta1, static_cast<T>(_steps)));
    const T correction2 = T(1) / (T(1) - std::pow(beta2, static_cast<T>(_steps)));

    for (std::size_t p = 0; p < params.size(); ++p) {
        const std::size_t size = params[p].value->size();
        if (params[p].grad->size() != size || _firstMoment[p].size() != size)
            throw std::invalid_argument("Adam: parameter " + std::to_string(p) + " changed size");
        T *w = params[p].value->data();
        const T *g = params[p].grad->data();
        T *m = _firstMoment[p].data();
        T *v = _secondMoment[p].data();
        const std::size_t threads = size >= _minParallelSize ? ThreadPool::instance().size() : 1;

        ThreadPool::instance().run(threads, [=](std::size_t id, std::size_t count) {
            const std::size_t begin = size * id / count;
            const std::size_t end = size * (id + 1) / count;

            for (std::size_t i = begin; i < end; ++i) {
                const T gradient = g[i] + l2 * w[i];

                m[i] = beta1 * m[i] + (T(1) - beta1) * gradient;
                v[i] = beta2 * v[i] + (T(1) - beta2) * gradient * gradient;
                w[i] -= learningRate * (m[i] * correction1 / (std::sqrt(v[i] * correction2) + epsilon)
                    + weightDecay * w[i]);
            }
        });
    }
}

template class Adam<float>;
template class Adam<double>;

}
