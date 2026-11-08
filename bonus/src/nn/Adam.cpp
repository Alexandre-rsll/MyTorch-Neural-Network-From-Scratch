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
Adam<T>::Adam(T learningRate, T beta1, T beta2, T l2, T epsilon)
    : _learningRate(learningRate), _beta1(beta1), _beta2(beta2), _l2(l2), _epsilon(epsilon)
{
    setLearningRate(learningRate);
    if (!(beta1 >= T(0) && beta1 < T(1)))
        throw std::invalid_argument("Adam: beta1 must be in [0, 1), got " + std::to_string(beta1));
    if (!(beta2 >= T(0) && beta2 < T(1)))
        throw std::invalid_argument("Adam: beta2 must be in [0, 1), got " + std::to_string(beta2));
    if (!(l2 >= T(0)))
        throw std::invalid_argument("Adam: l2 must be non-negative, got " + std::to_string(l2));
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
    const T correction1 = T(1) - std::pow(_beta1, static_cast<T>(_steps));
    const T correction2 = T(1) - std::pow(_beta2, static_cast<T>(_steps));

    for (std::size_t p = 0; p < params.size(); ++p) {
        if (params[p].value->size() != params[p].grad->size() || _firstMoment[p].size() != params[p].value->size())
            throw std::invalid_argument("Adam: parameter " + std::to_string(p) + " changed size");
        T *w = params[p].value->data();
        const T *g = params[p].grad->data();
        T *m = _firstMoment[p].data();
        T *v = _secondMoment[p].data();
        const std::size_t size = _firstMoment[p].size();
        const std::size_t threads = size >= _minParallelSize ? ThreadPool::instance().size() : 1;

        ThreadPool::instance().run(threads, [&](std::size_t id, std::size_t count) {
            const std::size_t begin = size * id / count;
            const std::size_t end = size * (id + 1) / count;

            for (std::size_t i = begin; i < end; ++i) {
                const T gradient = g[i] + _l2 * w[i];

                m[i] = _beta1 * m[i] + (T(1) - _beta1) * gradient;
                v[i] = _beta2 * v[i] + (T(1) - _beta2) * gradient * gradient;
                w[i] -= _learningRate * (m[i] / correction1) / (std::sqrt(v[i] / correction2) + _epsilon);
            }
        });
    }
}

template class Adam<float>;
template class Adam<double>;

}
