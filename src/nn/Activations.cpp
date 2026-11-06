/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Activations
*/

#include "nn/Activations.hpp"

#include <cmath>

namespace mytorch {

template <typename T>
Tensor<T> ReLU<T>::forward(const Tensor<T> &input, bool training)
{
    if (training)
        _input = input;
    Tensor<T> output = input;

    for (std::size_t i = 0; i < output.size(); ++i)
        if (output[i] < T(0))
            output[i] = T(0);
    return output;
}

template <typename T>
Tensor<T> ReLU<T>::backward(const Tensor<T> &gradOutput)
{
    Tensor<T> derivative(_input.shape());

    for (std::size_t i = 0; i < derivative.size(); ++i)
        derivative[i] = _input[i] > T(0) ? T(1) : T(0);
    return gradOutput * derivative;
}

template <typename T>
Tensor<T> LeakyReLU<T>::forward(const Tensor<T> &input, bool training)
{
    if (training)
        _input = input;
    Tensor<T> output = input;

    for (std::size_t i = 0; i < output.size(); ++i)
        if (output[i] < T(0))
            output[i] *= _alpha;
    return output;
}

template <typename T>
Tensor<T> LeakyReLU<T>::backward(const Tensor<T> &gradOutput)
{
    Tensor<T> derivative(_input.shape());

    for (std::size_t i = 0; i < derivative.size(); ++i)
        derivative[i] = _input[i] > T(0) ? T(1) : _alpha;
    return gradOutput * derivative;
}

template <typename T>
Tensor<T> Tanh<T>::forward(const Tensor<T> &input, bool training)
{
    Tensor<T> output = input;

    for (std::size_t i = 0; i < output.size(); ++i)
        output[i] = std::tanh(output[i]);
    if (training)
        _output = output;
    return output;
}

template <typename T>
Tensor<T> Tanh<T>::backward(const Tensor<T> &gradOutput)
{
    Tensor<T> derivative(_output.shape());

    for (std::size_t i = 0; i < derivative.size(); ++i)
        derivative[i] = T(1) - _output[i] * _output[i];
    return gradOutput * derivative;
}

template <typename T>
Tensor<T> Sigmoid<T>::forward(const Tensor<T> &input, bool training)
{
    Tensor<T> output = input;

    for (std::size_t i = 0; i < output.size(); ++i) {
        if (output[i] >= T(0)) {
            output[i] = T(1) / (T(1) + std::exp(-output[i]));
        } else {
            const T e = std::exp(output[i]);
            output[i] = e / (T(1) + e);
        }
    }
    if (training)
        _output = output;
    return output;
}

template <typename T>
Tensor<T> Sigmoid<T>::backward(const Tensor<T> &gradOutput)
{
    Tensor<T> derivative(_output.shape());

    for (std::size_t i = 0; i < derivative.size(); ++i)
        derivative[i] = _output[i] * (T(1) - _output[i]);
    return gradOutput * derivative;
}

template class ReLU<float>;
template class ReLU<double>;
template class LeakyReLU<float>;
template class LeakyReLU<double>;
template class Tanh<float>;
template class Tanh<double>;
template class Sigmoid<float>;
template class Sigmoid<double>;

}
