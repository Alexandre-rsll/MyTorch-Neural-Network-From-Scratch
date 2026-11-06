/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Dense
*/

#include "nn/Dense.hpp"

namespace mytorch {

template <typename T>
Dense<T>::Dense(std::size_t inputs, std::size_t outputs)
    : _weights({inputs, outputs}), _bias({1, outputs}),
      _weightsGrad({inputs, outputs}), _biasGrad({1, outputs})
{
}

template <typename T>
Tensor<T> Dense<T>::forward(const Tensor<T> &input, bool training)
{
    if (training)
        _input = input;
    return input.matmul(_weights).addRowVector(_bias);
}

template <typename T>
Tensor<T> Dense<T>::backward(const Tensor<T> &gradOutput)
{
    _weightsGrad = _input.transpose().matmul(gradOutput);
    _biasGrad = gradOutput.sumRows();
    return gradOutput.matmul(_weights.transpose());
}

template <typename T>
std::vector<Param<T>> Dense<T>::params()
{
    return {{&_weights, &_weightsGrad}, {&_bias, &_biasGrad}};
}

template class Dense<float>;
template class Dense<double>;

}
