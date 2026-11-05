/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Tensor
*/

#include "nn/Tensor.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace mytorch {

namespace {

std::size_t shapeSize(const std::vector<std::size_t> &shape)
{
    std::size_t size = 1;

    for (const std::size_t dim : shape)
        size *= dim;
    return size;
}

std::string shapeToString(const std::vector<std::size_t> &shape)
{
    std::string text = "{";

    for (std::size_t i = 0; i < shape.size(); ++i)
        text += (i ? ", " : "") + std::to_string(shape[i]);
    return text + "}";
}

}

template <typename T>
Tensor<T>::Tensor(std::vector<std::size_t> shape, T value)
    : _shape(std::move(shape)), _data(shapeSize(_shape), value)
{
}

template <typename T>
Tensor<T>::Tensor(std::vector<std::size_t> shape, std::vector<T> data)
    : _shape(std::move(shape)), _data(std::move(data))
{
    if (_data.size() != shapeSize(_shape))
        throw std::invalid_argument("tensor of shape " + shapeToString(_shape) + " needs "
            + std::to_string(shapeSize(_shape)) + " values, got " + std::to_string(_data.size()));
}

template class Tensor<float>;
template class Tensor<double>;

}
