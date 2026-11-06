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

template <typename T>
std::size_t Tensor<T>::rows() const
{
    if (_shape.size() != 2)
        throw std::invalid_argument("rows: tensor of shape " + shapeToString(_shape) + " is not 2D");
    return _shape[0];
}

template <typename T>
std::size_t Tensor<T>::cols() const
{
    if (_shape.size() != 2)
        throw std::invalid_argument("cols: tensor of shape " + shapeToString(_shape) + " is not 2D");
    return _shape[1];
}

template <typename T>
Tensor<T> Tensor<T>::matmul(const Tensor &other) const
{
    if (cols() != other.rows())
        throw std::invalid_argument("matmul: shapes " + shapeToString(_shape) + " and "
            + shapeToString(other._shape) + " are not compatible");
    const std::size_t n = rows();
    const std::size_t m = cols();
    const std::size_t p = other.cols();
    Tensor result({n, p});
    const T *a = this->data();
    const T *b = other.data();
    T *r = result.data();

    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t k = 0; k < m; ++k) {
            const T value = a[i * m + k];
            for (std::size_t j = 0; j < p; ++j)
                r[i * p + j] += value * b[k * p + j];
        }
    return result;
}

template <typename T>
Tensor<T> Tensor<T>::transpose() const
{
    const std::size_t n = rows();
    const std::size_t m = cols();
    Tensor result({m, n});
    const T *a = this->data();
    T *r = result.data();

    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < m; ++j)
            r[j * n + i] = a[i * m + j];
    return result;
}

template <typename T>
Tensor<T> Tensor<T>::addRowVector(const Tensor &bias) const
{
    if (bias.rows() != 1 || bias.cols() != cols())
        throw std::invalid_argument("addRowVector: bias of shape " + shapeToString(bias._shape)
            + " does not fit tensor of shape " + shapeToString(_shape));
    const std::size_t n = rows();
    const std::size_t m = cols();
    Tensor result = *this;
    const T *b = bias.data();
    T *r = result.data();

    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < m; ++j)
            r[i * m + j] += b[j];
    return result;
}

template <typename T>
Tensor<T> Tensor<T>::sumRows() const
{
    const std::size_t n = rows();
    const std::size_t m = cols();
    Tensor result({1, m});
    const T *a = this->data();
    T *r = result.data();

    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < m; ++j)
            r[j] += a[i * m + j];
    return result;
}

template <typename T>
std::vector<std::size_t> Tensor<T>::argmaxRows() const
{
    const std::size_t n = rows();
    const std::size_t m = cols();
    std::vector<std::size_t> best(n, 0);
    const T *a = this->data();

    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 1; j < m; ++j)
            if (a[i * m + j] > a[i * m + best[i]])
                best[i] = j;
    return best;
}

template <typename T>
std::vector<T> Tensor<T>::maxRows() const
{
    const std::size_t n = rows();
    const std::size_t m = cols();
    std::vector<T> best(n);
    const T *a = this->data();

    for (std::size_t i = 0; i < n; ++i) {
        best[i] = a[i * m];
        for (std::size_t j = 1; j < m; ++j)
            if (a[i * m + j] > best[i])
                best[i] = a[i * m + j];
    }
    return best;
}

template <typename T>
void Tensor<T>::requireSameShape(const Tensor &other, const char *operation) const
{
    if (_shape != other._shape)
        throw std::invalid_argument(std::string(operation) + ": shapes " + shapeToString(_shape) + " and "
            + shapeToString(other._shape) + " differ");
}

template <typename T>
Tensor<T> Tensor<T>::operator+(const Tensor &other) const
{
    requireSameShape(other, "operator+");
    Tensor result = *this;

    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] += other[i];
    return result;
}

template <typename T>
Tensor<T> Tensor<T>::operator-(const Tensor &other) const
{
    requireSameShape(other, "operator-");
    Tensor result = *this;

    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] -= other[i];
    return result;
}

template <typename T>
Tensor<T> Tensor<T>::operator*(const Tensor &other) const
{
    requireSameShape(other, "operator*");
    Tensor result = *this;

    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] *= other[i];
    return result;
}

template <typename T>
Tensor<T> Tensor<T>::operator*(T scalar) const
{
    Tensor result = *this;

    for (std::size_t i = 0; i < result.size(); ++i)
        result[i] *= scalar;
    return result;
}

template <typename T>
Tensor<T> Tensor<T>::operator/(T scalar) const
{
    if (scalar == T(0))
        throw std::invalid_argument("operator/: division by zero");
    return *this * (T(1) / scalar);
}

template class Tensor<float>;
template class Tensor<double>;

}
