/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Tensor
*/

#include "nn/Tensor.hpp"

#include "nn/ThreadPool.hpp"

#include <Eigen/Core>

#include <algorithm>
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

template <typename T>
using MatrixMap = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;

template <typename T>
using ConstMatrixMap = Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;

template <typename T>
MatrixMap<T> asMatrix(Tensor<T> &t)
{
    return MatrixMap<T>(t.data(), static_cast<Eigen::Index>(t.rows()), static_cast<Eigen::Index>(t.cols()));
}

template <typename T>
ConstMatrixMap<T> asMatrix(const Tensor<T> &t)
{
    return ConstMatrixMap<T>(t.data(), static_cast<Eigen::Index>(t.rows()), static_cast<Eigen::Index>(t.cols()));
}

}

template <typename T>
template <typename Result, typename Lhs, typename Rhs>
void Tensor<T>::parallelProduct(Result result, const Lhs &lhs, const Rhs &rhs)
{
    ThreadPool &pool = ThreadPool::instance();
    const Eigen::Index cols = result.cols();
    const Eigen::Index work = result.rows() * cols * lhs.cols();
    const Eigen::Index maxThreads = std::max<Eigen::Index>(1, cols / _columnAlign);
    const std::size_t threads = work <= _minParallelWork ? 1
        : static_cast<std::size_t>(std::min<Eigen::Index>(static_cast<Eigen::Index>(pool.size()), maxThreads));

    pool.run(threads, [&](std::size_t thread, std::size_t count) {
        const auto id = static_cast<Eigen::Index>(thread);
        const auto total = static_cast<Eigen::Index>(count);
        const Eigen::Index begin = (cols * id / total) / _columnAlign * _columnAlign;
        const Eigen::Index end = id + 1 == total ? cols : (cols * (id + 1) / total) / _columnAlign * _columnAlign;

        if (end > begin)
            result.middleCols(begin, end - begin).noalias() = lhs * rhs.middleCols(begin, end - begin);
    });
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
    Tensor result({rows(), other.cols()});

    parallelProduct(asMatrix(result), asMatrix(*this), asMatrix(other));
    return result;
}

template <typename T>
Tensor<T> Tensor<T>::transposedMatmul(const Tensor &other) const
{
    if (rows() != other.rows())
        throw std::invalid_argument("transposedMatmul: shapes " + shapeToString(_shape) + " and "
            + shapeToString(other._shape) + " are not compatible");
    Tensor result({cols(), other.cols()});

    parallelProduct(asMatrix(result), asMatrix(*this).transpose(), asMatrix(other));
    return result;
}

template <typename T>
Tensor<T> Tensor<T>::matmulTransposed(const Tensor &other) const
{
    if (cols() != other.cols())
        throw std::invalid_argument("matmulTransposed: shapes " + shapeToString(_shape) + " and "
            + shapeToString(other._shape) + " are not compatible");
    Tensor result({rows(), other.rows()});

    parallelProduct(asMatrix(result), asMatrix(*this), asMatrix(other).transpose());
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
