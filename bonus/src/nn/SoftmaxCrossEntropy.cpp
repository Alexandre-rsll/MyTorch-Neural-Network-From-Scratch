/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** SoftmaxCrossEntropy
*/

#include "nn/SoftmaxCrossEntropy.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace mytorch {

    template <typename T>
    SoftmaxCrossEntropy<T>::SoftmaxCrossEntropy(std::vector<T> classWeights)
        : _classWeights(std::move(classWeights))
    {
        for (const T weight : _classWeights)
            if (!(weight >= T(0)))
                throw std::invalid_argument("loss: class weights must be non-negative");
    }

    template <typename T>
    T SoftmaxCrossEntropy<T>::weightOf(std::size_t label) const
    {
        return _classWeights.empty() ? T(1) : _classWeights[label];
    }

    template <typename T>
    Tensor<T> SoftmaxCrossEntropy<T>::softmax(const Tensor<T> &logits, const std::vector<T> &maxima)
    {
        const std::size_t n = logits.rows();
        const std::size_t m = logits.cols();
        Tensor<T> result({n, m});

        for (std::size_t i = 0; i < n; ++i) {
            const T *z =  &logits.data()[i * m];
            T *p =  &result.data()[i * m];
            T sum = T(0);
            for (std::size_t j = 0; j < m; ++j) {
                p[j] = std::exp(z[j] - maxima[i]);
                sum += p[j];
            }
            for (std::size_t j = 0; j < m; ++j)
                p[j] /= sum;
        }
        return result;
    }

    template <typename T>
    T SoftmaxCrossEntropy<T>::forward(const Tensor<T> &output, const std::vector<std::size_t> &labels)
    {
        const std::size_t n = output.rows();
        const std::size_t m = output.cols();

        if (labels.size() != n)
            throw std::invalid_argument("loss: " + std::to_string(labels.size()) + " labels for a batch of "
                + std::to_string(n));
        if (!_classWeights.empty() && _classWeights.size() != m)
            throw std::invalid_argument("loss: " + std::to_string(_classWeights.size()) + " class weights for "
                + std::to_string(m) + " classes");
        for (const std::size_t label : labels)
            if (label >= m)
                throw std::invalid_argument("loss: label " + std::to_string(label) + " out of range for "
                    + std::to_string(m) + " classes");
        const std::vector<T> maxima = output.maxRows();
        _probabilities = softmax(output, maxima);
        _labels = labels;

        T total = T(0);
        for (std::size_t i = 0; i < n; ++i) {
            const T *z = &output.data()[i * m];
            T sum = T(0);
            for (std::size_t j = 0; j < m; ++j)
                sum += std::exp(z[j] - maxima[i]);
            total += weightOf(labels[i]) * (std::log(sum) - (z[labels[i]] - maxima[i]));
        }
        return total / static_cast<T>(n);
    }

    template <typename T>
    Tensor<T> SoftmaxCrossEntropy<T>::backward() const
    {
        const std::size_t n = _probabilities.rows();
        const std::size_t m = _probabilities.cols();
        Tensor<T> grad = _probabilities;

        for (std::size_t i = 0; i < n; ++i) {
            const T weight = weightOf(_labels[i]);

            grad[i * m + _labels[i]] -= T(1);
            for (std::size_t j = 0; j < m; ++j)
                grad[i * m + j] *= weight;
        }
        return grad / static_cast<T>(n);
    }

    template class SoftmaxCrossEntropy<float>;
    template class SoftmaxCrossEntropy<double>;

}
