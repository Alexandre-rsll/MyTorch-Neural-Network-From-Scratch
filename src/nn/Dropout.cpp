/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Dropout
*/

#include "nn/Dropout.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace mytorch {

    template <typename T>
    Dropout<T>::Dropout(T rate, unsigned seed) : _rate(rate), _rng(seed)
    {
        if (!(rate >= T(0) && rate < T(1)))
            throw std::invalid_argument("Dropout: rate must be in [0, 1), got " + std::to_string(rate));
    }

    template <typename T>
    Tensor<T> Dropout<T>::forward(const Tensor<T> &input, bool training)
    {
        if (!training || _rate == T(0)) {
            _mask = Tensor<T>();
            return input;
        }
        const T keep = T(1) - _rate;
        const auto threshold = static_cast<std::uint64_t>(static_cast<double>(keep) * 4294967296.0);

        _mask = Tensor<T>(input.shape());
        for (std::size_t i = 0; i < _mask.size(); ++i)
            _mask[i] = _rng() < threshold ? T(1) / keep : T(0);
        return input * _mask;
    }

    template <typename T>
    Tensor<T> Dropout<T>::backward(const Tensor<T> &gradOutput)
    {
        if (_mask.size() == 0)
            return gradOutput;
        return gradOutput * _mask;
    }

template class Dropout<float>;
template class Dropout<double>;

}
