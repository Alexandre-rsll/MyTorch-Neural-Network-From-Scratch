/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Tensor
*/

#pragma once

#include <cstddef>
#include <vector>

namespace mytorch {

    template <typename T>
    class Tensor {
        public:
            Tensor() = default;
            explicit Tensor(std::vector<std::size_t> shape, T value = T(0));
            Tensor(std::vector<std::size_t> shape, std::vector<T> data);

            const std::vector<std::size_t> &shape() const { return _shape; }
            std::size_t size() const { return _data.size(); }
            std::size_t rows() const;
            std::size_t cols() const;

            T *data() { return _data.data(); }
            const T *data() const { return _data.data(); }

            T &operator[](std::size_t i) { return _data[i]; }
            T operator[](std::size_t i) const { return _data[i]; }
            T &at(std::size_t row, std::size_t col) { return _data[row * cols() + col]; }
            T at(std::size_t row, std::size_t col) const { return _data[row * cols() + col]; }

            Tensor matmul(const Tensor &other) const;
            Tensor transposedMatmul(const Tensor &other) const;
            Tensor matmulTransposed(const Tensor &other) const;
            Tensor transpose() const;
            Tensor addRowVector(const Tensor &bias) const;
            Tensor sumRows() const;
            std::vector<std::size_t> argmaxRows() const;
            std::vector<T> maxRows() const;

            Tensor operator+(const Tensor &other) const;
            Tensor operator-(const Tensor &other) const;
            Tensor operator*(const Tensor &other) const;
            Tensor operator*(T scalar) const;
            Tensor operator/(T scalar) const;

        private:
            void requireSameShape(const Tensor &other, const char *operation) const;

            std::vector<std::size_t> _shape;
            std::vector<T> _data;
        };

}
