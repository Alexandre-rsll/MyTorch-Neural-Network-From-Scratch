/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Dense
*/

#include "nn/Dense.hpp"
#include "nn/ThreadPool.hpp"

#include <algorithm>

namespace mytorch {

namespace {

constexpr std::size_t MIN_PARALLEL_WORK = 64 * 128 * 6;
constexpr std::size_t COLUMN_ALIGN = 8;

/*
** Repartit les colonnes de sortie entre les threads du pool, par blocs multiples de COLUMN_ALIGN
** pour garder les instructions SIMD pleines. Chaque thread n'ecrit que ses colonnes : le resultat
** ne depend pas du nombre de threads.
*/
template <typename Task>
void forEachColumnBlock(std::size_t columns, std::size_t work, const Task &task)
{
    ThreadPool &pool = ThreadPool::instance();
    const std::size_t maxThreads = std::max<std::size_t>(1, columns / COLUMN_ALIGN);
    const std::size_t threads = work <= MIN_PARALLEL_WORK ? 1 : std::min(pool.size(), maxThreads);

    pool.run(threads, [&](std::size_t id, std::size_t count) {
        const std::size_t begin = (columns * id / count) / COLUMN_ALIGN * COLUMN_ALIGN;
        const std::size_t end = id + 1 == count ? columns : (columns * (id + 1) / count) / COLUMN_ALIGN * COLUMN_ALIGN;

        if (end > begin)
            task(begin, end);
    });
}

}

template <typename T>
Dense<T>::Dense(std::size_t inputs, std::size_t outputs, bool inputLayer)
    : _inputLayer(inputLayer), _weights({inputs, outputs}), _bias({1, outputs}),
      _weightsGrad({inputs, outputs}), _biasGrad({1, outputs})
{
}

template <typename T>
bool Dense<T>::collectNonZeros(const Tensor<T> &input)
{
    const std::size_t rows = input.rows();
    const std::size_t cols = input.cols();
    const std::size_t limit = input.size() / 4;
    const T *data = input.data();

    _rowStarts.assign(1, 0);
    _columns.clear();
    _values.clear();
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            if (data[row * cols + col] == T(0))
                continue;
            if (_columns.size() == limit)
                return false;
            _columns.push_back(col);
            _values.push_back(data[row * cols + col]);
        }
        _rowStarts.push_back(_columns.size());
    }
    return true;
}

template <typename T>
Tensor<T> Dense<T>::sparseForward() const
{
    const std::size_t outputs = _weights.cols();
    const std::size_t rows = _rowStarts.size() - 1;
    Tensor<T> output({rows, outputs});

    forEachColumnBlock(outputs, _values.size() * outputs, [&](std::size_t begin, std::size_t end) {
        for (std::size_t row = 0; row < rows; ++row) {
            T *out = output.data() + row * outputs;

            std::copy(_bias.data() + begin, _bias.data() + end, out + begin);
            for (std::size_t k = _rowStarts[row]; k < _rowStarts[row + 1]; ++k) {
                const T value = _values[k];
                const T *weights = _weights.data() + _columns[k] * outputs;

                for (std::size_t j = begin; j < end; ++j)
                    out[j] += value * weights[j];
            }
        }
    });
    return output;
}

template <typename T>
void Dense<T>::sparseWeightsGrad(const Tensor<T> &gradOutput)
{
    const std::size_t outputs = _weights.cols();
    const std::size_t rows = _rowStarts.size() - 1;

    std::fill(_weightsGrad.data(), _weightsGrad.data() + _weightsGrad.size(), T(0));
    forEachColumnBlock(outputs, _values.size() * outputs, [&](std::size_t begin, std::size_t end) {
        for (std::size_t row = 0; row < rows; ++row) {
            const T *grad = gradOutput.data() + row * outputs;

            for (std::size_t k = _rowStarts[row]; k < _rowStarts[row + 1]; ++k) {
                const T value = _values[k];
                T *weightsGrad = _weightsGrad.data() + _columns[k] * outputs;

                for (std::size_t j = begin; j < end; ++j)
                    weightsGrad[j] += value * grad[j];
            }
        }
    });
}

template <typename T>
Tensor<T> Dense<T>::forward(const Tensor<T> &input, bool training)
{
    _sparse = _inputLayer && input.cols() == _weights.rows() && collectNonZeros(input);
    if (_sparse)
        return sparseForward();
    if (training)
        _input = input;
    return input.matmul(_weights).addRowVector(_bias);
}

template <typename T>
Tensor<T> Dense<T>::backward(const Tensor<T> &gradOutput)
{
    if (_sparse)
        sparseWeightsGrad(gradOutput);
    else
        _weightsGrad = _input.transposedMatmul(gradOutput);
    _biasGrad = gradOutput.sumRows();
    if (_inputLayer)
        return Tensor<T>();
    return gradOutput.matmulTransposed(_weights);
}

template <typename T>
std::vector<Param<T>> Dense<T>::params()
{
    return {{&_weights, &_weightsGrad}, {&_bias, &_biasGrad}};
}

template class Dense<float>;
template class Dense<double>;

}
