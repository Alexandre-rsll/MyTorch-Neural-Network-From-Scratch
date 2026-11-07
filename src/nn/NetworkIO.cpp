/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** NetworkIO
*/

#include "nn/NetworkIO.hpp"
#include "parsing/ParseError.hpp"

#include <cstdint>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace mytorch {

namespace {

constexpr const char *MAGIC = "MY_TORCH_NETWORK 1";
constexpr const char *WEIGHTS_MARKER = "WEIGHTS";

void writeSize(std::ostream &out, std::size_t value)
{
    const std::uint64_t size = value;

    out.write(reinterpret_cast<const char *>(&size), sizeof(size));
}

std::size_t readSize(std::istream &in, const std::string &path)
{
    std::uint64_t size = 0;

    if (!in.read(reinterpret_cast<char *>(&size), sizeof(size)))
        throw ParseError(path + ": truncated weights");
    return static_cast<std::size_t>(size);
}

std::string shapeToString(std::size_t rows, std::size_t cols)
{
    return "{" + std::to_string(rows) + ", " + std::to_string(cols) + "}";
}

// Lit l'en-tete jusqu'a WEIGHTS ; la ligne MAGIC devient une ligne vide
// pour que les numeros de ligne des erreurs de config correspondent au fichier
bool readHeaderLine(std::istream &in, std::string &line)
{
    if (!std::getline(in, line))
        return false;
    // en-tete edite a la main sous Windows
    if (!line.empty() && line.back() == '\r')
        line.pop_back();
    return true;
}

NetworkConfig readHeader(std::istream &in, const std::string &path)
{
    std::string line;
    std::string header = "\n";

    if (!readHeaderLine(in, line) || line != MAGIC)
        throw ParseError(path + ": not a my_torch network file (expected '" + std::string(MAGIC) + "' header)");
    while (readHeaderLine(in, line)) {
        if (line == WEIGHTS_MARKER) {
            std::istringstream config(header);
            return parseConfig(config, path);
        }
        header += line + "\n";
    }
    throw ParseError(path + ": missing '" + std::string(WEIGHTS_MARKER) + "' section");
}

} // namespace

template <typename T>
void saveNetwork(const std::string &path, const NetworkConfig &config, Network<T> &network)
{
    std::ofstream file(path, std::ios::binary | std::ios::trunc);

    if (!file)
        throw std::runtime_error("cannot write '" + path + "'");
    file << MAGIC << "\n";
    writeConfig(file, config);
    file << WEIGHTS_MARKER << "\n";
    for (const Param<T> &param : network.params()) {
        const Tensor<T> &value = *param.value;
        std::vector<double> buffer(value.size());

        for (std::size_t i = 0; i < value.size(); ++i)
            buffer[i] = static_cast<double>(value[i]);
        writeSize(file, value.rows());
        writeSize(file, value.cols());
        file.write(reinterpret_cast<const char *>(buffer.data()),
            static_cast<std::streamsize>(buffer.size() * sizeof(double)));
    }
    if (!file)
        throw std::runtime_error("error while writing '" + path + "'");
}

template <typename T>
SavedNetwork<T> loadNetwork(const std::string &path)
{
    std::ifstream file(path, std::ios::binary);

    if (!file)
        throw ParseError("cannot open '" + path + "'");
    const NetworkConfig config = readHeader(file, path);
    // les poids aleatoires du constructeur sont ecrases juste apres
    std::mt19937 rng(0);
    SavedNetwork<T> saved{config, Network<T>(config, rng)};

    for (const Param<T> &param : saved.network.params()) {
        Tensor<T> &value = *param.value;
        const std::size_t rows = readSize(file, path);
        const std::size_t cols = readSize(file, path);

        if (rows != value.rows() || cols != value.cols())
            throw ParseError(path + ": weights of shape " + shapeToString(rows, cols)
                + " do not match the layers of the config, expected " + shapeToString(value.rows(), value.cols()));
        std::vector<double> buffer(value.size());
        if (!file.read(reinterpret_cast<char *>(buffer.data()),
                static_cast<std::streamsize>(buffer.size() * sizeof(double))))
            throw ParseError(path + ": truncated weights");
        for (std::size_t i = 0; i < value.size(); ++i)
            value[i] = static_cast<T>(buffer[i]);
    }
    if (file.peek() != std::char_traits<char>::eof())
        throw ParseError(path + ": unexpected data after the weights");
    return saved;
}

template void saveNetwork<float>(const std::string &, const NetworkConfig &, Network<float> &);
template void saveNetwork<double>(const std::string &, const NetworkConfig &, Network<double> &);
template SavedNetwork<float> loadNetwork<float>(const std::string &);
template SavedNetwork<double> loadNetwork<double>(const std::string &);

}
