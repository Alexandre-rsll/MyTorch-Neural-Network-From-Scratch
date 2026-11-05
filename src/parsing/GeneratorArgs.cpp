/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** GeneratorArgs
*/

#include "parsing/GeneratorArgs.hpp"
#include "parsing/ParseError.hpp"
#include "parsing/StringUtils.hpp"

#include <filesystem>
#include <string_view>

namespace mytorch {

GeneratorArgs parseGeneratorArgs(int argc, const char *const *argv)
{
    const std::vector<std::string_view> args(argv + 1, argv + argc);
    GeneratorArgs result;

    if (args.empty())
        throw ParseError("missing arguments, see --help");
    for (const auto arg : args) {
        if (arg == "--help" || arg == "-h") {
            result.help = true;
            return result;
        }
    }
    if (args.size() % 2 != 0)
        throw ParseError("arguments go by pairs: config_file nb");

    for (std::size_t i = 0; i < args.size(); i += 2) {
        const std::string_view configFile = args[i];
        const std::string_view count = args[i + 1];
        const auto value = utils::parseInt(count);

        if (configFile.size() > 1 && configFile.starts_with('-'))
            throw ParseError("unknown option '" + std::string(configFile) + "'");
        if (!value || *value < 1)
            throw ParseError("invalid number of networks '" + std::string(count) + "' for '"
                + std::string(configFile) + "', expected a positive integer");
        result.jobs.push_back({std::string(configFile), static_cast<std::size_t>(*value)});
    }
    return result;
}

void printGeneratorUsage(std::ostream &out)
{
    out << "USAGE\n"
           "    ./my_torch_generator config_file_1 nb_1 [config_file_2 nb_2...]\n"
           "\n"
           "DESCRIPTION\n"
           "    config_file_i   Configuration file containing description of a neural network we\n"
           "                    want to generate.\n"
           "    nb_i            Number of neural networks to generate based on the configuration file.\n";
}

std::string generatedNetworkName(const std::string &configFile, std::size_t index)
{
    return std::filesystem::path(configFile).stem().string() + "_" + std::to_string(index) + ".nn";
}

} // namespace mytorch
