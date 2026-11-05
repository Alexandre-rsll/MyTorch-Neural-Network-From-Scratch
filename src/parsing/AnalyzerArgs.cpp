/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** AnalyzerArgs
*/

#include "parsing/AnalyzerArgs.hpp"
#include "parsing/ParseError.hpp"

#include <optional>
#include <string_view>
#include <vector>

namespace mytorch {

AnalyzerArgs parseAnalyzerArgs(int argc, const char *const *argv)
{
    const std::vector<std::string_view> args(argv + 1, argv + argc);
    AnalyzerArgs result;
    std::optional<Mode> mode;
    std::optional<std::string> saveFile;
    std::vector<std::string> positionals;

    if (args.empty())
        throw ParseError("missing arguments, see --help");
    for (const auto arg : args) {
        if (arg == "--help" || arg == "-h") {
            result.help = true;
            return result;
        }
    }
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string_view arg = args[i];

        if (arg == "--train" || arg == "--predict") {
            if (mode)
                throw ParseError("--train and --predict can only be given once, and not together");
            mode = arg == "--train" ? Mode::Train : Mode::Predict;
        } else if (arg == "--save") {
            if (saveFile)
                throw ParseError("--save given twice");
            if (i + 1 >= args.size() || args[i + 1].starts_with("--"))
                throw ParseError("--save needs a SAVEFILE");
            saveFile = std::string(args[++i]);
        } else if (arg.size() > 1 && arg.starts_with('-')) {
            throw ParseError("unknown option '" + std::string(arg) + "'");
        } else {
            positionals.emplace_back(arg);
        }
    }

    if (!mode)
        throw ParseError("missing mode: --train or --predict");
    if (saveFile && *mode != Mode::Train)
        throw ParseError("--save only works in train mode");
    if (positionals.size() != 2)
        throw ParseError("expected LOADFILE and CHESSFILE, got " + std::to_string(positionals.size()) + " file(s)");

    result.mode = *mode;
    result.loadFile = positionals[0];
    result.chessFile = positionals[1];
    result.saveFile = saveFile.value_or(result.loadFile);
    return result;
}

void printAnalyzerUsage(std::ostream &out)
{
    out << "USAGE\n"
           "    ./my_torch_analyzer [--predict | --train [--save SAVEFILE]] LOADFILE CHESSFILE\n"
           "\n"
           "DESCRIPTION\n"
           "    --train     Launch the neural network in training mode. Each chessboard in CHESSFILE\n"
           "                must contain inputs to send to the neural network in FEN notation and\n"
           "                the expected output separated by space. If specified, the newly trained\n"
           "                neural network will be saved in SAVEFILE. Otherwise, it will be saved in\n"
           "                the original LOADFILE.\n"
           "    --predict   Launch the neural network in prediction mode. Each chessboard in CHESSFILE\n"
           "                must contain inputs to send to the neural network in FEN notation, and\n"
           "                optionally an expected output.\n"
           "    --save      Save neural network into SAVEFILE. Only works in train mode.\n"
           "\n"
           "    LOADFILE    File containing an artificial neural network\n"
           "    CHESSFILE   File containing chessboards\n";
}

} // namespace mytorch
