/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** AnalyzerArgs
*/

#pragma once

#include <ostream>
#include <string>

namespace mytorch {

enum class Mode {
    Train,
    Predict,
};

struct AnalyzerArgs {
    bool help = false;
    Mode mode = Mode::Predict;
    std::string loadFile;
    std::string chessFile;
    std::string saveFile;
};

AnalyzerArgs parseAnalyzerArgs(int argc, const char *const *argv);
void printAnalyzerUsage(std::ostream &out);

} // namespace mytorch
