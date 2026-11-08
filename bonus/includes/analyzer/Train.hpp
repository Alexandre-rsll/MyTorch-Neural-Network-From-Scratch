/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Train
*/

#pragma once

#include "parsing/AnalyzerArgs.hpp"

namespace mytorch {

// --train : charge args.loadFile, entraine sur args.chessFile et sauvegarde dans args.saveFile
void train(const AnalyzerArgs &args);

} // namespace mytorch
