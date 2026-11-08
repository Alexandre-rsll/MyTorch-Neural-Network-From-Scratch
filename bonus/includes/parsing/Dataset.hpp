/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Dataset
*/

#pragma once

#include "parsing/Fen.hpp"
#include "parsing/Label.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace mytorch {

struct Sample {
    Fen fen;
    std::optional<Label> label;
};

Sample parseChessLine(std::string_view line, bool labelRequired);

std::vector<Sample> loadChessFile(const std::string &path, bool labelRequired);

} // namespace mytorch
