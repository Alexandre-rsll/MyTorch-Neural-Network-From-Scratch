/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Label
*/

#pragma once

#include <cstddef>
#include <optional>
#include <string_view>

namespace mytorch {


enum class Label {
    Nothing,
    CheckWhite,
    CheckBlack,
    CheckmateWhite,
    CheckmateBlack,
    Stalemate,
};

inline constexpr std::size_t NB_LABELS = 6;

std::optional<Label> parseLabel(std::string_view text);
std::string_view labelToString(Label label);
std::size_t labelIndex(Label label);
Label labelFromIndex(std::size_t index);
Label flipColors(Label label);

} // namespace mytorch
