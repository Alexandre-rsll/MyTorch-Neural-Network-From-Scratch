/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** Label
*/

#include "parsing/Label.hpp"

#include <array>
#include <stdexcept>

namespace mytorch {

namespace {

constexpr std::array<std::string_view, NB_LABELS> LABEL_NAMES = {
    "Nothing",
    "Check White",
    "Check Black",
    "Checkmate White",
    "Checkmate Black",
    "Stalemate",
};

} // namespace

std::optional<Label> parseLabel(std::string_view text)
{
    for (std::size_t i = 0; i < NB_LABELS; ++i) {
        if (LABEL_NAMES[i] == text)
            return static_cast<Label>(i);
    }
    return std::nullopt;
}

std::string_view labelToString(Label label)
{
    return LABEL_NAMES[labelIndex(label)];
}

std::size_t labelIndex(Label label)
{
    return static_cast<std::size_t>(label);
}

Label labelFromIndex(std::size_t index)
{
    if (index >= NB_LABELS)
        throw std::out_of_range("label index out of range");
    return static_cast<Label>(index);
}

Label flipColors(Label label)
{
    switch (label) {
        case Label::CheckWhite:
            return Label::CheckBlack;
        case Label::CheckBlack:
            return Label::CheckWhite;
        case Label::CheckmateWhite:
            return Label::CheckmateBlack;
        case Label::CheckmateBlack:
            return Label::CheckmateWhite;
        default:
            return label;
    }
}

} // namespace mytorch
