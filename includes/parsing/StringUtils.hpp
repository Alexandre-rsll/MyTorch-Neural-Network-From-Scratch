/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** StringUtils
*/

#pragma once

#include <optional>
#include <string_view>
#include <vector>

namespace mytorch::utils {

std::string_view trim(std::string_view text);

std::vector<std::string_view> split(std::string_view text, char delimiter);

std::vector<std::string_view> splitWhitespace(std::string_view text);

std::optional<long long> parseInt(std::string_view text);
std::optional<double> parseDouble(std::string_view text);

} // namespace mytorch::utils
