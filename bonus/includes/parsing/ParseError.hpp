/*
** EPITECH PROJECT, 2026
** my_torch
** File description:
** ParseError
*/

#pragma once

#include <stdexcept>

namespace mytorch {

class ParseError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

} // namespace mytorch
