#pragma once

#include "operator_lib/types.hpp"

namespace operator_lib::detail {

// A singleton expands to the other extent, including zero.
[[nodiscard]] constexpr bool matches_broadcast_axis(std::size_t lhs, std::size_t rhs,
                                                    std::size_t out) noexcept {
    return (lhs == rhs || lhs == 1 || rhs == 1) && out == (lhs == 1 ? rhs : lhs);
}

[[nodiscard]] constexpr bool matches_broadcast_shape(Shape lhs, Shape rhs, Shape out) noexcept {
    return matches_broadcast_axis(lhs.rows, rhs.rows, out.rows) &&
           matches_broadcast_axis(lhs.cols, rhs.cols, out.cols);
}

// Use after shape validation. A singleton input axis always reads index zero.
[[nodiscard]] constexpr Stride broadcast_stride(ConstTensorView input) noexcept {
    return {input.shape.rows == 1 ? 0 : input.stride.row,
            input.shape.cols == 1 ? 0 : input.stride.col};
}

}  // namespace operator_lib::detail
