#pragma once

#include "operator_lib/types.hpp"

namespace operator_lib::detail {

// Element offset (not bytes) for a coordinate in a validated 2D view.
[[nodiscard]] constexpr std::size_t tensor_offset(Stride stride, std::size_t row,
                                                  std::size_t col) noexcept {
    return row * stride.row + col * stride.col;
}

}  // namespace operator_lib::detail
