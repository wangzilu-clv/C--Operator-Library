#pragma once

#include "operator_lib/types.hpp"

namespace operator_lib {

// Elementwise addition of 2D Float32 views in host memory. On each axis,
// equal extents are preserved, and an extent of 1 expands to the other extent.
// Output must have the resulting shape. Empty results require no storage.
// For nonempty results, supply positive element strides and enough storage.
// Output elements must have distinct addresses disjoint from both inputs.
[[nodiscard]] Status add(ConstTensorView lhs, ConstTensorView rhs,
                         TensorView output) noexcept;

}  // namespace operator_lib
