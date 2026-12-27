#pragma once

#include "operator_lib/types.hpp"

namespace operator_lib {

// Normalize Float32 values along one axis. Negative axes count from the end.
// The 2D axes are rows and columns. The contiguous 4D axes are N, C, H, W.
// Shapes must match. Use disjoint storage or identical views for in-place use.
// Empty views require no storage. A NaN propagates through its slice only.
// Positive infinities share the mass equally. All -Inf gives a uniform slice.
[[nodiscard]] Status softmax(ConstTensorView input, TensorView output, int axis = -1) noexcept;
[[nodiscard]] Status softmax(ConstTensorView4D input, TensorView4D output, int axis = -1) noexcept;

}  // namespace operator_lib
