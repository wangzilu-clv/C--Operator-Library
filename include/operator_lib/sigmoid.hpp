#pragma once

#include "operator_lib/types.hpp"

namespace operator_lib {

// Elementwise Float32 logistic sigmoid. -Inf maps to 0, +Inf to 1, NaNs propagate.
// Input and output must have the same shape and either use separate storage
// or be identical views for in-place evaluation. Empty views need no storage.
[[nodiscard]] Status sigmoid(ConstTensorView input, TensorView output) noexcept;
[[nodiscard]] Status sigmoid(ConstTensorView4D input, TensorView4D output) noexcept;

}  // namespace operator_lib
