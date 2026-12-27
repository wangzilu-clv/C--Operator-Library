#pragma once

#include "operator_lib/types.hpp"

namespace operator_lib::reference {

// The caller validates the views and flattens contiguous 4D tensors.
[[nodiscard]] Status relu(ConstTensorView input, TensorView output) noexcept;
[[nodiscard]] Status sigmoid(ConstTensorView input, TensorView output) noexcept;

}  // namespace operator_lib::reference
