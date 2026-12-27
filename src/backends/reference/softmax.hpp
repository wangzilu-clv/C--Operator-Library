#pragma once

#include "operator_lib/types.hpp"

namespace operator_lib::reference {

// The caller supplies validated, nonempty views and a nonnegative axis.
[[nodiscard]] Status softmax(ConstTensorView input, TensorView output, int axis) noexcept;
[[nodiscard]] Status softmax(ConstTensorView4D input, TensorView4D output, int axis) noexcept;

}  // namespace operator_lib::reference
