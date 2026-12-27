#pragma once

#include "operator_lib/types.hpp"

namespace operator_lib::reference {

// The caller validates the Float32 views and matrix dimensions before dispatch.
[[nodiscard]] Status matmul(ConstTensorView lhs, ConstTensorView rhs,
                            TensorView output) noexcept;

}  // namespace operator_lib::reference
