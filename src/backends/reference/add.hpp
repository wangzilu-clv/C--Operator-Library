#pragma once

#include "operator_lib/types.hpp"

namespace operator_lib::reference {

// The caller validates the Float32 views and broadcast shape before dispatch.
[[nodiscard]] Status add(ConstTensorView lhs, ConstTensorView rhs,
                         TensorView output) noexcept;

}  // namespace operator_lib::reference
