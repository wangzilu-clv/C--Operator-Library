#pragma once

#include "operator_lib/resize.hpp"

namespace operator_lib::reference {

// The caller validates the mode and nonempty NCHW views before dispatch.
[[nodiscard]] Status resize(ConstTensorView4D input, TensorView4D output,
                            ResizeMode mode) noexcept;

}  // namespace operator_lib::reference
