#pragma once

#include "operator_lib/conv2d.hpp"

namespace operator_lib::reference {

// The caller validates the views and convolution parameters before dispatch.
[[nodiscard]] Status conv2d(ConstTensorView4D input, ConstTensorView4D weights,
                            TensorView4D output, const Conv2DParams& params) noexcept;

}  // namespace operator_lib::reference
