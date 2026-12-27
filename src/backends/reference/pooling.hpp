#pragma once

#include "operator_lib/pooling.hpp"

namespace operator_lib::reference {

// The caller validates the mode, views and window geometry before dispatch.
[[nodiscard]] Status pooling(ConstTensorView4D input, TensorView4D output,
                             PoolMode mode, const PoolingParams& params) noexcept;

}  // namespace operator_lib::reference
