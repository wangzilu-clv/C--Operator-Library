#pragma once

#include "operator_lib/types.hpp"

namespace operator_lib {

enum class PoolMode : std::uint8_t {
    Max,
    Average,
};

// Pairs are {height, width}. Padding is symmetric on each axis.
struct PoolingParams {
    Shape kernel_size{2, 2};
    Shape stride{2, 2};
    Shape padding{0, 0};
    bool count_include_pad = false;  // Average only. Include padded zeros in the divisor.
};

// Pool each channel independently in contiguous Float32 NCHW storage.
// N and C are unchanged. Each spatial extent is floor((in + 2*pad - kernel) / stride) + 1.
// Kernel and stride must be positive. Each pad must be smaller than its kernel
// extent, and the whole kernel must fit the padded input. Max ignores padding.
// NaNs propagate within a window. Input and output storage must be disjoint.
[[nodiscard]] Status pooling(ConstTensorView4D input, TensorView4D output,
                             PoolMode mode, const PoolingParams& params) noexcept;

}  // namespace operator_lib
