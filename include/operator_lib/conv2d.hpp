#pragma once

#include "operator_lib/types.hpp"

namespace operator_lib {

// Each pair is {height, width}. Padding applies to both sides of each axis.
struct Conv2DParams {
    Shape kernel_size{1, 1};
    Shape padding{0, 0};
    Shape stride{1, 1};
    Shape dilation{1, 1};
    std::size_t groups = 1;
};

// Float32 cross-correlation without bias, using contiguous host buffers.
// Input [N, Cin, H, W], weights [Cout, Cin / groups, Kh, Kw], output [N, Cout, Oh, Ow].
// The group count must be positive and divide both Cin and Cout. Each block of
// Cout / groups filters sees only its corresponding block of Cin / groups inputs.
// For depthwise convolution, set groups = Cin and Cout = Cin * channel_multiplier.
// Each spatial output extent is floor((in + 2*pad - effective) / stride) + 1,
// where effective = dilation * (kernel_size - 1) + 1. Padding values are zero.
// Kernel size must match the weights. All dimensions except N, plus stride and
// dilation, must be positive. The effective kernel must fit the padded input.
// Supply enough storage and keep output disjoint from both inputs.
[[nodiscard]] Status conv2d(ConstTensorView4D input, ConstTensorView4D weights,
                            TensorView4D output, const Conv2DParams& params) noexcept;

}  // namespace operator_lib
