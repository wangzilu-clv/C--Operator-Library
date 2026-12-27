#pragma once

#include "operator_lib/types.hpp"

namespace operator_lib {

enum class ResizeMode : std::uint8_t {
    Nearest,   // Source coordinate floor(i * input_size / output_size).
    Bilinear,  // Half-pixel centers, clamped to the input edges.
};

// Resize each spatial plane of contiguous Float32 NCHW data independently.
// Output H and W specify the target size. N and C must match the input.
// All extents except N must be positive. Storage must be disjoint unless
// input and output are identical views, in which case this is a no-op.
[[nodiscard]] Status resize(ConstTensorView4D input, TensorView4D output,
                            ResizeMode mode) noexcept;

}  // namespace operator_lib
