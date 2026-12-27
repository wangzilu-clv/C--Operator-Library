#pragma once

#include "operator_lib/types.hpp"

namespace operator_lib {

// Computes output = lhs * rhs for 2D Float32 views in host memory.
// Required shapes are (M, K), (K, N), and (M, N), respectively.
// If M or N is zero, no storage is accessed. If K is zero, output is filled
// with zeros without reading either input.
// Supply positive element strides and sufficient storage for accessed views.
// Output elements must have distinct addresses in storage disjoint from the
// inputs. On error, output is left unchanged.
[[nodiscard]] Status matmul(ConstTensorView lhs, ConstTensorView rhs,
                            TensorView output) noexcept;

}  // namespace operator_lib
