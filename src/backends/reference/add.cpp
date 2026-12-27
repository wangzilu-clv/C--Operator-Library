#include "backends/reference/add.hpp"

#include "common/broadcast.hpp"
#include "common/tensor_offset.hpp"

namespace operator_lib::reference {

Status add(ConstTensorView lhs, ConstTensorView rhs, TensorView output) noexcept {
    const auto* a = static_cast<const float*>(lhs.data);
    const auto* b = static_cast<const float*>(rhs.data);
    auto* out = static_cast<float*>(output.data);
    const Stride a_stride = detail::broadcast_stride(lhs);
    const Stride b_stride = detail::broadcast_stride(rhs);

    for (std::size_t row = 0; row < output.shape.rows; ++row) {
        for (std::size_t col = 0; col < output.shape.cols; ++col) {
            out[detail::tensor_offset(output.stride, row, col)] =
                a[detail::tensor_offset(a_stride, row, col)] +
                b[detail::tensor_offset(b_stride, row, col)];
        }
    }
    return Status::Ok;
}

}  // namespace operator_lib::reference
