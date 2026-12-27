#include "backends/reference/matmul.hpp"

#include "common/tensor_offset.hpp"

namespace operator_lib::reference {

Status matmul(ConstTensorView lhs, ConstTensorView rhs, TensorView output) noexcept {
    const auto* a = static_cast<const float*>(lhs.data);
    const auto* b = static_cast<const float*>(rhs.data);
    auto* out = static_cast<float*>(output.data);

    for (std::size_t row = 0; row < output.shape.rows; ++row) {
        for (std::size_t col = 0; col < output.shape.cols; ++col) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < lhs.shape.cols; ++k) {
                sum += a[detail::tensor_offset(lhs.stride, row, k)] *
                       b[detail::tensor_offset(rhs.stride, k, col)];
            }
            out[detail::tensor_offset(output.stride, row, col)] = sum;
        }
    }
    return Status::Ok;
}

}  // namespace operator_lib::reference
