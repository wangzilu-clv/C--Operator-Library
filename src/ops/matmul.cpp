#include "operator_lib/matmul.hpp"

#include "backends/reference/matmul.hpp"
#include "common/view_validation.hpp"

namespace operator_lib {

Status matmul(ConstTensorView lhs, ConstTensorView rhs, TensorView output) noexcept {
    if (lhs.dtype != DType::Float32 || rhs.dtype != DType::Float32 ||
        output.dtype != DType::Float32) {
        return Status::UnsupportedDataType;
    }
    if (lhs.shape.cols != rhs.shape.rows || output.shape.rows != lhs.shape.rows ||
        output.shape.cols != rhs.shape.cols) {
        return Status::InvalidArgument;
    }
    if (output.shape.rows == 0 || output.shape.cols == 0) {
        return Status::Ok;
    }
    if (!detail::valid_float32_layout(lhs) || !detail::valid_float32_layout(rhs) ||
        !detail::valid_float32_output(output)) {
        return Status::InvalidArgument;
    }
    if (lhs.shape.cols != 0 && (output.data == lhs.data || output.data == rhs.data)) {
        return Status::InvalidArgument;
    }
    return reference::matmul(lhs, rhs, output);
}

}  // namespace operator_lib
