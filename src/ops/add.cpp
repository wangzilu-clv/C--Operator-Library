#include "operator_lib/add.hpp"

#include "backends/reference/add.hpp"
#include "common/broadcast.hpp"
#include "common/view_validation.hpp"

namespace operator_lib {

Status add(ConstTensorView lhs, ConstTensorView rhs, TensorView output) noexcept {
    if (lhs.dtype != DType::Float32 || rhs.dtype != DType::Float32 ||
        output.dtype != DType::Float32) {
        return Status::UnsupportedDataType;
    }
    if (!detail::matches_broadcast_shape(lhs.shape, rhs.shape, output.shape)) {
        return Status::InvalidArgument;
    }
    if (output.shape.rows == 0 || output.shape.cols == 0) {
        return Status::Ok;
    }
    if (!detail::valid_float32_layout(lhs) || !detail::valid_float32_layout(rhs) ||
        !detail::valid_float32_output(output)) {
        return Status::InvalidArgument;
    }
    return reference::add(lhs, rhs, output);
}

}  // namespace operator_lib
