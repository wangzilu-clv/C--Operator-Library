#include "operator_lib/resize.hpp"

#include "backends/reference/resize.hpp"
#include "common/view_validation.hpp"

namespace operator_lib {

Status resize(ConstTensorView4D input, TensorView4D output, ResizeMode mode) noexcept {
    if (input.dtype != DType::Float32 || output.dtype != DType::Float32) {
        return Status::UnsupportedDataType;
    }
    if (mode != ResizeMode::Nearest && mode != ResizeMode::Bilinear) {
        return Status::InvalidArgument;
    }
    const auto [n, c, h, w] = input.shape;
    if (output.shape.n != n || output.shape.c != c || c == 0 || h == 0 || w == 0 ||
        output.shape.h == 0 || output.shape.w == 0) {
        return Status::InvalidArgument;
    }
    if (n == 0) {
        return Status::Ok;
    }
    const auto input_bytes = detail::float32_buffer_bytes(input.shape);
    const auto output_bytes = detail::float32_buffer_bytes(output.shape);
    if (!detail::valid_storage_span(input.data, input_bytes) ||
        !detail::valid_storage_span(output.data, output_bytes)) {
        return Status::InvalidArgument;
    }
    if (input.data == output.data && h == output.shape.h && w == output.shape.w) {
        return Status::Ok;
    }
    if (detail::buffers_overlap(input.data, input_bytes, output.data, output_bytes)) {
        return Status::InvalidArgument;
    }
    return reference::resize(input, output, mode);
}

}  // namespace operator_lib
