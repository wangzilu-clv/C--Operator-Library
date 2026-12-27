#pragma once

#include "common/tensor_offset.hpp"
#include "common/view_validation.hpp"

namespace operator_lib::detail {

inline bool empty(Shape shape) noexcept {
    return shape.rows == 0 || shape.cols == 0;
}

inline bool empty(Shape4D shape) noexcept {
    return shape.n == 0 || shape.c == 0 || shape.h == 0 || shape.w == 0;
}

// Call only for a validated, nonempty layout.
inline std::size_t span_bytes(ConstTensorView view) noexcept {
    const auto last = tensor_offset(view.stride, view.shape.rows - 1, view.shape.cols - 1);
    return (last + 1) * sizeof(float);
}

inline Status validate_unary(ConstTensorView input, TensorView output) noexcept {
    if (input.dtype != DType::Float32 || output.dtype != DType::Float32) {
        return Status::UnsupportedDataType;
    }
    if (input.shape.rows != output.shape.rows || input.shape.cols != output.shape.cols) {
        return Status::InvalidArgument;
    }
    if (empty(input.shape)) {
        return Status::Ok;
    }
    if (!valid_float32_layout(input) || !valid_float32_output(output)) {
        return Status::InvalidArgument;
    }
    const auto input_bytes = span_bytes(input);
    const auto output_bytes = span_bytes(output);
    const bool in_place = input.data == output.data && input.stride.row == output.stride.row &&
                          input.stride.col == output.stride.col;
    if (!valid_storage_span(input.data, input_bytes) || !valid_storage_span(output.data, output_bytes) ||
        (!in_place && buffers_overlap(input.data, input_bytes, output.data, output_bytes))) {
        return Status::InvalidArgument;
    }
    return Status::Ok;
}

inline Status validate_unary(ConstTensorView4D input, TensorView4D output) noexcept {
    if (input.dtype != DType::Float32 || output.dtype != DType::Float32) {
        return Status::UnsupportedDataType;
    }
    const auto [n, c, h, w] = input.shape;
    if (n != output.shape.n || c != output.shape.c || h != output.shape.h || w != output.shape.w) {
        return Status::InvalidArgument;
    }
    if (empty(input.shape)) {
        return Status::Ok;
    }
    const auto bytes = float32_buffer_bytes(input.shape);
    if (!valid_storage_span(input.data, bytes) || !valid_storage_span(output.data, bytes) ||
        (input.data != output.data && buffers_overlap(input.data, bytes, output.data, bytes))) {
        return Status::InvalidArgument;
    }
    return Status::Ok;
}

}  // namespace operator_lib::detail
