#include "operator_lib/conv2d.hpp"

#include "backends/reference/conv2d.hpp"
#include "common/view_validation.hpp"
#include "common/window.hpp"

namespace operator_lib {

Status conv2d(ConstTensorView4D input, ConstTensorView4D weights,
              TensorView4D output, const Conv2DParams& params) noexcept {
    if (input.dtype != DType::Float32 || weights.dtype != DType::Float32 ||
        output.dtype != DType::Float32) {
        return Status::UnsupportedDataType;
    }

    const auto [n, cin, h, w] = input.shape;
    const auto [cout, weight_channels, kh, kw] = weights.shape;
    const auto [kernel, padding, stride, dilation, groups] = params;
    if (cin == 0 || cout == 0 || groups == 0 ||
        cin % groups != 0 || cout % groups != 0 || weight_channels != cin / groups ||
        output.shape.n != n || output.shape.c != cout ||
        kernel.rows != kh || kernel.cols != kw ||
        !detail::matches_output_extent(h, kh, padding.rows, stride.rows, dilation.rows, output.shape.h) ||
        !detail::matches_output_extent(w, kw, padding.cols, stride.cols, dilation.cols, output.shape.w)) {
        return Status::InvalidArgument;
    }
    if (n == 0) {
        return Status::Ok;
    }

    const auto input_bytes = detail::float32_buffer_bytes(input.shape);
    const auto weight_bytes = detail::float32_buffer_bytes(weights.shape);
    const auto output_bytes = detail::float32_buffer_bytes(output.shape);
    if (!input.data || !weights.data || !output.data ||
        !input_bytes || !weight_bytes || !output_bytes ||
        detail::buffers_overlap(output.data, output_bytes, input.data, input_bytes) ||
        detail::buffers_overlap(output.data, output_bytes, weights.data, weight_bytes)) {
        return Status::InvalidArgument;
    }
    return reference::conv2d(input, weights, output, params);
}

}  // namespace operator_lib
