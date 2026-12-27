#include "operator_lib/pooling.hpp"

#include "backends/reference/pooling.hpp"
#include "common/view_validation.hpp"
#include "common/window.hpp"

namespace operator_lib {

Status pooling(ConstTensorView4D input, TensorView4D output,
               PoolMode mode, const PoolingParams& params) noexcept {
    if (input.dtype != DType::Float32 || output.dtype != DType::Float32) {
        return Status::UnsupportedDataType;
    }
    if (mode != PoolMode::Max && mode != PoolMode::Average) {
        return Status::InvalidArgument;
    }

    const auto [n, c, h, w] = input.shape;
    const auto kernel = params.kernel_size;
    const auto pad = params.padding;
    const auto stride = params.stride;
    // Strictly smaller padding guarantees at least one real element per window.
    if (c == 0 || output.shape.n != n || output.shape.c != c ||
        pad.rows >= kernel.rows || pad.cols >= kernel.cols ||
        !detail::matches_output_extent(h, kernel.rows, pad.rows, stride.rows, 1, output.shape.h) ||
        !detail::matches_output_extent(w, kernel.cols, pad.cols, stride.cols, 1, output.shape.w)) {
        return Status::InvalidArgument;
    }
    if (n == 0) {
        return Status::Ok;
    }
    const auto input_bytes = detail::float32_buffer_bytes(input.shape);
    const auto output_bytes = detail::float32_buffer_bytes(output.shape);
    if (!detail::valid_storage_span(input.data, input_bytes) ||
        !detail::valid_storage_span(output.data, output_bytes) ||
        detail::buffers_overlap(input.data, input_bytes, output.data, output_bytes)) {
        return Status::InvalidArgument;
    }
    return reference::pooling(input, output, mode, params);
}

}  // namespace operator_lib
