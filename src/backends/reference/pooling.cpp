#include "backends/reference/pooling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace operator_lib::reference {
namespace {

struct Range {
    std::size_t begin;
    std::size_t end;
};

// Clip the window to real input coordinates. Validation ensures kernel > pad.
Range clip(std::size_t start, std::size_t kernel, std::size_t pad, std::size_t extent) noexcept {
    return {start > pad ? start - pad : 0, std::min(start + kernel - pad, extent)};
}

float pool_window(const float* plane, std::size_t width, Range rows, Range cols,
                  PoolMode mode, const PoolingParams& params) noexcept {
    float maximum = -std::numeric_limits<float>::infinity();
    double sum = 0.0;
    for (std::size_t row = rows.begin; row < rows.end; ++row) {
        for (std::size_t col = cols.begin; col < cols.end; ++col) {
            const float value = plane[row * width + col];
            if (std::isnan(value)) {
                return value;
            }
            if (mode == PoolMode::Max) {
                maximum = std::max(maximum, value);
            } else {
                sum += value;
            }
        }
    }
    if (mode == PoolMode::Max) {
        return maximum;
    }
    const Shape valid{rows.end - rows.begin, cols.end - cols.begin};
    const auto area = params.count_include_pad ? params.kernel_size : valid;
    return static_cast<float>(sum / (static_cast<double>(area.rows) * area.cols));
}

}  // namespace

Status pooling(ConstTensorView4D input, TensorView4D output,
               PoolMode mode, const PoolingParams& params) noexcept {
    const auto* x = static_cast<const float*>(input.data);
    auto* y = static_cast<float*>(output.data);
    const auto [n, c, h, w] = input.shape;
    const auto oh = output.shape.h;
    const auto ow = output.shape.w;
    const auto kernel = params.kernel_size;
    const auto pad = params.padding;
    const auto stride = params.stride;
    for (std::size_t plane = 0; plane < n * c; ++plane) {
        const auto* src = x + plane * h * w;
        auto* dst = y + plane * oh * ow;
        for (std::size_t row = 0; row < oh; ++row) {
            const auto rows = clip(row * stride.rows, kernel.rows, pad.rows, h);
            for (std::size_t col = 0; col < ow; ++col) {
                const auto cols = clip(col * stride.cols, kernel.cols, pad.cols, w);
                dst[row * ow + col] = pool_window(src, w, rows, cols, mode, params);
            }
        }
    }
    return Status::Ok;
}

}  // namespace operator_lib::reference
