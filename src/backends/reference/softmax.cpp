#include "backends/reference/softmax.hpp"

#include <cmath>
#include <limits>

namespace operator_lib::reference {
namespace {

void softmax_slice(const float* x, float* y, std::size_t length,
                   std::size_t input_step, std::size_t output_step) noexcept {
    float maximum = -std::numeric_limits<float>::infinity();
    std::size_t max_count = 0;
    for (std::size_t i = 0; i < length; ++i) {
        const float value = x[i * input_step];
        if (std::isnan(value)) {
            for (std::size_t j = 0; j < length; ++j) {
                y[j * output_step] = value;
            }
            return;
        }
        if (value > maximum) {
            maximum = value;
            max_count = 1;
        } else if (value == maximum) {
            ++max_count;
        }
    }

    // Avoid Inf - Inf, and handle constant and singleton slices exactly.
    if (std::isinf(maximum) || max_count == length) {
        const float share = static_cast<float>(1.0 / max_count);
        for (std::size_t i = 0; i < length; ++i) {
            y[i * output_step] = x[i * input_step] == maximum ? share : 0.0f;
        }
        return;
    }

    const auto weight = [maximum](float value) noexcept {
        // Convert before subtraction so even lowest() - max() fits.
        const double delta = static_cast<double>(value) - maximum;
        // The denominator is at least one, so these probabilities round to zero.
        return delta <= -104.0 ? 0.0 : std::exp(delta);
    };
    double sum = 0.0;
    for (std::size_t i = 0; i < length; ++i) {
        sum += weight(x[i * input_step]);
    }
    // Recompute instead of allocating scratch space or rounding weights to float.
    for (std::size_t i = 0; i < length; ++i) {
        y[i * output_step] = static_cast<float>(weight(x[i * input_step]) / sum);
    }
}

}  // namespace

Status softmax(ConstTensorView input, TensorView output, int axis) noexcept {
    const auto* x = static_cast<const float*>(input.data);
    auto* y = static_cast<float*>(output.data);
    const auto [rows, cols] = input.shape;
    if (axis == 0) {
        for (std::size_t col = 0; col < cols; ++col) {
            softmax_slice(x + col * input.stride.col, y + col * output.stride.col,
                          rows, input.stride.row, output.stride.row);
        }
    } else {
        for (std::size_t row = 0; row < rows; ++row) {
            softmax_slice(x + row * input.stride.row, y + row * output.stride.row,
                          cols, input.stride.col, output.stride.col);
        }
    }
    return Status::Ok;
}

Status softmax(ConstTensorView4D input, TensorView4D output, int axis) noexcept {
    const auto* x = static_cast<const float*>(input.data);
    auto* y = static_cast<float*>(output.data);
    const auto [n, c, h, w] = input.shape;
    const std::size_t dims[] = {n, c, h, w};
    // View contiguous storage as [outer, axis length, inner].
    std::size_t outer = 1;
    std::size_t inner = 1;
    for (int d = 0; d < axis; ++d) {
        outer *= dims[d];
    }
    for (int d = axis + 1; d < 4; ++d) {
        inner *= dims[d];
    }
    const auto length = dims[axis];
    for (std::size_t block = 0; block < outer; ++block) {
        for (std::size_t i = 0; i < inner; ++i) {
            const auto offset = block * length * inner + i;
            softmax_slice(x + offset, y + offset, length, inner, inner);
        }
    }
    return Status::Ok;
}

}  // namespace operator_lib::reference
