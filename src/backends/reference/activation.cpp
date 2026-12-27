#include "backends/reference/activation.hpp"

#include "common/tensor_offset.hpp"

#include <cmath>

namespace operator_lib::reference {
namespace {

template <typename Function>
Status transform(ConstTensorView input, TensorView output, Function activate) noexcept {
    const auto* x = static_cast<const float*>(input.data);
    auto* y = static_cast<float*>(output.data);
    for (std::size_t row = 0; row < input.shape.rows; ++row) {
        for (std::size_t col = 0; col < input.shape.cols; ++col) {
            y[detail::tensor_offset(output.stride, row, col)] =
                activate(x[detail::tensor_offset(input.stride, row, col)]);
        }
    }
    return Status::Ok;
}

}  // namespace

Status relu(ConstTensorView input, TensorView output) noexcept {
    return transform(input, output, [](float x) noexcept {
        if (std::isnan(x)) {
            return x;
        }
        // Explicitly map -0 to +0 even when the compiler optimizes comparisons.
        return std::signbit(x) ? 0.0f : x;
    });
}

Status sigmoid(ConstTensorView input, TensorView output) noexcept {
    return transform(input, output, [](float x) noexcept {
        if (std::isnan(x)) {
            return x;
        }
        // Beyond these bounds the result rounds to exactly 0 or 1 in Float32.
        if (x <= -104.0f) {
            return 0.0f;
        }
        if (x >= 18.0f) {
            return 1.0f;
        }
        // The exponent is always nonpositive. Round only the final result to float.
        const double z = std::exp(-std::abs(static_cast<double>(x)));
        return static_cast<float>((x < 0.0f ? z : 1.0) / (1.0 + z));
    });
}

}  // namespace operator_lib::reference
