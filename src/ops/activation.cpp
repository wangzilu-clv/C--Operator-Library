#include "operator_lib/relu.hpp"
#include "operator_lib/sigmoid.hpp"

#include "backends/reference/activation.hpp"
#include "common/unary_validation.hpp"

namespace operator_lib {
namespace {

using Activation = Status (*)(ConstTensorView, TensorView) noexcept;

Status apply(ConstTensorView input, TensorView output, Activation activate) noexcept {
    const auto status = detail::validate_unary(input, output);
    if (status != Status::Ok || detail::empty(input.shape)) {
        return status;
    }
    return activate(input, output);
}

Status apply(ConstTensorView4D input, TensorView4D output, Activation activate) noexcept {
    const auto status = detail::validate_unary(input, output);
    if (status != Status::Ok || detail::empty(input.shape)) {
        return status;
    }
    // A contiguous NCHW tensor can be traversed as one row without copying.
    const auto [n, c, h, w] = input.shape;
    const auto count = n * c * h * w;
    return activate({input.data, {1, count}, {count, 1}, input.dtype},
                    {output.data, {1, count}, {count, 1}, output.dtype});
}

}  // namespace

Status relu(ConstTensorView input, TensorView output) noexcept {
    return apply(input, output, reference::relu);
}

Status relu(ConstTensorView4D input, TensorView4D output) noexcept {
    return apply(input, output, reference::relu);
}

Status sigmoid(ConstTensorView input, TensorView output) noexcept {
    return apply(input, output, reference::sigmoid);
}

Status sigmoid(ConstTensorView4D input, TensorView4D output) noexcept {
    return apply(input, output, reference::sigmoid);
}

}  // namespace operator_lib
