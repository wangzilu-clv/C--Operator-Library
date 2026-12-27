#include "operator_lib/softmax.hpp"

#include "backends/reference/softmax.hpp"
#include "common/unary_validation.hpp"

namespace operator_lib {
namespace {

template <typename Input, typename Output>
Status dispatch_softmax(Input input, Output output, int axis, int rank) noexcept {
    if (axis < -rank || axis >= rank) {
        return Status::InvalidArgument;
    }
    const auto status = detail::validate_unary(input, output);
    if (status != Status::Ok || detail::empty(input.shape)) {
        return status;
    }
    return reference::softmax(input, output, axis < 0 ? axis + rank : axis);
}

}  // namespace

Status softmax(ConstTensorView input, TensorView output, int axis) noexcept {
    return dispatch_softmax(input, output, axis, 2);
}

Status softmax(ConstTensorView4D input, TensorView4D output, int axis) noexcept {
    return dispatch_softmax(input, output, axis, 4);
}

}  // namespace operator_lib
