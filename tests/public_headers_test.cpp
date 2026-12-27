#include <operator_lib/operator_lib.hpp>

#include <cstdio>
#include <type_traits>

namespace ol = operator_lib;

static_assert(std::is_convertible_v<ol::TensorView, ol::ConstTensorView>);
static_assert(!std::is_convertible_v<ol::ConstTensorView, ol::TensorView>);
static_assert(std::is_convertible_v<ol::TensorView4D, ol::ConstTensorView4D>);
static_assert(!std::is_convertible_v<ol::ConstTensorView4D, ol::TensorView4D>);

int main() {
    float lhs_data[] = {10.0f, 20.0f, 30.0f, 0.0f, 40.0f, 50.0f, 60.0f, 0.0f};
    const ol::TensorView lhs{lhs_data, {2, 3}, {4, 1}, ol::DType::Float32};
    const ol::ConstTensorView input = lhs;
    if (input.data != lhs_data || input.shape.rows != 2 || input.shape.cols != 3 ||
        input.stride.row != 4 || input.stride.col != 1 || input.dtype != ol::DType::Float32) {
        std::fputs("TensorView conversion failed\n", stderr);
        return 1;
    }

    const float rhs_data[] = {1.0f, 1.0f, 1.0f};
    const ol::ConstTensorView rhs{rhs_data, {3, 1}, {1, 1}, ol::DType::Float32};
    float output_data[] = {7.0f, 8.0f};
    const ol::TensorView output{output_data, {2, 1}, {1, 1}, ol::DType::Float32};

    if (ol::matmul(input, rhs, output) != ol::Status::Ok ||
        output_data[0] != 60.0f || output_data[1] != 150.0f) {
        std::fputs("MatMul failed\n", stderr);
        return 1;
    }

    // Link every operator through the same public header used by consumers.
    constexpr auto f32 = ol::DType::Float32;
    float temp[2]{};
    const ol::TensorView sum{temp, {2, 1}, {1, 1}, f32};
    if (ol::add(output, output, sum) != ol::Status::Ok ||
        ol::relu(sum, sum) != ol::Status::Ok ||
        ol::sigmoid(sum, sum) != ol::Status::Ok ||
        ol::softmax(sum, sum) != ol::Status::Ok || temp[0] != 1 || temp[1] != 1) {
        std::fputs("2D operator calls failed\n", stderr);
        return 1;
    }

    const ol::ConstTensorView4D image{lhs_data, {1, 1, 2, 2}, f32};
    const ol::ConstTensorView4D kernel{rhs_data, {1, 1, 1, 1}, f32};
    float plane[4]{};
    const ol::TensorView4D filtered{plane, image.shape, f32};
    const ol::TensorView4D pooled{temp, {1, 1, 1, 1}, f32};
    if (ol::conv2d(image, kernel, filtered, {}) != ol::Status::Ok ||
        ol::pooling(filtered, pooled, ol::PoolMode::Max, {}) != ol::Status::Ok ||
        ol::resize(pooled, filtered, ol::ResizeMode::Nearest) != ol::Status::Ok ||
        plane[0] != 30 || plane[3] != 30) {
        std::fputs("NCHW operator calls failed\n", stderr);
        return 1;
    }

    return 0;
}
