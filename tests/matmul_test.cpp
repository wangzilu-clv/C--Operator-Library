#include "operator_lib/matmul.hpp"

#include <array>
#include <cstdio>
#include <limits>

namespace ol = operator_lib;

namespace {

constexpr auto f32 = ol::DType::Float32;
using ol::Status;

bool rectangular_product() {
    const float a[] = {1, 2, 3, 4, 5, 6};
    const float b[] = {1, 0, 2, -1, 0, 1, -1, 0.5f, 1, -1, 0, 2};
    std::array<float, 8> result{};
    result.fill(99);
    const auto status = ol::matmul({a, {2, 3}, {3, 1}, f32},
                                   {b, {3, 4}, {4, 1}, f32},
                                   {result.data(), {2, 4}, {4, 1}, f32});
    const std::array<float, 8> expected{4, -1, 0, 6, 10, -1, 3, 10.5f};
    return status == Status::Ok && result == expected;
}

bool strided_product() {
    // Column-major lhs, sliced rhs, and a padded column-major output.
    const float a[] = {1, 4, 99, 2, 5, 99, 3, 6};
    const float b[] = {1, 99, 0, 99, 0, 99, 1, 99, 1, 99, -1};
    std::array<float, 6> result{};
    result.fill(77);
    const auto status = ol::matmul({a, {2, 3}, {1, 3}, f32},
                                   {b, {3, 2}, {4, 2}, f32},
                                   {result.data(), {2, 2}, {1, 3}, f32});
    const std::array<float, 6> expected{4, 10, 77, -1, -1, 77};
    return status == Status::Ok && result == expected;
}

bool empty_dimensions() {
    const ol::ConstTensorView empty_rows{nullptr, {0, 3}, {}, f32};
    const ol::ConstTensorView empty_cols{nullptr, {2, 0}, {}, f32};
    const ol::ConstTensorView unused{nullptr, {3, 2}, {}, f32};
    if (ol::matmul(empty_rows, unused, {nullptr, {0, 2}, {}, f32}) != Status::Ok ||
        ol::matmul(unused, empty_cols, {nullptr, {3, 0}, {}, f32}) != Status::Ok) {
        return false;
    }

    // K == 0 still writes every logical output element, preserving padding.
    std::array<float, 8> result{};
    result.fill(7);
    const ol::TensorView out{result.data(), {2, 3}, {4, 1}, f32};
    const std::array<float, 8> expected{0, 0, 0, 7, 0, 0, 0, 7};
    return ol::matmul(empty_cols, empty_rows, out) == Status::Ok && result == expected;
}

bool invalid_arguments() {
    std::array<float, 4> data{1, 2, 3, 4};
    std::array<float, 4> result{9, 8, 7, 6};
    const auto original_data = data;
    const auto original_result = result;
    const ol::ConstTensorView input{data.data(), {2, 2}, {2, 1}, f32};
    const ol::TensorView out{result.data(), {2, 2}, {2, 1}, f32};
    const auto invalid = [&](ol::ConstTensorView a, ol::ConstTensorView b, ol::TensorView c) {
        return ol::matmul(a, b, c) == Status::InvalidArgument &&
               result == original_result && data == original_data;
    };
    const auto huge = std::numeric_limits<std::size_t>::max();
    return invalid(input, {data.data(), {1, 2}, {2, 1}, f32}, out) &&
           invalid(input, input, {result.data(), {1, 2}, {2, 1}, f32}) &&
           invalid(input, input, {result.data(), {2, 1}, {2, 1}, f32}) &&
           invalid({nullptr, {2, 2}, {2, 1}, f32}, input, out) &&
           invalid(input, input, {nullptr, {2, 2}, {2, 1}, f32}) &&
           invalid(input, {data.data(), {2, 2}, {2, 0}, f32}, out) &&
           invalid({data.data(), {2, 2}, {huge, 1}, f32}, input, out) &&
           invalid(input, input, {result.data(), {2, 2}, {1, 1}, f32}) &&
           invalid(input, input, {data.data(), {2, 2}, {2, 1}, f32}) &&
           ol::matmul(input, {data.data(), {2, 2}, {2, 1}, ol::DType::Int8}, out) ==
               Status::UnsupportedDataType &&
           result == original_result;
}

}  // namespace

int main() {
    if (!rectangular_product()) {
        std::fputs("Rectangular product failed\n", stderr);
        return 1;
    }
    if (!strided_product()) {
        std::fputs("Strided product failed\n", stderr);
        return 1;
    }
    if (!empty_dimensions()) {
        std::fputs("Empty dimension handling failed\n", stderr);
        return 1;
    }
    if (!invalid_arguments()) {
        std::fputs("Invalid argument handling failed\n", stderr);
        return 1;
    }
    return 0;
}
