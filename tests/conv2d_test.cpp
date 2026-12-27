#include "operator_lib/conv2d.hpp"

#include <cstdio>
#include <limits>
#include <string_view>
#include <vector>

namespace ol = operator_lib;

namespace {

constexpr auto f32 = ol::DType::Float32;

bool check(ol::Shape4D input_shape, const std::vector<float>& input,
           ol::Shape4D weight_shape, const std::vector<float>& weights,
           ol::Shape4D output_shape, const std::vector<float>& expected,
           const ol::Conv2DParams& params) {
    std::vector<float> result(expected.size(), -999.0f);
    const auto status = ol::conv2d({input.data(), input_shape, f32},
                                   {weights.data(), weight_shape, f32},
                                   {result.data(), output_shape, f32}, params);
    if (status != ol::Status::Ok) {
        std::fprintf(stderr, "Unexpected status %d\n", static_cast<int>(status));
        return false;
    }
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (result[i] != expected[i]) {
            std::fprintf(stderr, "Output[%zu]: expected %g, got %g\n", i, expected[i], result[i]);
            return false;
        }
    }
    return true;
}

bool invalid_arguments() {
    float x[] = {1, 2, 3, 4};
    const float w = 1;
    const ol::ConstTensorView4D input{x, {1, 1, 2, 2}, f32};
    const ol::ConstTensorView4D weights{&w, {1, 1, 1, 1}, f32};
    std::vector<float> result(4, 99);
    const ol::TensorView4D output{result.data(), {1, 1, 2, 2}, f32};
    const auto invalid = ol::Status::InvalidArgument;
    const auto max_size = std::numeric_limits<std::size_t>::max();
    const auto rejects = [&](ol::Conv2DParams p) {
        return ol::conv2d(input, weights, output, p) == invalid;
    };
    return rejects({{3, 3}}) && rejects({{1, 1}, {}, {0, 1}}) &&
           rejects({{1, 1}, {}, {1, 1}, {1, 0}}) && rejects({{1, 1}, {max_size, 0}}) &&
           ol::conv2d(input, weights, {result.data(), {1, 1, 1, 2}, f32}, {}) == invalid &&
           ol::conv2d(input, {&w, {1, 2, 1, 1}, f32}, output, {}) == invalid &&
           ol::conv2d(input, {&w, {1, 1, 3, 3}, f32}, output, {{3, 3}}) == invalid &&
           ol::conv2d(input, {nullptr, weights.shape, f32}, output, {}) == invalid &&
           ol::conv2d(input, weights, {x + 1, output.shape, f32}, {}) == invalid &&
           ol::conv2d(input, {&w, weights.shape, ol::DType::Int8}, output, {}) ==
               ol::Status::UnsupportedDataType &&
           ol::conv2d({nullptr, {0, 1, 2, 2}, f32}, weights,
                      {nullptr, {0, 1, 2, 2}, f32}, {}) == ol::Status::Ok &&
           result == std::vector<float>(4, 99);
}

bool invalid_groups() {
    const float input[] = {1, 2, 3, 4};
    const float weights[16]{};
    const std::vector<float> untouched(4, 99);
    auto result = untouched;
    const auto rejects = [&](std::size_t groups, std::size_t cin, std::size_t cout,
                             std::size_t weight_channels) {
        ol::Conv2DParams params;
        params.groups = groups;
        const auto status = ol::conv2d({input, {1, cin, 1, 1}, f32},
                                       {weights, {cout, weight_channels, 1, 1}, f32},
                                       {result.data(), {1, cout, 1, 1}, f32}, params);
        return status == ol::Status::InvalidArgument && result == untouched;
    };
    return rejects(0, 4, 4, 4) &&  // Zero groups.
           rejects(2, 3, 4, 1) &&  // Cin is not divisible by groups.
           rejects(2, 4, 3, 2) &&  // Cout is not divisible by groups.
           rejects(2, 4, 4, 4) &&  // Dense weights supplied to a grouped convolution.
           rejects(4, 4, 4, 2);    // Depthwise weights must have one input channel.
}

bool run(std::string_view name) {
    if (name == "kernel_1x1") {
        // Two batches, two input channels and two distinct output channels.
        return check({2, 2, 1, 3}, {1, 2, 3, 4, 5, 6, -1, 0, 1, 2, 0, -2},
                     {2, 2, 1, 1}, {2, -1, 0.5f, 1},
                     {2, 2, 1, 3}, {-2, -1, 0, 4.5f, 6, 7.5f, -4, 0, 4, 1.5f, 0, -1.5f},
                     {{1, 1}});
    }
    if (name == "kernel_3x3") {
        // An asymmetric filter distinguishes cross-correlation from a flipped kernel.
        return check({1, 1, 4, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16},
                     {1, 1, 3, 3}, {1, 2, 0, 0, -1, 0, 0, 0, 1},
                     {1, 1, 2, 2}, {10, 13, 22, 25}, {{3, 3}});
    }
    if (name == "padding") {
        return check({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9},
                     {1, 1, 3, 3}, std::vector<float>(9, 1),
                     {1, 1, 3, 3}, {12, 21, 16, 27, 45, 33, 24, 39, 28},
                     {{3, 3}, {1, 1}});
    }
    if (name == "stride_2") {
        return check({1, 1, 4, 5}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                    11, 12, 13, 14, 15, 16, 17, 18, 19, 20},
                     {1, 1, 2, 2}, {1, 1, 1, 1},
                     {1, 1, 2, 2}, {16, 24, 56, 64}, {{2, 2}, {}, {2, 2}});
    }
    if (name == "dilation") {
        return check({1, 1, 5, 5}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
                                    14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25},
                     {1, 1, 3, 3}, std::vector<float>(9, 1),
                     {1, 1, 1, 1}, {117}, {{3, 3}, {}, {1, 1}, {2, 2}});
    }
    if (name == "mixed_axes") {
        return check({1, 1, 2, 4}, {1, 2, 3, 4, 5, 6, 7, 8},
                     {1, 1, 1, 2}, {1, 1}, {1, 1, 2, 2}, {2, 6, 6, 14},
                     {{1, 2}, {0, 1}, {1, 2}, {1, 2}});
    }
    if (name == "grouped") {
        // Each group maps two inputs to three outputs, independently in both batches.
        ol::Conv2DParams params;
        params.groups = 2;
        return check({2, 4, 1, 1}, {1, 2, 10, 20, -3, 5, 7, -4},
                     {6, 2, 1, 1}, {1, 1, 1, -1, 2, 1, -1, 1, 2, -1, 1, 3},
                     {2, 6, 1, 1}, {3, -1, 4, 10, 0, 70, 2, -8, -1, -11, 18, -5},
                     params);
    }
    if (name == "depthwise") {
        // Distinct spatial kernels, padding and stride on two independent channels.
        return check({1, 2, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9,
                                    10, 20, 30, 40, 50, 60, 70, 80, 90},
                     {2, 1, 3, 3}, {1, 1, 1, 1, 1, 1, 1, 1, 1,
                                    0, 0, 0, 0, 2, 0, 0, 0, -1},
                     {1, 2, 2, 2}, {12, 16, 24, 28, -30, 60, 140, 180},
                     {{3, 3}, {1, 1}, {2, 2}, {1, 1}, 2});
    }
    if (name == "depthwise_multiplier") {
        // Two consecutive output channels per input channel.
        ol::Conv2DParams params;
        params.groups = 3;
        return check({1, 3, 1, 2}, {1, 2, 3, 4, -1, -4},
                     {6, 1, 1, 1}, {1, -2, 2, 0.5f, -1, 3},
                     {1, 6, 1, 2}, {1, 2, -2, -4, 6, 8, 1.5f, 2, 1, 4, -3, -12},
                     params);
    }
    if (name == "invalid_groups") {
        return invalid_groups();
    }
    return name == "invalid" && invalid_arguments();
}

}  // namespace

int main(int argc, char** argv) {
    return argc == 2 && run(argv[1]) ? 0 : 1;
}
