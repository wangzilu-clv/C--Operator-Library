#include "operator_lib/pooling.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string_view>
#include <vector>

namespace ol = operator_lib;

namespace {

using ol::PoolMode;
constexpr auto f32 = ol::DType::Float32;

bool check(ol::Shape4D shape, const std::vector<float>& input, PoolMode mode,
           const ol::PoolingParams& params, ol::Shape spatial, const std::vector<float>& expected) {
    const ol::Shape4D out_shape{shape.n, shape.c, spatial.rows, spatial.cols};
    if (input.size() != shape.n * shape.c * shape.h * shape.w ||
        expected.size() != shape.n * shape.c * spatial.rows * spatial.cols) {
        return false;
    }
    std::vector<float> result(expected.size(), -999);
    const auto status = ol::pooling({input.data(), shape, f32}, {result.data(), out_shape, f32},
                                    mode, params);
    if (status != ol::Status::Ok) {
        std::fprintf(stderr, "Unexpected status %d\n", static_cast<int>(status));
        return false;
    }
    for (std::size_t i = 0; i < result.size(); ++i) {
        if (std::isnan(expected[i]) ? !std::isnan(result[i]) : result[i] != expected[i]) {
            std::fprintf(stderr, "Output[%zu]: expected %g, got %g\n", i, expected[i], result[i]);
            return false;
        }
    }
    return true;
}

bool invalid_arguments() {
    float data[] = {1, 2, 3, 4};
    const ol::ConstTensorView4D input{data, {1, 1, 2, 2}, f32};
    std::vector<float> result(9, 99);
    const ol::TensorView4D output{result.data(), {1, 1, 1, 1}, f32};
    const auto invalid = ol::Status::InvalidArgument;
    const auto max_size = std::numeric_limits<std::size_t>::max();
    const auto rejects = [&](ol::PoolingParams params, ol::Shape spatial) {
        return ol::pooling(input, {result.data(), {1, 1, spatial.rows, spatial.cols}, f32},
                           PoolMode::Average, params) == invalid;
    };
    const ol::ConstTensorView4D empty{nullptr, {0, 1, 2, 2}, f32};
    return rejects({{0, 2}}, {1, 1}) && rejects({{2, 2}, {1, 0}}, {1, 1}) &&
           rejects({{3, 3}}, {1, 1}) && rejects({}, {1, 2}) &&
           rejects({{2, 2}, {2, 2}, {2, 2}}, {3, 3}) &&  // Fully padded windows.
           rejects({{max_size, 2}, {1, 1}, {max_size - 1, 0}}, {1, 1}) &&
           ol::pooling(input, output, static_cast<PoolMode>(99), {}) == invalid &&
           ol::pooling(input, {data + 1, output.shape, f32}, PoolMode::Max, {}) == invalid &&
           ol::pooling(input, {nullptr, output.shape, f32}, PoolMode::Max, {}) == invalid &&
           ol::pooling(input, {result.data(), {1, 2, 1, 1}, f32}, PoolMode::Max, {}) == invalid &&
           ol::pooling({data, input.shape, ol::DType::Int8}, output, PoolMode::Max, {}) ==
               ol::Status::UnsupportedDataType &&
           ol::pooling(empty, {nullptr, {0, 1, 1, 1}, f32}, PoolMode::Average, {}) == ol::Status::Ok &&
           result == std::vector<float>(9, 99);
}

bool run(std::string_view name) {
    if (name == "basic") {
        const std::vector<float> x{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        return check({1, 1, 4, 4}, x, PoolMode::Max, {}, {2, 2}, {6, 8, 14, 16}) &&
               check({1, 1, 4, 4}, x, PoolMode::Average, {}, {2, 2}, {3.5f, 5.5f, 11.5f, 13.5f});
    }
    constexpr ol::PoolingParams padded{{3, 3}, {1, 1}, {1, 1}};
    if (name == "max_padding") {
        // Implicit zeros must never win against real, negative input values.
        return check({1, 1, 3, 3}, {-1, -2, -3, -4, -5, -6, -7, -8, -9},
                     PoolMode::Max, padded, {3, 3}, {-1, -1, -2, -1, -1, -2, -4, -4, -5});
    }
    if (name == "average_padding") {
        // Corners contain 4 values, edges 6 and the center 9.
        return check({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9},
                     PoolMode::Average, padded, {3, 3}, {3, 3.5f, 4, 4.5f, 5, 5.5f, 6, 6.5f, 7});
    }
    if (name == "include_pad") {
        auto params = padded;
        params.count_include_pad = true;
        return check({1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9},
                     PoolMode::Average, params, {3, 3},
                     {12/9.f, 21/9.f, 16/9.f, 27/9.f, 45/9.f, 33/9.f, 24/9.f, 39/9.f, 28/9.f});
    }
    if (name == "single_pixel") {
        const std::vector<float> x{-9, 0, 18, 27};
        const ol::Shape4D shape{2, 2, 1, 1};
        auto params = padded;
        params.count_include_pad = true;
        return check(shape, x, PoolMode::Max, padded, {1, 1}, x) &&
               check(shape, x, PoolMode::Average, padded, {1, 1}, x) &&
               check(shape, x, PoolMode::Average, params, {1, 1}, {-1, 0, 2, 3});
    }
    if (name == "rectangular") {
        const std::vector<float> x{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        const ol::PoolingParams params{{2, 3}, {2, 1}, {0, 1}};
        return check({1, 1, 3, 4}, x, PoolMode::Max, params, {1, 4}, {6, 7, 8, 8}) &&
               check({1, 1, 3, 4}, x, PoolMode::Average, params, {1, 4}, {3.5f, 4, 5, 5.5f});
    }
    if (name == "floating_point") {
        using Float = std::numeric_limits<float>;
        const auto nan = Float::quiet_NaN();
        const auto inf = Float::infinity();
        const auto max = Float::max();
        const std::vector<float> x{max, max, max, max, -inf, -inf, -inf, -inf, 1, 2, nan, 3};
        return check({1, 3, 2, 2}, x, PoolMode::Max, {}, {1, 1}, {max, -inf, nan}) &&
               check({1, 3, 2, 2}, x, PoolMode::Average, {}, {1, 1}, {max, -inf, nan});
    }
    return name == "invalid" && invalid_arguments();
}

}  // namespace

int main(int argc, char** argv) {
    return argc == 2 && run(argv[1]) ? 0 : 1;
}
