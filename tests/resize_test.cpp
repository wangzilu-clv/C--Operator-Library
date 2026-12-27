#include "operator_lib/resize.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <string_view>
#include <vector>

namespace ol = operator_lib;

namespace {

using ol::ResizeMode;
constexpr auto f32 = ol::DType::Float32;

bool check(ol::Shape4D shape, const std::vector<float>& input, ol::Shape target,
           ResizeMode mode, const std::vector<float>& expected) {
    const ol::Shape4D out_shape{shape.n, shape.c, target.rows, target.cols};
    if (input.size() != shape.n * shape.c * shape.h * shape.w ||
        expected.size() != shape.n * shape.c * target.rows * target.cols) {
        return false;
    }
    std::vector<float> result(expected.size(), -999);
    const auto status = ol::resize({input.data(), shape, f32}, {result.data(), out_shape, f32}, mode);
    if (status != ol::Status::Ok) {
        std::fprintf(stderr, "Unexpected status %d\n", static_cast<int>(status));
        return false;
    }
    for (std::size_t i = 0; i < result.size(); ++i) {
        if (result[i] == expected[i] || (std::isnan(result[i]) && std::isnan(expected[i]))) {
            continue;
        }
        std::fprintf(stderr, "Output[%zu]: expected %g, got %g\n", i, expected[i], result[i]);
        return false;
    }
    return true;
}

bool invalid_arguments() {
    std::vector<float> data{1, 2, 3, 4, 5};
    const auto original = data;
    const ol::TensorView4D x{data.data(), {1, 1, 2, 2}, f32};
    std::vector<float> result(8, 99);
    const ol::TensorView4D y{result.data(), {1, 1, 2, 4}, f32};
    const auto invalid = ol::Status::InvalidArgument;
    const auto mode = ResizeMode::Bilinear;
    const auto huge = std::numeric_limits<std::size_t>::max();
    const ol::ConstTensorView4D empty{nullptr, {0, 1, 2, 2}, f32};
    return ol::resize(x, y, static_cast<ResizeMode>(99)) == invalid &&
           ol::resize(x, {y.data, {1, 2, 2, 2}, f32}, mode) == invalid &&
           ol::resize(x, {y.data, {2, 1, 2, 2}, f32}, mode) == invalid &&
           ol::resize(x, {y.data, {1, 1, 0, 4}, f32}, mode) == invalid &&
           ol::resize({x.data, {1, 1, 2, 0}, f32}, y, mode) == invalid &&
           ol::resize(x, {y.data, {1, 1, 2, huge}, f32}, mode) == invalid &&
           ol::resize({nullptr, x.shape, f32}, y, mode) == invalid &&
           ol::resize(x, {nullptr, y.shape, f32}, mode) == invalid &&
           ol::resize(x, {data.data() + 1, x.shape, f32}, mode) == invalid &&
           ol::resize(x, {x.data, {1, 1, 1, 4}, f32}, mode) == invalid &&
           ol::resize(x, {y.data, y.shape, ol::DType::Int8}, mode) == ol::Status::UnsupportedDataType &&
           ol::resize(empty, {nullptr, {0, 1, 1, 1}, f32}, mode) == ol::Status::Ok &&
           ol::resize(x, x, mode) == ol::Status::Ok &&
           data == original && result == std::vector<float>(8, 99);
}

bool run(std::string_view name) {
    constexpr auto nearest = ResizeMode::Nearest;
    constexpr auto bilinear = ResizeMode::Bilinear;
    if (name == "nearest") {
        return check({1, 1, 2, 2}, {1, 2, 3, 4}, {4, 4}, nearest,
                     {1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4});
    }
    if (name == "bilinear") {
        return check({1, 1, 2, 2}, {1, 2, 3, 4}, {4, 4}, bilinear,
                     {1,    1.25f, 1.75f, 2,
                      1.5f, 1.75f, 2.25f, 2.5f,
                      2.5f, 2.75f, 3.25f, 3.5f,
                      3,    3.25f, 3.75f, 4});
    }
    if (name == "downsample") {
        const std::vector<float> x{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        return check({1, 1, 4, 4}, x, {2, 2}, nearest, {1, 3, 9, 11}) &&
               check({1, 1, 4, 4}, x, {2, 2}, bilinear, {3.5f, 5.5f, 11.5f, 13.5f});
    }
    if (name == "mixed_axes") {
        // Noninteger scales: grow height while shrinking width.
        const std::vector<float> x{0, 4, 8, 10, 14, 18};
        return check({1, 1, 2, 3}, x, {3, 2}, nearest, {0, 4, 0, 4, 10, 14}) &&
               check({1, 1, 2, 3}, x, {3, 2}, bilinear, {1, 7, 6, 12, 11, 17});
    }
    if (name == "singleton") {
        const std::vector<float> x{1, 2, 3, 4};
        return check({1, 1, 1, 1}, {-7}, {2, 3}, nearest, std::vector<float>(6, -7)) &&
               check({1, 1, 1, 1}, {-7}, {2, 3}, bilinear, std::vector<float>(6, -7)) &&
               check({1, 1, 2, 2}, x, {1, 1}, nearest, {1}) &&
               check({1, 1, 2, 2}, x, {1, 1}, bilinear, {2.5f});
    }
    if (name == "nchw") {
        const ol::Shape4D shape{2, 2, 1, 2};
        const std::vector<float> x{0, 2, 4, 6, 10, 14, -4, -2};
        return check(shape, x, {1, 3}, nearest, {0, 0, 2, 4, 4, 6, 10, 10, 14, -4, -4, -2}) &&
               check(shape, x, {1, 3}, bilinear, {0, 1, 2, 4, 5, 6, 10, 12, 14, -4, -3, -2}) &&
               check(shape, x, {1, 2}, nearest, x) && check(shape, x, {1, 2}, bilinear, x);
    }
    if (name == "floating_point") {
        using Float = std::numeric_limits<float>;
        const auto inf = Float::infinity();
        const auto nan = Float::quiet_NaN();
        return check({1, 1, 1, 2}, {Float::lowest(), Float::max()}, {1, 3}, bilinear,
                     {Float::lowest(), 0, Float::max()}) &&
               check({1, 1, 1, 3}, {inf, 5, nan}, {1, 5}, bilinear, {inf, inf, 5, nan, nan});
    }
    return name == "invalid" && invalid_arguments();
}

}  // namespace

int main(int argc, char** argv) {
    return argc == 2 && run(argv[1]) ? 0 : 1;
}
