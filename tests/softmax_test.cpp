#include "operator_lib/softmax.hpp"

#include <array>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string_view>
#include <vector>

namespace ol = operator_lib;

namespace {

using Float = std::numeric_limits<float>;
constexpr auto f32 = ol::DType::Float32;
constexpr auto ok = ol::Status::Ok;

#define CHECK(expr)                                                          \
    do {                                                                     \
        if (!(expr)) {                                                       \
            std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #expr);   \
            return false;                                                    \
        }                                                                    \
    } while (false)

bool near(double actual, double expected) {
    return std::abs(actual - expected) <= 1e-7;
}

bool extremes(bool large) {
    // Adding a common offset to [0, 1, 2] must not change the probabilities.
    const float offset = large ? 10000.0f : -10000.0f;
    const float peak = large ? Float::max() : std::nextafter(Float::lowest(), 0.0f);
    const float x[] = {offset, offset + 1, offset + 2,
                       Float::lowest(), peak, Float::lowest(),
                       -100, 0, Float::lowest()};
    float y[9]{};
    std::feclearexcept(FE_ALL_EXCEPT);
    CHECK(ol::softmax({x, {3, 3}, {3, 1}, f32}, {y, {3, 3}, {3, 1}, f32}) == ok);
    CHECK(std::fetestexcept(FE_OVERFLOW | FE_DIVBYZERO | FE_INVALID) == 0);
    CHECK(near(y[0], 0.0900305732) && near(y[1], 0.2447284711) && near(y[2], 0.6652409558));
    CHECK(y[3] == 0 && y[4] == 1 && y[5] == 0);
    CHECK(y[6] == static_cast<float>(std::exp(-100.0)) && y[6] > 0);
    CHECK(y[7] == 1 && y[8] == 0);
    for (int i = 0; i < 9; i += 3) {
        CHECK(near(static_cast<double>(y[i]) + y[i + 1] + y[i + 2], 1));
    }
    return true;
}

bool equal_values() {
    for (const float value : {0.0f, -2.5f, 7.0f, Float::lowest(), Float::max()}) {
        std::array<float, 7> storage{};
        storage.fill(value);
        const ol::TensorView view{storage.data(), {1, 7}, {7, 1}, f32};
        CHECK(ol::softmax(view, view, 1) == ok);
        double sum = 0;
        for (const auto p : storage) {
            CHECK(p == 1.0f / 7.0f);
            sum += p;
        }
        CHECK(near(sum, 1));
        CHECK(ol::softmax(view, view, 0) == ok);
        for (const auto p : storage) {
            CHECK(p == 1);
        }
    }
    return true;
}

bool long_axis() {
    // Each exp(-17) is too small to change a Float32 accumulator starting at 1.
    constexpr std::size_t tail = 65536;
    std::vector<float> values(tail + 1, -17.0f);
    values[0] = 0.0f;
    const ol::TensorView view{values.data(), {1, values.size()}, {values.size(), 1}, f32};
    CHECK(ol::softmax(view, view) == ok);
    const double weight = std::exp(-17.0);
    const double denominator = 1.0 + tail * weight;
    CHECK(near(values[0], 1.0 / denominator));
    double sum = values[0];
    for (std::size_t i = 1; i < values.size(); ++i) {
        CHECK(values[i] == static_cast<float>(weight / denominator));
        sum += values[i];
    }
    CHECK(near(sum, 1.0));
    return true;
}

bool strided_views() {
    float x[] = {0, 99, 1, 99, 4, 99, 99, 2, 99, 1, 99, 3};
    const ol::TensorView input{x, {2, 3}, {7, 2}, f32};
    std::array<float, 9> y{};
    y.fill(-1);
    const ol::TensorView output{y.data(), {2, 3}, {1, 3}, f32};
    CHECK(ol::softmax(input, output, 0) == ok);
    CHECK(near(y[0], 0.119202922) && near(y[1], 0.880797078));
    CHECK(y[3] == 0.5f && y[4] == 0.5f);
    CHECK(near(y[6], 0.731058579) && near(y[7], 0.268941421));
    CHECK(y[2] == -1 && y[5] == -1 && y[8] == -1);
    CHECK(ol::softmax(input, input, -2) == ok);
    CHECK(x[0] == y[0] && x[2] == y[3] && x[4] == y[6]);
    CHECK(x[7] == y[1] && x[9] == y[4] && x[11] == y[7]);
    CHECK(x[1] == 99 && x[3] == 99 && x[5] == 99 && x[6] == 99 && x[8] == 99 && x[10] == 99);
    return true;
}

bool nchw_axes() {
    // Separable logits give a known distribution for every axis independently.
    constexpr ol::Shape4D shape{2, 3, 2, 4};
    constexpr int lengths[] = {2, 3, 2, 4};
    constexpr int steps[] = {24, 8, 4, 1};
    constexpr double slopes[] = {1, 2, -1, 0.5};
    std::array<float, 48> x{};
    for (int i = 0; i < 48; ++i) {
        for (int d = 0; d < 4; ++d) {
            x[i] += static_cast<float>(slopes[d] * ((i / steps[d]) % lengths[d]));
        }
    }
    for (int axis = 0; axis < 4; ++axis) {
        auto y = x;
        const ol::TensorView4D view{y.data(), shape, f32};
        CHECK(ol::softmax(view, view, axis) == ok);
        double sum = 0;
        for (int j = 0; j < lengths[axis]; ++j) {
            sum += std::exp(slopes[axis] * j);
        }
        for (int i = 0; i < 48; ++i) {
            const int position = (i / steps[axis]) % lengths[axis];
            CHECK(near(y[i], std::exp(slopes[axis] * position) / sum));
        }
        std::array<float, 48> other{};
        CHECK(ol::softmax({x.data(), shape, f32}, {other.data(), shape, f32}, axis - 4) == ok);
        CHECK(other == y);
    }
    return true;
}

bool nonfinite_values() {
    constexpr auto inf = Float::infinity();
    float x[] = {inf, 1, inf, -inf, -inf, -inf, 0, -inf, 0, 1, Float::quiet_NaN(), inf};
    const ol::TensorView view{x, {4, 3}, {3, 1}, f32};
    CHECK(ol::softmax(view, view) == ok);
    CHECK(x[0] == 0.5f && x[1] == 0 && x[2] == 0.5f);
    CHECK(x[3] == 1.0f / 3 && x[4] == x[3] && x[5] == x[3]);
    CHECK(x[6] == 0.5f && x[7] == 0 && x[8] == 0.5f);
    CHECK(std::isnan(x[9]) && std::isnan(x[10]) && std::isnan(x[11]));
    return true;
}

bool invalid_arguments() {
    const auto invalid = ol::Status::InvalidArgument;
    std::array<float, 5> data{1, 2, 3, 4, 5};
    const auto original = data;
    const ol::TensorView x{data.data(), {2, 2}, {2, 1}, f32};
    const ol::TensorView4D z{data.data(), {1, 2, 1, 2}, f32};
    CHECK(ol::softmax(x, x, -3) == invalid && ol::softmax(x, x, 2) == invalid);
    CHECK(ol::softmax(z, z, -5) == invalid && ol::softmax(z, z, 4) == invalid);
    CHECK(ol::softmax(x, {x.data, {1, 4}, {4, 1}, f32}) == invalid);
    CHECK(ol::softmax(x, {data.data() + 1, x.shape, x.stride, f32}) == invalid);
    CHECK(ol::softmax(x, {x.data, x.shape, {1, 1}, f32}) == invalid);
    CHECK(ol::softmax(z, {nullptr, z.shape, f32}) == invalid);
    CHECK(ol::softmax(z, {z.data, z.shape, ol::DType::Int8}) == ol::Status::UnsupportedDataType);
    const ol::TensorView empty{nullptr, {3, 0}, {}, f32};
    CHECK(ol::softmax(empty, empty) == ok && ol::softmax(empty, empty, 2) == invalid);
    const ol::TensorView4D empty4d{nullptr, {1, 0, 1, 2}, f32};
    CHECK(ol::softmax(empty4d, empty4d, 1) == ok);
    CHECK(data == original);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return 1;
    }
    const std::string_view name = argv[1];
    const bool passed = (name == "large" && extremes(true)) ||
                        (name == "small" && extremes(false)) ||
                        (name == "equal" && equal_values()) ||
                        (name == "long_axis" && long_axis()) ||
                        (name == "strided" && strided_views()) ||
                        (name == "nchw" && nchw_axes()) ||
                        (name == "nonfinite" && nonfinite_values()) ||
                        (name == "invalid" && invalid_arguments());
    return passed ? 0 : 1;
}
