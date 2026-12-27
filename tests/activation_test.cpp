#include "operator_lib/relu.hpp"
#include "operator_lib/sigmoid.hpp"

#include <array>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string_view>

namespace ol = operator_lib;

namespace {

using Float = std::numeric_limits<float>;
constexpr auto f32 = ol::DType::Float32;
constexpr float inf = Float::infinity();
constexpr float nan_value = Float::quiet_NaN();

#define CHECK(expr)                                                      \
    do {                                                                 \
        if (!(expr)) {                                                   \
            std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #expr); \
            return false;                                                \
        }                                                                \
    } while (false)

bool relu_values() {
    const std::array<float, 13> input{
        -inf, Float::lowest(), -2.5f, -Float::min(), -Float::denorm_min(), -0.0f, 0.0f,
        Float::denorm_min(), Float::min(), 2.5f, Float::max(), inf, nan_value};
    std::array<float, input.size()> output{};
    output.fill(-1);
    const ol::Shape shape{1, input.size()};
    const ol::Stride stride{input.size(), 1};
    CHECK(ol::relu({input.data(), shape, stride, f32},
                   {output.data(), shape, stride, f32}) == ol::Status::Ok);
    for (std::size_t i = 0; i < 7; ++i) {
        CHECK(output[i] == 0.0f && !std::signbit(output[i]));
    }
    for (std::size_t i = 7; i + 1 < input.size(); ++i) {
        CHECK(output[i] == input[i]);
    }
    CHECK(std::isnan(output.back()));
    return true;
}

bool sigmoid_values() {
    const std::array<float, 28> input{
        -inf, Float::lowest(), -104, -103.5f, -100, -90, -88, -20, -2, -1, -0.001f,
        -Float::min(), -Float::denorm_min(), -0.0f, 0.0f, Float::denorm_min(), Float::min(),
        0.001f, 1, 2, 16, 17, 17.5f, 18, 100, Float::max(), inf, nan_value};
    std::array<float, input.size()> output{};
    output.fill(-1);
    const ol::Shape shape{1, input.size()};
    const ol::Stride stride{input.size(), 1};
    std::feclearexcept(FE_ALL_EXCEPT);
    CHECK(ol::sigmoid({input.data(), shape, stride, f32},
                      {output.data(), shape, stride, f32}) == ol::Status::Ok);
    CHECK(std::fetestexcept(FE_OVERFLOW | FE_DIVBYZERO | FE_INVALID) == 0);
    for (std::size_t i = 0; i + 1 < input.size(); ++i) {
        const double x = input[i];
        const float y = output[i];
        CHECK(y >= 0.0f && y <= 1.0f);
        CHECK(i == 0 || y >= output[i - 1]);
        if (x == 0.0) {
            CHECK(y == 0.5f);
        } else if (x < -700 || x > 700) {
            CHECK(y == (x < 0 ? 0.0f : 1.0f));
        } else {
            // Compare against the direct double formula, even for subnormal outputs.
            const auto expected = static_cast<float>(1.0 / (1.0 + std::exp(-x)));
            if (expected == 0.0f || expected == 1.0f) {
                CHECK(y == expected);
            } else {
                CHECK(y > 0.0f && y < 1.0f);
                CHECK(y >= std::nextafter(expected, 0.0f) && y <= std::nextafter(expected, 1.0f));
            }
        }
    }
    CHECK(std::isnan(output.back()));
    return true;
}

bool strided_views() {
    const float input[] = {-1, 77, 0, 77, 1, 77, -2};
    const ol::ConstTensorView x{input, {2, 2}, {4, 2}, f32};
    std::array<float, 6> storage{};
    storage.fill(99);
    const ol::TensorView y{storage.data(), {2, 2}, {1, 3}, f32};
    CHECK(ol::relu(x, y) == ol::Status::Ok);
    const std::array<float, 6> expected{0, 1, 99, 0, 0, 99};
    CHECK(storage == expected);
    CHECK(ol::sigmoid(x, y) == ol::Status::Ok);
    CHECK(std::abs(storage[0] - 0.26894142f) < 1e-7f);
    CHECK(std::abs(storage[1] - 0.73105858f) < 1e-7f);
    CHECK(storage[3] == 0.5f && std::abs(storage[4] - 0.11920292f) < 1e-7f);
    CHECK(storage[2] == 99 && storage[5] == 99);
    CHECK(ol::sigmoid(y, y) == ol::Status::Ok);
    CHECK(std::abs(storage[3] - 0.62245933f) < 1e-7f);
    CHECK(storage[2] == 99 && storage[5] == 99);
    return true;
}

bool nchw_views() {
    std::array<float, 8> storage{-inf, -1, -0.0f, 0.0f, 1, 2, Float::max(), inf};
    const ol::TensorView4D x{storage.data(), {2, 2, 1, 2}, f32};
    CHECK(ol::relu(x, x) == ol::Status::Ok);
    const std::array<float, 8> expected{0, 0, 0, 0, 1, 2, Float::max(), inf};
    CHECK(storage == expected);
    std::array<float, 8> output{};
    CHECK(ol::sigmoid(x, {output.data(), x.shape, f32}) == ol::Status::Ok);
    CHECK(storage == expected);
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(output[i] == 0.5f);
    }
    CHECK(std::abs(output[4] - 0.73105858f) < 1e-7f);
    CHECK(std::abs(output[5] - 0.88079708f) < 1e-7f);
    CHECK(output[6] == 1 && output[7] == 1);
    return true;
}

bool invalid_views() {
    const auto invalid = ol::Status::InvalidArgument;
    const auto unsupported = ol::Status::UnsupportedDataType;
    const auto huge = std::numeric_limits<std::size_t>::max();
    std::array<float, 5> data{-1, 2, -3, 4, 5};
    const auto original = data;
    const ol::ConstTensorView x{data.data(), {2, 2}, {2, 1}, f32};
    std::array<float, 4> output{1, 2, 3, 4};
    const auto untouched = output;
    const ol::TensorView y{output.data(), x.shape, x.stride, f32};
    CHECK(ol::relu({nullptr, {0, 2}, {}, f32}, {nullptr, {0, 2}, {}, f32}) == ol::Status::Ok);
    CHECK(ol::relu({nullptr, x.shape, x.stride, f32}, y) == invalid);
    CHECK(ol::sigmoid(x, {nullptr, x.shape, x.stride, f32}) == invalid);
    CHECK(ol::relu(x, {y.data, {1, 4}, {4, 1}, f32}) == invalid);
    CHECK(ol::sigmoid(x, {y.data, x.shape, {0, 1}, f32}) == invalid);
    CHECK(ol::relu(x, {y.data, x.shape, {1, 1}, f32}) == invalid);
    CHECK(ol::sigmoid({x.data, x.shape, {huge, 1}, f32}, y) == invalid);
    alignas(float) unsigned char raw[4 * sizeof(float) + 1]{};
    CHECK(ol::relu({raw + 1, x.shape, x.stride, f32}, y) == invalid);
    CHECK(ol::sigmoid(x, {data.data() + 1, x.shape, x.stride, f32}) == invalid);
    CHECK(ol::relu(x, {data.data(), x.shape, {1, 2}, f32}) == invalid);
    CHECK(ol::relu({x.data, x.shape, x.stride, ol::DType::Int8}, y) == unsupported);
    CHECK(ol::sigmoid(x, {y.data, y.shape, y.stride, ol::DType::Unknown}) == unsupported);
    const ol::Shape4D empty{1, 2, 0, 4};
    CHECK(ol::sigmoid({nullptr, empty, f32}, {nullptr, empty, f32}) == ol::Status::Ok);
    const ol::Shape4D overflow{huge, 2, 1, 1};
    CHECK(ol::relu({x.data, overflow, f32}, {y.data, overflow, f32}) == invalid);
    CHECK(ol::sigmoid({x.data, {1, 2, 1, 2}, f32}, {y.data, {2, 1, 1, 2}, f32}) == invalid);
    CHECK(output == untouched && data == original);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return 1;
    }
    const std::string_view name = argv[1];
    const bool passed = (name == "relu" && relu_values()) ||
                        (name == "sigmoid" && sigmoid_values()) ||
                        (name == "strided" && strided_views()) ||
                        (name == "nchw" && nchw_views()) ||
                        (name == "invalid" && invalid_views());
    return passed ? 0 : 1;
}
