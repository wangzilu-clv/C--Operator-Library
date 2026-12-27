#include "backends/reference/resize.hpp"

#include <algorithm>

namespace operator_lib::reference {
namespace {

// Track the quotient and remainder of i * input_size / output_size without
// forming the potentially overflowing product. Both extents fit Float32 buffers.
struct NearestAxis {
    std::size_t input_size;
    std::size_t output_size;
    std::size_t index = 0;
    std::size_t remainder = 0;

    std::size_t next() noexcept {
        const auto current = index;
        remainder += input_size;
        index += remainder / output_size;
        remainder %= output_size;
        return current;
    }
};

void nearest(const float* src, float* dst, std::size_t h, std::size_t w,
             std::size_t oh, std::size_t ow) noexcept {
    NearestAxis rows{h, oh};
    for (std::size_t row = 0; row < oh; ++row) {
        const auto* in_row = src + rows.next() * w;
        NearestAxis cols{w, ow};
        for (std::size_t col = 0; col < ow; ++col) {
            dst[row * ow + col] = in_row[cols.next()];
        }
    }
}

struct LinearSample {
    std::size_t lower;
    std::size_t upper;
    double weight;
};

LinearSample sample(std::size_t i, std::size_t input_size, std::size_t output_size) noexcept {
    const double pos = (static_cast<double>(i) + 0.5) * input_size / output_size - 0.5;
    const auto last = input_size - 1;
    if (pos <= 0.0) {
        return {0, 0, 0.0};
    }
    const auto lower = static_cast<std::size_t>(pos);
    if (lower >= last) {
        return {last, last, 0.0};
    }
    const double weight = pos - lower;
    // An exact sample must not pick up NaN or Inf from a zero-weight neighbor.
    return {lower, weight == 0.0 ? lower : lower + 1, weight};
}

double interpolate(double a, double b, double weight) noexcept {
    return weight == 0.0 ? a : (1.0 - weight) * a + weight * b;
}

void bilinear(const float* src, float* dst, std::size_t h, std::size_t w,
              std::size_t oh, std::size_t ow) noexcept {
    for (std::size_t row = 0; row < oh; ++row) {
        const auto y = sample(row, h, oh);
        const auto* top = src + y.lower * w;
        const auto* bottom = src + y.upper * w;
        for (std::size_t col = 0; col < ow; ++col) {
            const auto x = sample(col, w, ow);
            const double a = interpolate(top[x.lower], top[x.upper], x.weight);
            const double b = interpolate(bottom[x.lower], bottom[x.upper], x.weight);
            dst[row * ow + col] = static_cast<float>(interpolate(a, b, y.weight));
        }
    }
}

}  // namespace

Status resize(ConstTensorView4D input, TensorView4D output, ResizeMode mode) noexcept {
    const auto* x = static_cast<const float*>(input.data);
    auto* y = static_cast<float*>(output.data);
    const auto [n, c, h, w] = input.shape;
    const auto oh = output.shape.h;
    const auto ow = output.shape.w;
    if (h == oh && w == ow) {
        std::copy_n(x, n * c * h * w, y);
        return Status::Ok;
    }
    const auto resize_plane = mode == ResizeMode::Nearest ? nearest : bilinear;
    for (std::size_t plane = 0; plane < n * c; ++plane) {
        resize_plane(x + plane * h * w, y + plane * oh * ow, h, w, oh, ow);
    }
    return Status::Ok;
}

}  // namespace operator_lib::reference
