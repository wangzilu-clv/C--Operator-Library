#include "backends/reference/conv2d.hpp"

namespace operator_lib::reference {

Status conv2d(ConstTensorView4D input, ConstTensorView4D weights,
              TensorView4D output, const Conv2DParams& params) noexcept {
    const auto* x = static_cast<const float*>(input.data);
    const auto* filter = static_cast<const float*>(weights.data);
    auto* y = static_cast<float*>(output.data);
    const auto [batches, cin, height, width] = input.shape;
    const auto [kernel, padding, stride, dilation, groups] = params;
    const auto cout = output.shape.c;
    const auto inputs_per_group = cin / groups;
    const auto outputs_per_group = cout / groups;
    const auto oh = output.shape.h;
    const auto ow = output.shape.w;

    for (std::size_t n = 0; n < batches; ++n) {
        for (std::size_t oc = 0; oc < cout; ++oc) {
            // Input channels are global in NCHW but local to the group in the weights.
            const auto group = oc / outputs_per_group;
            const auto first_ic = group * inputs_per_group;
            const auto* group_input = x + (n * cin + first_ic) * height * width;
            const auto* oc_filter = filter + oc * inputs_per_group * kernel.rows * kernel.cols;
            auto* out_plane = y + (n * cout + oc) * oh * ow;
            for (std::size_t row = 0; row < oh; ++row) {
                for (std::size_t col = 0; col < ow; ++col) {
                    float sum = 0.0f;
                    for (std::size_t ic = 0; ic < inputs_per_group; ++ic) {
                        const auto* plane = group_input + ic * height * width;
                        const auto* k = oc_filter + ic * kernel.rows * kernel.cols;
                        for (std::size_t ky = 0; ky < kernel.rows; ++ky) {
                            // Work in padded coordinates until the bounds check passes.
                            const auto py = row * stride.rows + ky * dilation.rows;
                            if (py < padding.rows || py - padding.rows >= height) {
                                continue;
                            }
                            const auto* in_row = plane + (py - padding.rows) * width;
                            for (std::size_t kx = 0; kx < kernel.cols; ++kx) {
                                const auto px = col * stride.cols + kx * dilation.cols;
                                if (px < padding.cols || px - padding.cols >= width) {
                                    continue;
                                }
                                sum += in_row[px - padding.cols] * k[ky * kernel.cols + kx];
                            }
                        }
                    }
                    out_plane[row * ow + col] = sum;
                }
            }
        }
    }
    return Status::Ok;
}

}  // namespace operator_lib::reference
