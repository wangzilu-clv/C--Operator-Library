#pragma once

#include <cstddef>
#include <limits>

namespace operator_lib::detail {

// Check one spatial axis before using unsigned window coordinates.
inline bool matches_output_extent(std::size_t input, std::size_t kernel, std::size_t padding,
                                  std::size_t stride, std::size_t dilation, std::size_t output) noexcept {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (input == 0 || kernel == 0 || stride == 0 || dilation == 0 ||
        padding > (limit - input) / 2 || kernel - 1 > (limit - 1) / dilation) {
        return false;
    }
    const auto padded = input + 2 * padding;
    const auto effective = (kernel - 1) * dilation + 1;
    return padded >= effective && output == (padded - effective) / stride + 1;
}

}  // namespace operator_lib::detail
