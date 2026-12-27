#pragma once

#include "operator_lib/types.hpp"

#include <initializer_list>
#include <limits>
#include <numeric>

namespace operator_lib::detail {

// A zero result means an empty tensor or a byte count that would overflow.
inline std::size_t float32_buffer_bytes(Shape4D shape) noexcept {
    std::size_t bytes = sizeof(float);
    for (const auto extent : {shape.n, shape.c, shape.h, shape.w}) {
        if (extent == 0 || extent > std::numeric_limits<std::size_t>::max() / bytes) {
            return 0;
        }
        bytes *= extent;
    }
    return bytes;
}

inline bool valid_storage_span(const void* data, std::size_t bytes) noexcept {
    const auto start = reinterpret_cast<std::uintptr_t>(data);
    return data && bytes != 0 && start % alignof(float) == 0 &&
           bytes - 1 <= std::numeric_limits<std::uintptr_t>::max() - start;
}

// Both byte spans must be nonempty.
inline bool buffers_overlap(const void* a, std::size_t a_bytes,
                            const void* b, std::size_t b_bytes) noexcept {
    const auto start_a = reinterpret_cast<std::uintptr_t>(a);
    const auto start_b = reinterpret_cast<std::uintptr_t>(b);
    return start_a <= start_b ? start_b - start_a < a_bytes : start_a - start_b < b_bytes;
}

// Checks layout arithmetic. The caller still owns the storage and its capacity.
inline bool valid_float32_layout(ConstTensorView view) noexcept {
    const auto [rows, cols] = view.shape;
    if (rows == 0 || cols == 0) {
        return true;
    }
    const auto [row_stride, col_stride] = view.stride;
    if (!view.data || row_stride == 0 || col_stride == 0) {
        return false;
    }

    // Check the last element's offset without overflowing either product or sum.
    constexpr auto max_offset = std::numeric_limits<std::size_t>::max() / sizeof(float) - 1;
    return rows - 1 <= max_offset / row_stride &&
           cols - 1 <= (max_offset - (rows - 1) * row_stride) / col_stride;
}

inline bool valid_float32_output(TensorView output) noexcept {
    if (!valid_float32_layout(output)) {
        return false;
    }
    if (output.shape.rows <= 1 || output.shape.cols <= 1) {
        return true;
    }
    const auto [row_stride, col_stride] = output.stride;
    const auto divisor = std::gcd(row_stride, col_stride);
    // The smallest collision spans col_stride/divisor rows and row_stride/divisor columns.
    return output.shape.rows <= col_stride / divisor ||
           output.shape.cols <= row_stride / divisor;
}

}  // namespace operator_lib::detail
