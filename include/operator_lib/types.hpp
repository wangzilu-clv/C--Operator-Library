#pragma once

#include <cstddef>
#include <cstdint>

namespace operator_lib {

enum class DType : std::uint8_t {
    Unknown,
    Float32,
    Int8,
};

enum class Status : std::uint8_t {
    Ok,
    InvalidArgument,
    UnsupportedDataType,
    NotImplemented,
};

struct Shape {
    std::size_t rows = 0;
    std::size_t cols = 0;
};

// Element offsets for advancing one row or one column in a 2D view.
struct Stride {
    std::size_t row = 0;
    std::size_t col = 0;
};

// Borrows read-only storage. Keep it alive while an operator uses the view.
struct ConstTensorView {
    const void* data = nullptr;
    Shape shape{};
    Stride stride{};
    DType dtype = DType::Unknown;
};

// Borrows writable storage with the same layout and lifetime rules.
struct TensorView {
    void* data = nullptr;
    Shape shape{};
    Stride stride{};
    DType dtype = DType::Unknown;

    constexpr operator ConstTensorView() const noexcept {
        return {data, shape, stride, dtype};
    }
};

// Contiguous storage, with the last dimension varying fastest.
struct Shape4D {
    std::size_t n = 0;
    std::size_t c = 0;
    std::size_t h = 0;
    std::size_t w = 0;
};

struct ConstTensorView4D {
    const void* data = nullptr;
    Shape4D shape{};
    DType dtype = DType::Unknown;
};

struct TensorView4D {
    void* data = nullptr;
    Shape4D shape{};
    DType dtype = DType::Unknown;

    constexpr operator ConstTensorView4D() const noexcept {
        return {data, shape, dtype};
    }
};

}  // namespace operator_lib
