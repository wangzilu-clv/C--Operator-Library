#include "operator_lib/add.hpp"
#include "common/broadcast.hpp"
#include "common/tensor_offset.hpp"

#include <array>
#include <cstdio>
#include <limits>

namespace ol = operator_lib;

static_assert(ol::detail::tensor_offset({7, 2}, 2, 3) == 20);
static_assert(ol::detail::tensor_offset({0, 2}, 4, 3) == 6);
static_assert(ol::detail::tensor_offset({7, 0}, 2, 3) == 14);

namespace {

static_assert(ol::detail::matches_broadcast_shape({2, 1}, {1, 3}, {2, 3}));
static_assert(ol::detail::matches_broadcast_shape({1, 3}, {0, 1}, {0, 3}));
static_assert(!ol::detail::matches_broadcast_shape({2, 3}, {2, 4}, {2, 4}));
static_assert(!ol::detail::matches_broadcast_shape({1, 3}, {1, 3}, {2, 3}));

constexpr auto row_stride = ol::detail::broadcast_stride({nullptr, {1, 3}, {8, 2}});
constexpr auto col_stride = ol::detail::broadcast_stride({nullptr, {2, 1}, {4, 1}});
static_assert(row_stride.row == 0 && row_stride.col == 2);
static_assert(col_stride.row == 4 && col_stride.col == 0);

constexpr auto f32 = ol::DType::Float32;

bool check_sum(ol::ConstTensorView lhs, ol::ConstTensorView rhs,
               const std::array<float, 6>& expected) {
    std::array<float, 6> result{};
    const ol::TensorView out{result.data(), {2, 3}, {3, 1}, f32};
    return ol::add(lhs, rhs, out) == ol::Status::Ok && result == expected;
}

}  // namespace

#define CHECK(expr)                                                     \
    do {                                                                \
        if (!(expr)) {                                                  \
            std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #expr); \
            return 1;                                                   \
        }                                                               \
    } while (false)

int main() {
    const float matrix_data[] = {1, 2, 3, -99, 4, 5, 6};
    const float row_data[] = {10, -99, 20, -99, 30};
    const float col_data[] = {100, 200};
    const float scalar_data = -0.5f;
    const ol::ConstTensorView matrix{matrix_data, {2, 3}, {4, 1}, f32};
    const ol::ConstTensorView row{row_data, {1, 3}, {6, 2}, f32};
    const ol::ConstTensorView col{col_data, {2, 1}, {1, 1}, f32};
    const ol::ConstTensorView scalar{&scalar_data, {1, 1}, {1, 1}, f32};

    CHECK(check_sum(matrix, matrix, {2, 4, 6, 8, 10, 12}));
    CHECK(check_sum(matrix, row, {11, 22, 33, 14, 25, 36}));
    CHECK(check_sum(col, matrix, {101, 102, 103, 204, 205, 206}));
    CHECK(check_sum(scalar, matrix, {0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f}));
    CHECK(check_sum(row, col, {110, 120, 130, 210, 220, 230}));
    CHECK(check_sum(col, row, {110, 120, 130, 210, 220, 230}));

    // Column-major output with padding between columns.
    std::array<float, 8> storage{};
    storage.fill(-1);
    const ol::TensorView out{storage.data(), {2, 3}, {1, 3}, f32};
    CHECK(ol::add(matrix, scalar, out) == ol::Status::Ok);
    const std::array<float, 8> expected{0.5f, 3.5f, -1, 1.5f, 4.5f, -1, 2.5f, 5.5f};
    CHECK(storage == expected);

    const ol::ConstTensorView empty{nullptr, {0, 3}, {}, f32};
    CHECK(ol::add(empty, row, {nullptr, {0, 3}, {}, f32}) == ol::Status::Ok);
    CHECK(ol::add(empty, row, out) == ol::Status::InvalidArgument);
    CHECK(ol::add(row, row, out) == ol::Status::InvalidArgument);
    CHECK(ol::add(matrix, {col_data, {1, 2}, {2, 1}, f32}, out) == ol::Status::InvalidArgument);
    CHECK(ol::add(matrix, {nullptr, {1, 1}, {1, 1}, f32}, out) == ol::Status::InvalidArgument);
    CHECK(ol::add(matrix, {row_data, {1, 3}, {1, 0}, f32}, out) == ol::Status::InvalidArgument);
    CHECK(ol::add(matrix, row, {storage.data(), {2, 3}, {2, 1}, f32}) == ol::Status::InvalidArgument);
    auto invalid = matrix;
    invalid.stride.row = std::numeric_limits<std::size_t>::max();
    CHECK(ol::add(invalid, row, out) == ol::Status::InvalidArgument);
    invalid = matrix;
    invalid.dtype = ol::DType::Int8;
    CHECK(ol::add(invalid, row, out) == ol::Status::UnsupportedDataType);
    CHECK(storage == expected);
    return 0;
}
