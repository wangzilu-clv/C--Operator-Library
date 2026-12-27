#include <operator_lib/operator_lib.hpp>

#include <iostream>

int main() {
    namespace ol = operator_lib;
    constexpr auto f32 = ol::DType::Float32;
    const float matrix[] = {1, 2, 3, 4, 5, 6};
    const float vector[] = {1, 2, 3};
    float result[2]{};

    const ol::ConstTensorView a{matrix, {2, 3}, {3, 1}, f32};
    const ol::ConstTensorView b{vector, {3, 1}, {1, 1}, f32};
    const ol::TensorView out{result, {2, 1}, {1, 1}, f32};
    if (ol::matmul(a, b, out) != ol::Status::Ok) {
        std::cerr << "MatMul failed\n";
        return 1;
    }
    std::cout << result[0] << ' ' << result[1] << '\n';
    return result[0] == 14.0f && result[1] == 32.0f ? 0 : 1;
}
