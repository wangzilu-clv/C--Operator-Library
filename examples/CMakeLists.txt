cmake_minimum_required(VERSION 3.16)
project(OperatorLibExample LANGUAGES CXX)

find_package(OperatorLib CONFIG REQUIRED)

add_executable(operator_lib_example main.cpp)
target_link_libraries(operator_lib_example PRIVATE operator_lib::operator_lib)
