cmake_minimum_required(VERSION 3.16)
project(OperatorLib LANGUAGES CXX)

include(GNUInstallDirs)

# Public operator entry points and the scalar reference backend.
add_library(operator_lib STATIC
    src/ops/activation.cpp
    src/ops/add.cpp
    src/ops/conv2d.cpp
    src/ops/matmul.cpp
    src/ops/pooling.cpp
    src/ops/resize.cpp
    src/ops/softmax.cpp

    src/backends/reference/activation.cpp
    src/backends/reference/add.cpp
    src/backends/reference/conv2d.cpp
    src/backends/reference/matmul.cpp
    src/backends/reference/pooling.cpp
    src/backends/reference/resize.cpp
    src/backends/reference/softmax.cpp
)
add_library(operator_lib::operator_lib ALIAS operator_lib)
set_target_properties(operator_lib PROPERTIES DEBUG_POSTFIX d)

# Consumers inherit C++17 and the public headers through target_link_libraries.
target_compile_features(operator_lib PUBLIC cxx_std_17)
target_include_directories(operator_lib
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

# As a subdirectory, only contribute the library to the parent project.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    include(CTest)
    if(BUILD_TESTING)
        add_subdirectory(tests)
    endif()

    install(TARGETS operator_lib
        EXPORT OperatorLibTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    )
    install(DIRECTORY include/operator_lib
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp"
    )

    # With no external dependencies the exported targets form the complete package.
    install(EXPORT OperatorLibTargets
        FILE OperatorLibConfig.cmake
        NAMESPACE operator_lib::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/OperatorLib"
    )
endif()
