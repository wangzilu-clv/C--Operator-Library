# Each executable runs either a single test or one named case per argument.
function(operator_lib_add_test name)
    set(target "operator_lib_${name}_test")
    add_executable(${target} "${name}_test.cpp")
    target_link_libraries(${target} PRIVATE operator_lib::operator_lib)

    if(ARGC EQUAL 1)
        add_test(NAME "operator_lib.${name}" COMMAND ${target})
    else()
        foreach(case_name IN LISTS ARGN)
            add_test(NAME "operator_lib.${name}.${case_name}" COMMAND ${target} "${case_name}")
        endforeach()
    endif()
endfunction()

operator_lib_add_test(public_headers)
operator_lib_add_test(activation relu sigmoid strided nchw invalid)
operator_lib_add_test(add)
operator_lib_add_test(conv2d
    kernel_1x1 kernel_3x3 padding stride_2 dilation mixed_axes
    grouped depthwise depthwise_multiplier invalid invalid_groups
)
operator_lib_add_test(matmul)
operator_lib_add_test(pooling
    basic max_padding average_padding include_pad single_pixel rectangular floating_point invalid
)
operator_lib_add_test(resize
    nearest bilinear downsample mixed_axes singleton nchw floating_point invalid
)
operator_lib_add_test(softmax large small equal long_axis strided nchw nonfinite invalid)

# Only the Add test directly exercises private broadcast and offset helpers.
target_include_directories(operator_lib_add_test PRIVATE "${PROJECT_SOURCE_DIR}/src")
