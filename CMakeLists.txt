cmake_minimum_required(VERSION 3.16)
project(zo_ascendc_kernels LANGUAGES CXX)

set(SOC_VERSION "Ascend910B4" CACHE STRING "Ascend SOC version")
if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(DEFAULT_CANN "$ENV{ASCEND_TOOLKIT_HOME}")
else()
    set(DEFAULT_CANN "/usr/local/Ascend/ascend-toolkit/latest")
endif()
set(ASCEND_CANN_PACKAGE_PATH "${DEFAULT_CANN}" CACHE PATH "CANN toolkit path")
set(RUN_MODE "npu" CACHE STRING "run mode")

set(CMAKE_MODULE_PATH "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake" ${CMAKE_MODULE_PATH})
include(ascendc)

ascendc_library(zo_ascendc_kernels STATIC
    csrc/zo_philox_kernel.cpp
)
