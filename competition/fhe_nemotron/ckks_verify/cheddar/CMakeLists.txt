# Built inside Cheddar's source tree: modal_cheddar.py copies this directory to <cheddar>/ws5/cheddar and
# gpu/ws5_gpu_verify.cpp to <cheddar>/ws5/gpu, then appends add_subdirectory(ws5/cheddar) to Cheddar's CMakeLists.txt.
# WS5_JSON_DIR holds nlohmann's single-header json.hpp.
find_package(OpenMP REQUIRED)

add_library(ws5_cheddar_session STATIC session/gpu_encode.cu)
target_include_directories(ws5_cheddar_session PUBLIC session ${WS5_JSON_DIR})
target_link_libraries(ws5_cheddar_session PUBLIC cheddar CUDA::cufft)

add_executable(cheddar_bench cheddar_bench.cpp)
target_link_libraries(cheddar_bench PRIVATE ws5_cheddar_session)

# The HEonGPU verifier itself, with heongpu/heongpu.hpp resolved to session/heongpu/heongpu.hpp.
add_executable(cheddar_verify ../gpu/ws5_gpu_verify.cpp)
target_link_libraries(cheddar_verify PRIVATE ws5_cheddar_session OpenMP::OpenMP_CXX)
