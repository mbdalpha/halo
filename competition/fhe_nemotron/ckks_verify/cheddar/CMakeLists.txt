# Built inside Cheddar's source tree: modal_cheddar.py copies this directory to <cheddar>/ws5/cheddar and
# gpu/ws5_gpu_verify.cpp and gpu/ws5_jit.hpp to <cheddar>/ws5/gpu, then appends add_subdirectory(ws5/cheddar) to
# Cheddar's CMakeLists.txt.
# WS5_JSON_DIR holds nlohmann's single-header json.hpp.
find_package(OpenMP REQUIRED)

add_library(ws5_cheddar_session STATIC session/gpu_encode.cu)
target_include_directories(ws5_cheddar_session PUBLIC session ${WS5_JSON_DIR})
target_link_libraries(ws5_cheddar_session PUBLIC cheddar CUDA::cufft)

add_executable(cheddar_bench cheddar_bench.cpp)
target_link_libraries(cheddar_bench PRIVATE ws5_cheddar_session)

add_executable(overnight_bench overnight_bench.cpp)
target_link_libraries(overnight_bench PRIVATE ws5_cheddar_session)

# The HEonGPU verifier itself, with heongpu/heongpu.hpp resolved to session/heongpu/heongpu.hpp and its just-in-time
# diagonals (gpu/ws5_jit.hpp) implemented on Cheddar.
add_executable(cheddar_verify ../gpu/ws5_gpu_verify.cpp session/ws5_jit.cu)
target_include_directories(cheddar_verify PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../gpu)
target_link_libraries(cheddar_verify PRIVATE ws5_cheddar_session OpenMP::OpenMP_CXX)

# The verifier at an earlier commit, against the same session, for before/after runs in one container: built when
# modal_cheddar.py copies its source to <cheddar>/ws5/base (WS5_BASE_SOURCE).
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../base/ws5_gpu_verify.cpp)
  add_executable(cheddar_verify_base ../base/ws5_gpu_verify.cpp session/ws5_jit.cu)
  target_include_directories(cheddar_verify_base PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../gpu)
  target_link_libraries(cheddar_verify_base PRIVATE ws5_cheddar_session OpenMP::OpenMP_CXX)
endif()
