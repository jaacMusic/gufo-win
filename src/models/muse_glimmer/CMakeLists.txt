# Muse-Glimmer-1.5-30B (GGUF arch muse-glimmer): Stage-1 runtime — GGUF
# geometry bind, VRAM weight binding, the 52-layer forward, the inkling2
# tokenizer wiring and the Harmony/ATEM chat renderer. gufo.exe links it when
# GUFO_WITH_MUSE is on (root CMakeLists); gufo-muse is the load/geometry and
# tokenizer diagnostics driver (mirrors gufo-a3b). DFlash-2 drafting and
# vision land in later stages (docs/models/muse-glimmer/PORT-PLAN.md).
if (NOT ENGINE_ENABLE_HIP)
  return()
endif()

add_library(gufo_muse_glimmer STATIC EXCLUDE_FROM_ALL
  engine.cpp
  runtime.cpp
  kernels.hip
  harmony.cpp
  text_runner.cpp)
set_source_files_properties(kernels.hip PROPERTIES LANGUAGE HIP)
target_compile_options(gufo_muse_glimmer PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O2>
  $<$<COMPILE_LANGUAGE:HIP>:-O3;-Wno-unused-command-line-argument>)
target_link_libraries(gufo_muse_glimmer PUBLIC
  gufo_core hip::host roc::hipblas)

# text_model_runner.cpp and continuation_cache.cpp are compiled per-target in
# this repo (neither is part of gufo_core); the driver needs them to resolve
# the TextModelRunner default virtuals its Runner vftable references.
add_executable(gufo-muse EXCLUDE_FROM_ALL
  main.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/text_model_runner.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/continuation_cache.cpp
  ${PROJECT_SOURCE_DIR}/src/cli/serve/continuation_disk_store.cpp)
# Next to gufo.exe, where build.ps1 stages the ROCm and vcpkg DLLs.
set_target_properties(gufo-muse PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_compile_options(gufo-muse PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O2>)
target_link_libraries(gufo-muse PRIVATE gufo_muse_glimmer gufo_logging)