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
  dflash.cpp
  kernels.hip
  harmony.cpp
  text_runner.cpp
  fq4/kernels/fq4.hip
  fq4/kernels/mm.hip
  fq4/kernels/mv.hip
  fq4/kernels/quant.hip
  fq4/kernels/attn_mg16.hip
  fq4/src/model/qtype.c)
set_source_files_properties(kernels.hip PROPERTIES LANGUAGE HIP)
# FQ4/W4A8 closure (ported from libosmos, parity-proven on gfx1151:
# docs/models/muse-glimmer/PERF-RESEARCH.md). Determinism contract needs
# -ffp-contract=off on exactly these TUs (the library default -O3 stays).
foreach (_fq4_tu fq4/kernels/fq4.hip fq4/kernels/mm.hip
                 fq4/kernels/mv.hip fq4/kernels/quant.hip
                 fq4/kernels/attn_mg16.hip)
  set_source_files_properties(${_fq4_tu} PROPERTIES
    LANGUAGE HIP COMPILE_OPTIONS "-ffp-contract=off")
endforeach()
target_include_directories(gufo_muse_glimmer PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/fq4/include)
target_compile_options(gufo_muse_glimmer PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O2>
  $<$<COMPILE_LANGUAGE:HIP>:-O3;-Wno-unused-command-line-argument>)
target_link_libraries(gufo_muse_glimmer PUBLIC
  gufo_core hip::host roc::hipblas)

# Standalone parity driver (test_fq4_gpu.hip): CPU int32 exact-match +
# 0-ULP M-invariance for the whole FQ4 family. Not linked into gufo.exe.
add_executable(gufo-fq4-test EXCLUDE_FROM_ALL fq4/tests/test_fq4_gpu.hip)
set_source_files_properties(fq4/tests/test_fq4_gpu.hip PROPERTIES LANGUAGE HIP)
set_target_properties(gufo-fq4-test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(gufo-fq4-test PRIVATE gufo_muse_glimmer)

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

# Bit-identity gate for the weight loader (runtime.cpp): reads every bound
# matrix back and compares it against the source-derived expected bytes. A
# manual driver, not a ctest test — it needs the real ~15.7 GB Muse GGUF.
add_executable(gufo-muse-load-test EXCLUDE_FROM_ALL
  ${PROJECT_SOURCE_DIR}/tests/models/muse_glimmer/runtime_load_test.cpp)
set_target_properties(gufo-muse-load-test PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
target_link_libraries(gufo-muse-load-test PRIVATE gufo_muse_glimmer)