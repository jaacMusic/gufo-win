// gufo-muse: Stage-0 load/geometry diagnostics driver for Muse-Glimmer-
// 1.5-30B (mirrors gufo-a3b). Usage: gufo-muse <model.gguf> [--context N]
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>

#include "src/models/muse_glimmer/text_runner.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: gufo-muse <model.gguf> [--context N]\n";
    return 2;
  }
  gufo::models::muse_glimmer::ServeConfig config;
  for (int i = 2; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--context")
      config.max_context =
          static_cast<std::uint32_t>(std::strtoul(argv[i + 1], nullptr, 10));
  }
  std::string error;
  auto runner = gufo::models::muse_glimmer::CreateTextRunner(
      argv[1], config, &error);
  if (runner == nullptr) {
    std::cerr << "gufo-muse: " << error << "\n";
    return 1;
  }
  const auto descriptor = runner->Descriptor();
  std::cout << "model:       " << descriptor.model_id << "\n"
            << "state_abi:   " << descriptor.state_abi << "\n"
            << "max_context: " << descriptor.max_context << "\n"
            << "stage:       0 (geometry bound; generation arrives in "
               "Stage 1)\n";
  return 0;
}
