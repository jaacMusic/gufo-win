// gufo-muse: Stage-0 load/geometry diagnostics driver for Muse-Glimmer-
// 1.5-30B (mirrors gufo-a3b). Usage: gufo-muse <model.gguf> [--context N]
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

#include "src/core/gguf_reader.hpp"
#include "src/models/muse_glimmer/text_runner.hpp"
#include "src/models/qwen/tokenizer.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: gufo-muse <model.gguf> [--context N] "
                 "[--tokenize TEXT | --tokenize-file PATH]\n";
    return 2;
  }
  gufo::models::muse_glimmer::ServeConfig config;
  for (int i = 2; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--context")
      config.max_context =
          static_cast<std::uint32_t>(std::strtoul(argv[i + 1], nullptr, 10));
  }
  for (int i = 2; i + 1 < argc; ++i) {
    const std::string flag = argv[i];
    if (flag != "--tokenize" && flag != "--tokenize-file")
      continue;
    // Windows argv arrives in the ANSI code page; read UTF-8 test text from a
    // file (--tokenize-file) when it is not ASCII.
    std::string input = argv[i + 1];
    if (flag == "--tokenize-file") {
      std::ifstream in(input, std::ios::binary);
      if (!in) {
        std::cerr << "gufo-muse: cannot open " << input << "\n";
        return 1;
      }
      input.assign(std::istreambuf_iterator<char>(in), {});
    }
    std::string terr;
    auto reader = gufo::core::GgufReader::OpenFile(argv[1], &terr);
    if (reader == nullptr) {
      std::cerr << "gufo-muse: " << terr << "\n";
      return 1;
    }
    auto tok =
        gufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &terr);
    if (tok == nullptr) {
      std::cerr << "gufo-muse: " << terr << "\n";
      return 1;
    }
    const auto ids = tok->Encode(input);
    for (std::size_t k = 0; k < ids.size(); ++k)
      std::cout << (k ? " " : "") << ids[k];
    std::cout << "\n";
    for (auto id : ids)
      std::cout << "[" << tok->DecodeTokenCopy(id) << "]";
    std::cout << "\n";
    return 0;
  }
  std::string error;
  auto runner =
      gufo::models::muse_glimmer::CreateTextRunner(argv[1], config, &error);
  if (runner == nullptr) {
    std::cerr << "gufo-muse: " << error << "\n";
    return 1;
  }
  const auto descriptor = runner->Descriptor();
  std::cout << "model:       " << descriptor.model_id << "\n"
            << "state_abi:   " << descriptor.state_abi << "\n"
            << "max_context: " << descriptor.max_context << "\n"
            << "stage:       1 (text-only runtime; DFlash-2 and vision "
               "follow)\n";
  return 0;
}
