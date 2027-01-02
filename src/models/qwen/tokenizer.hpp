#ifndef GUFO_TOKENIZATION_QWEN_TOKENIZER_HPP_
#define GUFO_TOKENIZATION_QWEN_TOKENIZER_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gufo::core {
class GgufReader;
}

namespace gufo::tokenization {

using TokenId = std::uint32_t;

constexpr TokenId kInvalidTokenId = 0xFFFFFFFFU;

/// Configuration options for the tokenizer encoding pass.
struct TokenizerOptions {
  bool add_bos{false};
  bool add_eos{false};
  bool parse_special_tokens{true};
};

/// Cut point where a prompt extension can resume encoding: byte offset in the
/// input text and the token count covering those bytes. Encoding a suffix that
/// starts at one of these offsets reproduces a full re-encode exactly, because
/// each special-delimited segment is encoded independently.
struct TokenBoundary {
  std::size_t byte_end{0};
  std::size_t token_count{0};
};

struct VocabularyLoadOptions {
  bool eager_decoded_tokens{true};
};

/// Deterministic, zero-allocation-on-query Qwen BPE Tokenizer.
class QwenTokenizer {
public:
  ~QwenTokenizer() = default;

  QwenTokenizer(const QwenTokenizer&) = delete;
  QwenTokenizer& operator=(const QwenTokenizer&) = delete;
  QwenTokenizer(QwenTokenizer&& other) noexcept = default;
  QwenTokenizer& operator=(QwenTokenizer&& other) noexcept = default;

  /// Creates a tokenizer by extracting vocabulary and merges from GGUF
  /// metadata.
  [[nodiscard]] static std::unique_ptr<QwenTokenizer> CreateFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Creates a tokenizer directly from token and merge lists (useful for tests
  /// and custom models).
  [[nodiscard]] static std::unique_ptr<QwenTokenizer> CreateFromVocabulary(
      std::span<const std::string> tokens, std::span<const std::string> merges,
      const std::unordered_map<std::string, TokenId>& special_tokens = {},
      std::string* error_msg = nullptr,
      VocabularyLoadOptions load_options = {});

  /// Encodes a UTF-8 text string into token IDs. When boundaries is given,
  /// records every special-token end as a TokenBoundary cut point.
  [[nodiscard]] std::vector<TokenId> Encode(
      std::string_view text, const TokenizerOptions& options = {},
      std::vector<TokenBoundary>* boundaries = nullptr) const;

  /// Decodes a sequence of token IDs into a UTF-8 string.
  [[nodiscard]] std::string Decode(std::span<const TokenId> tokens) const;

  /// Decodes a single token ID into its string representation.
  [[nodiscard]] std::string_view DecodeToken(TokenId token_id) const noexcept;
  /// Decodes a single token by value. This remains exact when eager decoded
  /// token construction was disabled at load time.
  [[nodiscard]] std::string DecodeTokenCopy(TokenId token_id) const;

  [[nodiscard]] std::size_t GetVocabSize() const noexcept {
    return id_to_token_.size();
  }

  [[nodiscard]] TokenId GetEosTokenId() const noexcept { return eos_token_id_; }
  [[nodiscard]] TokenId GetEndOfTextTokenId() const noexcept {
    return endoftext_token_id_;
  }
  [[nodiscard]] TokenId GetBosTokenId() const noexcept { return bos_token_id_; }
  [[nodiscard]] TokenId GetPadTokenId() const noexcept { return pad_token_id_; }
  [[nodiscard]] bool IsQwen4() const noexcept { return qwen4_; }
  [[nodiscard]] bool IsAgnes() const noexcept { return agnes_; }
  [[nodiscard]] bool IsStopToken(TokenId token) const noexcept {
    return token != kInvalidTokenId &&
           (token == eos_token_id_ || token == endoftext_token_id_ ||
            (qwen4_ && token == pad_token_id_));
  }

  [[nodiscard]] std::optional<TokenId> FindSpecialToken(
      std::string_view token_str) const noexcept;
  [[nodiscard]] bool IsSpecialToken(TokenId id) const noexcept;

private:
  enum class PreTokenizer : std::uint8_t {
    kNone,
    kQwen35,
    kInkling2,
  };

  struct PairHash {
    std::size_t operator()(
        const std::pair<TokenId, TokenId>& p) const noexcept {
      return (static_cast<std::size_t>(p.first) << 32) ^
             static_cast<std::size_t>(p.second);
    }
  };

  /// Merge table entry: the rank that orders merges, and the token the pair
  /// merges into (kInvalidTokenId when the vocabulary has no such token).
  struct Merge {
    std::uint32_t rank;
    TokenId token;
  };

  QwenTokenizer() = default;

  void InitializeByteTokens(bool eager_decoded_tokens = true);
  std::vector<TokenId> BpeMergeChunk(std::string_view chunk) const;
  std::vector<TokenId> BpeEncodeText(std::string_view text) const;

  std::vector<std::string> id_to_token_;
  std::vector<std::string> id_to_decoded_token_;
  std::unordered_map<std::string, TokenId> token_to_id_;
  std::unordered_map<std::pair<TokenId, TokenId>, Merge, PairHash> merge_ranks_;
  std::unordered_map<std::string, TokenId> special_token_to_id_;
  /// Special tokens in one contiguous list, scanned per Encode call.
  std::vector<std::pair<std::string, TokenId>> special_token_list_;
  std::unordered_map<TokenId, bool> is_special_token_;

  std::array<TokenId, 256> byte_tokens_{};
  TokenId bos_token_id_{kInvalidTokenId};
  TokenId eos_token_id_{kInvalidTokenId};
  TokenId endoftext_token_id_{kInvalidTokenId};
  TokenId pad_token_id_{kInvalidTokenId};
  PreTokenizer pre_tokenizer_{PreTokenizer::kNone};
  /// Qwen4 reads a whole pre-tokenized piece as one token before BPE.
  bool ignore_merges_{false};
  bool qwen4_{false};
  bool agnes_{false};
};

}  // namespace gufo::tokenization

#endif  // GUFO_TOKENIZATION_QWEN_TOKENIZER_HPP_
