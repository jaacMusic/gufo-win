#include "src/models/qwen38_flash_next/prompt_lookup.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace qfn = gufo::models::qwen38_flash_next;
using Lookup = qfn::PromptLookup;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::vector<std::int32_t> Range(std::int32_t first, std::size_t count) {
  std::vector<std::int32_t> out(count);
  for (std::size_t i = 0; i < count; ++i)
    out[i] = first + static_cast<std::int32_t>(i);
  return out;
}

// A copied passage is proposed once the context repeats kMinMatch tokens of
// it; the proposal continues where the earlier copy continued.
void CheckCopy() {
  auto committed = Range(1000, 40);  // the "file"
  const auto noise = Range(5000, 7);
  committed.insert(committed.end(), noise.begin(), noise.end());
  // The answer starts quoting the file: 10 committed + anchor + one draft.
  committed.insert(committed.end(), committed.begin() + 5,
                   committed.begin() + 15);
  Lookup lookup;
  lookup.Extend(committed);
  const std::vector<std::int32_t> tail = {1015, 1016};
  const auto match = lookup.Find(committed, tail);
  Require(match.length == 12, "a 12-token copy was not matched in full");
  Require(match.start == 17 && committed[match.start] == 1017,
          "the proposal does not continue the copied passage");
  // One token shorter is below the gate.
  const std::vector<std::int32_t> short_tail = {1015};
  Require(lookup.Find(committed, short_tail).length == 0,
          "an 11-token match passed the 12-token gate");
}

// Several earlier occurrences of the key: the one matching furthest back
// wins, not merely the most recent.
void CheckLongestWins() {
  std::vector<std::int32_t> committed;
  const auto a = Range(100, 20);  // occurrence with a long shared history
  committed.insert(committed.end(), a.begin(), a.end());
  committed.push_back(7);
  // A later occurrence of the last three tokens (117 118 119) with a
  // different history and continuation.
  committed.insert(committed.end(), {900, 901, 117, 118, 119, 8});
  // Context: the long history again.
  committed.insert(committed.end(), a.begin(), a.begin() + 17);
  Lookup lookup;
  lookup.Extend(committed);
  const std::vector<std::int32_t> tail = {117, 118, 119};
  const auto match = lookup.Find(committed, tail);
  Require(match.length >= 12 && committed[match.start] == 7,
          "the longest-matching occurrence was not chosen");
}

// Incremental indexing equals indexing everything at once; a shorter
// history (a reset session) restarts the index.
void CheckIncremental() {
  auto committed = Range(1, 30);
  committed.insert(committed.end(), committed.begin(), committed.begin() + 20);
  Lookup whole;
  whole.Extend(committed);
  Lookup steps;
  for (std::size_t n = 1; n <= committed.size(); n += 3) {
    steps.Extend(std::span<const std::int32_t>(committed).first(n));
  }
  steps.Extend(committed);
  const std::vector<std::int32_t> tail = {21};
  const auto a = whole.Find(committed, tail);
  const auto b = steps.Find(committed, tail);
  Require(a.length == b.length && a.start == b.start && a.length >= 12,
          "incremental indexing differs from a full build");
  const auto fresh = Range(500, 10);
  steps.Extend(fresh);
  Require(steps.Find(fresh, tail).length == 0,
          "a shorter history kept old keys");
}

void CheckNoMatch() {
  const auto committed = Range(1, 100);
  Lookup lookup;
  lookup.Extend(committed);
  const std::vector<std::int32_t> tail = {7, 8, 9};
  Require(lookup.Find(committed, tail).length == 0,
          "a context without history of its own tokens matched");
  Require(Lookup{}.Find(committed, tail).length == 0, "an empty index matched");
}

// Structured copy: the prompt lists entries U P1..P6 X_i S <break>; the answer
// writes T.. Q P1..P6 X_i S E1 E2 <break> per entry (Q differs from U, as a
// quote fused with the path's first segment does). A copy of the answer's
// previous line splices in the next entry where that line had its own.
void CheckSplice() {
  constexpr std::int32_t kBreak = 9, kS = 8, kE1 = 7, kE2 = 6, kU = 5, kQ = 4;
  const auto is_break = [](std::int32_t t) { return t == kBreak; };
  const auto is_blank = [](std::int32_t) { return false; };
  const auto prefix = Range(100, 6);
  const auto tmpl = Range(200, 4);
  // The list follows a line break.
  std::vector<std::int32_t> committed = {1, 2, kBreak};
  for (std::int32_t i = 0; i < 4; ++i) {
    committed.push_back(kU);
    committed.insert(committed.end(), prefix.begin(), prefix.end());
    committed.push_back(300 + i);
    committed.push_back(kS);
    committed.push_back(kBreak);
  }
  Lookup lookup;
  lookup.BeginRequest();
  const std::size_t request = committed.size();
  Require(!lookup.Step(request), "a request's first step copied");
  const std::size_t line0 = committed.size();
  committed.insert(committed.end(), tmpl.begin(), tmpl.end());
  committed.push_back(kQ);
  committed.insert(committed.end(), prefix.begin(), prefix.end());
  committed.push_back(300);
  committed.push_back(kS);
  committed.push_back(kE1);
  committed.push_back(kE2);
  committed.push_back(kBreak);
  lookup.Extend(committed);
  std::vector<std::int32_t> out;
  // A copy of line 0 from its template start: entry 1 replaces entry 0.
  Require(lookup.Splice(committed, line0, 16, is_break, is_blank, out),
          "no splice of the next entry");
  std::vector<std::int32_t> want(tmpl.begin(), tmpl.end());
  want.push_back(kQ);
  want.insert(want.end(), prefix.begin(), prefix.end());
  want.push_back(301);
  want.push_back(kS);
  want.push_back(kE1);
  want.push_back(kE2);
  want.push_back(kBreak);
  Require(out == want, "the splice is not template, entry 1, template");
  // The limit bounds the proposal.
  Require(lookup.Splice(committed, line0, 8, is_break, is_blank, out) &&
              out.size() == 8,
          "the splice exceeded its limit");
  // A source in the prompt, or a window without a field, keeps the plain copy.
  Require(
      !lookup.Splice(committed, 3, 16, is_break, is_blank, out) && out.empty(),
      "a prompt source was spliced");
  Require(!lookup.Splice(committed, line0, 4, is_break, is_blank, out),
          "a window without a whole field was spliced");
  // A blank shared prefix (indentation) does not make a list.
  const auto all_blank = [&](std::int32_t t) {
    return t == kU || t == kQ || (t >= 100 && t < 106);
  };
  Require(!lookup.Splice(committed, line0, 16, is_break, all_blank, out),
          "a blank shared prefix was spliced");
}

// Prompt lines whose text before the run is longer than kSpliceMaxField
// (minified JSON, base64) are not walked back to their start, nor spliced.
void CheckSpliceLongLine() {
  constexpr std::int32_t kBreak = 9, kS = 8;
  const auto is_break = [](std::int32_t t) { return t == kBreak; };
  const auto is_blank = [](std::int32_t) { return false; };
  const auto lead = Range(500, Lookup::kSpliceMaxField + 6);
  const auto prefix = Range(100, 6);
  std::vector<std::int32_t> committed = {1, 2, kBreak};
  for (std::int32_t i = 0; i < 4; ++i) {
    committed.insert(committed.end(), lead.begin(), lead.end());
    committed.insert(committed.end(), prefix.begin(), prefix.end());
    committed.push_back(300 + i);
    committed.push_back(kS);
    committed.push_back(kBreak);
  }
  Lookup lookup;
  lookup.BeginRequest();
  Require(!lookup.Step(committed.size()), "a request's first step copied");
  const std::size_t line0 = committed.size();
  committed.insert(committed.end(), prefix.begin(), prefix.end());
  committed.push_back(300);
  committed.push_back(kS);
  committed.push_back(kBreak);
  lookup.Extend(committed);
  std::vector<std::int32_t> out;
  Require(!lookup.Splice(committed, line0, 16, is_break, is_blank, out),
          "a line longer than kSpliceMaxField before the run was spliced");
}

int main() {
  try {
    CheckCopy();
    CheckLongestWins();
    CheckIncremental();
    CheckNoMatch();
    CheckSplice();
    CheckSpliceLongLine();
  } catch (const std::exception& e) {
    std::cerr << "prompt_lookup_test: " << e.what() << "\n";
    return 1;
  }
  std::cout << "prompt_lookup_test: ok\n";
  return 0;
}
