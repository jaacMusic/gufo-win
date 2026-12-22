// Muse-Glimmer Harmony/ATEM chat rendering (see harmony.hpp).
//
// Hand-coded renderer for the jinja template embedded in the GGUF
// (tokenizer.chat_template): roles <|start|>user|assistant|system|tool with
// <|message|>/<|eot|>/<|eom|>, to=self reasoning blocks, <atem:function_calls>
// tool calls, and the tool/recipient system header. Caller-supplied text is
// neutralised the template's way: "<|" -> "< |", "<image>" -> "< image>",
// "<video>" -> "< video>".
#include "src/models/muse_glimmer/harmony.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace gufo::models::muse_glimmer {
namespace {

using tokenization::ChatMessage;
using tokenization::ChatRole;

std::string ReplaceAll(std::string s, std::string_view from,
                       std::string_view to) {
  if (from.empty())
    return s;
  std::size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
  return s;
}

// The template's esc() macro.
std::string Esc(std::string s) {
  s = ReplaceAll(std::move(s), "<|", "< |");
  s = ReplaceAll(std::move(s), "<image>", "< image>");
  return ReplaceAll(std::move(s), "<video>", "< video>");
}

// esc_header: esc plus control newlines collapsed to spaces.
std::string EscHeader(std::string s) {
  s = Esc(std::move(s));
  s = ReplaceAll(std::move(s), "\r", " ");
  return ReplaceAll(std::move(s), "\n", " ");
}

// esc_attr: esc_header plus XML entity escapes (& first, so the entities the
// later replacements introduce stay intact).
std::string EscAttr(std::string s) {
  s = EscHeader(std::move(s));
  s = ReplaceAll(std::move(s), "&", "&amp;");
  s = ReplaceAll(std::move(s), "\"", "&quot;");
  s = ReplaceAll(std::move(s), "'", "&#39;");
  s = ReplaceAll(std::move(s), "<", "&lt;");
  return ReplaceAll(std::move(s), ">", "&gt;");
}

std::string Trim(std::string s) {
  const auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
  std::size_t begin = 0;
  while (begin < s.size() && is_space(static_cast<unsigned char>(s[begin])))
    ++begin;
  std::size_t end = s.size();
  while (end > begin && is_space(static_cast<unsigned char>(s[end - 1])))
    --end;
  return s.substr(begin, end - begin);
}

// Python json.dumps string encoding (ensure_ascii=True): the jinja tojson
// filter's string form.
std::string PyDumpString(std::string_view s) {
  std::string out = "\"";
  for (std::size_t i = 0; i < s.size();) {
    const unsigned char b = static_cast<unsigned char>(s[i]);
    if (b < 0x80) {
      switch (b) {
        case '"':
          out += "\\\"";
          break;
        case '\\':
          out += "\\\\";
          break;
        case '\b':
          out += "\\b";
          break;
        case '\f':
          out += "\\f";
          break;
        case '\n':
          out += "\\n";
          break;
        case '\r':
          out += "\\r";
          break;
        case '\t':
          out += "\\t";
          break;
        default:
          if (b < 0x20) {
            static constexpr char kHex[] = "0123456789abcdef";
            out += "\\u00";
            out += kHex[b >> 4];
            out += kHex[b & 0xF];
          } else {
            out += static_cast<char>(b);
          }
      }
      ++i;
      continue;
    }
    // Decode the UTF-8 sequence to a code point.
    std::size_t length = (b & 0xE0) == 0xC0   ? 2
                         : (b & 0xF0) == 0xE0 ? 3
                         : (b & 0xF8) == 0xF0 ? 4
                                              : 0;
    if (length == 0 || i + length > s.size()) {  // invalid: replacement char
      out += "\\ufffd";
      ++i;
      continue;
    }
    unsigned cp = b & (0x7F >> length);
    for (std::size_t j = 1; j < length; ++j)
      cp = (cp << 6) | (s[i + j] & 0x3F);
    i += length;
    static constexpr char kHex[] = "0123456789abcdef";
    if (cp < 0x10000) {
      out += "\\u";
      out += kHex[(cp >> 12) & 0xF];
      out += kHex[(cp >> 8) & 0xF];
      out += kHex[(cp >> 4) & 0xF];
      out += kHex[cp & 0xF];
    } else {
      const unsigned v = cp - 0x10000;
      const unsigned hi = 0xD800 + (v >> 10);
      const unsigned lo = 0xDC00 + (v & 0x3FF);
      out += "\\u";
      out += kHex[(hi >> 12) & 0xF];
      out += kHex[(hi >> 8) & 0xF];
      out += kHex[(hi >> 4) & 0xF];
      out += kHex[hi & 0xF];
      out += "\\u";
      out += kHex[(lo >> 12) & 0xF];
      out += kHex[(lo >> 8) & 0xF];
      out += kHex[(lo >> 4) & 0xF];
      out += kHex[lo & 0xF];
    }
  }
  out += "\"";
  return out;
}

// Python json.dumps of a parsed value: insertion order kept (no sort_keys),
// ", " item and ": " key separators, ensure_ascii. Numbers keep the client's
// spelling (kAsParsed), which is what a replayed turn needs.
std::string PyDump(const json::Value& v) {
  using json::Value;
  switch (v.type()) {
    case Value::Type::kNull:
      return "null";
    case Value::Type::kBool:
      return v.as_bool() ? "true" : "false";
    case Value::Type::kNumber:
      return v.dump(Value::Numbers::kAsParsed);
    case Value::Type::kString:
      return PyDumpString(v.str());
    case Value::Type::kArray: {
      std::string out = "[";
      for (std::size_t i = 0; i < v.items().size(); ++i) {
        if (i != 0)
          out += ", ";
        out += PyDump(v.items()[i]);
      }
      return out + "]";
    }
    default: {
      std::string out = "{";
      for (std::size_t i = 0; i < v.members().size(); ++i) {
        if (i != 0)
          out += ", ";
        out += PyDumpString(v.members()[i].first) + ": " +
               PyDump(v.members()[i].second);
      }
      return out + "}";
    }
  }
}

// fn_line's schema value: empty objects become the fixed empty schema,
// objects without additionalProperties gain it, everything else dumps as-is.
std::string ParamSchema(const tokenization::ChatTool& tool,
                        std::string* error) {
  json::Value parsed;
  try {
    parsed = json::parse(tool.parameters_json);
  } catch (const std::exception& e) {
    *error = std::string("tool '") + tool.name +
             "' has an unparsable parameters schema: " + e.what();
    return "{}";
  }
  if (!parsed.is_object() || parsed.empty())
    return "{\"type\": \"object\", \"properties\": {}, "
           "\"additionalProperties\": false}";
  if (parsed.contains("additionalProperties"))
    return PyDump(parsed);
  std::string dumped = PyDump(parsed);
  // (p | tojson)[:-1] ~ ', "additionalProperties": false}'
  dumped.pop_back();
  return dumped + ", \"additionalProperties\": false}";
}

std::string RenderAtem(const ChatMessage::ToolCall& call) {
  std::string out = "<atem:function_calls>\n<atem:invoke name=\"";
  out += EscAttr(call.name);
  out += "\">\n";
  for (const auto& arg : call.arguments) {
    out += "<atem:parameter name=\"";
    out += EscAttr(arg.name);
    out += "\">";
    if (arg.is_string) {
      out += Esc(arg.value);
    } else if (!arg.value.empty() &&
               (arg.value.front() == '{' || arg.value.front() == '[')) {
      // Containers re-serialize through the template's tojson.
      try {
        out += Esc(PyDump(json::parse(arg.value)));
      } catch (const std::exception&) {
        out += Esc(arg.value);
      }
    } else {
      out += Esc(arg.value);  // numbers, true/false, null pass through
    }
    out += "</atem:parameter>\n";
  }
  out += "</atem:invoke>\n</atem:function_calls>";
  return out;
}

std::string RenderToolDefs(const std::vector<tokenization::ChatTool>& tools,
                           std::string* error) {
  std::string meta;
  std::string fns;
  for (const auto& tool : tools) {
    // The template's quirk for the first plain function: an empty metadata
    // entry precedes the real ones.
    if (meta.empty())
      meta = "\n{\"name\": \"\", \"description\": \"\"}";
    fns += "\n{\"name\": " + Esc(PyDumpString(tool.name));
    fns += ", \"description\": " + Esc(PyDumpString(tool.description));
    fns += ", \"parameters\": " + Esc(ParamSchema(tool, error)) + "}";
  }
  std::string out;
  out +=
      "In this environment you have access to a set of tools you can use "
      "to answer the user's question.\n\n";
  out +=
      "You can invoke a function by writing a \"<atem:function_calls>\" "
      "block like the following:\n";
  out +=
      "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
      "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE"
      "</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n";
  out +=
      "String and scalar parameters should be specified as is, while "
      "lists and objects should use JSON format. Note that spaces for "
      "string values are not stripped. The output is not expected to be "
      "valid XML and is parsed with regular expressions.\n";
  out += "Here are the functions available in JSONSchema format:\n";
  out += "// Tool metadata" + meta + "\n// Function schemas" + fns;
  out += "\n\n";
  out +=
      "Here are examples of how to call functions in the tool set. To "
      "make parallel tool calls, emit each call as its own message (one "
      "tool call per message) in consecutive messages, as shown below:\n";
  out +=
      "(If the tool namespace is not specified, invoke the function "
      "directly as `example_function_name_1` rather than "
      "`example_tool_name_1.example_function_name_1`)\n\n";
  out += "to=example_tool_name_1.example_function_name_1\n\n";
  out +=
      "<atem:function_calls>\n<atem:invoke name="
      "\"example_tool_name_1.example_function_name_1\">\n";
  out +=
      "<atem:parameter name=\"example_parameter_1\">value_1"
      "</atem:parameter>\n";
  out += "</atem:invoke>\n</atem:function_calls>\n\n";
  out += "to=example_tool_name_2.example_function_name_2\n\n";
  out +=
      "<atem:function_calls>\n<atem:invoke name="
      "\"example_tool_name_2.example_function_name_2\">\n";
  out +=
      "<atem:parameter name=\"example_parameter_2\">This is the value "
      "for the second parameter\nthat can span\n\"multiple\" lines"
      "</atem:parameter>\n";
  out +=
      "<atem:parameter name=\"example_parameter_3\">value_3"
      "</atem:parameter>\n";
  out += "</atem:invoke>\n</atem:function_calls>\n\n";
  out += "Tool Use Constraints:\n";
  out +=
      "You can only invoke one tool call in a single message. To invoke "
      "multiple tools in parallel, emit them across separate messages in "
      "the same assistant turn, one per message.";
  return out;
}

std::string RenderRecipients(const std::vector<tokenization::ChatTool>& tools,
                             std::string* error) {
  std::string out;
  out += "Use the appropriate recipient for each message:\n\n";
  out += "- \"self\": private reasoning and tool planning.\n";
  out +=
      "- \"commentary\": user-visible intermediate updates while the "
      "assistant will continue working, including messages sent to the "
      "user before or between tool calls.\n";
  std::vector<std::string> names = {"\"self\"", "\"commentary\""};
  if (!tools.empty()) {
    out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    // The template lists only the first plain tool's name, as an example.
    names.push_back(
        "\"" + EscHeader("[func_name] (e.g., " + tools.front().name + ")") +
        "\"");
  }
  names.push_back("\"user\"");
  out +=
      "- \"user\": messages that end the assistant turn, such as a "
      "completed response or clarification question that waits for the "
      "user's reply; do not use for pre-tool updates or partial "
      "responses.\n";
  out += "\n# Valid recipients: ";
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i != 0)
      out += ", ";
    out += names[i];
  }
  out += ".";
  (void)error;
  return out;
}

std::string LowerAscii(std::string s) {
  for (char& c : s)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

/// Resolves a tool message's function name: its own `name`, else the
/// tool_call id's match among every assistant message (the template scans
/// the full message list).
std::string ResolveToolName(const server::ChatRequest& request,
                            const ChatMessage& message) {
  if (!message.name.empty())
    return message.name;
  if (message.tool_call_id.empty())
    return {};
  for (const auto& m : request.messages) {
    for (const auto& call : m.tool_calls) {
      if (call.id == message.tool_call_id)
        return call.name;
    }
  }
  return {};
}

}  // namespace

std::optional<std::string> RenderHarmony(const server::ChatRequest& request,
                                         int reasoning_strength,
                                         std::string* error) {
  if (reasoning_strength != 8 && reasoning_strength != 32 &&
      reasoning_strength != 256 && reasoning_strength != 512) {
    if (error != nullptr)
      *error = "unsupported reasoning strength " +
               std::to_string(reasoning_strength);
    return std::nullopt;
  }
  for (const auto& message : request.messages) {
    if (!message.images.empty()) {
      if (error != nullptr)
        *error = "Muse-Glimmer Stage 1 supports text input only";
      return std::nullopt;
    }
  }

  std::string out = "<|begin_of_text|>";

  // System block: identity + knowledge cutoff, the caller's instructions
  // (first system/developer message, "reasoning effort" renamed), tool
  // definitions, the reasoning-strength line, and the recipient guide.
  std::vector<std::string> parts;
  parts.push_back(
      "You are an open source large language model trained by "
      "Meta Superintelligence Labs");
  parts.push_back("Knowledge cutoff: 2026-02-28.");
  {
    // The template's current_date default is strftime_now('%Y-%m-%d').
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &now);
#else
    localtime_r(&now, &tm);
#endif
    char date[16];
    std::snprintf(date, sizeof(date), "%04d-%02d-%02d", tm.tm_year + 1900,
                  tm.tm_mon + 1, tm.tm_mday);
    parts.push_back(std::string("Current date: ") + date + ".");
  }
  std::span<const ChatMessage> rest = request.messages;
  std::string instructions;
  if (!request.messages.empty() &&
      (request.messages[0].role == ChatRole::kSystem ||
       request.messages[0].role == ChatRole::kDeveloper)) {
    instructions = Esc(request.messages[0].content);
    instructions = ReplaceAll(std::move(instructions), "Reasoning effort",
                              "Reasoning strength");
    instructions = ReplaceAll(std::move(instructions), "Reasoning Effort",
                              "Reasoning Strength");
    instructions = ReplaceAll(std::move(instructions), "reasoning effort",
                              "reasoning strength");
    instructions = ReplaceAll(std::move(instructions), "REASONING EFFORT",
                              "REASONING STRENGTH");
    rest = std::span(request.messages).subspan(1);
  }
  if (!instructions.empty())
    parts.push_back(instructions);
  if (!request.tools.empty())
    parts.push_back(Trim(RenderToolDefs(request.tools, error)));
  if (error != nullptr && !error->empty())
    return std::nullopt;
  if (LowerAscii(instructions).find("reasoning strength:") == std::string::npos)
    parts.push_back(
        "Reasoning strength: " + std::to_string(reasoning_strength) + ".");
  parts.push_back(Trim(RenderRecipients(request.tools, error)));

  out += "<|start|>system<|message|>";
  for (std::size_t i = 0; i < parts.size(); ++i) {
    if (i != 0)
      out += "\n\n";
    out += parts[i];
  }
  out += "<|eot|>";

  for (std::size_t i = 0; i < rest.size(); ++i) {
    const ChatMessage& message = rest[i];
    // Consecutive same-role messages merge with <|eom|>; the last one (or a
    // role change) closes the turn with <|eot|>.
    const bool same_next =
        i + 1 < rest.size() && rest[i + 1].role == message.role;
    const std::string_view end_token = same_next ? "<|eom|>" : "<|eot|>";
    switch (message.role) {
      case ChatRole::kSystem:
      case ChatRole::kDeveloper: {
        // The template prints the original role word; gufo's ChatRole does
        // not keep developer distinct, so both render as "system".
        out += "<|start|>system<|message|>" + Esc(message.content) + "<|eot|>";
        break;
      }
      case ChatRole::kUser:
        out += "<|start|>user<|message|>" + Esc(message.content) + "<|eot|>";
        break;
      case ChatRole::kTool: {
        const std::string name = ResolveToolName(request, message);
        if (name.empty()) {
          if (error != nullptr)
            *error = "tool message has no name and no matching tool_call_id";
          return std::nullopt;
        }
        out += "<|start|>tool " + EscHeader(name) +
               "<|message|><tool_output name=\"" + EscAttr(name) + "\">\n" +
               Esc(message.content) + "\n</tool_output><|eot|>";
        break;
      }
      case ChatRole::kAssistant: {
        const std::string reasoning = message.thought;
        if (!reasoning.empty())
          out += "<|start|>assistant to=self<|message|>" + Esc(reasoning) +
                 "<|eom|>";
        const std::string body = Esc(message.content);
        if (!message.tool_calls.empty()) {
          if (!body.empty())
            out += "<|start|>assistant to=commentary<|message|>" + body +
                   "<|eom|>";
          for (std::size_t j = 0; j < message.tool_calls.size(); ++j) {
            out += "<|start|>assistant to=" +
                   EscHeader(message.tool_calls[j].name) + "<|message|>" +
                   RenderAtem(message.tool_calls[j]);
            out += (j + 1 == message.tool_calls.size()) ? end_token : "<|eom|>";
          }
        } else if (!body.empty() || reasoning.empty()) {
          // gufo carries no per-message recipient: plain replies go to the
          // user and end the turn.
          out += "<|start|>assistant to=user<|message|>" + body + "<|eot|>";
        }
        break;
      }
    }
  }

  out += "<|start|>assistant";
  return out;
}

}  // namespace gufo::models::muse_glimmer