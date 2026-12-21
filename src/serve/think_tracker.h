#pragma once
// Shared <think> / [THINK] re-entry, markdown code-fence, and tool-call block state machine
// used by both Router (text-level in openai.cpp) and Scheduler (token-level in sched.cpp), so
// reasoning_content extraction, reasoning_tokens accounting, reasoning_budget_tokens
// enforcement, and overlap suppression agree 1:1 across interleaved reasoning segments and
// NEVER mutate or miscount `<think>` / `[THINK]` occurring inside tool-call arguments.
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vx::serve {

struct ThinkFenceTracker {
  enum class ToolBlockKind : uint8_t {
    None = 0,
    QwenXml,        // <tool_call> ... </tool_call>
    Dsml,           // <｜DSML｜( )?(calls|function_calls)> ... </｜DSML｜( )?(calls|function_calls)>
    MistralHeader,  // [TOOL_CALLS] ... [ARGS]
    MistralArgs,    // [ARGS] { balanced JSON object }
  };

  bool in_code_fence = false;
  int bt_run = 0;
  bool at_line_start = true;
  bool seen_think_or_tool = false;

  bool track_tools = false;
  bool mistral_dialect = false;
  ToolBlockKind tool_kind = ToolBlockKind::None;
  bool m_json_started = false;
  int m_json_depth = 0;
  bool m_json_in_str = false;
  bool m_json_esc = false;
  std::string tag_tail;

  void reset(bool start_in_think, bool enable_tool_tracking = false, bool is_mistral = false) {
    in_code_fence = false;
    bt_run = 0;
    at_line_start = true;
    seen_think_or_tool = start_in_think;
    track_tools = enable_tool_tracking;
    mistral_dialect = is_mistral;
    tool_kind = ToolBlockKind::None;
    m_json_started = false;
    m_json_depth = 0;
    m_json_in_str = false;
    m_json_esc = false;
    tag_tail.clear();
  }

  bool in_tool_block() const { return tool_kind != ToolBlockKind::None; }

  void feed_content(std::string_view s) {
    for (char ch : s) {
      if (track_tools) {
        if (tool_kind != ToolBlockKind::None) {
          step_in_tool(ch);
          continue;
        }
        // Outside a tool block: update fence/line tracking AND match tool-opening tags across token boundaries.
        step_fence_char(ch);
        step_open_tool(ch);
      } else {
        step_fence_char(ch);
      }
    }
  }

  // Non-mutating lookahead: returns true iff `<think>` / `[THINK]` immediately after `prefix`
  // is allowed to re-enter reasoning (outside tool-call blocks and markdown triple-backtick
  // fences, and either after an earlier think/tool block or at the start of a line).
  bool can_reenter_after(std::string_view prefix = {}) const {
    ThinkFenceTracker probe = *this;
    if (!prefix.empty()) probe.feed_content(prefix);
    if (probe.in_tool_block()) return false;
    if (probe.bt_run >= 3) probe.in_code_fence = !probe.in_code_fence;
    if (probe.in_code_fence) return false;
    return probe.seen_think_or_tool || probe.at_line_start;
  }

  void on_enter_think() {
    seen_think_or_tool = true;
    tag_tail.clear();
  }

  void on_exit_think() {
    if (bt_run >= 3) in_code_fence = !in_code_fence;
    bt_run = 0;
    seen_think_or_tool = true;
    at_line_start = true;
    tag_tail.clear();
  }

  void on_tool_event() { seen_think_or_tool = true; }

 private:
  void step_fence_char(char ch) {
    if (ch == '`') {
      ++bt_run;
    } else {
      if (bt_run >= 3) in_code_fence = !in_code_fence;
      bt_run = 0;
    }
    if (ch == '\n' || ch == '\r') {
      at_line_start = true;
    } else if (ch != ' ' && ch != '\t') {
      at_line_start = false;
    }
  }

  void exit_tool_block() {
    tool_kind = ToolBlockKind::None;
    m_json_started = false;
    m_json_depth = 0;
    m_json_in_str = false;
    m_json_esc = false;
    tag_tail.clear();
    if (bt_run >= 3) in_code_fence = !in_code_fence;
    bt_run = 0;
    seen_think_or_tool = true;
    at_line_start = true;
  }

  // Advances `tag_tail` by one byte against `tags` (all sharing `lead_ch`).
  // Returns the matched tag index `[0..N-1]` on exact match (clearing `tag_tail`), or -1 otherwise.
  template <size_t N>
  int match_tag_stream(char ch, char lead_ch, const std::array<std::string_view, N>& tags) {
    if (tag_tail.empty() && ch != lead_ch) return -1;
    tag_tail.push_back(ch);
    for (;;) {
      bool any_prefix = false;
      for (size_t i = 0; i < N; ++i) {
        if (tag_tail == tags[i]) {
          tag_tail.clear();
          return static_cast<int>(i);
        }
        if (tags[i].size() > tag_tail.size() &&
            tags[i].compare(0, tag_tail.size(), tag_tail) == 0) {
          any_prefix = true;
        }
      }
      if (any_prefix || tag_tail.empty()) return -1;
      tag_tail.erase(0, 1);
      while (!tag_tail.empty() && tag_tail.front() != lead_ch) tag_tail.erase(0, 1);
    }
  }

  void step_open_tool(char ch) {
    if (mistral_dialect) {
      static constexpr std::array<std::string_view, 1> kMistralOpen = {"[TOOL_CALLS]"};
      if (match_tag_stream(ch, '[', kMistralOpen) == 0) {
        tool_kind = ToolBlockKind::MistralHeader;
        seen_think_or_tool = true;
      }
      return;
    }
    static constexpr std::array<std::string_view, 5> kOpenTags = {
        "<tool_call>",
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>",
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>",
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_calls>",
        "<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>",
    };
    const int hit = match_tag_stream(ch, '<', kOpenTags);
    if (hit == 0) {
      tool_kind = ToolBlockKind::QwenXml;
      seen_think_or_tool = true;
    } else if (hit >= 1) {
      tool_kind = ToolBlockKind::Dsml;
      seen_think_or_tool = true;
    }
  }

  void step_in_tool(char ch) {
    switch (tool_kind) {
      case ToolBlockKind::QwenXml: {
        static constexpr std::array<std::string_view, 1> kQwenClose = {"</tool_call>"};
        if (match_tag_stream(ch, '<', kQwenClose) == 0) exit_tool_block();
        return;
      }
      case ToolBlockKind::Dsml: {
        static constexpr std::array<std::string_view, 4> kDsmlClose = {
            "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C calls>",
            "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>",
            "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C function_calls>",
            "</\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>",
        };
        if (match_tag_stream(ch, '<', kDsmlClose) >= 0) exit_tool_block();
        return;
      }
      case ToolBlockKind::MistralHeader: {
        static constexpr std::array<std::string_view, 2> kMistralHdr = {"[ARGS]", "[TOOL_CALLS]"};
        const int hit = match_tag_stream(ch, '[', kMistralHdr);
        if (hit == 0) {
          tool_kind = ToolBlockKind::MistralArgs;
          m_json_started = false;
          m_json_depth = 0;
          m_json_in_str = false;
          m_json_esc = false;
        }
        return;
      }
      case ToolBlockKind::MistralArgs: {
        if (!m_json_started) {
          if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r') return;
          if (ch == '{') {
            m_json_started = true;
            m_json_depth = 1;
            m_json_in_str = false;
            m_json_esc = false;
            tag_tail.clear();
            return;
          }
          static constexpr std::array<std::string_view, 1> kMistralNext = {"[TOOL_CALLS]"};
          if (match_tag_stream(ch, '[', kMistralNext) == 0) {
            tool_kind = ToolBlockKind::MistralHeader;
          }
          return;
        }
        if (m_json_esc) {
          m_json_esc = false;
          return;
        }
        if (m_json_in_str) {
          if (ch == '\\') m_json_esc = true;
          else if (ch == '"') m_json_in_str = false;
          return;
        }
        if (ch == '"') {
          m_json_in_str = true;
        } else if (ch == '{') {
          ++m_json_depth;
        } else if (ch == '}') {
          --m_json_depth;
          if (m_json_depth == 0) exit_tool_block();
        }
        return;
      }
      case ToolBlockKind::None:
        return;
    }
  }
};

// Compact flat-CSR per-vocabulary byte lookup so Scheduler::deliver() updates ThinkFenceTracker
// with O(1) fast paths when tools are disabled and exact byte-level tag/JSON parity (including
// byte-split and multi-token tags) whenever tools or backticks/newlines are present.
struct ThinkVocabInfo {
  static constexpr uint8_t kNormal = 0;      // non-empty, no backtick/newline/CR, not all horiz ws
  static constexpr uint8_t kHorizWs = 1;     // non-empty, only ' ' / '\t'
  static constexpr uint8_t kExactBytes = 2;  // normal token containing '`', '\n', or '\r'
  static constexpr uint8_t kSpecial = 3;     // special/control/empty token (matched when track_tools)

  std::vector<uint8_t> kind;
  std::string blob;
  std::vector<uint32_t> off;  // size == kind.size() + 1

  std::string_view bytes_of(int32_t tid) const {
    if (tid < 0 || static_cast<size_t>(tid) + 1 >= off.size()) return {};
    const uint32_t b = off[static_cast<size_t>(tid)];
    const uint32_t e = off[static_cast<size_t>(tid) + 1];
    return std::string_view(blob.data() + b, static_cast<size_t>(e - b));
  }

  void feed_token(ThinkFenceTracker& tr, int32_t tid) const {
    if (tid < 0 || static_cast<size_t>(tid) >= kind.size()) return;
    if (tr.track_tools) {
      const std::string_view sv = bytes_of(tid);
      if (!sv.empty()) tr.feed_content(sv);
      return;
    }
    const uint8_t k = kind[static_cast<size_t>(tid)];
    if (k == kNormal) {
      if (tr.bt_run >= 3) tr.in_code_fence = !tr.in_code_fence;
      tr.bt_run = 0;
      tr.at_line_start = false;
    } else if (k == kHorizWs) {
      if (tr.bt_run >= 3) tr.in_code_fence = !tr.in_code_fence;
      tr.bt_run = 0;
    } else if (k == kExactBytes) {
      const std::string_view sv = bytes_of(tid);
      if (!sv.empty()) tr.feed_content(sv);
    }
  }
};

}  // namespace vx::serve
