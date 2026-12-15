#pragma once
// Shared strict CLI argument parsing utilities used across vx, vx-serve, and vx-spec.
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>

#include "core/error.h"
#include "platform/platform.h"

namespace vx::cli {

inline std::string_view trim_ascii(std::string_view sv) {
  size_t b = 0;
  size_t e = sv.size();
  while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
  while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
  return sv.substr(b, e - b);
}

// Normalizes a case-insensitive boolean flag token ("1"/"true"/"on" -> "1", "0"/"false"/"off" -> "0").
inline std::optional<std::string> norm_bool01(std::string_view sv) {
  std::string lv(sv);
  for (char& ch : lv) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  if (lv == "1" || lv == "true" || lv == "on") return std::string("1");
  if (lv == "0" || lv == "false" || lv == "off") return std::string("0");
  return std::nullopt;
}

inline int parse_strict_int(std::string_view raw, std::string_view label) {
  const std::string s(trim_ascii(raw));
  if (s.empty()) fail("{}: expected integer, got '{}'", label, raw);
  size_t end_pos = 0;
  int v = 0;
  try {
    v = std::stoi(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return v;
}

inline int64_t parse_strict_i64(std::string_view raw, std::string_view label) {
  const std::string s(trim_ascii(raw));
  if (s.empty()) fail("{}: expected 64-bit integer, got '{}'", label, raw);
  size_t end_pos = 0;
  long long v = 0;
  try {
    v = std::stoll(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected 64-bit integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return static_cast<int64_t>(v);
}

inline uint64_t parse_strict_u64(std::string_view raw, std::string_view label) {
  const std::string s(trim_ascii(raw));
  if (s.empty() || s[0] == '-') fail("{}: expected non-negative 64-bit integer, got '{}'", label, raw);
  size_t end_pos = 0;
  unsigned long long v = 0;
  try {
    v = std::stoull(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected non-negative 64-bit integer, got '{}'", label, raw);
  }
  if (end_pos != s.size()) fail("{}: trailing characters in integer '{}'", label, raw);
  return static_cast<uint64_t>(v);
}

inline double parse_strict_double(std::string_view raw, std::string_view label) {
  const std::string s(trim_ascii(raw));
  if (s.empty()) fail("{}: expected finite number, got '{}'", label, raw);
  size_t end_pos = 0;
  double v = 0.0;
  try {
    v = std::stod(s, &end_pos);
  } catch (const std::exception&) {
    fail("{}: expected finite number, got '{}'", label, raw);
  }
  if (end_pos != s.size() || !std::isfinite(v)) fail("{}: expected finite number, got '{}'", label, raw);
  return v;
}

// Parses '|'-separated `--track-opt NAME:key=value;...[|NAME2:...]` segments into `out`.
// For repeated segments of the same track: a leading '+' appends onto the prior segment (`+k=v`),
// whereas a segment without '+' replaces the prior segment (matching `vx run` last-segment-wins semantics).
inline void parse_track_opts(std::string_view raw, std::map<std::string, std::string>& out) {
  const std::string_view trimmed = trim_ascii(raw);
  if (trimmed.empty()) return;
  size_t pos = 0;
  while (pos <= trimmed.size()) {
    const size_t bar = trimmed.find('|', pos);
    const std::string_view seg =
        trim_ascii((bar == std::string_view::npos) ? trimmed.substr(pos) : trimmed.substr(pos, bar - pos));
    if (seg.empty()) fail("--track-opt {}: empty track segment", raw);
    const size_t colon = seg.find(':');
    if (colon == std::string_view::npos || colon == 0) {
      fail("--track-opt {}: expected NAME:key=value;...", seg);
    }
    const std::string name(trim_ascii(seg.substr(0, colon)));
    if (name.empty()) fail("--track-opt {}: expected NAME:key=value;...", seg);
    const std::string body(trim_ascii(seg.substr(colon + 1)));
    auto it = out.find(name);
    if (it == out.end()) {
      out[name] = body;
    } else if (!body.empty() && body[0] == '+') {
      const std::string_view rest = trim_ascii(std::string_view(body).substr(1));
      if (!rest.empty()) {
        if (!it->second.empty() && it->second != "+") it->second += ";";
        it->second.append(rest.data(), rest.size());
      }
    } else {
      it->second = body;
    }
    if (bar == std::string_view::npos) break;
    pos = bar + 1;
  }
}

// Evaluates whether S3 reproducibility (`repro=1`) is effectively active, matching `Engine::Impl::parse_s3_opts()`
// and `vx run`'s `s3_repro_requested()` 1:1 (`--track-off s3`, `VX_S3` env, `+` merge prefix, bare keys, `off=1` /
// `builtin_moe=1`, and `;`-separated last-value-wins precedence).
inline bool track_opts_s3_repro(const std::map<std::string, std::string>& track_opts,
                                std::string_view track_off_csv = "",
                                std::optional<std::string_view> vx_s3_override = std::nullopt) {
  const std::string_view toff = trim_ascii(track_off_csv);
  if (!toff.empty() && toff != "none") {
    size_t tp = 0;
    while (tp <= toff.size()) {
      const size_t tc = toff.find(',', tp);
      const std::string_view item =
          trim_ascii((tc == std::string_view::npos) ? toff.substr(tp) : toff.substr(tp, tc - tp));
      if (item == "s3") return false;
      if (tc == std::string_view::npos) break;
      tp = tc + 1;
    }
  }

  std::string env_s;
  if (vx_s3_override.has_value()) {
    env_s.assign(vx_s3_override->data(), vx_s3_override->size());
  } else if (const auto env_opt = platform::env_utf8("VX_S3")) {
    env_s = *env_opt;
  }

  std::string src;
  const auto it = track_opts.find("s3");
  if (it != track_opts.end()) {
    if (!it->second.empty() && it->second[0] == '+') {
      src = (!env_s.empty() ? (env_s + ";") : std::string()) + it->second.substr(1);
    } else {
      src = it->second;
    }
  } else if (!env_s.empty()) {
    src = env_s;
  }
  if (src.empty()) return false;

  std::string repro_val, off_val, builtin_val;
  size_t pos = 0;
  while (pos <= src.size()) {
    const size_t semi = src.find(';', pos);
    const std::string_view kv =
        trim_ascii((semi == std::string_view::npos) ? std::string_view(src).substr(pos)
                                                    : std::string_view(src).substr(pos, semi - pos));
    if (!kv.empty()) {
      const size_t eq = kv.find('=');
      const std::string_view k = (eq == std::string_view::npos) ? kv : trim_ascii(kv.substr(0, eq));
      const std::string_view v = (eq == std::string_view::npos) ? std::string_view("1") : trim_ascii(kv.substr(eq + 1));
      if (k == "repro") repro_val.assign(v.data(), v.size());
      else if (k == "off") off_val.assign(v.data(), v.size());
      else if (k == "builtin_moe") builtin_val.assign(v.data(), v.size());
    }
    if (semi == std::string_view::npos) break;
    pos = semi + 1;
  }
  const bool s3_skipped = (!off_val.empty() && off_val != "0" && off_val != "false") ||
                          (!builtin_val.empty() && builtin_val != "0" && builtin_val != "false");
  return !s3_skipped && repro_val == "1";
}

}  // namespace vx::cli
