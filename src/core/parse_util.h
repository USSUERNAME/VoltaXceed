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
// Repeated segments for the same track name are concatenated with ';'.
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
    if (it == out.end() || it->second.empty()) {
      out[name] = body;
    } else if (!body.empty()) {
      it->second += ";";
      it->second += body;
    }
    if (bar == std::string_view::npos) break;
    pos = bar + 1;
  }
}

inline bool track_opts_s3_repro(const std::map<std::string, std::string>& track_opts) {
  const auto it = track_opts.find("s3");
  if (it == track_opts.end() || it->second.empty()) return false;
  const std::string_view body = it->second;
  size_t pos = 0;
  while (pos <= body.size()) {
    const size_t sep = body.find_first_of(";,", pos);
    const std::string_view kv =
        trim_ascii((sep == std::string_view::npos) ? body.substr(pos) : body.substr(pos, sep - pos));
    if (!kv.empty()) {
      const size_t eq = kv.find('=');
      if (eq != std::string_view::npos && trim_ascii(kv.substr(0, eq)) == "repro") {
        const auto nb = norm_bool01(trim_ascii(kv.substr(eq + 1)));
        if (nb.has_value() && *nb == "1") return true;
      }
    }
    if (sep == std::string_view::npos) break;
    pos = sep + 1;
  }
  return false;
}

}  // namespace vx::cli
