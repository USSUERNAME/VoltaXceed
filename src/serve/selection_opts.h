#pragma once
// Shared kernel Selection builder for `vx serve` and `vx bench` (`cli.cpp` & `gpu_backend.cpp`).
// Ensures `--reproducible`, `--check-invariance`, `--check`, and `--track-opt s3:...repro=1` consistently
// enable `require_batch_invariance` across both CLI planning/validation and GPU backend initialization.
#include <map>
#include <string>
#include <string_view>

#include "core/error.h"
#include "kern/registry.h"

namespace vx::serve {

inline bool track_opt_requests_s3_repro(std::string_view topt) {
  size_t pos = 0;
  while (pos < topt.size()) {
    const size_t bar = topt.find('|', pos);
    const std::string_view part = (bar == std::string_view::npos) ? topt.substr(pos) : topt.substr(pos, bar - pos);
    if (part.rfind("s3:", 0) == 0 && part.find("repro=1") != std::string_view::npos) return true;
    if (bar == std::string_view::npos) break;
    pos = bar + 1;
  }
  return false;
}

inline kern::Selection build_serve_selection(const std::map<std::string, std::string>& opts) {
  auto get_opt = [&](const char* k, const char* def_v) -> std::string {
    auto it = opts.find(k);
    return it == opts.end() ? std::string(def_v) : it->second;
  };
  auto flag_on = [&](const char* k) -> bool {
    auto it = opts.find(k);
    return it != opts.end() && it->second != "0";
  };

  const std::string mode_str = get_opt("mode", "default");
  if (mode_str != "default" && mode_str != "exact" && mode_str != "reproducible") {
    fail("--mode {}: expected default, exact, or reproducible", mode_str);
  }
  const bool has_opt_in = opts.find("opt-in") != opts.end();
  const bool has_disable = opts.find("disable") != opts.end();
  kern::validate_selection_csv(get_opt("opt-in", ""), has_opt_in, get_opt("disable", ""), has_disable);

  kern::Selection s;
  s.mode = mode_str == "exact" ? kern::Mode::Exact
         : mode_str == "reproducible" ? kern::Mode::Reproducible
         : kern::Mode::Default;
  s.verify = flag_on("verify");
  s.require_batch_invariance =
      flag_on("reproducible") || flag_on("check-invariance") || flag_on("check") ||
      track_opt_requests_s3_repro(get_opt("track-opt", ""));

  if (has_opt_in) s.opt_in = kern::split_selection_csv(get_opt("opt-in", ""), "--opt-in");
  if (has_disable) {
    s.disable = kern::split_selection_csv(get_opt("disable", ""), "--disable");
  } else {
    s.disable = {s.mode == kern::Mode::Default ? "none" : "*/dense2"};
  }
  if (s.mode != kern::Mode::Default && !s.has_disable("*/dense2", false)) {
    if (s.disable.size() == 1 && s.disable[0] == "none") s.disable[0] = "*/dense2";
    else s.disable.push_back("*/dense2");
  }
  if (flag_on("no-relax")) {
    if (s.has_opt_in("relax") && !s.has_disable("relax")) {
      fail("--no-relax cannot be combined with --relax / --relax-prose / --opt-in relax");
    }
    if (!s.has_disable("relax", false)) {
      if (s.disable.size() == 1 && s.disable[0] == "none") s.disable[0] = "relax";
      else s.disable.push_back("relax");
    }
  }
  kern::validate_selection_options(s);
  return s;
}

}  // namespace vx::serve
