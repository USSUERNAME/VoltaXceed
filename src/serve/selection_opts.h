#pragma once
// Shared kernel Selection and relaxed-acceptance default builder for `vx serve` and `vx bench`
// (`cli.cpp` & `gpu_backend.cpp`). Ensures `--reproducible`, `--check-invariance`, `--check`,
// and multi-segment `--track-opt "...|s3:...repro=1"` consistently enable `require_batch_invariance`
// and disable default relaxed acceptance across CLI planning/validation and GPU backend initialization.
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>

#include "core/error.h"
#include "core/parse_util.h"
#include "kern/registry.h"

namespace vx::serve {

inline bool track_opt_requests_s3_repro(std::string_view topt,
                                        std::string_view track_off_csv = "",
                                        std::optional<std::string_view> vx_s3_override = std::nullopt) {
  std::map<std::string, std::string> parsed;
  if (!cli::trim_ascii(topt).empty()) cli::parse_track_opts(topt, parsed);
  return cli::track_opts_s3_repro(parsed, track_off_csv, vx_s3_override);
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

  std::map<std::string, std::string> track_opts;
  if (const auto it_to = opts.find("track-opt"); it_to != opts.end() && !cli::trim_ascii(it_to->second).empty()) {
    cli::parse_track_opts(it_to->second, track_opts);
  }

  kern::Selection s;
  s.mode = mode_str == "exact" ? kern::Mode::Exact
         : mode_str == "reproducible" ? kern::Mode::Reproducible
         : kern::Mode::Default;
  s.verify = flag_on("verify");
  s.require_batch_invariance =
      flag_on("reproducible") || flag_on("check-invariance") || flag_on("check") ||
      cli::track_opts_s3_repro(track_opts, get_opt("track-off", ""));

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

inline void resolve_serve_relax_defaults(const std::map<std::string, std::string>& opts,
                                         const kern::Selection& sel,
                                         float& out_relax_r,
                                         float& out_relax_prose) {
  auto has_key = [&](const char* k) -> bool { return opts.find(k) != opts.end(); };
  auto get_opt = [&](const char* k, const char* def_v) -> std::string {
    auto it = opts.find(k);
    return it == opts.end() ? std::string(def_v) : it->second;
  };

  const std::string mode = get_opt("mode", "default");
  const bool exact_or_repro = (sel.mode != kern::Mode::Default) || sel.require_batch_invariance;
  const bool dis_relax = sel.has_disable("relax");
  const bool opt_in_relax = sel.has_opt_in("relax") && !dis_relax;
  const bool no_relax_flag = get_opt("no-relax", "0") != "0";
  const char* env_dr = std::getenv("VX_DEFAULT_RELAX");
  const bool env_dr_off = env_dr && *env_dr && std::strtod(env_dr, nullptr) <= 0.0;

  const double explicit_relax_val =
      has_key("relax") ? cli::parse_strict_double(get_opt("relax", "0"), "--relax") : 0.0;
  const double explicit_relax_prose_val =
      has_key("relax-prose") ? cli::parse_strict_double(get_opt("relax-prose", "-1"), "--relax-prose") : -1.0;
  const bool explicit_relax = has_key("relax") && explicit_relax_val > 0.0;
  const bool explicit_relax_prose = has_key("relax-prose") && explicit_relax_prose_val > 0.0;

  if (no_relax_flag && (explicit_relax || explicit_relax_prose || opt_in_relax)) {
    fail("--no-relax cannot be combined with --relax / --relax-prose / --opt-in relax");
  }
  if (explicit_relax || explicit_relax_prose || opt_in_relax) {
    if (exact_or_repro) {
      fail("relaxed acceptance (--relax / --opt-in relax) is lossy and cannot be used in {} mode",
           mode != "default" ? mode : "reproducible");
    }
  }
  if (dis_relax && (explicit_relax || explicit_relax_prose)) {
    fail("--disable relax cannot be combined with --relax / --relax-prose");
  }

  const bool dflt_on = !exact_or_repro && !dis_relax && !no_relax_flag && !env_dr_off;
  const double rr = has_key("relax") ? explicit_relax_val : (dflt_on ? 0.30 : 0.0);
  if (rr < 0.0 || rr > 1.0) fail("--relax {}: expected a value in [0, 1]", rr);
  if (has_key("relax") && !opt_in_relax && rr > 0.0 && static_cast<float>(rr) < 0.30f) {
    fail("--relax below 0.30 requires --opt-in relax");
  }
  out_relax_r = static_cast<float>(rr);

  const double rp = has_key("relax-prose") ? explicit_relax_prose_val : ((rr > 0.0 && !env_dr_off) ? 0.10 : -1.0);
  if (has_key("relax-prose") && (rp < -1.0 || rp > 1.0)) {
    fail("--relax-prose {}: expected a value in [-1, 1]", rp);
  }
  if (has_key("relax-prose") && !opt_in_relax && rp > 0.0 && static_cast<float>(rp) < 0.10f) {
    fail("--relax-prose below 0.10 requires --opt-in relax");
  }
  out_relax_prose = static_cast<float>(rp);
}

}  // namespace vx::serve
