// SPDX-FileCopyrightText: (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "sift_extractor/features.hpp"
#include "sift_extractor/version.hpp"

#if SIFT_EXTRACTOR_HAS_OPENCL
#include "sift_extractor/opencl_matcher.hpp"
#endif

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace sift_extractor {

// Host L2-normalized descriptor correlation match (dot product). Same score /
// ambiguity convention as OpenCLMatcher: ambiguity = second / (best + 1e-6).
// Prefer OpenCLMatcher on GPU when available; this path always works.
inline std::vector<SiftMatchResult>
match_host(const std::vector<SiftFeature> &query,
           const std::vector<SiftFeature> &train) {
  std::vector<SiftMatchResult> out(query.size());
  for (std::size_t qi = 0; qi < query.size(); ++qi) {
    float best = -1.0f;
    float second = -1.0f;
    int best_index = -1;
    for (std::size_t ti = 0; ti < train.size(); ++ti) {
      float score = 0.0f;
      for (int d = 0; d < 128; ++d) {
        score += query[qi].descriptor[static_cast<std::size_t>(d)] *
                 train[ti].descriptor[static_cast<std::size_t>(d)];
      }
      if (score > best) {
        second = best;
        best = score;
        best_index = static_cast<int>(ti);
      } else if (score > second) {
        second = score;
      }
    }
    out[qi].match = best_index;
    out[qi].score = best;
    // No second neighbor → Lowe ratio is undefined; treat as maximally
    // ambiguous (matches OpenCL/SYCL kernels) so callers reject.
    out[qi].ambiguity =
        (second >= 0.0f) ? second / (best + 1.0e-6f) : 1.0f;
    if (best_index >= 0) {
      out[qi].match_x = train[static_cast<std::size_t>(best_index)].x;
      out[qi].match_y = train[static_cast<std::size_t>(best_index)].y;
    }
  }
  return out;
}

#if SIFT_EXTRACTOR_HAS_OPENCL
inline std::vector<SiftMatchResult>
match(OpenCLMatcher &matcher, const std::vector<SiftFeature> &query,
      const std::vector<SiftFeature> &train) {
  return matcher.match(query, train);
}
#endif

inline std::vector<SiftMatchResult> match(const std::vector<SiftFeature> &query,
                                          const std::vector<SiftFeature> &train) {
#if SIFT_EXTRACTOR_HAS_OPENCL
  try {
    OpenCLMatcher matcher;
    return matcher.match(query, train);
  } catch (...) {
    return match_host(query, train);
  }
#else
  return match_host(query, train);
#endif
}

// Lowe ratio test: keep matches with ambiguity < ratio. Returns (query_idx,
// train_idx) pairs.
inline std::vector<std::pair<int, int>>
filter_matches_ratio(const std::vector<SiftMatchResult> &raw, float ratio = 0.8f) {
  std::vector<std::pair<int, int>> accepted;
  accepted.reserve(raw.size());
  for (std::size_t qi = 0; qi < raw.size(); ++qi) {
    const auto &m = raw[qi];
    if (m.match < 0) continue;
    if (m.ambiguity < ratio)
      accepted.emplace_back(static_cast<int>(qi), m.match);
  }
  return accepted;
}

// Bidirectional (mutual) matches after independent ratio filtering each way.
inline std::vector<std::pair<int, int>>
match_mutual(const std::vector<SiftFeature> &a, const std::vector<SiftFeature> &b,
             float ratio = 0.8f) {
  const auto ab = filter_matches_ratio(match(a, b), ratio);
  const auto ba = filter_matches_ratio(match(b, a), ratio);
  std::vector<int> b_to_a(b.size(), -1);
  for (const auto &p : ba) b_to_a[static_cast<std::size_t>(p.first)] = p.second;
  std::vector<std::pair<int, int>> mutual;
  mutual.reserve(ab.size());
  for (const auto &p : ab) {
    if (p.second < 0 || static_cast<std::size_t>(p.second) >= b_to_a.size()) continue;
    if (b_to_a[static_cast<std::size_t>(p.second)] == p.first)
      mutual.push_back(p);
  }
  return mutual;
}

} // namespace sift_extractor
