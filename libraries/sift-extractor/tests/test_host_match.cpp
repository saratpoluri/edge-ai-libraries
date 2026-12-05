// SPDX-FileCopyrightText: (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include <sift_extractor/features.hpp>
#include <sift_extractor/match.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>

namespace {

sift_extractor::SiftFeature make_unit(float fill, float x = 0.0f, float y = 0.0f) {
  sift_extractor::SiftFeature f;
  f.x = x;
  f.y = y;
  f.scale = 1.6f;
  f.descriptor.fill(0.0f);
  f.descriptor[0] = fill;
  // Renormalize first two bins for a simple unit-ish vector.
  const float n = std::sqrt(fill * fill);
  if (n > 0.0f) f.descriptor[0] = fill / n;
  return f;
}

} // namespace

int main() {
  using sift_extractor::SiftFeature;
  using sift_extractor::assign_octave_from_scale;
  using sift_extractor::filter_features_by_mask;
  using sift_extractor::filter_matches_ratio;
  using sift_extractor::match_host;
  using sift_extractor::match_mutual;

  SiftFeature a = make_unit(1.0f, 10.0f, 10.0f);
  SiftFeature b = make_unit(1.0f, 12.0f, 10.0f);
  SiftFeature c = make_unit(0.0f, 50.0f, 50.0f);
  c.descriptor[1] = 1.0f;

  const std::vector<SiftFeature> query{a};
  const std::vector<SiftFeature> train{b, c};
  const auto raw = match_host(query, train);
  if (raw.size() != 1 || raw[0].match != 0) {
    std::cerr << "host match failed to pick nearest descriptor\n";
    return 1;
  }
  const auto accepted = filter_matches_ratio(raw, 0.95f);
  if (accepted.size() != 1) {
    std::cerr << "ratio filter rejected a clear match\n";
    return 1;
  }

  const auto mutual = match_mutual({a}, {b}, 0.95f);
  if (mutual.size() != 1 || mutual[0].first != 0 || mutual[0].second != 0) {
    std::cerr << "mutual match failed\n";
    return 1;
  }

  SiftFeature scaled;
  scaled.scale = 6.4f; // 1.6 * 4 -> octave ~2
  assign_octave_from_scale(scaled);
  if (scaled.octave != 2) {
    std::cerr << "octave from scale expected 2, got " << scaled.octave << "\n";
    return 1;
  }

  std::vector<unsigned char> mask(100, 0);
  mask[10 * 10 + 10] = 255;
  const auto kept = filter_features_by_mask({a, b}, mask.data(), 10, 10);
  if (kept.size() != 1 || kept[0].x != 10.0f) {
    std::cerr << "mask filter failed\n";
    return 1;
  }

  std::cout << "test_host_match ok\n";
  return 0;
}
