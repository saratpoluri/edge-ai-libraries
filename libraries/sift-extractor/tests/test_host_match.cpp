// SPDX-FileCopyrightText: (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include <sift_extractor/features.hpp>
#include <sift_extractor/match.hpp>

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>

namespace {

sift_extractor::SiftFeature make_axis(int axis, float x = 0.0f, float y = 0.0f) {
  sift_extractor::SiftFeature f;
  f.x = x;
  f.y = y;
  f.scale = 1.6f;
  f.descriptor.fill(0.0f);
  f.descriptor[static_cast<std::size_t>(axis)] = 1.0f;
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

  // Orthogonal unit axes: a0↔b0 and a1↔b1 are unique nearest neighbors.
  SiftFeature a0 = make_axis(0, 10.0f, 10.0f);
  SiftFeature a1 = make_axis(1, 20.0f, 20.0f);
  SiftFeature b0 = make_axis(0, 12.0f, 10.0f);
  SiftFeature b1 = make_axis(1, 22.0f, 20.0f);

  const std::vector<SiftFeature> query{a0};
  const std::vector<SiftFeature> train{b0, b1};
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

  // Mutual needs ≥2 features per side so Lowe ambiguity is defined.
  const auto mutual = match_mutual({a0, a1}, {b0, b1}, 0.95f);
  if (mutual.size() != 2) {
    std::cerr << "mutual match failed, got " << mutual.size() << " pairs\n";
    return 1;
  }
  if (!(mutual[0] == std::make_pair(0, 0) || mutual[0] == std::make_pair(1, 1)) ||
      !(mutual[1] == std::make_pair(0, 0) || mutual[1] == std::make_pair(1, 1)) ||
      mutual[0] == mutual[1]) {
    std::cerr << "mutual match indices unexpected\n";
    return 1;
  }

  SiftFeature scaled;
  scaled.scale = 6.4f; // 1.6 * 4 -> octave ~2
  assign_octave_from_scale(scaled);
  if (scaled.octave != 2) {
    std::cerr << "octave from scale expected 2, got " << scaled.octave << "\n";
    return 1;
  }

  // 10x10 mask; keep feature at (5,5), drop (8,8).
  std::vector<unsigned char> mask(10 * 10, 0);
  mask[5 * 10 + 5] = 255;
  SiftFeature inside = make_axis(0, 5.0f, 5.0f);
  SiftFeature outside = make_axis(0, 8.0f, 8.0f);
  const auto kept = filter_features_by_mask({inside, outside}, mask.data(), 10, 10);
  if (kept.size() != 1 || kept[0].x != 5.0f) {
    std::cerr << "mask filter failed\n";
    return 1;
  }

  std::cout << "test_host_match ok\n";
  return 0;
}
