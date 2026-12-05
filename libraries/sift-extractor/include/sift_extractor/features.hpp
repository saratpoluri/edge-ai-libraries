// SPDX-FileCopyrightText: (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cmath>
#include <vector>

namespace sift_extractor {

struct SiftFeature {
  float x = 0.0f;
  float y = 0.0f;
  float scale = 0.0f; // image-space sigma
  float orientation_degrees = 0.0f;
  float response = 0.0f;
  // Pyramid indices when known (OpenCL path fills these). -1 means unknown;
  // consumers may call assign_octave_from_scale() as a fallback.
  int octave = -1;
  int layer = -1;
  std::array<float, 128> descriptor{};
};

// Best / second-best descriptor match for one query feature (Lowe ratio uses
// ambiguity = second / (best + 1e-6)). Shared by host and OpenCL matchers.
struct SiftMatchResult {
  int match = -1;
  float score = 0.0f;
  float ambiguity = 1.0f;
  float match_x = 0.0f;
  float match_y = 0.0f;
};

// Approximate octave from image-space sigma when the backend did not publish one.
// Uses octave = floor(log2(scale / base_sigma)), clamped to >= 0.
inline void assign_octave_from_scale(SiftFeature &feature, float base_sigma = 1.6f) {
  if (feature.octave >= 0) return;
  if (!(feature.scale > 0.0f) || !(base_sigma > 0.0f)) {
    feature.octave = 0;
    return;
  }
  const float ratio = feature.scale / base_sigma;
  feature.octave = ratio > 1.0f ? static_cast<int>(std::floor(std::log2(ratio))) : 0;
  if (feature.octave < 0) feature.octave = 0;
}

inline void assign_octave_from_scale(std::vector<SiftFeature> &features,
                                     float base_sigma = 1.6f) {
  for (auto &feature : features) assign_octave_from_scale(feature, base_sigma);
}

// Keep features whose (x, y) land on non-zero mask pixels (CV_8U semantics:
// 0 = reject). Empty mask keeps all features. Mask is row-major, width*height.
inline std::vector<SiftFeature>
filter_features_by_mask(const std::vector<SiftFeature> &features,
                        const unsigned char *mask, int width, int height) {
  if (!mask || width <= 0 || height <= 0) return features;
  std::vector<SiftFeature> kept;
  kept.reserve(features.size());
  for (const auto &feature : features) {
    const int x = static_cast<int>(std::lround(feature.x));
    const int y = static_cast<int>(std::lround(feature.y));
    if (x < 0 || y < 0 || x >= width || y >= height) continue;
    if (mask[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
             static_cast<std::size_t>(x)] == 0)
      continue;
    kept.push_back(feature);
  }
  return kept;
}

} // namespace sift_extractor
