#pragma once

#include "gerosio/core.hpp"
#include "gerosio/context.hpp"

#include <limits>
#include <random>
#include <vector>

namespace ger {

class GEROSIO_API Mesh
  {
  public:
    static Mesh createPoissonDiskSampled(float frequency, float aspectRatio = 1.0f, uint32_t seed = std::ranlux24_base::default_seed, uint32_t maxAttempts = 30);

    Mesh() = delete;
    explicit Mesh(std::vector<float> &&points);
    explicit Mesh(std::vector<float> &&points, std::vector<uint32_t> &&triangles, std::vector<uint32_t> &&halfEdges);
    
    ~Mesh();

    const std::vector<float> &points() const { return points_; }
    const std::vector<uint32_t> &triangles() const { return triangles_; }
    const std::vector<uint32_t> &halfEdges() const { return halfEdges_; }

  private:
    std::vector<float> points_;
    std::vector<uint32_t> triangles_;
    std::vector<uint32_t> halfEdges_;
  };
}