#include "gerosio/mesh.hpp"

#include "utils/delaunator.hpp"
#include "utils/pds_Bridson.hpp"

#include <glm/vec2.hpp>

namespace ger
{

  Mesh Mesh::createPoissonDiskSampled(float frequency, float aspectRatio, uint32_t seed, uint32_t maxAttempts)
  {
    if (frequency <= 0)
    {
      throw std::invalid_argument("Frequency cannot be negative.");
    }
    std::ranlux24_base rng(seed);
    std::vector<glm::vec2> vec2s =
        blue_noise::bridson_2d::poisson_disc_sampling<glm::vec2, std::ranlux24_base>(
            blue_noise::bridson_2d::config{aspectRatio <= 1.0f ? aspectRatio : 1.0f, aspectRatio > 1.0f ? 1.0f / aspectRatio : 1.0f,
                                           1.0f/frequency, static_cast<int32_t>(maxAttempts)},
            rng);

    float *pFloat = reinterpret_cast<float *>(vec2s.data());
    std::vector<float> points(pFloat, pFloat + vec2s.size() * 2);
    return Mesh(std::move(points));
  }

  Mesh::Mesh(std::vector<float> &&points) : points_(std::move(points))
  {
    delaunator::Delaunator delaunator(points_);
    triangles_ = std::move(delaunator.triangles);
    halfEdges_ = std::move(delaunator.halfedges);
  }

  Mesh::Mesh(std::vector<float> &&points, std::vector<uint32_t> &&triangles, std::vector<uint32_t> &&halfEdges)
      : points_(std::move(points)), triangles_(std::move(triangles)), halfEdges_(std::move(halfEdges))
  {
  }

  Mesh::~Mesh() {};

}