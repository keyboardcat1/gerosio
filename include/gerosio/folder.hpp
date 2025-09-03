#pragma once

#include "gerosio/core.hpp"
#include "gerosio/context.hpp"
#include "gerosio/mesh.hpp"

#include <array>
#include <memory>

namespace ger
{

  class GEROSIO_API Folder
  {
  public:
    class PreSkeleton;

    struct Data
    {
      PreSkeleton &preSkeleton;
      std::span<float> uplift;
      std::span<const float> compression;
    };

    struct Config
    {
      float foldingSpeed;
    };

    struct Results
    {
    };

    const Context &context;
    const Extent extent;

    Folder(const Context &context, const Extent extent);
    ~Folder();

    void fold(Data maps, Config config, std::function<void(const Results)> callback);

  private:
    class BackendStrategy;
    class GPUStrategy;
    class CPUStrategy;
    std::shared_ptr<BackendStrategy> pStrategy;
  };

  class Folder::PreSkeleton
  {
  public:
    struct PreEdge
    {
      std::array<uint32_t, 5> centers;
      std::array<float, 10> normDirs;
    };

    const Extent extent;
    const Mesh &mesh;
    const std::vector<PreEdge> &preEdges() const { return preEdges_; }
    const std::vector<uint32_t> &renderedIdx() const { return renderedIdx_; }
    const std::vector<uint32_t> &renderedStr() const { return renderedStr_; }

    PreSkeleton(const Extent extent, const Mesh &mesh);
    ~PreSkeleton();

  private:
    std::vector<PreEdge> preEdges_;
    std::vector<uint32_t> renderedIdx_;
    std::vector<uint32_t> renderedStr_;
  };

  void jumpFloodAlgorithm(std::span<float> output, std::span<const float> input,
                          int width, int height);

}