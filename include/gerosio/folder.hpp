#pragma once

#include "gerosio/core.hpp"
#include "gerosio/context.hpp"
#include "gerosio/mesh.hpp"

#include <array>
#include <future>
#include <memory>

namespace ger
{

  class GEROSIO_API Folder
  {
  public:
    class PreSkeleton;

    struct Data
    {
      const PreSkeleton &preSkeleton;
      std::span<const float> compression;
      std::span<float> uplift;
    };

    struct Config
    {
      float foldingSpeed;
    };

    const Context &context;
    const Extent extent;

    Folder(const Context &context, const Extent extent);
    ~Folder();

    void fold(Data maps, Config config, std::function<void(const Result)> callback);
    std::future<Result> fold(Data maps, Config config);
    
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

    const Extent extent() const { return extent_; }
    const Mesh &mesh() const { return mesh_.get(); }

    const std::vector<PreEdge> &preEdges() const { return preEdges_; }
    const std::vector<uint32_t> &renderedIdx() const { return renderedIdx_; }
    const std::vector<uint32_t> &renderedStr() const { return renderedStr_; }

    PreSkeleton(const Extent extent, Mesh &mesh);
    ~PreSkeleton();

  private:
    Extent extent_;
    std::reference_wrapper<Mesh> mesh_;

    std::vector<PreEdge> preEdges_;
    std::vector<uint32_t> renderedIdx_;
    std::vector<uint32_t> renderedStr_;
  };

}