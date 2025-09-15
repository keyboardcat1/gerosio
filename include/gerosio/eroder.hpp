#pragma once

#include "gerosio/core.hpp"
#include "gerosio/context.hpp"

#include <future>
#include <memory>
#include <span>

namespace ger
{
  class GEROSIO_API Eroder
  {
  public:
    struct Data
    {
      std::span<const float> uplift;
      std::span<float> height, drainageArea;
    };

    enum ErosionMode : int32_t
    {
      STREAM_POWER = 0,
      HILL_SLOPE = 1,
      DEBRIS_FLOW = 2
    };

    struct Config
    {
      uint32_t iters;
      ErosionMode erosionMode = STREAM_POWER;
      float cellSize = 500.0f;
      float u = 0.01f;
      float k = 0.0005f;
      float k_d = 10.0f;
      float k_h = 2.0f;
      float p_sa = 0.8f;
      float p_sl = 2.0f;
      float dt = 50.0f;
    };

    const Context &context;
    const Extent extent;

    Eroder(const Context &context, const Extent extent);
    ~Eroder();

    void erode(Data data, Config config, std::function<void(const Result)> callback);
    std::future<Result> erode(Data data, Config config);

  private:
    class BackendStrategy;
    class GPUStrategy;
    class CPUStrategy;
    std::unique_ptr<BackendStrategy> pStrategy;
  };

}