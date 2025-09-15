#include "gerosio/folder.hpp"

#include "utils/asyncTaskProcessor.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/vec2.hpp>
#include <glm/gtx/norm.hpp>

#include <ranges>
#include <algorithm>
#include <execution>

namespace ger
{
  class Folder::BackendStrategy
  {
  public:
    struct Task
    {
      Data data;
      Config config;
      std::function<void(const Result)> callback;
    };

    BackendStrategy(const Context &context, const Extent &extent);
    virtual ~BackendStrategy() = default;

    void fold(Data maps, Config config, std::function<void(const Result)> callback);

  protected:
    const Context &context;
    const Extent &extent;

    AsyncTaskProcessor taskProcessor;

    virtual void processTask(Task task) = 0;
  };

  class Folder::GPUStrategy : public BackendStrategy
  {
  public:
    GPUStrategy(const Context &context, const Extent &extent);
    ~GPUStrategy();

  private:
    void processTask(Task task) override;
  };

  class Folder::CPUStrategy : public BackendStrategy
  {
  public:
    CPUStrategy(const Context &context, const Extent &extent);
    ~CPUStrategy();

    void processTask(Task task) override;

  private:
    void jumpFloodAlgorithm(std::vector<float> &distanceMap);
  };

  Folder::PreSkeleton::PreSkeleton(const Extent extent, Mesh &mesh) : extent_(extent), mesh_(mesh)
  {
    using namespace glm;

    auto toId = [extent](vec2 p) -> uint32_t
    {
      return static_cast<uint32_t>(std::floor(p.x * extent.width) + extent.width * std::floor(p.y * extent.height));
    };

    auto clampToExtent = [extent](vec2 p) -> vec2
    {
      return vec2(std::clamp(p.x, 0.0f, static_cast<float>(extent.width)),
                  std::clamp(p.y, 0.0f, static_cast<float>(extent.height)));
    };

    auto render = [extent, &renderedIdx_ = renderedIdx_, &renderedStr_ = renderedStr_](vec2 p, vec2 q)
    {
      renderedIdx_.push_back(renderedStr_.size());

      int p_x = std::floor(p.x * extent.width);
      int p_y = std::floor(p.y * extent.height);
      int q_x = std::floor(q.x * extent.width);
      int q_y = std::floor(q.y * extent.height);

      int dx = std::abs(q_x - p_x);
      int dy = std::abs(q_y - p_y);
      int sx = (p_x < q_x) ? 1 : -1;
      int sy = (p_y < q_y) ? 1 : -1;
      int err = dx - dy;

      int x = p_x;
      int y = p_y;

      while (true)
      {
        // Set pixel if within bounds
        if (x >= 0 && x < extent.width && y >= 0 && y < extent.height)
        {
          renderedStr_.push_back(x + y * extent.width);
        }

        if (x == q_x && y == q_y)
          break;

        int e2 = 2 * err;
        if (e2 > -dy)
        {
          err -= dy;
          x += sx;
        }
        if (e2 < dx)
        {
          err += dx;
          y += sy;
        }
      }

      renderedStr_.push_back(UINT32_MAX);
    };

    const auto &points = mesh.points();
    const auto &triangles = mesh.triangles();
    const auto &halfEdges = mesh.halfEdges();

    preEdges_.resize(halfEdges.size());

    for (uint32_t i = 0; i < halfEdges.size(); ++i)
    {
      uint32_t j = halfEdges[i];
      if (i > j)
        continue;

      const uint32_t start = 3 * (i / 3);
      const uint32_t A_id = triangles[start + (i + 0) % 3];
      const uint32_t B_id = triangles[start + (i + 2) % 3];
      const uint32_t C_id = triangles[start + (i + 1) % 3];

      const float *pointA = &points[2 * A_id];
      const float *pointB = &points[2 * B_id];
      const float *pointC = &points[2 * C_id];

      vec2 A(pointA[0], pointA[1]);
      vec2 B(pointB[0], pointB[1]);
      vec2 C(pointC[0], pointC[1]);
      vec2 D;

      if (j == UINT32_MAX)
      {
        vec2 BC = C - B;
        float t = dot(A - B, BC) / dot(BC, BC);
        D = 2.0f * (B + t * BC) - A;
      }
      else
      {
        const uint32_t D_id = triangles[3 * (j / 3) + (j + 2) % 3];
        const float *pointD = &points[2 * D_id];
        D = vec2(pointD[0], pointD[1]);
      }

      vec2 L1 = (A + B) * 0.5f;
      vec2 L2 = (B + C) * 0.5f;
      vec2 R1 = (C + D) * 0.5f;
      vec2 R2 = (D + A) * 0.5f;

      vec2 O1 = clampToExtent((L1 + R1) * 0.5f);
      vec2 O2 = clampToExtent((L1 + R2) * 0.5f);
      vec2 O3 = clampToExtent((L2 + R1) * 0.5f);
      vec2 O4 = clampToExtent((L2 + R2) * 0.5f);
      vec2 O5 = clampToExtent((A + C) * 0.5f);

      vec2 v1 = normalize(L1 - R1);
      vec2 v2 = normalize(L1 - R2);
      vec2 v3 = normalize(L2 - R1);
      vec2 v4 = normalize(L2 - R2);
      vec2 v5 = normalize(A - C);

      PreEdge preEdge = {
          .centers{toId(O1), toId(O2), toId(O3), toId(O4), toId(O5)},
          .normDirs{v1.x, v1.y, v2.x, v2.y, v3.x, v3.y, v4.x, v4.y, v5.x, v5.y}};
      preEdges_[i] = preEdge;
      if (j != UINT32_MAX)
        preEdges_[j] = preEdge;
    }

    renderedIdx_.reserve(3 * triangles.size());
    renderedStr_.reserve(extent.size());

    for (uint32_t i = 0; i < triangles.size() / 3; ++i)
    {
      const uint32_t A_id = triangles[3 * i + 0];
      const uint32_t B_id = triangles[3 * i + 1];
      const uint32_t C_id = triangles[3 * i + 2];
      const float *pointA = &points[2 * A_id];
      const float *pointB = &points[2 * B_id];
      const float *pointC = &points[2 * C_id];

      vec2 A(pointA[0], pointA[1]);
      vec2 B(pointB[0], pointB[1]);
      vec2 C(pointC[0], pointC[1]);

      vec2 a = (B + C) * 0.5f;
      vec2 b = (C + A) * 0.5f;
      vec2 c = (A + B) * 0.5f;
      vec2 O = (A + B + C) / 3.0f;

      render(A, B);
      render(B, C);
      render(C, A);
      render(a, b);
      render(b, c);
      render(c, a);
      render(a, O);
      render(b, O);
      render(c, O);
    }
  }

  Folder::PreSkeleton::~PreSkeleton()
  {
  }

  Folder::Folder(const Context &context, const Extent extent) : context(context), extent(extent)
  {
    if (context.isGPUAvailable())
    {
      pStrategy = std::make_shared<GPUStrategy>(context, this->extent);
    }
    else
    {
      pStrategy = std::make_shared<CPUStrategy>(context, this->extent);
    }
  }

  Folder::~Folder()
  {
  }

  void Folder::fold(Data data, Config config, std::function<void(const Result)> callback)
  {
    if (data.uplift.size() < extent.size())
    {
      throw std::invalid_argument("Size of data.uplift must be at least width*height.");
    }
    if (data.uplift.size() < extent.size())
    {
      throw std::invalid_argument("Size of data.compression be at least 2*width*height.");
    }
    if (data.preSkeleton.extent() != extent)
    {
      throw std::invalid_argument("data.preSkeleton.extent must be same as this->extent.");
    }
    return pStrategy->fold(std::move(data), std::move(config), std::move(callback));
  }

  std::future<Result> Folder::fold(Data data, Config config)
  {
    auto promise = std::make_shared<std::promise<Result>>();
    std::future<Result> future = promise->get_future();
    fold(std::move(data), std::move(config), [promise](auto out)
         { promise->set_value(out); });
    return future;
  }

  Folder::BackendStrategy::BackendStrategy(const Context &context, const Extent &extent) : context(context), extent(extent)
  {
  }

  void Folder::BackendStrategy::fold(Data data, Config config, std::function<void(const Result)> callback)
  {
    auto task = std::bind(&BackendStrategy::processTask, this,
                          Task{std::move(data), std::move(config), std::move(callback)});
    taskProcessor.push(task);
  }

  Folder::GPUStrategy::GPUStrategy(const Context &context, const Extent &extent) : BackendStrategy(context, extent)
  {
    taskProcessor.start();
  }

  Folder::GPUStrategy::~GPUStrategy()
  {
    taskProcessor.stop();
  }

  void Folder::GPUStrategy::processTask(Task task)
  {
  }

  Folder::CPUStrategy::CPUStrategy(const Context &context, const Extent &extent) : BackendStrategy(context, extent)
  {
    taskProcessor.start();
  }

  Folder::CPUStrategy::~CPUStrategy()
  {
    taskProcessor.stop();
  }

  void Folder::CPUStrategy::processTask(Task task)
  {
    const auto &preSkeleton = task.data.preSkeleton;
    const auto &compression = task.data.compression;
    const auto &uplift = task.data.uplift;

    auto draw = [&preSkeleton](uint32_t idx, std::vector<float> &skeleton)
    {
      auto i = preSkeleton.renderedIdx()[idx];
      while (true)
      {
        auto id = preSkeleton.renderedStr()[i];
        if (id == UINT32_MAX)
          break;
        skeleton[id] = 0.0f;
        ++i;
      }
    };

    std::vector<float> topSkeleton(extent.size(), std::numeric_limits<float>::max()),
        bottomSkeleton(extent.size(), std::numeric_limits<float>::max());

    // pre-compute compression magnitude
    std::vector<float> magn_compression;
    magn_compression.reserve(extent.size());
    for (int i = 0; i < extent.size(); ++i)
    {
      magn_compression.push_back(glm::length(glm::vec2(compression[2 * i], compression[2 * i + 1])));
    }

    for (uint32_t tri = 0; tri < preSkeleton.mesh().triangles().size() / 3; ++tri)
    {
      std::array<float, 3> energies{0.0f, 0.0f, 0.0f};
      char configurationId = 0b000; // which edges are top, as in 0b101 means edge 1 and 3 are top
      // for each edge in a triangle: compute energy and compare with dual energies to determine if part of top skeleton
      for (int edge = 0; edge < 3; ++edge)
      {
        bool isTop = true;
        const PreSkeleton::PreEdge &preEdge = preSkeleton.preEdges()[3 * tri + edge];
        float energy = std::abs(glm::dot(
            glm::vec2(compression[2 * preEdge.centers[4]], compression[2 * preEdge.centers[4] + 1]) / magn_compression[preEdge.centers[4]],
            glm::vec2(preEdge.normDirs[8], preEdge.normDirs[9])));
        for (int dual = 0; dual < 4; ++dual)
        {
          float dualEnergy = std::abs(glm::dot(
              glm::vec2(compression[2 * preEdge.centers[dual]], compression[2 * preEdge.centers[dual] + 1]) / magn_compression[preEdge.centers[dual]],
              glm::vec2(preEdge.normDirs[2 * dual], preEdge.normDirs[2 * dual + 1])));
          if (energy > dualEnergy)
          {
            isTop = false;
            break;
          }
        }
        if (!isTop)
          continue;
        configurationId |= 1 << edge; // make this edge top
        energies[edge] = energy;
      }

      if (configurationId == 0b111)
      {
        if (energies[0] <= energies[1] && energies[0] <= energies[2])
        {
          configurationId = 0b110;
        }
        else if (energies[1] <= energies[2] && energies[1] <= energies[0])
        {
          configurationId = 0b101;
        }
        else
        {
          configurationId = 0b011;
        }
      }

      if (configurationId & 0b001)
      {
        draw(9 * tri + 0, topSkeleton);
      }
      if (configurationId & 0b010)
      {
        draw(9 * tri + 1, topSkeleton);
      }
      if (configurationId & 0b100)
      {
        draw(9 * tri + 2, topSkeleton);
      }

      switch (configurationId)
      {
      case 0b001:
        draw(9 * tri + 3, bottomSkeleton);
        break;
      case 0b010:
        draw(9 * tri + 4, bottomSkeleton);
        break;
      case 0b100:
        draw(9 * tri + 5, bottomSkeleton);
        break;
      case 0b101:
        draw(9 * tri + 6, bottomSkeleton);
        break;
      case 0b011:
        draw(9 * tri + 7, bottomSkeleton);
        break;
      case 0b110:
        draw(9 * tri + 8, bottomSkeleton);
        break;
      default:
        draw(9 * tri + 6, bottomSkeleton);
        draw(9 * tri + 7, bottomSkeleton);
        draw(9 * tri + 8, bottomSkeleton);
        break;
      }
    }
    auto start = std::chrono::steady_clock::now();
    jumpFloodAlgorithm(topSkeleton);
    jumpFloodAlgorithm(bottomSkeleton);

    for (int y = 0; y < extent.height; ++y)
      for (int x = 0; x < extent.width; ++x)
      {
        auto id = x + y * extent.width;
        float u = 0.5f * task.config.foldingSpeed * magn_compression[id] * (1 + std::cos(M_PIf32 * topSkeleton[id] / (topSkeleton[id] + bottomSkeleton[id])));
        u = std::isfinite(u) ? u : 0;
        uplift[id] = u;
      }

    task.callback(SUCCESS);
  }

  void Folder::CPUStrategy::jumpFloodAlgorithm(std::vector<float> &distanceMap)
  {
    const int width = extent.width;
    const int height = extent.height;
    const int size = width * height;

    std::vector<glm::vec2> positions(size, glm::vec2(-1.0f, -1.0f));
    std::vector<glm::vec2> tempPositions(size);

#pragma omp parallel for collapse(2)
    for (int y = 0; y < height; ++y)
    {
      for (int x = 0; x < width; ++x)
      {
        int idx = x + y * width;
        if (distanceMap[idx] == 0.0f)
        {
          positions[idx] = glm::vec2(x, y);
        }
      }
    }

    int step = std::max(width, height) / 2;

    const int dx_offsets[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const int dy_offsets[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

    while (step >= 1)
    {
#pragma omp parallel for collapse(2)
      for (int y = 0; y < height; ++y)
      {
        for (int x = 0; x < width; ++x)
        {
          int currentIdx = x + y * width;
          glm::vec2 bestPos = positions[currentIdx];
          float bestDist = (bestPos.x >= 0) ? glm::distance2(glm::vec2(x, y), bestPos) : std::numeric_limits<float>::max();

          for (int i = 0; i < 8; ++i)
          {
            int dx = dx_offsets[i];
            int dy = dy_offsets[i];

            int nx = x + dx * step;
            int ny = y + dy * step;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height)
            {
              int neighborIdx = nx + ny * width;
              const glm::vec2 &neighborPos = positions[neighborIdx];

              if (neighborPos.x >= 0)
              {
                float dx_val = x - neighborPos.x;
                float dy_val = y - neighborPos.y;
                float dist = dx_val * dx_val + dy_val * dy_val;

                if (dist < bestDist)
                {
                  bestDist = dist;
                  bestPos = neighborPos;
                }
              }
            }
          }

          tempPositions[currentIdx] = bestPos;
        }
      }

      std::swap(positions, tempPositions);
      step /= 2;
    }

#pragma omp parallel for collapse(2)
    for (int y = 0; y < height; ++y)
    {
      for (int x = 0; x < width; ++x)
      {
        int idx = x + y * width;
        const glm::vec2 &pos = positions[idx];

        if (pos.x >= 0)
        {
          float dx = x - pos.x;
          float dy = y - pos.y;
          distanceMap[idx] = std::sqrt(dx * dx + dy * dy);
        }
        else
        {
          distanceMap[idx] = 1.0f; // so that it doesn't break with -nan's
        }
      }
    }
  }
}