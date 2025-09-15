#include "gerosio/eroder.hpp"

#include "shaders.hpp"
#include "utils/gpu.hpp"
#include "utils/asyncTaskProcessor.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/vec2.hpp>
#include <glm/integer.hpp>

namespace ger
{
  class Eroder::BackendStrategy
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

    void erode(Data data, Config config, std::function<void(const Result)> callback);

  protected:
    const Context &context;
    const Extent &extent;

    AsyncTaskProcessor taskProcessor;

    virtual void processTask(Task task) = 0;
  };

  class Eroder::GPUStrategy : public BackendStrategy
  {

  public:
    GPUStrategy(const Context &context, const Extent &extent);
    ~GPUStrategy();

  private:
    struct UniformBufferObject
    {
      int erosionMode;
      float cellSize;
      float u;
      float k;
      float k_d;
      float k_h;
      float p_sa;
      float p_sl;
      float dt;
    };

    vk::DescriptorSetLayout descriptorSetLayout = nullptr;
    vk::PipelineLayout pipelineLayout = nullptr;
    vk::Pipeline pipeline = nullptr;

    vk::Buffer uniformBuffer = nullptr;
    vk::DeviceMemory uniformBufferMemory = nullptr;
    void *uniformBufferMaped = nullptr;

    const size_t staticBufferCount = 1;
    std::vector<gpu::StaticBuffer> staticBuffers;

    const size_t switchBufferCount = 2;
    std::vector<gpu::SwitchBuffer> switchBuffers;

    const size_t numBuffers = 1 + staticBufferCount + 2 * switchBufferCount;

    vk::DescriptorPool descriptorPool = nullptr;
    std::vector<vk::DescriptorSet> descriptorSets;

    vk::CommandPool commandPool = nullptr;
    std::vector<vk::CommandBuffer> commandBuffers;

    vk::Semaphore uploadCompleteSemaphore = nullptr;
    vk::Semaphore computeCompleteSemaphore = nullptr;
    vk::Fence downloadCompleteFence = nullptr;

    void processTask(Task task) override;

    void createDescriptorSetLayout();
    void createPipeline();
    void createBuffers();
    void createDescriptorPool();
    void createDescriptorSet();
    void createCommandPool();
    void createCommandBuffers();
    void createSyncObjects();
  };

  class Eroder::CPUStrategy : public BackendStrategy
  {
  public:
    CPUStrategy(const Context &context, const Extent &extent);
    ~CPUStrategy();
  
  private:
    void processTask(Task task) override;
  };

  Eroder::Eroder(const Context &context, const Extent extent) : context(context), extent(extent)
  {
    if (context.isGPUAvailable())
    {
      pStrategy = std::make_unique<GPUStrategy>(context, this->extent);
    }
    else
    {
      pStrategy = std::make_unique<CPUStrategy>(context, this->extent);
    }
  }

  Eroder::~Eroder()
  {
  }

  void Eroder::erode(Data data, Config config, std::function<void(const Result)> callback)
  {
    if (data.height.size() < extent.size() || data.drainageArea.size() < extent.size() ||
        data.uplift.size() < extent.size())
    {
      throw std::invalid_argument("Size of spans must be at least width*height.");
    }
    return pStrategy->erode(std::move(data), std::move(config), std::move(callback));
  }

  std::future<Result> Eroder::erode(Data data, Config config) {
    auto promise = std::make_shared<std::promise<Result>>();
    std::future<Result> future = promise->get_future();
    erode(std::move(data), std::move(config), [promise](auto out) { promise->set_value(out); });
    return future;
  }

  Eroder::BackendStrategy::BackendStrategy(const Context &context, const Extent &extent) : context(context), extent(extent)
  {
  }

  void Eroder::BackendStrategy::erode(Data data, Config config, std::function<void(const Result)> callback)
  {
    auto task = std::bind(&BackendStrategy::processTask, this,
                          Task{std::move(data), std::move(config), std::move(callback)});
    taskProcessor.push(task);
  }

  Eroder::GPUStrategy::GPUStrategy(const Context &context, const Extent &extent) : BackendStrategy(context, extent)
  {
    taskProcessor.start();

    createDescriptorSetLayout();
    createPipeline();
    createBuffers();
    createDescriptorPool();
    createDescriptorSet();
    createCommandPool();
    createCommandBuffers();
    createSyncObjects();
  }

  Eroder::GPUStrategy::~GPUStrategy()
  {
    taskProcessor.stop();

    context.device().destroySemaphore(uploadCompleteSemaphore);
    context.device().destroySemaphore(computeCompleteSemaphore);
    context.device().destroyFence(downloadCompleteFence);

    context.device().destroyDescriptorPool(descriptorPool);

    context.device().destroyCommandPool(commandPool);

    context.device().unmapMemory(uniformBufferMemory);
    context.device().destroyBuffer(uniformBuffer);
    context.device().freeMemory(uniformBufferMemory);

    for (auto &staticBuffer : staticBuffers)
    {
      staticBuffer.destroy();
    }

    for (auto &switchBuffer : switchBuffers)
    {
      switchBuffer.destroy();
    }

    context.device().destroyPipelineLayout(pipelineLayout);
    context.device().destroyPipeline(pipeline);

    context.device().destroyDescriptorSetLayout(descriptorSetLayout);
  }

  void Eroder::GPUStrategy::processTask(Task task)
  {
    vk::CommandBuffer &uploadCmdBuffer = commandBuffers[0],
                      computeCmdBuffer = commandBuffers[1],
                      downloadCmdBuffer = commandBuffers[2];

    gpu::StaticBuffer &upliftBuffer = staticBuffers[0];
    gpu::SwitchBuffer &heightBuffer = switchBuffers[0];
    gpu::SwitchBuffer &drainageAreaBuffer = switchBuffers[1];

    UniformBufferObject uniformBufferObject{
        .erosionMode = task.config.erosionMode,
        .cellSize = task.config.cellSize,
        .u = task.config.u,
        .k = task.config.k,
        .k_d = task.config.k_d,
        .k_h = task.config.k_h,
        .p_sa = task.config.p_sa,
        .p_sl = task.config.p_sl,
        .dt = task.config.dt};

    context.device().resetFences(downloadCompleteFence);
    context.device().resetCommandPool(commandPool);

    std::memcpy(uniformBufferMaped, &uniformBufferObject, sizeof(uniformBufferObject));
    std::memcpy(upliftBuffer.stagingBufferMaped, task.data.uplift.data(), upliftBuffer.size);
    std::memcpy(heightBuffer.stagingBufferMaped, task.data.height.data(), heightBuffer.size);
    std::memcpy(drainageAreaBuffer.stagingBufferMaped, task.data.drainageArea.data(), drainageAreaBuffer.size);

    vk::CommandBufferBeginInfo beginInfo(vk::CommandBufferUsageFlagBits::eOneTimeSubmit);

    // UPLOAD
    uploadCmdBuffer.begin(beginInfo);
    for (auto &staticBuffer : staticBuffers)
    {
      const vk::BufferCopy copyRegion(0, 0, staticBuffer.size);
      uploadCmdBuffer.copyBuffer(staticBuffer.stagingBuffer, staticBuffer.SSBuffer, copyRegion);
      vk::BufferMemoryBarrier uploadBufferBarrier(
          vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eShaderRead,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
          staticBuffer.SSBuffer, 0, VK_WHOLE_SIZE);
      uploadCmdBuffer.pipelineBarrier(
          vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader,
          {}, {}, uploadBufferBarrier, {});
    }
    for (auto &switchBuffer : switchBuffers)
    {
      vk::BufferCopy copyRegion(0, 0, switchBuffer.size);
      uploadCmdBuffer.copyBuffer(switchBuffer.stagingBuffer, switchBuffer.SSBufferA, copyRegion);
      vk::BufferMemoryBarrier uploadBufferBarrierA(
          vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eShaderRead,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
          switchBuffer.SSBufferA, 0, VK_WHOLE_SIZE);
      uploadCmdBuffer.pipelineBarrier(
          vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader,
          {}, {}, uploadBufferBarrierA, {});
      uploadCmdBuffer.copyBuffer(switchBuffer.stagingBuffer, switchBuffer.SSBufferB, copyRegion);
      vk::BufferMemoryBarrier uploadBufferBarrierB(
          vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eShaderRead,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
          switchBuffer.SSBufferB, 0, VK_WHOLE_SIZE);
      uploadCmdBuffer.pipelineBarrier(
          vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader,
          {}, {}, uploadBufferBarrierB, {});
    }
    uploadCmdBuffer.end();

    // COMPUTE
    uint32_t groupCountX = (extent.width + 15) / 16, groupCountY = (extent.height + 15) / 16;
    computeCmdBuffer.begin(beginInfo);
    computeCmdBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);

    bool pingPong = false;
    for (int i = 0; i < task.config.iters; ++i)
    {
      computeCmdBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, pipelineLayout, 0,
                                          descriptorSets[pingPong], {});
      computeCmdBuffer.dispatch(groupCountX, groupCountY, 1);

      for (auto &switchBuffer : switchBuffers)
      {
        vk::BufferMemoryBarrier barrier(
            vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eShaderRead,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            pingPong ? switchBuffer.SSBufferA : switchBuffer.SSBufferB, 0, VK_WHOLE_SIZE);
        computeCmdBuffer.pipelineBarrier(
            vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eComputeShader,
            {}, {}, barrier, {});
      }

      pingPong = !pingPong;
    }

    // prepare for download
    for (auto &staticBuffer : staticBuffers)
    {
      vk::BufferMemoryBarrier downloadBufferBarrier(
          vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eTransferRead,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
          staticBuffer.SSBuffer, 0, VK_WHOLE_SIZE);
      computeCmdBuffer.pipelineBarrier(
          vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eTransfer,
          {}, {}, downloadBufferBarrier, {});
    }

    for (auto &switchBuffer : switchBuffers)
    {
      vk::BufferMemoryBarrier downloadBufferBarrier(
          vk::AccessFlagBits::eShaderWrite, vk::AccessFlagBits::eTransferRead,
          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
          !pingPong ? switchBuffer.SSBufferA : switchBuffer.SSBufferB, 0, VK_WHOLE_SIZE);
      computeCmdBuffer.pipelineBarrier(
          vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eTransfer,
          {}, {}, downloadBufferBarrier, {});
    }
    computeCmdBuffer.end();

    // DOWNLOAD
    downloadCmdBuffer.begin(beginInfo);
    for (auto &switchBuffer : switchBuffers)
    {
      vk::BufferCopy copyRegion(0, 0, switchBuffer.size);
      downloadCmdBuffer.copyBuffer(!pingPong ? switchBuffer.SSBufferA : switchBuffer.SSBufferB,
                                   switchBuffer.stagingBuffer, copyRegion);
    }
    downloadCmdBuffer.end();

    vk::PipelineStageFlags transferStage = vk::PipelineStageFlagBits::eTransfer;
    vk::PipelineStageFlags computeShaderStage = vk::PipelineStageFlagBits::eComputeShader;

    std::vector<vk::SubmitInfo> submitInfos = {
        vk::SubmitInfo({}, {}, uploadCmdBuffer, uploadCompleteSemaphore),
        vk::SubmitInfo(uploadCompleteSemaphore, computeShaderStage, computeCmdBuffer, computeCompleteSemaphore),
        vk::SubmitInfo(computeCompleteSemaphore, computeShaderStage, downloadCmdBuffer)};

    context.queue().submit(submitInfos, downloadCompleteFence);

    auto start = std::chrono::steady_clock::now();

    if (context.device().waitForFences(downloadCompleteFence, VK_TRUE, UINT64_MAX) != vk::Result::eSuccess)
    {
      task.callback(ERROR_VULKAN);
    }

    std::memcpy(task.data.height.data(), heightBuffer.stagingBufferMaped, heightBuffer.size);
    std::memcpy(task.data.drainageArea.data(), drainageAreaBuffer.stagingBufferMaped, drainageAreaBuffer.size);

    task.callback(SUCCESS);
  }

  void Eroder::GPUStrategy::createDescriptorSetLayout()
  {
    std::vector<vk::DescriptorSetLayoutBinding> layoutBindings(numBuffers);
    layoutBindings[0] = vk::DescriptorSetLayoutBinding(
        0, vk::DescriptorType::eUniformBuffer, 1, vk::ShaderStageFlagBits::eCompute);

    for (int i = 0; i < staticBufferCount + 2 * switchBufferCount; ++i)
    {
      layoutBindings[1 + i] = vk::DescriptorSetLayoutBinding(
          1 + i, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute);
    }

    vk::DescriptorSetLayoutCreateInfo layoutInfo({}, layoutBindings);
    descriptorSetLayout = context.device().createDescriptorSetLayout(layoutInfo);
  }

  void Eroder::GPUStrategy::createPipeline()
  {
    vk::ShaderModule shaderModule = gpu::createShaderModule(context, gpu::shaders::eroder_comp);

    std::vector<vk::SpecializationMapEntry> specializationMapEntries = {
        vk::SpecializationMapEntry(0, 0, sizeof(uint32_t)),
        vk::SpecializationMapEntry(1, sizeof(uint32_t), sizeof(uint32_t))};

    vk::SpecializationInfo specializationInfo(specializationMapEntries.size(),
                                              specializationMapEntries.data(), sizeof(Extent), &extent);

    vk::PipelineShaderStageCreateInfo shaderStageInfo(
        {}, vk::ShaderStageFlagBits::eCompute, shaderModule, "main", &specializationInfo);

    vk::PipelineLayoutCreateInfo pipelineLayoutInfo({}, descriptorSetLayout);
    pipelineLayout = context.device().createPipelineLayout(pipelineLayoutInfo);

    vk::ComputePipelineCreateInfo pipelineInfo({}, shaderStageInfo, pipelineLayout);
    auto result = context.device().createComputePipeline(nullptr, pipelineInfo);
    pipeline = result.value;

    context.device().destroyShaderModule(shaderModule);
  }

  void Eroder::GPUStrategy::createBuffers()
  {
    vk::BufferCreateInfo uniformBufferInfo(
        {}, sizeof(UniformBufferObject),
        vk::BufferUsageFlagBits::eUniformBuffer,
        vk::SharingMode::eExclusive);
    uniformBuffer = context.device().createBuffer(uniformBufferInfo);

    vk::MemoryRequirements memRequirements = context.device().getBufferMemoryRequirements(uniformBuffer);
    vk::MemoryAllocateInfo allocInfo(
        memRequirements.size,
        gpu::findMemoryType(context, memRequirements.memoryTypeBits,
                            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent));
    uniformBufferMemory = context.device().allocateMemory(allocInfo);
    context.device().bindBufferMemory(uniformBuffer, uniformBufferMemory, 0);
    uniformBufferMaped = context.device().mapMemory(uniformBufferMemory, 0, sizeof(UniformBufferObject));

    for (int i = 0; i < staticBufferCount; ++i)
    {
      staticBuffers.emplace_back(context, sizeof(float) * extent.size());
      staticBuffers[i].create();
    }

    for (int i = 0; i < switchBufferCount; ++i)
    {
      switchBuffers.emplace_back(context, sizeof(float) * extent.size());
      switchBuffers[i].create();
    }
  }

  void Eroder::GPUStrategy::createDescriptorPool()
  {
    std::vector<vk::DescriptorPoolSize> poolSizes = {
        vk::DescriptorPoolSize(vk::DescriptorType::eUniformBuffer, 2),
        vk::DescriptorPoolSize(vk::DescriptorType::eStorageBuffer, 2 * static_cast<uint32_t>(staticBufferCount + 2 * switchBufferCount))};

    vk::DescriptorPoolCreateInfo poolInfo({}, 2, poolSizes);
    descriptorPool = context.device().createDescriptorPool(poolInfo);
  }

  void Eroder::GPUStrategy::createDescriptorSet()
  {
    std::vector<vk::DescriptorSetLayout> layouts(2, descriptorSetLayout);
    vk::DescriptorSetAllocateInfo allocInfo(descriptorPool, layouts);
    descriptorSets = context.device().allocateDescriptorSets(allocInfo);

    std::vector<vk::DescriptorBufferInfo> bufferInfos(numBuffers);
    bufferInfos[0] = vk::DescriptorBufferInfo(uniformBuffer, 0, sizeof(UniformBufferObject));

    for (int i = 0; i < staticBufferCount; ++i)
    {
      bufferInfos[1 + i] = vk::DescriptorBufferInfo(staticBuffers[i].SSBuffer, 0, staticBuffers[i].size);
    }

    for (int i = 0; i < switchBufferCount; ++i)
    {
      vk::DeviceSize bufferSize = switchBuffers[i].size;
      bufferInfos[1 + i + staticBufferCount] = vk::DescriptorBufferInfo(switchBuffers[i].SSBufferA, 0, bufferSize);
      bufferInfos[1 + i + staticBufferCount + switchBufferCount] = vk::DescriptorBufferInfo(switchBuffers[i].SSBufferB, 0, bufferSize);
    }

    std::vector<vk::WriteDescriptorSet> descriptorWrites;
    descriptorWrites.reserve(2 * numBuffers);

    for (int n = 0; n < 2; ++n)
    {
      descriptorWrites.push_back(vk::WriteDescriptorSet(
          descriptorSets[n], 0, 0, 1, vk::DescriptorType::eUniformBuffer, nullptr, &bufferInfos[0]));

      for (int i = 0; i < staticBufferCount; ++i)
      {
        descriptorWrites.push_back(vk::WriteDescriptorSet(
            descriptorSets[n], 1 + i, 0, 1, vk::DescriptorType::eStorageBuffer, nullptr, &bufferInfos[1 + i]));
      }

      for (int i = 0; i < switchBufferCount; ++i)
      {
        descriptorWrites.push_back(vk::WriteDescriptorSet(
            descriptorSets[n], 1 + i + staticBufferCount, 0, 1, vk::DescriptorType::eStorageBuffer,
            nullptr, &bufferInfos[1 + i + staticBufferCount + n * switchBufferCount]));

        descriptorWrites.push_back(vk::WriteDescriptorSet(
            descriptorSets[n], 1 + i + staticBufferCount + switchBufferCount, 0, 1, vk::DescriptorType::eStorageBuffer,
            nullptr, &bufferInfos[1 + i + staticBufferCount + (!n) * switchBufferCount]));
      }
    }

    context.device().updateDescriptorSets(descriptorWrites, {});
  }

  void Eroder::GPUStrategy::createCommandPool()
  {
    vk::CommandPoolCreateInfo poolInfo(
        vk::CommandPoolCreateFlagBits::eResetCommandBuffer, context.computeQueueFamilyIndex());
    commandPool = context.device().createCommandPool(poolInfo);
  }

  void Eroder::GPUStrategy::createCommandBuffers()
  {
    vk::CommandBufferAllocateInfo allocInfo(
        commandPool, vk::CommandBufferLevel::ePrimary, 3);
    commandBuffers = context.device().allocateCommandBuffers(allocInfo);
  }

  void Eroder::GPUStrategy::createSyncObjects()
  {
    uploadCompleteSemaphore = context.device().createSemaphore(vk::SemaphoreCreateInfo());
    computeCompleteSemaphore = context.device().createSemaphore(vk::SemaphoreCreateInfo());
    downloadCompleteFence = context.device().createFence(vk::FenceCreateInfo());
  }

  Eroder::CPUStrategy::CPUStrategy(const Context &context, const Extent &extent)
      : BackendStrategy(context, extent)
  {
    taskProcessor.start();
  }

  Eroder::CPUStrategy::~CPUStrategy()
  {
    taskProcessor.stop();
  }

  void Eroder::CPUStrategy::processTask(Task task)
  {
    using namespace glm;

    const size_t size = extent.size();
    std::vector<float> heightA(size), heightB(size);
    std::vector<float> drainageAreaA(size), drainageAreaB(size);

    std::copy(task.data.height.begin(), task.data.height.end(), heightA.begin());
    std::copy(task.data.drainageArea.begin(), task.data.drainageArea.end(), drainageAreaA.begin());
    std::copy(task.data.height.begin(), task.data.height.end(), heightB.begin());
    std::copy(task.data.drainageArea.begin(), task.data.drainageArea.end(), drainageAreaB.begin());

    bool pingPong = false;

    const uint32 nx = extent.width;
    const uint32 ny = extent.height;
    constexpr ivec2 next8[8] = {ivec2(0, 1), ivec2(1, 1), ivec2(1, 0), ivec2(1, -1),
                                ivec2(0, -1), ivec2(-1, -1), ivec2(-1, 0), ivec2(-1, 1)};

    for (int i = 0; i < task.config.iters; ++i)
    {
      const auto &params = task.config;
      const auto &u = task.data.uplift;
      const auto &h_in = !pingPong ? heightA : heightB;
      const auto &da_in = !pingPong ? drainageAreaA : drainageAreaB;
      auto &h_out = pingPong ? heightA : heightB;
      auto &da_out = pingPong ? drainageAreaA : drainageAreaB;

      auto toIndex1 = [&](int32 i, int32 j)
      { return i + nx * j; };
      auto toIndex2 = [&](ivec2 p)
      { return p.x + nx * p.y; };

      auto slope = [&](ivec2 p, ivec2 q)
      {
        if (p.x < 0 || p.x >= nx || p.y < 0 || p.y >= ny)
          return 0.0f;
        if (q.x < 0 || q.x >= nx || q.y < 0 || q.y >= ny)
          return 0.0f;
        if (p == q)
          return 0.0f;
        int32 index_p = toIndex1(p.x, p.y);
        int32 index_q = toIndex1(q.x, q.y);
        float d = params.cellSize * length(vec2(p) - vec2(q));
        return (h_in[index_q] - h_in[index_p]) / d;
      };

      auto laplacian_h = [&](ivec2 p)
      {
        float lapl = 0.0f;
        int32 i = p.x;
        int32 j = p.y;

        if (i == 0)
          lapl += (h_in[toIndex1(i, j)] - 2.0f * h_in[toIndex1(i + 1, j)] + h_in[toIndex1(i + 2, j)]);
        else if (i == nx - 1)
          lapl += (h_in[toIndex1(i, j)] - 2.0f * h_in[toIndex1(i - 1, j)] + h_in[toIndex1(i - 2, j)]);
        else
          lapl += (h_in[toIndex1(i + 1, j)] - 2.0f * h_in[toIndex1(i, j)] + h_in[toIndex1(i - 1, j)]);

        if (j == 0)
          lapl += (h_in[toIndex1(i, j)] - 2.0f * h_in[toIndex1(i, j + 1)] + h_in[toIndex1(i, j + 2)]);
        else if (j == ny - 1)
          lapl += (h_in[toIndex1(i, j)] - 2.0f * h_in[toIndex1(i, j - 1)] + h_in[toIndex1(i, j - 2)]);
        else
          lapl += (h_in[toIndex1(i, j + 1)] - 2.0f * h_in[toIndex1(i, j)] + h_in[toIndex1(i, j - 1)]);

        lapl /= params.cellSize * params.cellSize;

        return lapl;
      };

      auto getOffsetToDownstream = [&](ivec2 p)
      {
        ivec2 d = ivec2(0, 0);
        float maxSlope = 0.0f;
        for (int i = 0; i < 8; i++)
        {
          float ss = slope(p + next8[i], p);
          if (ss > maxSlope)
          {
            maxSlope = ss;
            d = next8[i];
          }
        }
        return d;
      };

      auto getDiffDrainageArea = [&](ivec2 p)
      {
        float water = 0.0f;
        for (int i = 0; i < 8; i++)
        {
          ivec2 q = p + next8[i];
          ivec2 fd = getOffsetToDownstream(q);
          if (q + fd == p)
          {
            water += q.x < 0 || q.x >= nx || q.y < 0 || q.y >= ny ? 0.0f : da_in[toIndex2(q)];
          }
        }
        return water;
      };

#pragma omp parallel for collapse(2)
      for (uint32 globalInvocationID_y = 0; globalInvocationID_y < ny; ++globalInvocationID_y)
        for (uint32 globalInvocationID_x = 0; globalInvocationID_x < nx; ++globalInvocationID_x)
        {
          ivec2 p = ivec2(globalInvocationID_x, globalInvocationID_y);
          if (p.x >= nx || p.y >= ny)
            continue;

          int32 id = toIndex1(p.x, p.y);

          // Border nodes are fixed to zero (elevation and drainage)
          if (p.x == 0 || p.x == nx - 1 || p.y == 0 || p.y == ny - 1)
          {
            h_out[id] = 0.0f;
            da_out[id] = sqrt(2.0f) * params.cellSize;
            continue;
          }

          float h = h_in[id];
          float da = sqrt(2.0f) * params.cellSize + getDiffDrainageArea(p);

          // Erosion at p (relative to steepest)
          ivec2 downstream = p + getOffsetToDownstream(p);
          float pslope = abs(slope(downstream, p));

          float spe = params.k * pow(da, params.p_sa) * pow(pslope, params.p_sl);

          if (params.erosionMode == 0) // Stream power
            h -= params.dt * (spe);
          else if (params.erosionMode == 1) // Stream power + Hillslope erosion (Laplacian)
            h -= params.dt * (spe - params.k_h * laplacian_h(p));
          else if (params.erosionMode == 2) // Stream power + Hillslope erosion (Laplacian) + Debris flow
            h -= params.dt * (spe - params.k_h * laplacian_h(p) - params.k_d * pslope);
          h = max(h, h_in[toIndex1(downstream.x, downstream.y)]);
          h += params.dt * params.u * u[id];

          h_out[id] = h;
          da_out[id] = da;
        }

      pingPong = !pingPong;
    }

    auto &h_out = !pingPong ? heightA : heightB;
    auto &da_out = !pingPong ? drainageAreaA : drainageAreaB;

    std::copy(h_out.begin(), h_out.end(), task.data.height.begin());
    std::copy(da_out.begin(), da_out.end(), task.data.drainageArea.begin());

    task.callback(SUCCESS);
  }
}
