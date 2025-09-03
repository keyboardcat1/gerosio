#pragma once

#include "gerosio/core.hpp"

#include <optional>

namespace ger
{
  class GEROSIO_API Context
  {
  public:
    

    // Factory methods for different creation scenarios
    static Context createWithGPU(uint32_t physicalDeviceIndex = 0,
                                 std::optional<uint32_t> computeQueueFamilyIndex = std::nullopt);

    static Context createWithoutGPU();

    static Context createFromExisting(vk::Instance instance,
                                      vk::PhysicalDevice physicalDevice,
                                      vk::Device device,
                                      std::optional<uint32_t> computeQueueFamilyIndex = std::nullopt);

    ~Context();

    bool isGPUAvailable() const noexcept { return isGPUAvailable_; }

    // Accessors with validation
    vk::Instance instance() const noexcept { return instance_; }
    vk::PhysicalDevice physicalDevice() const noexcept { return physicalDevice_; }
    vk::Device device() const noexcept { return device_; }
    vk::Queue queue() const noexcept { return queue_; }

    uint32_t computeQueueFamilyIndex() const noexcept { return computeQueueFamilyIndex_; }

    Context(const Context &) = delete;
    Context &operator=(const Context &) = delete;

    Context(Context &&other) noexcept;
    Context &operator=(Context &&other) noexcept;

  private:
    Context(vk::Instance instance,
                   vk::PhysicalDevice physicalDevice,
                   vk::Device device,
                   vk::Queue queue,
                   uint32_t computeQueueFamilyIndex,
                   bool managesResources,
                   vk::DebugUtilsMessengerEXT debugUtilsMessenger);

    void cleanup() noexcept;
    void moveFrom(Context &&other) noexcept;

    vk::Instance instance_ = nullptr;
    vk::PhysicalDevice physicalDevice_ = nullptr;
    vk::Device device_ = nullptr;
    vk::Queue queue_ = nullptr;
    uint32_t computeQueueFamilyIndex_ = UINT32_MAX;

    vk::DebugUtilsMessengerEXT debugUtilsMessenger_ = nullptr;

    bool managesResources_ = false;
    bool isGPUAvailable_ = false;
  };
}