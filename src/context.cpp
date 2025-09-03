#include "gerosio/context.hpp"

#include <iostream>

static VKAPI_ATTR VkBool32 VKAPI_CALL debugMessageFunc(vk::DebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
                                                       vk::DebugUtilsMessageTypeFlagsEXT messageTypes,
                                                       const vk::DebugUtilsMessengerCallbackDataEXT *pCallbackData,
                                                       void * /*pUserData*/)
{
  std::cout << "[VALIDATION LAYER]: " << pCallbackData->pMessage << std::endl;
  return false;
}

namespace ger
{
  inline uint32_t findComputeQueueFamilyIndex(const std::vector<vk::QueueFamilyProperties> &queueFamilyProperties)
  {
    auto computeQueueFamilyProperty =
        std::find_if(queueFamilyProperties.begin(),
                     queueFamilyProperties.end(),
                     [](const vk::QueueFamilyProperties &qfp)
                     { return qfp.queueFlags & vk::QueueFlagBits::eCompute; });
    if (computeQueueFamilyProperty == queueFamilyProperties.end())
    {
      throw std::runtime_error("No compute queue family found");
    }
    return static_cast<uint32_t>(std::distance(queueFamilyProperties.begin(), computeQueueFamilyProperty));
  }
  // Private constructor
  Context::Context(vk::Instance instance,
                   vk::PhysicalDevice physicalDevice,
                   vk::Device device,
                   vk::Queue queue,
                   uint32_t computeQueueFamilyIndex,
                   bool managesResources,
                   vk::DebugUtilsMessengerEXT debugUtilsMessenger)
      : instance_(instance),
        physicalDevice_(physicalDevice),
        device_(device),
        queue_(queue),
        computeQueueFamilyIndex_(computeQueueFamilyIndex),
        debugUtilsMessenger_(debugUtilsMessenger),
        managesResources_(managesResources),
        isGPUAvailable_(physicalDevice != nullptr)
  {
  }

  Context::~Context()
  {
    if (managesResources_)
    {
      cleanup();
    }
  }

  Context::Context(Context &&other) noexcept
  {
    moveFrom(std::move(other));
  }

  Context &Context::operator=(Context &&other) noexcept
  {
    if (this != &other)
    {
      if (managesResources_)
      {
        cleanup();
      }
      moveFrom(std::move(other));
    }
    return *this;
  }

  void Context::cleanup() noexcept
  {
    try
    {
      if (device_)
      {
        device_.waitIdle();
        device_.destroy();
        device_ = nullptr;
      }

      if (instance_ && debugUtilsMessenger_)
      {
        instance_.destroyDebugUtilsMessengerEXT(debugUtilsMessenger_);
        debugUtilsMessenger_ = nullptr;
      }

      if (instance_)
      {
        instance_.destroy();
        instance_ = nullptr;
      }
    }
    catch (const std::exception &e)
    {
#if !defined(NDEBUG)
      std::cerr << "Error during Vulkan cleanup: " << e.what() << std::endl;
#endif
      // Continue with cleanup despite errors
    }

    // Reset all members
    physicalDevice_ = nullptr;
    queue_ = nullptr;
    computeQueueFamilyIndex_ = UINT32_MAX;
    isGPUAvailable_ = false;
    managesResources_ = false;
  }

  void Context::moveFrom(Context &&other) noexcept
  {
    // Transfer ownership
    instance_ = other.instance_;
    physicalDevice_ = other.physicalDevice_;
    device_ = other.device_;
    queue_ = other.queue_;
    computeQueueFamilyIndex_ = other.computeQueueFamilyIndex_;
    debugUtilsMessenger_ = other.debugUtilsMessenger_;
    managesResources_ = other.managesResources_;
    isGPUAvailable_ = other.isGPUAvailable_;

    // Reset source object
    other.instance_ = nullptr;
    other.physicalDevice_ = nullptr;
    other.device_ = nullptr;
    other.queue_ = nullptr;
    other.computeQueueFamilyIndex_ = UINT32_MAX;
    other.debugUtilsMessenger_ = nullptr;
    other.managesResources_ = false;
    other.isGPUAvailable_ = false;
  }

  // uint32_t Context::findComputeQueueFamilyIndex(const std::vector<vk::QueueFamilyProperties> &queueFamilyProperties)
  // {
  //   for (uint32_t i = 0; i < queueFamilyProperties.size(); ++i)
  //   {
  //     if (queueFamilyProperties[i].queueFlags & vk::QueueFlagBits::eCompute)
  //     {
  //       return i;
  //     }
  //   }
  //   throw std::runtime_error("No compute queue family found");
  // }

  Context Context::createFromExisting(vk::Instance instance,
                                      vk::PhysicalDevice physicalDevice,
                                      vk::Device device,
                                      std::optional<uint32_t> computeQueueFamilyIndex)
  {
    if (!instance || !physicalDevice || !device)
    {
      throw std::invalid_argument("Vulkan handles cannot be null");
    }

    const uint32_t queueIndex = computeQueueFamilyIndex.value_or(
        findComputeQueueFamilyIndex(physicalDevice.getQueueFamilyProperties()));

    vk::Queue queue = device.getQueue(queueIndex, 0);

    return Context(instance, physicalDevice, device, queue, queueIndex, false, nullptr);
  }

  Context Context::createWithoutGPU()
  {
    return Context(nullptr, nullptr, nullptr, nullptr, UINT32_MAX, false, nullptr);
  }

  Context Context::createWithGPU(uint32_t physicalDeviceIndex,
                                 std::optional<uint32_t> computeQueueFamilyIndex)
  {
    try
    {
      VULKAN_HPP_DEFAULT_DISPATCHER.init();

      // Instance creation
      std::vector<const char *> instanceLayerNames;
      std::vector<const char *> instanceExtensionNames;

#if !defined(NDEBUG)
      // Validation layers and debug utils in debug builds
      instanceLayerNames.push_back("VK_LAYER_KHRONOS_validation");
      instanceExtensionNames.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

      // Verify layers are available
      auto availableLayers = vk::enumerateInstanceLayerProperties();
      for (const char *layerName : instanceLayerNames)
      {
        bool found = std::any_of(availableLayers.begin(), availableLayers.end(),
                                 [layerName](const vk::LayerProperties &prop)
                                 {
                                   return std::strcmp(prop.layerName, layerName) == 0;
                                 });
        if (!found)
        {
          throw std::runtime_error(std::string("Vulkan layer not available: ") + layerName);
        }
      }
#endif

      vk::ApplicationInfo appInfo("gerosio", 1, "gerosio", 1, VK_API_VERSION_1_1);
      vk::InstanceCreateInfo instanceCreateInfo({}, &appInfo, instanceLayerNames, instanceExtensionNames);

      vk::Instance instance = vk::createInstance(instanceCreateInfo);
      VULKAN_HPP_DEFAULT_DISPATCHER.init(instance);

      // Debug messenger (debug builds only)
      vk::DebugUtilsMessengerEXT debugMessenger = nullptr;
#if !defined(NDEBUG)
      vk::DebugUtilsMessageSeverityFlagsEXT severityFlags(
          vk::DebugUtilsMessageSeverityFlagBitsEXT::eWarning |
          vk::DebugUtilsMessageSeverityFlagBitsEXT::eError);

      vk::DebugUtilsMessageTypeFlagsEXT messageTypeFlags(
          vk::DebugUtilsMessageTypeFlagBitsEXT::eGeneral |
          vk::DebugUtilsMessageTypeFlagBitsEXT::ePerformance |
          vk::DebugUtilsMessageTypeFlagBitsEXT::eValidation);

      debugMessenger = instance.createDebugUtilsMessengerEXT(
          vk::DebugUtilsMessengerCreateInfoEXT({}, severityFlags, messageTypeFlags, &debugMessageFunc));
#endif

      // Physical device
      auto physicalDevices = instance.enumeratePhysicalDevices();
      if (physicalDeviceIndex >= physicalDevices.size())
      {
        throw std::out_of_range("Physical device index out of range");
      }
      vk::PhysicalDevice physicalDevice = physicalDevices[physicalDeviceIndex];

      // Queue family index
      uint32_t queueIndex = computeQueueFamilyIndex.value_or(
          findComputeQueueFamilyIndex(physicalDevice.getQueueFamilyProperties()));

      // Device creation
      float queuePriority = 1.0f;
      vk::DeviceQueueCreateInfo queueCreateInfo({}, queueIndex, 1, &queuePriority);
      vk::Device device = physicalDevice.createDevice(vk::DeviceCreateInfo({}, queueCreateInfo));

      // Queue
      vk::Queue queue = device.getQueue(queueIndex, 0);

      return Context(instance, physicalDevice, device, queue, queueIndex, true, debugMessenger);
    }
    catch (const std::exception &e)
    {
#if !defined(NDEBUG)
      std::cerr << "Failed to create Vulkan context: " << e.what() << std::endl;
#endif
      throw; // Re-throw for caller to handle
    }
  }
}
