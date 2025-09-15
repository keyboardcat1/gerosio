#pragma once

#include "gerosio/core.hpp"
#include "gerosio/context.hpp"

namespace ger::gpu
{

  static uint32_t findMemoryType(const Context &context, uint32_t typeFilter, vk::MemoryPropertyFlags properties)
  {
    vk::PhysicalDeviceMemoryProperties memProperties = context.physicalDevice().getMemoryProperties();

    for (uint32_t i = 0; i < memProperties.memoryTypeCount; ++i)
    {
      if ((typeFilter & (1 << i)) && (memProperties.memoryTypes[i].propertyFlags & properties) == properties)
      {
        return i;
      }
    }

    throw std::runtime_error("failed to find suitable memory type!");
  }

  static vk::ShaderModule createShaderModule(const Context &context, const std::vector<uint8_t> &code)
  {
    vk::ShaderModuleCreateInfo createInfo({}, code.size(), reinterpret_cast<const uint32_t *>(code.data()));

    return context.device().createShaderModule(createInfo);
  }

  struct StaticBuffer
  {
    size_t size;
    vk::Buffer SSBuffer = nullptr;
    vk::DeviceMemory SSBufferMemory = nullptr;
    vk::Buffer stagingBuffer = nullptr;
    vk::DeviceMemory stagingBufferMemory = nullptr;
    void *stagingBufferMaped = nullptr;

    StaticBuffer(const Context &context, size_t size) : context(context), size(size) {}

    void create()
  {
    vk::BufferCreateInfo bufferInfo(
        {}, size,
        vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst,
        vk::SharingMode::eExclusive);
    SSBuffer = context.device().createBuffer(bufferInfo);

    vk::MemoryRequirements memRequirements = context.device().getBufferMemoryRequirements(SSBuffer);
    vk::MemoryAllocateInfo allocInfo = vk::MemoryAllocateInfo(
        memRequirements.size,
        gpu::findMemoryType(context, memRequirements.memoryTypeBits, vk::MemoryPropertyFlagBits::eDeviceLocal));
    SSBufferMemory = context.device().allocateMemory(allocInfo);
    context.device().bindBufferMemory(SSBuffer, SSBufferMemory, 0);

    vk::BufferCreateInfo stagingBufferInfo(
        {}, size,
        vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst,
        vk::SharingMode::eExclusive);
    stagingBuffer = context.device().createBuffer(stagingBufferInfo);

    memRequirements = context.device().getBufferMemoryRequirements(stagingBuffer);
    allocInfo = vk::MemoryAllocateInfo(
        memRequirements.size,
        gpu::findMemoryType(context, memRequirements.memoryTypeBits,
                            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent));
    stagingBufferMemory = context.device().allocateMemory(allocInfo);
    context.device().bindBufferMemory(stagingBuffer, stagingBufferMemory, 0);

    stagingBufferMaped = context.device().mapMemory(stagingBufferMemory, 0, size);
  }
    void destroy()
  {
    context.device().destroyBuffer(SSBuffer);
    context.device().freeMemory(SSBufferMemory);
    context.device().unmapMemory(stagingBufferMemory);
    context.device().destroyBuffer(stagingBuffer);
    context.device().freeMemory(stagingBufferMemory);
  }

  private:
    const Context &context;
  };

  struct SwitchBuffer
  {
    size_t size;
    vk::Buffer SSBufferA = nullptr;
    vk::DeviceMemory SSBufferMemoryA = nullptr;
    vk::Buffer SSBufferB = nullptr;
    vk::DeviceMemory SSBufferMemoryB = nullptr;
    vk::Buffer stagingBuffer = nullptr;
    vk::DeviceMemory stagingBufferMemory = nullptr;
    void *stagingBufferMaped = nullptr;

    SwitchBuffer(const Context &context, size_t size) : context(context), size(size) {}

    void create()
  {
    vk::BufferCreateInfo bufferInfoA(
        {}, size,
        vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst,
        vk::SharingMode::eExclusive);
    SSBufferA = context.device().createBuffer(bufferInfoA);

    vk::MemoryRequirements memRequirements = context.device().getBufferMemoryRequirements(SSBufferA);
    vk::MemoryAllocateInfo allocInfo = vk::MemoryAllocateInfo(
        memRequirements.size,
        gpu::findMemoryType(context, memRequirements.memoryTypeBits, vk::MemoryPropertyFlagBits::eDeviceLocal));
    SSBufferMemoryA = context.device().allocateMemory(allocInfo);
    context.device().bindBufferMemory(SSBufferA, SSBufferMemoryA, 0);

    vk::BufferCreateInfo bufferInfoB(
        {}, size,
        vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst,
        vk::SharingMode::eExclusive);
    SSBufferB = context.device().createBuffer(bufferInfoB);

    memRequirements = context.device().getBufferMemoryRequirements(SSBufferB);
    allocInfo = vk::MemoryAllocateInfo(
        memRequirements.size,
        gpu::findMemoryType(context, memRequirements.memoryTypeBits, vk::MemoryPropertyFlagBits::eDeviceLocal));
    SSBufferMemoryB = context.device().allocateMemory(allocInfo);
    context.device().bindBufferMemory(SSBufferB, SSBufferMemoryB, 0);

    vk::BufferCreateInfo stagingBufferInfo(
        {}, size,
        vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst,
        vk::SharingMode::eExclusive);
    stagingBuffer = context.device().createBuffer(stagingBufferInfo);

    memRequirements = context.device().getBufferMemoryRequirements(stagingBuffer);
    allocInfo = vk::MemoryAllocateInfo(
        memRequirements.size,
        gpu::findMemoryType(context, memRequirements.memoryTypeBits,
                            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent));
    stagingBufferMemory = context.device().allocateMemory(allocInfo);
    context.device().bindBufferMemory(stagingBuffer, stagingBufferMemory, 0);

    stagingBufferMaped = context.device().mapMemory(stagingBufferMemory, 0, size);
  }
    void destroy()
  {
    context.device().destroyBuffer(SSBufferA);
    context.device().freeMemory(SSBufferMemoryA);
    context.device().destroyBuffer(SSBufferB);
    context.device().freeMemory(SSBufferMemoryB);
    context.device().unmapMemory(stagingBufferMemory);
    context.device().destroyBuffer(stagingBuffer);
    context.device().freeMemory(stagingBufferMemory);
  }

  private:
    const Context &context;
  };

}
