#pragma once

#include "gerosio/export.hpp"
#include "gerosio/version.hpp"

#define VULKAN_HPP_DISPATCH_LOADER_DYNAMIC 1
#include <vulkan/vulkan.hpp>

#include <iostream> // ifndef NDEBUG

namespace ger
{
  struct GEROSIO_API Extent
  {
    const uint32_t width, height;
    Extent(const uint32_t width, const uint32_t height) : width(width), height(height) {}
    inline size_t size() const { return width * height; }

    bool operator==(const Extent& other) const {
        return width == other.width && height == other.height;
    }
    
    bool operator!=(const Extent& other) const {
        return !(*this == other);
    }
  };
}