#include <gerosio/gerosio.hpp>

#include <cassert>
#include <iostream>
#include <span>
#include <thread>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <span>
#include <vector>
#include <fstream>
#include <limits>
#include <future>

void write_grayscale_image(
    std::span<const float> pixels,
    int width,
    int height,
    const std::string &filepath);

int main()
{

  std::cout << "GErosio version: " << GEROSIO_VERSION_MAJOR << "." << GEROSIO_VERSION_MINOR << "." << GEROSIO_VERSION_PATCH << std::endl;

  ger::Extent extent(512, 512);
  size_t size = extent.size();
  std::cout << "w: " << extent.width << ", h: " << extent.height << std::endl;

  ger::Context gpuContext = ger::Context::createWithGPU();
  ger::Context cpuContext = ger::Context::createWithoutGPU();

  ger::Folder folder(cpuContext, extent);
  ger::Eroder eroder(gpuContext, extent);

  std::vector<float> compression(size * 2, 0.0f);
  std::vector<float> uplift(size, 0.0f);
  std::vector<float> height(size, 0.0);
  std::vector<float> drainageArea(size, 0.0);

  for (int i = 0; i < size; ++i)
  {

    float x = (float)(i / extent.width) / (float)extent.width - 0.5f;
    float y = (float)(i % extent.width) / (float)extent.height - 0.5f;
    float C_x = y + 0.5f;
    float C_y = y + x;
    compression[2 * i] = C_x, compression[2 * i + 1] = C_y;
  }

  std::vector<float> uplift_tmp(size, 0.0f);
  for (auto [frequency, speed] :
       std::vector<std::pair<float, float>>{{6.7, 1.5}, {10, 1.0}, {67, 0.5}})
  {
    auto mesh = ger::Mesh::createPoissonDiskSampled(frequency);
    auto preSkeleton = ger::Folder::PreSkeleton(extent, mesh);
    folder.fold(
              {
                  .preSkeleton = preSkeleton,
                  .compression = compression,
                  .uplift = uplift_tmp,
              },
              {speed})
        .wait();

    std::transform(uplift.begin(), uplift.end(), uplift_tmp.begin(), uplift.begin(), std::plus<float>());
  }

  write_grayscale_image(uplift, extent.height, extent.width, "uplift.pgm");

  eroder.erode(
            {
                .uplift = uplift,
                .height = height,
                .drainageArea = drainageArea,
            },
            {.iters = 2000,
             .erosionMode = ger::Eroder::DEBRIS_FLOW,
             .cellSize = 500.0f,
             .u = 0.01f,
             .k = 0.005f,
             .k_d = 0.00f,
             .k_h = 0.00})
      .wait();

  write_grayscale_image(height, extent.width, extent.height, "height.pgm");

  return EXIT_SUCCESS;
}

void write_grayscale_image(std::span<const float> pixels, int width, int height, const std::string &filepath)
{
  // Validate input
  assert(!pixels.empty() && "Pixel data cannot be empty");
  assert(width > 0 && height > 0 && "Dimensions must be positive");
  assert(pixels.size() == static_cast<size_t>(width * height) &&
         "Pixel count must match width*height");

  // Open the file in binary mode
  std::ofstream file(filepath, std::ios::binary);
  if (!file)
  {
    throw std::runtime_error("Failed to open file for writing");
  }

  // Write PGM header (P5 format - binary grayscale)
  file << "P5\n"
       << width << " " << height << "\n255\n";

  // Convert normalized floats to bytes and write to file
  std::vector<unsigned char> byte_buffer;
  byte_buffer.reserve(pixels.size());

  float min = *std::min_element(pixels.begin(), pixels.end());
  float max = *std::max_element(pixels.begin(), pixels.end());
  // std::cout << "min: " << min << " , max: " << max << std::endl;
  float range = max - min;

  for (float pixel : pixels)
  {
    // Clamp to [0,1] range
    pixel -= min;
    pixel /= range;
    pixel = std::clamp(pixel, 0.0f, 1.0f);
    // Convert to byte (0-255)
    byte_buffer.push_back(static_cast<unsigned char>(pixel * 255.0f));
  }

  // Write the pixel data
  file.write(reinterpret_cast<const char *>(byte_buffer.data()), byte_buffer.size());

  if (!file)
  {
    throw std::runtime_error("Failed to write pixel data to file");
  }
}