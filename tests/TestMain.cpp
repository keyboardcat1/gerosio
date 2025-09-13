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

  std::vector<float> compression(size * 2, 0.0f);
  std::span<float> compressionSpan(compression.data(), compression.size());
  std::vector<float> uplift(size, 0.0f);
  std::span<float> upliftSpan(uplift.data(), uplift.size());
  std::vector<float> uplift2(size, 0.0f);
  std::span<float> upliftSpan2(uplift2.data(), uplift2.size());

  for (int i = 0; i < size; ++i)
  {

    float x = (float)(i / extent.width) / (float)extent.width - 0.5f;
    float y = (float)(i % extent.width) / (float)extent.height - 0.5f;
    float C_x = y + 0.5f;
    float C_y = y + x;
    compression[2 * i] = C_x, compression[2 * i + 1] = C_y;
  }

  auto mesh = ger::Mesh::createPoissonDiskSampled(0.15);
  auto preSkeleton = ger::Folder::PreSkeleton(extent, mesh);

  std::promise<void> promise;
  std::future<void> future = promise.get_future();

  ger::Folder folder(cpuContext, extent);
  folder.fold(
      {
          .preSkeleton = preSkeleton,
          .compression = compressionSpan,
          .uplift = upliftSpan,
      },
      {1.5f},
      [&promise](auto out)
      {
        promise.set_value();
      });
  future.wait();

  mesh = ger::Mesh::createPoissonDiskSampled(0.10);
  preSkeleton = ger::Folder::PreSkeleton(extent, mesh);

  promise = std::promise<void>();
  future = promise.get_future();

  folder.fold(
      {
          .preSkeleton = preSkeleton,
          .compression = compressionSpan,
          .uplift = upliftSpan2,
      },
      {1.5f},
      [&promise](auto out)
      {
        promise.set_value();
      });
  future.wait();

  std::transform(uplift.begin(), uplift.end(), uplift2.begin(), uplift.begin(), std::plus<float>()); // plus in fold()?

  mesh = ger::Mesh::createPoissonDiskSampled(0.015);
  preSkeleton = ger::Folder::PreSkeleton(extent, mesh);

  promise = std::promise<void>();
  future = promise.get_future();

  folder.fold(
      {
          .preSkeleton = preSkeleton,
          .compression = compressionSpan,
          .uplift = upliftSpan2,
      },
      {0.5f},
      [&promise](auto out)
      {
        promise.set_value();
      });
  future.wait();

  std::transform(uplift.begin(), uplift.end(), uplift2.begin(), uplift.begin(), std::plus<float>()); // plus in fold()?

  write_grayscale_image(uplift, extent.height, extent.width, "uplift.pgm");

  std::vector<float> height(size, 0.0);
  std::span<float> heightSpan(height.data(), height.size());
  std::vector<float> drainageArea(size, 0.0);
  std::span<float> drainageAreaSpan(drainageArea.data(), drainageArea.size());

  ger::Eroder::Config config{
      .iters = 2000,
      .erosionMode = ger::Eroder::DEBRIS_FLOW,
      .cellSize = 500.0f,
      .u = 0.1f,
      .k = 0.005f,
      .k_d = 0.00f,
      .k_h = 0.00};

  promise = std::promise<void>();
  future = promise.get_future();

  ger::Eroder eroder(gpuContext, extent);
  eroder.erode(
      {
          .uplift = upliftSpan,
          .height = heightSpan,
          .drainageArea = drainageAreaSpan,
      },
      config,
      [&promise](auto out)
      {
        promise.set_value();
      });
  future.wait();

  write_grayscale_image(heightSpan, extent.width, extent.height, "height.pgm");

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