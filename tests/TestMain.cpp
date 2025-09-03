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

void write_grayscale_image(
    std::span<const float> pixels,
    int width,
    int height,
    const std::string &filepath);

void drawEdge(
    std::span<float> pixels,
    int width,
    int height,
    float x0, float y0, // Changed from size_t indices
    float x1, float y1  // to float coordinates
)
{
  // Convert float coordinates to integer pixel positions
  int ix0 = static_cast<int>(std::floor(x0 * width));
  int iy0 = static_cast<int>(std::floor(y0 * height));
  int ix1 = static_cast<int>(std::floor(x1 * width));
  int iy1 = static_cast<int>(std::floor(y1 * height));

  if (ix0 < 0 || ix0 >= width || iy0 < 0 || iy0 >= height)
    return;
  if (ix1 < 0 || ix1 >= width || iy1 < 0 || iy1 >= height)
    return;

  // Bresenham's line algorithm
  int dx = std::abs(ix1 - ix0);
  int dy = std::abs(iy1 - iy0);
  int sx = (ix0 < ix1) ? 1 : -1;
  int sy = (iy0 < iy1) ? 1 : -1;
  int err = dx - dy;

  int x = ix0;
  int y = iy0;

  while (true)
  {
    // Convert coordinates to index and set pixel
    size_t index = y * width + x;
    if (index < pixels.size())
    {
      pixels[index] = 1.0f; // Set to maximum intensity
    }

    // Check if we reached the end point
    if (x == ix1 && y == iy1)
      break;

    // Bresenham error calculation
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
}

int main()
{

  std::cout << "GErosio version: " << GEROSIO_VERSION_MAJOR << "." << GEROSIO_VERSION_MINOR << "." << GEROSIO_VERSION_PATCH << std::endl;

  ger::Extent extent(512, 512);
  size_t size = extent.size();

  // ger::Mesh mesh = ger::Mesh::createPoissonDiskSampled(0.04);
  // const auto &points = mesh.points();
  // const auto &triangles = mesh.triangles();
  // std::cout << "Edge count: " << mesh.halfEdges().size() / 2 << std::endl;

  // std::vector<float> image(extent.size(), std::numeric_limits<float>::max());
  // std::span<float> imageSpan(image.data(), image.size());

  // for (int i = 0; i < triangles.size() / 3; i++)
  // {
  //     size_t index0 = triangles[i * 3 + 0];
  //     size_t index1 = triangles[i * 3 + 1];
  //     size_t index2 = triangles[i * 3 + 2];

  //     const float *p0 = &points[2 * index0]; // Each point has 2 coordinates (x,y)
  //     const float *p1 = &points[2 * index1];
  //     const float *p2 = &points[2 * index2];

  //     drawEdge(imageSpan, extent.width, extent.height, p0[0], p0[1], p1[0], p1[1]);
  //     drawEdge(imageSpan, extent.width, extent.height, p1[0], p1[1], p2[0], p2[1]);
  //     drawEdge(imageSpan, extent.width, extent.height, p2[0], p2[1], p0[0], p0[1]);
  // }

  // auto start = std::chrono::steady_clock::now();
  // ger::Folder::PreSkeleton preSkeleton(extent, mesh);
  // std::cout << "Pre-skeleton compute time: " << std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count() << " [µs]" << std::endl;

  // ger::Context cpuContext = ger::Context::createWithoutGPU();
  // ger::Folder folder(cpuContext, extent);
  // std::vector<float> compression(extent.size() * 2, 1.0f);

  // folder.fold(
  //     {
  //         .preSkeleton = preSkeleton,
  //         .uplift = imageSpan,
  //         .compression = std::span(compression.data(), compression.size()),
  //     },
  //     {1.0f},
  //     [&imageSpan, extent](auto out)
  //     {
  //       write_grayscale_image(imageSpan, extent.width, extent.height, "points.pgm");
  //     });

  //     std::vector<float> height(size, 0.0), drainageArea(size, 0.0), uplift(size, 0.0);
  //     std::span<float> heightSpan(height.data(), size), drainageAreaSpan(drainageArea.data(), size), upliftSpan(uplift.data(), size);

  //     for (int i = 0; i < extent.width; i++) for (int j = 0; j < extent.height; j++) {
  //         float u = std::pow(std::sin(i/64.0+j/128.0),2.0);
  //         uplift[i+j*extent.width] = u;
  //     }

  ger::Context context = ger::Context::createWithGPU();

  std::vector<float>
      height(size, 0.0),
      drainageArea(size, 0.0),
      uplift(size);

  for (int i = 0; i < extent.width; i++)
    for (int j = 0; j < extent.height; j++)
    {
      float u = std::pow(std::sin(i / 64.0 + j / 128.0), 2.0);
      uplift[i + j * extent.width] = u;
    }

  ger::Eroder::Config config{
      .iters = 1500,
      .erosionMode = ger::Eroder::DEBRIS_FLOW,
      .u = 20.0f,
      .k_d = 1.0f,
      .k_h = 0.5f};

  ger::Eroder eroder = ger::Eroder(context, extent);

  auto start = std::chrono::steady_clock::now();
  eroder.erode(
      {std::span(uplift.data(), uplift.size()),
       std::span(height.data(), height.size()),
       std::span(drainageArea.data(), drainageArea.size())},
      config,
      [extent, &height, &drainageArea, &uplift, start, &config](ger::Eroder::Results out)
      {
        std::cout << "Per iteration: " << std::chrono::duration_cast<std::chrono::microseconds>((std::chrono::steady_clock::now() - start) / config.iters).count() << " [µs]" << std::endl;
        write_grayscale_image(std::span(uplift.data(), uplift.size()), extent.width, extent.height, "uplift.pgm");
        write_grayscale_image(std::span(height.data(), height.size()), extent.width, extent.height, "height.pgm");
        write_grayscale_image(std::span(drainageArea.data(), drainageArea.size()), extent.width, extent.height, "drainageArea.pgm");
      });

  std::this_thread::sleep_for(std::chrono::seconds(3));

  // ger::Context gpuContext(true);
  // ger::Context cpuContext(false);
  // ger::Eroder gpuEroder(gpuContext, extent);
  // ger::Eroder cpuEroder(cpuContext, extent);
  // cpuEroder.erode(
  //     {heightSpan, drainageAreaSpan}, config,
  //     [&](ger::Eroder::Results out) {
  //         std::vector<float> cpuHeight = height;
  //         std::fill(height.begin(), height.end(), 0.0f);
  //         std::fill(drainageArea.begin(), drainageArea.end(), 0.0f);
  //         gpuEroder.erode(
  //             {heightSpan, drainageAreaSpan}, config,
  //             [&, cpuHeight](ger::Eroder::Results out) {
  //                 std::transform(height.begin(), height.end(), cpuHeight.begin(), height.begin(), std::minus<float>());
  //                 write_grayscale_image(heightSpan, extent.width, extent.height, "diff.pgm");
  //             }
  //         );
  //     }
  // );

  std::this_thread::sleep_for(std::chrono::seconds(3));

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