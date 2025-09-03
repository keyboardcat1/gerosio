#pragma once

#include "gerosio/core.hpp"
#include "gerosio/context.hpp"
#include "gerosio/eroder.hpp"
#include "gerosio/mesh.hpp"
#include "gerosio/folder.hpp"

// Copyright (C) keyboardcat1 (GitHub)

/*
### TODO
- [x] improve cmake/project setup
- [x] cross-platform support:
  - [x] Windows
  - [x] Linux
  - [x] MacOS
  - [ ] Android
- [ ] maximize hardware compat:
  - [ ] check type sizes
- [ ] buffering & thread pooling
- [ ] device ranking
- [ ] features:
  - [ ] Erosio parameters
  - [ ] domain edge
  - [ ] pit cells (std::vector<uint32_t>)
  - [ ] utils (coords, upscale/downscale)
- [ ] C interface:
  - [ ] error codes
- [ ] CPU-GPU switching:
  - [ ] implement Vulkan detection / OpenMP
  - [ ] test on GPU-less hardware
  - [ ] CMake?
- [ ] optimization:
  - [ ] optimize shader / ping-pong
- [ ] refactor:
 - [ ]
*/

namespace ger
{
}
