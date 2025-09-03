cmake_minimum_required(VERSION 3.18)

project(gerosio
    VERSION 0.0.1
    LANGUAGES CXX
    DESCRIPTION "Fast and realistic procedural terrain."
    HOMEPAGE_URL "https://github.com/keyboardcat1/gerosio"
)

#-------------------------------------------------------------------------------
# Basic setup
#-------------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(BUILD_TESTS "Build tests" ON)

# Output directories
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)


#-------------------------------------------------------------------------------
# Dependencies - Build-time only
#-------------------------------------------------------------------------------

find_package(OpenMP REQUIRED)
find_package(Vulkan REQUIRED)

include(FetchContent)

FetchContent_Declare(
	glm
	GIT_REPOSITORY	https://github.com/g-truc/glm.git
	GIT_TAG 	bf71a834948186f4097caa076cd2663c69a10e1e #refs/tags/1.0.1
)

FetchContent_MakeAvailable(glm)

#-------------------------------------------------------------------------------
# Library target - Build version with dependencies
#-------------------------------------------------------------------------------
add_library(${PROJECT_NAME} STATIC)
add_library(${PROJECT_NAME}::${PROJECT_NAME} ALIAS ${PROJECT_NAME})

target_sources(${PROJECT_NAME}
    PRIVATE
        src/context.cpp
        src/core.cpp
        src/eroder.cpp
        src/mesh.cpp
        src/folder.cpp
)
SET(CMAKE_CXX_FLAGS  "${CMAKE_CXX_FLAGS} -fno-fast-math")
# Version info header
configure_file(
    cmake/version.hpp.in
    ${CMAKE_CURRENT_BINARY_DIR}/include/gerosio/version.hpp
)

# Export symbols
include(GenerateExportHeader)
generate_export_header(${PROJECT_NAME}
    EXPORT_FILE_NAME include/gerosio/export.hpp
    EXPORT_MACRO_NAME GEROSIO_API
)

set_target_properties(${PROJECT_NAME} PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    OUTPUT_NAME "gerosio"
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

target_include_directories(${PROJECT_NAME}
    PUBLIC 
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
        ${Vulkan_INCLUDE_DIRS}
        $<INSTALL_INTERFACE:include>
    PRIVATE 
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_BINARY_DIR}/generated
)

# Link dependencies for BUILDING only
target_link_libraries(${PROJECT_NAME}
    PRIVATE
        OpenMP::OpenMP_CXX
        glm::glm
)

#-------------------------------------------------------------------------------
# Shader compilation
#-------------------------------------------------------------------------------
file(GLOB SHADER_FILES 
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.vert 
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.frag
    ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp
)

file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/shaders)

if(NOT Vulkan_GLSLC_EXECUTABLE)
    find_program(Vulkan_GLSLC_EXECUTABLE 
        NAMES glslc
        PATHS "${Vulkan_INCLUDE_DIR}/../bin"
        REQUIRED
    )
endif()

foreach(SHADER ${SHADER_FILES})
    get_filename_component(SHADER_NAME ${SHADER} NAME)
    
    execute_process(
        COMMAND ${Vulkan_GLSLC_EXECUTABLE} -O0  ${SHADER} -o  ${CMAKE_CURRENT_BINARY_DIR}/shaders/${SHADER_NAME}.spv
        RESULT_VARIABLE result
    )

    if(NOT result EQUAL 0)
        message(FATAL_ERROR "Failed to compile shader: ${SHADER}")
    endif()
endforeach()

add_custom_target(CompileShaders ALL DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/shaders/*.spv)

set(EMBEDDED_SHADERS "")
foreach(SHADER ${SHADER_FILES})
    get_filename_component(SHADER_NAME ${SHADER} NAME)
    set(SPV_FILE ${CMAKE_CURRENT_BINARY_DIR}/shaders/${SHADER_NAME}.spv)
    
    file(READ ${SPV_FILE} SHADER_BINARY HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," SHADER_HEX "${SHADER_BINARY}")

    string(REGEX REPLACE "\\." "_" SHADER_ID "${SHADER_NAME}")
    
    set(${SHADER_NAME}_data "// ${SHADER_NAME}\nconst std::vector<uint8_t> ${SHADER_ID}({${SHADER_HEX}});")

    set(EMBEDDED_SHADERS "${EMBEDDED_SHADERS}\n${${SHADER_NAME}_data}\n")
endforeach()


configure_file(
    cmake/shaders.hpp.in
    ${CMAKE_CURRENT_BINARY_DIR}/generated/shaders.hpp
)

# Add generated shader to sources
target_sources(${PROJECT_NAME} PRIVATE 
    ${CMAKE_CURRENT_BINARY_DIR}/generated/shaders.hpp
)

#-------------------------------------------------------------------------------
# Installation - Create an INTERFACE library for export that has no dependencies
#-------------------------------------------------------------------------------
include(GNUInstallDirs)

# Create an interface library for installation (no dependencies)
add_library(${PROJECT_NAME}_install INTERFACE)
target_include_directories(${PROJECT_NAME}_install INTERFACE
    $<INSTALL_INTERFACE:include>
)

# Link only system dependencies that users can find themselves
target_link_libraries(${PROJECT_NAME}_install INTERFACE
    OpenMP::OpenMP_CXX
)

# Install the interface library (no volk/kompute dependencies)
install(TARGETS ${PROJECT_NAME}_install
    EXPORT ${PROJECT_NAME}Targets
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

# Install headers
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/gerosio/version.hpp
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/gerosio)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/include/gerosio/export.hpp
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/gerosio)

# Install the generated shader header
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/generated/eroder_comp.hpp
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/gerosio/shaders
)

# Config files
include(CMakePackageConfigHelpers)
configure_package_config_file(
    cmake/Config.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}Config.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}
)

install(EXPORT ${PROJECT_NAME}Targets
    FILE ${PROJECT_NAME}Targets.cmake
    NAMESPACE ${PROJECT_NAME}::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}
)

#-------------------------------------------------------------------------------
# Testing (minimal)
#-------------------------------------------------------------------------------
if(BUILD_TESTS)
    enable_testing()
    add_executable(Test${PROJECT_NAME} tests/TestMain.cpp)
    target_link_libraries(Test${PROJECT_NAME} PRIVATE ${PROJECT_NAME})
    add_test(NAME BasicTest COMMAND Test${PROJECT_NAME})
endif()