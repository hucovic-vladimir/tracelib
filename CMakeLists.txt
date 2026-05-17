cmake_minimum_required(VERSION 3.24)
project(tracelib VERSION 1.0 LANGUAGES CXX DESCRIPTION "Library for representation and manipulation of performance traces")
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

set(INSTALL_CONFIGDIR "${CMAKE_INSTALL_LIBDIR}/cmake/${PROJECT_NAME}")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(INCLUDE_PYTHON_BINDINGS "Include the python bindings in building and installation process." OFF)
option(INCLUDE_EXAMPLE_PROGRAMS "Include the example programs in building process." OFF)
option(TRACELIB_ENABLE_EMBEDDINGS "Build ONNX/tokenizer embedding support." OFF)

# Directory structure
set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Find required packages
find_package(Boost REQUIRED NO_MODULE COMPONENTS serialization)
find_package(zstd REQUIRED)
find_package(nlohmann_json REQUIRED)


# Add library target
add_library(${PROJECT_NAME} SHARED)
target_compile_options(${PROJECT_NAME} PRIVATE -g -Wno-unused-parameter -flto=auto)
target_sources(${PROJECT_NAME} PRIVATE
    ${SRC_DIR}/event.cpp
    ${SRC_DIR}/parser.cpp
    ${SRC_DIR}/serialization.cpp
    ${SRC_DIR}/perfFolded.cpp
    ${SRC_DIR}/perunPin.cpp
    ${SRC_DIR}/perunSystemTap.cpp
)
target_include_directories(${PROJECT_NAME} PUBLIC
        $<BUILD_INTERFACE:${INCLUDE_DIR}>
        $<INSTALL_INTERFACE:include>
)
set_target_properties(${PROJECT_NAME} PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
)
target_link_libraries(${PROJECT_NAME}
	PRIVATE Boost::serialization
  PUBLIC nlohmann_json::nlohmann_json
	PUBLIC zstd::libzstd_shared
)

if(TRACELIB_ENABLE_EMBEDDINGS)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(ONNXRUNTIME REQUIRED IMPORTED_TARGET libonnxruntime)
    add_subdirectory(external/tokenizers-cpp external/tokenizers-cpp-build EXCLUDE_FROM_ALL)
    target_sources(${PROJECT_NAME} PRIVATE
        ${SRC_DIR}/treedist/modelWrappers/onnxTextEmbedder.cpp
        ${SRC_DIR}/treedist/modelWrappers/onnxNliDeberta.cpp
        ${SRC_DIR}/treedist/modelWrappers/detail/onnxTextRuntime.cpp
        ${SRC_DIR}/treedist/modelWrappers/onnxStsCrossEncoder.cpp
        ${SRC_DIR}/treedist/costModels/semanticUpdateCost.cpp
    )
    target_compile_definitions(${PROJECT_NAME} PUBLIC TRACELIB_ENABLE_EMBEDDINGS)
    target_link_libraries(${PROJECT_NAME}
        PRIVATE tokenizers_cpp
        PRIVATE PkgConfig::ONNXRUNTIME
    )
endif()

install(TARGETS ${PROJECT_NAME} # EXPORT tracelibConfig
		EXPORT tracelibTargets
    ARCHIVE  DESTINATION lib
    LIBRARY  DESTINATION lib
    RUNTIME  DESTINATION bin
    INCLUDES DESTINATION include
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(EXPORT tracelibTargets
		FILE tracelibTargets.cmake
		NAMESPACE tracelib::
		DESTINATION ${INSTALL_CONFIGDIR}
)

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/tracelibConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/tracelibConfig.cmake"
    INSTALL_DESTINATION ${INSTALL_CONFIGDIR}
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/tracelibConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/tracelibConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/tracelibConfigVersion.cmake"
    DESTINATION ${INSTALL_CONFIGDIR}
)


if(INCLUDE_PYTHON_BINDINGS)
    add_subdirectory(python-bindings)
endif()

if(INCLUDE_EXAMPLE_PROGRAMS)
    add_subdirectory(examples)
endif()
