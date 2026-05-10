add_library(Vinculum STATIC
    derivative_system.cpp
    graph.cpp
    scc.cpp
    condensation.cpp
    relevance.cpp
    adjoint.cpp
    forward.cpp
)

# Create namespaced alias for use in build tree and by downstream projects
add_library(Vinculum::Vinculum ALIAS Vinculum)

target_link_libraries(Vinculum
    PUBLIC Eigen3::Eigen
    PRIVATE project_compiler_options
)

target_include_directories(Vinculum
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

set_target_properties(Vinculum PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    EXPORT_NAME Vinculum
)

# Install library
install(TARGETS Vinculum
    EXPORT VinculumTargets
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

# C API wrapper library
add_library(VinculumC STATIC vinculum_c.cpp)
add_library(Vinculum::C ALIAS VinculumC)

target_link_libraries(VinculumC
    PUBLIC Vinculum
    PRIVATE project_compiler_options
)

set_target_properties(VinculumC PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    EXPORT_NAME C
)

install(TARGETS VinculumC
    EXPORT VinculumTargets
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

# Install headers
install(DIRECTORY "${PROJECT_SOURCE_DIR}/include/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp"
)
