message("Building with tests.")

find_package(GTest REQUIRED)
include(GoogleTest)

add_executable(VinculumTests
    test_vinculum.cpp
)

target_link_libraries(VinculumTests
    Vinculum
    GTest::gtest_main
    Vinculum::compiler_options
)

gtest_discover_tests(VinculumTests)
