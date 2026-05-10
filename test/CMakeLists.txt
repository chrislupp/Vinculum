message("Building with tests.")

find_package(GTest REQUIRED)
include(GoogleTest)

add_executable(VinculumTests
    test_graph.cpp
    test_scc.cpp
    test_condensation.cpp
    test_relevance.cpp
    test_adjoint_feedforward.cpp
    test_adjoint_coupled.cpp
    test_forward_feedforward.cpp
    test_forward_coupled.cpp
    test_system.cpp
    test_c_api.cpp
)

target_link_libraries(VinculumTests
    Vinculum
    VinculumC
    GTest::gtest_main
    Vinculum::compiler_options
)

gtest_discover_tests(VinculumTests)
