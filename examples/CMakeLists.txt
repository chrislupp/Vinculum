add_executable(example_feedforward example_feedforward.cpp)
target_link_libraries(example_feedforward
    Vinculum
    Vinculum::compiler_options
)

add_executable(example_sellar example_sellar.cpp)
target_link_libraries(example_sellar
    Vinculum
    Vinculum::compiler_options
)
