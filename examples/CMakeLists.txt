add_executable(example example.cpp)

target_link_libraries(example
    Vinculum
    Vinculum::compiler_options
)
