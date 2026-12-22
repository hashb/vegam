find_package(Threads REQUIRED)

add_executable(vegam_fuzz_1m EXCLUDE_FROM_ALL fuzz_1m.cpp)
target_link_libraries(vegam_fuzz_1m PRIVATE vegam Threads::Threads)
target_compile_definitions(vegam_fuzz_1m PRIVATE VEGAM_VERSION="${PROJECT_VERSION}")
if(MSVC)
  target_compile_options(vegam_fuzz_1m PRIVATE /W3 /utf-8 /bigobj)
else()
  target_compile_options(vegam_fuzz_1m PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

if(VEGAM_BUILD_LIBFUZZER)
  add_executable(vegam_fuzz_deserialize EXCLUDE_FROM_ALL fuzz_deserialize.cpp)
  target_link_libraries(vegam_fuzz_deserialize PRIVATE vegam)
  target_compile_options(vegam_fuzz_deserialize PRIVATE
    -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer)
  target_link_options(vegam_fuzz_deserialize PRIVATE -fsanitize=fuzzer,address,undefined)
endif()
