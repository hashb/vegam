find_package(Threads REQUIRED)

add_executable(vegam_fuzz_1m EXCLUDE_FROM_ALL fuzz_1m.cpp)
target_link_libraries(vegam_fuzz_1m PRIVATE vegam Threads::Threads)
target_compile_definitions(vegam_fuzz_1m PRIVATE VEGAM_VERSION="${PROJECT_VERSION}")
if(MSVC)
  target_compile_options(vegam_fuzz_1m PRIVATE /W3 /utf-8 /bigobj)
else()
  target_compile_options(vegam_fuzz_1m PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()
if(WIN32 AND VEGAM_LIBRARY_TYPE STREQUAL "SHARED_LIBRARY")
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.21)
    add_custom_command(TARGET vegam_fuzz_1m POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:vegam> $<TARGET_RUNTIME_DLLS:vegam_fuzz_1m>
        $<TARGET_FILE_DIR:vegam_fuzz_1m>
      COMMAND_EXPAND_LISTS)
  else()
    add_custom_command(TARGET vegam_fuzz_1m POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_FILE:vegam> $<TARGET_FILE_DIR:vegam_fuzz_1m>)
  endif()
endif()

if(VEGAM_BUILD_LIBFUZZER)
  add_executable(vegam_fuzz_deserialize EXCLUDE_FROM_ALL fuzz_deserialize.cpp)
  target_link_libraries(vegam_fuzz_deserialize PRIVATE vegam)
  target_compile_options(vegam_fuzz_deserialize PRIVATE
    -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer)
  target_link_options(vegam_fuzz_deserialize PRIVATE -fsanitize=fuzzer,address,undefined)
endif()
