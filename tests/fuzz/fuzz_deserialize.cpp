#include <cstddef>
#include <cstdint>
#include <exception>
#include <sstream>
#include <string>
#include <vegam/geometric_path/piecewise_poly_path.hpp>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
  std::string input(reinterpret_cast<const char*>(data), size);
  std::istringstream is(input);
  try {
    (void)vegam::PiecewisePolyPath::deserialize(is);
  } catch (const std::exception&) {
  }
  return 0;
}
