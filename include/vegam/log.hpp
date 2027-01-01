#ifndef VEGAM_LOG_HPP
#define VEGAM_LOG_HPP

#include <functional>
#include <string>
#include <vegam/export.hpp>

namespace vegam {

/// Severity of a log message.
enum class LogLevel {
  Debug = 0,    ///< Verbose solver iterations.
  Info = 1,     ///< Remedies applied (grid refinement, slowdown).
  Warning = 2,  ///< Failed computations and warnings.
};

/// Log callback; may be invoked concurrently from multiple threads. Exceptions
/// thrown by the handler are caught and discarded.
using LogHandler = std::function<void(LogLevel level, const std::string& message)>;

/// Install (or clear, if empty) the global log handler for messages >= minLevel.
/// Thread-safe. By default no handler is installed and nothing is written.
VEGAM_EXPORT void setLogHandler(LogHandler handler, LogLevel minLevel = LogLevel::Warning);

}  // namespace vegam

#endif  // VEGAM_LOG_HPP
