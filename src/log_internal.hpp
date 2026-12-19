// Internal logging of the library: the macros that format a message and
// deliver it to the handler of the application (vegam::setLogHandler).
#ifndef VEGAM_SRC_LOG_INTERNAL_HPP
#define VEGAM_SRC_LOG_INTERNAL_HPP

#include <sstream>
#include <string>
#include <vegam/log.hpp>

namespace vegam {

namespace detail {
/// Whether a message of this level would be delivered (a relaxed atomic
/// load: the macros below cost nothing more when logging is off).
bool logEnabled(LogLevel level) noexcept;
void log(LogLevel level, const std::string& message);
}  // namespace detail

}  // namespace vegam

/// Format `X` (stream insertions) and deliver it to the log handler, only if
/// one is installed for `level`.
#define VEGAM_LOG(level, X)                                            \
  do {                                                                 \
    if (::vegam::detail::logEnabled(level)) {                          \
      std::ostringstream vegam_log_stream_;                            \
      vegam_log_stream_ << X; /* NOLINT(bugprone-macro-parentheses) */ \
      ::vegam::detail::log(level, vegam_log_stream_.str());            \
    }                                                                  \
  } while (0)
#define VEGAM_LOG_DEBUG(X) VEGAM_LOG(::vegam::LogLevel::Debug, X)
#define VEGAM_LOG_INFO(X) VEGAM_LOG(::vegam::LogLevel::Info, X)
#define VEGAM_LOG_WARN(X) VEGAM_LOG(::vegam::LogLevel::Warning, X)

#endif  // VEGAM_SRC_LOG_INTERNAL_HPP
