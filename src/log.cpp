#include <vegam/log.hpp>

#include "log_internal.hpp"

#include <atomic>
#include <memory>
#include <mutex>

namespace vegam {

namespace {
// Above every level: no handler.
constexpr int kOff = 1000;
std::atomic<int> g_minLevel{kOff};
std::mutex g_mutex;
std::shared_ptr<const LogHandler> g_handler;
}  // namespace

void setLogHandler(LogHandler handler, LogLevel minLevel) {
  std::shared_ptr<const LogHandler> next;
  if (handler) next = std::make_shared<const LogHandler>(std::move(handler));
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_handler.swap(next);
    g_minLevel.store(g_handler ? static_cast<int>(minLevel) : kOff, std::memory_order_relaxed);
  }
  // The previous handler is released here, outside the lock.
}

namespace detail {

bool logEnabled(LogLevel level) noexcept {
  return static_cast<int>(level) >= g_minLevel.load(std::memory_order_relaxed);
}

void log(LogLevel level, const std::string& message) {
  std::shared_ptr<const LogHandler> handler;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (static_cast<int>(level) >= g_minLevel.load(std::memory_order_relaxed)) handler = g_handler;
  }
  // Called without the lock, so that a handler may log or replace itself.
  if (handler) {
    // Never let a throwing log handler affect planner outcomes or throw out of plan().
    try {
      (*handler)(level, message);
    } catch (...) {  // NOLINT(bugprone-empty-catch): see above
    }
  }
}

}  // namespace detail
}  // namespace vegam
