// The library delivers its messages to the handler of the application, and
// writes nothing anywhere without one.
#include <gtest/gtest.h>

#include <vegam/all.hpp>

#include <atomic>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "log_internal.hpp"

using namespace vegam;

namespace {

struct Captured {
  std::mutex mutex;
  std::vector<std::pair<LogLevel, std::string>> messages;
  int count(LogLevel level) {
    std::lock_guard<std::mutex> lock(mutex);
    int n = 0;
    for (const auto& m : messages) n += m.first == level;
    return n;
  }
};

GeometricPathPtr line() {
  return PiecewisePolyPath::cubicSpline(Vectors{Vector::Zero(2), Vector::Ones(2), Vector::Zero(2)},
                                        Vector::LinSpaced(3, 0, 1),
                                        {BoundaryCond::Clamped, BoundaryCond::Clamped});
}

}  // namespace

TEST(Log, DeliversMessagesAtHandlerLevel) {
  Captured captured;
  auto handler = [&](LogLevel level, const std::string& message) {
    std::lock_guard<std::mutex> lock(captured.mutex);
    captured.messages.emplace_back(level, message);
  };
  // An infeasible problem: a velocity limit that excludes rest (the path
  // starts and ends at rest).
  LinearConstraintPtrs infeasible{std::make_shared<constraint::JointVelocity>(constraint::Limits(
                                      Vector::Constant(2, 0.5), Vector::Constant(2, 1.0))),
                                  std::make_shared<constraint::JointAcceleration>(Vector::Ones(2))};
  LinearConstraintPtrs feasible{std::make_shared<constraint::JointVelocity>(Vector::Ones(2)),
                                std::make_shared<constraint::JointAcceleration>(Vector::Ones(2)),
                                std::make_shared<constraint::JointJerk>(Vector::Constant(2, 10))};

  // No handler: nothing is delivered (and nothing is written to stdout).
  EXPECT_FALSE(detail::logEnabled(LogLevel::Warning));
  EXPECT_NE(plan(line(), infeasible).status(), ReturnCode::OK);

  setLogHandler(handler, LogLevel::Warning);
  EXPECT_TRUE(detail::logEnabled(LogLevel::Warning));
  EXPECT_FALSE(detail::logEnabled(LogLevel::Info));
  const PlanResult failed = plan(line(), infeasible);
  EXPECT_FALSE(failed.ok());
  EXPECT_EQ(captured.count(LogLevel::Warning), 1);
  EXPECT_NE(captured.messages.back().second.find(toString(failed.status())), std::string::npos);
  EXPECT_TRUE(plan(line(), feasible).ok());
  EXPECT_EQ(captured.count(LogLevel::Debug), 0);
  // An invalid input: logged by the algorithm.
  EXPECT_EQ(plan(nullptr, feasible).status(), ReturnCode::ERR_INVALID_INPUT);
  EXPECT_EQ(captured.count(LogLevel::Warning), 2);

  // Debug: the iterations of the jerk refinement.
  setLogHandler(handler, LogLevel::Debug);
  EXPECT_TRUE(plan(line(), feasible).ok());
  EXPECT_GT(captured.count(LogLevel::Debug), 0);

  // From several threads at once.
  setLogHandler(handler, LogLevel::Warning);
  const int before = captured.count(LogLevel::Warning);
  std::vector<std::thread> pool;
  for (int t = 0; t < 4; ++t)
    pool.emplace_back([&] { static_cast<void>(plan(line(), infeasible)); });
  for (std::thread& t : pool) t.join();
  EXPECT_EQ(captured.count(LogLevel::Warning), before + 4);

  // Swapping between a Warning-only handler and a Debug handler must never
  // deliver a Debug message to the Warning-only handler.
  {
    std::atomic<int> leakedDebug{0};
    std::atomic<bool> done{false};
    auto warnOnly = [&](LogLevel level, const std::string&) {
      if (level == LogLevel::Debug) leakedDebug.fetch_add(1, std::memory_order_relaxed);
    };
    auto debugHandler = [](LogLevel, const std::string&) {};
    std::thread logger([&] {
      while (!done.load(std::memory_order_relaxed)) detail::log(LogLevel::Debug, "dbg");
    });
    for (int i = 0; i < 2000; ++i) {
      setLogHandler(warnOnly, LogLevel::Warning);
      setLogHandler(debugHandler, LogLevel::Debug);
    }
    done.store(true, std::memory_order_relaxed);
    logger.join();
    setLogHandler(LogHandler());
    EXPECT_EQ(leakedDebug.load(), 0);
  }

  // Removed: nothing more.
  setLogHandler(LogHandler());
  EXPECT_FALSE(detail::logEnabled(LogLevel::Warning));
  const std::size_t total = captured.messages.size();
  EXPECT_FALSE(plan(line(), infeasible).ok());
  EXPECT_EQ(captured.messages.size(), total);
}

TEST(Log, ThrowingHandlerPreservesPlannerResult) {
  setLogHandler([](LogLevel, const std::string&) { throw std::runtime_error("log sink down"); });
  LinearConstraintPtrs limits{std::make_shared<constraint::JointVelocity>(Vector::Ones(2))};
  PlanOptions options;
  options.intervals = -1;
  PlanResult result;
  EXPECT_NO_THROW(result = plan(line(), limits, options));
  EXPECT_EQ(result.status(), ReturnCode::ERR_INVALID_INPUT);
  EXPECT_NE(result.data.message.find("intervals"), std::string::npos);
  setLogHandler(LogHandler());
}
