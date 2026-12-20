#include <gtest/gtest.h>

#include "algorithm/hard_constraint_rows.hpp"

using namespace vegam;

TEST(HardConstraintRows, DropsOnlyRowsImpliedThroughoutScaledBox) {
  solver::BandedLP lp;
  lp.reset(3);
  Vector lower(3), upper(3), scale(3);
  lower << 4, -4, 6;
  upper << 8, 8, 12;
  scale << 2, 4, 3;
  algorithm::detail::HardConstraintRows rows(lp, lower, upper, scale);
  // In LP units, -1 <= y <= 2. The first row follows from x <= 3.
  // The last row has slack at the midpoint but cuts off (3, -1).
  rows.add(0, {1, 0.1, 0, 0}, 3.3);
  rows.add(0, {1, 0, 0, 0}, 3);
  rows.add(0, {1, -0.9, 0, 0}, 3.6);
  // A one-column group at the end of the band. Keep near ties.
  rows.add(2, {-1, 0, 0, 0}, -2.1);
  rows.add(2, {-1, 0, 0, 0}, -2.5);
  rows.add(2, {-1, 0, 0, 0}, -2.5 + 1e-13);
  rows.flush();
  EXPECT_TRUE(lp.hasVariableBounds());
  EXPECT_EQ(lp.nbRows(), 4);

  Vector point, objective(3);
  objective << -1, 0.1, 1;
  ASSERT_EQ(lp.solve(objective, point), solver::BandedLP::Status::Optimal);
  EXPECT_NEAR(point[0], 3, 1e-7);
  EXPECT_NEAR(point[1], -2.0 / 3, 1e-7);
  EXPECT_NEAR(point[2], 2.5, 1e-7);
}
