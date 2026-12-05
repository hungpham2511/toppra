#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include <toppra/algorithm/toppra.hpp>
#include <toppra/constraint/cartesian_acceleration_norm.hpp>
#include <toppra/constraint/cartesian_velocity_norm.hpp>
#include <toppra/geometric_path/piecewise_poly_path.hpp>
#include <toppra/parametrizer/const_accel.hpp>
#include <toppra/toppra.hpp>

#include "gtest/gtest.h"

namespace {

const double kPi = std::acos(-1.0);

using toppra::Matrix;
using toppra::value_type;
using toppra::Vector;
using toppra::Vectors;

/// Frame velocity v and acceleration a for joint state (q, qd, qdd).
using Kinematics = std::function<void(const Vector& q, const Vector& qd,
                                      const Vector& qdd, Vector& v, Vector& a)>;

/// A point robot: the joints are the coordinates of the frame origin.
void pointRobot(const Vector&, const Vector& qd, const Vector& qdd, Vector& v,
                Vector& a) {
  v.setZero(6);
  a.setZero(6);
  v.head(qd.size()) = qd;
  a.head(qdd.size()) = qdd;
}

/// A one-joint arm of radius r turning about the z axis.
Kinematics arm(value_type r) {
  return
      [r](const Vector& q, const Vector& qd, const Vector& qdd, Vector& v, Vector& a) {
        const value_type c = std::cos(q[0]), s = std::sin(q[0]);
        v.setZero(6);
        a.setZero(6);
        v << -r * s * qd[0], r * c * qd[0], 0, 0, 0, qd[0];
        a << -r * c * qd[0] * qd[0] - r * s * qdd[0],
            -r * s * qd[0] * qd[0] + r * c * qdd[0], 0, 0, 0, qdd[0];
      };
}

Matrix translational() {
  Matrix S = Matrix::Zero(6, 6);
  S.topLeftCorner(3, 3).setIdentity();
  return S;
}

class AccelerationNorm : public toppra::constraint::CartesianAccelerationNorm {
 public:
  AccelerationNorm(Kinematics kinematics, value_type limit, int sides)
      : CartesianAccelerationNorm(translational(), limit, sides),
        m_kinematics(std::move(kinematics)) {}

 protected:
  void computeVelocityAndAcceleration(const Vector& q, const Vector& qd,
                                      const Vector& qdd, Vector& v,
                                      Vector& a) override {
    m_kinematics(q, qd, qdd, v, a);
  }

 private:
  Kinematics m_kinematics;
};

/// Varying limit: twice the limit on the second half of the path.
class VaryingAccelerationNorm : public toppra::constraint::CartesianAccelerationNorm {
 public:
  VaryingAccelerationNorm(Kinematics kinematics, value_type limit, value_type switch_at)
      : CartesianAccelerationNorm(16),
        m_kinematics(std::move(kinematics)),
        m_base(limit),
        m_switch(switch_at) {
    m_S = translational();
  }

 protected:
  void computeAccelerationLimit(value_type s) override {
    m_limit = s < m_switch ? m_base : 2 * m_base;
  }
  void computeVelocityAndAcceleration(const Vector& q, const Vector& qd,
                                      const Vector& qdd, Vector& v,
                                      Vector& a) override {
    m_kinematics(q, qd, qdd, v, a);
  }

 private:
  Kinematics m_kinematics;
  value_type m_base, m_switch;
};

class VelocityNorm : public toppra::constraint::CartesianVelocityNorm {
 public:
  VelocityNorm(Kinematics kinematics, value_type limit)
      : CartesianVelocityNorm(translational(), limit * limit),
        m_kinematics(std::move(kinematics)) {}

 protected:
  void computeVelocity(const Vector& q, const Vector& qd, Vector& v) override {
    Vector a;
    m_kinematics(q, qd, Vector::Zero(qd.size()), v, a);
  }

 private:
  Kinematics m_kinematics;
};

/// A straight segment of length `length` along `direction`, with s in [0, 1].
toppra::GeometricPathPtr line(const Vector& direction, value_type length) {
  Matrix coeff(2, direction.size());
  coeff.row(0) = length * direction.normalized().transpose();
  coeff.row(1).setZero();
  return std::make_shared<toppra::PiecewisePolyPath>(toppra::Matrices{coeff},
                                                     std::vector<value_type>{0, 1});
}

/// The joint path q(s) = s on [0, angle].
toppra::GeometricPathPtr turn(value_type angle) {
  Matrix coeff(2, 1);
  coeff << 1, 0;
  return std::make_shared<toppra::PiecewisePolyPath>(toppra::Matrices{coeff},
                                                     std::vector<value_type>{0, angle});
}

/// A planar curve with mixed tangential and centripetal accelerations.
toppra::GeometricPathPtr curve() {
  Vector p0(2), p1(2), p2(2), v0(2), v1(2), v2(2);
  p0 << 0, 0;
  p1 << 1, 2;
  p2 << 2, 0;
  v0 << 0, 0;
  v1 << 1, 1;
  v2 << 0, 0;
  return std::make_shared<toppra::PiecewisePolyPath>(
      toppra::PiecewisePolyPath::CubicHermiteSpline({p0, p1, p2}, {v0, v1, v2},
                                                    {0, 1, 2}));
}

struct Solution {
  std::shared_ptr<toppra::parametrizer::ConstAccel> trajectory;
  value_type duration;
};

Solution solve(const toppra::GeometricPathPtr& path,
               const toppra::LinearConstraintPtrs& constraints, int intervals) {
  toppra::algorithm::TOPPRA algo(constraints, path);
  algo.setN(intervals);
  EXPECT_EQ(algo.computePathParametrization(0, 0), toppra::ReturnCode::OK);
  const toppra::ParametrizationData& data = algo.getParameterizationData();
  auto trajectory = std::make_shared<toppra::parametrizer::ConstAccel>(
      path, data.gridpoints, data.parametrization);
  EXPECT_TRUE(trajectory->validate());
  return {trajectory, trajectory->pathInterval()[1]};
}

/// The largest translational speed and acceleration of the frame, sampled at
/// `samples` instants along the trajectory.
std::pair<value_type, value_type> peaks(const Solution& solution,
                                        const Kinematics& kinematics, int samples) {
  const Vector times = Vector::LinSpaced(samples, 0, solution.duration);
  const Vectors q = solution.trajectory->eval(times, 0);
  const Vectors qd = solution.trajectory->eval(times, 1);
  const Vectors qdd = solution.trajectory->eval(times, 2);
  value_type speed = 0, acceleration = 0;
  Vector v, a;
  for (int k = 0; k < samples; ++k) {
    kinematics(q[k], qd[k], qdd[k], v, a);
    speed = std::max(speed, v.head<3>().norm());
    acceleration = std::max(acceleration, a.head<3>().norm());
  }
  return {speed, acceleration};
}

constexpr int kIntervals = 200;
constexpr int kSamples = 10 * (kIntervals + 1);

}  // namespace

TEST(CartesianAccelerationNorm, RejectsInvalidArguments) {
  EXPECT_THROW(AccelerationNorm(pointRobot, 1., 6), std::invalid_argument);
  EXPECT_THROW(AccelerationNorm(pointRobot, 1., 0), std::invalid_argument);
  EXPECT_THROW(AccelerationNorm(pointRobot, 0., 16), std::invalid_argument);
  EXPECT_NO_THROW(AccelerationNorm(pointRobot, 1., 4));
}

TEST(CartesianAccelerationNorm, CircleCoefficients) {
  // On a circle of radius r at unit joint rate the acceleration is
  // centripetal r x and tangential r u.
  const value_type r = 0.5, limit = 2.;
  AccelerationNorm constraint(arm(r), limit, 8);
  constraint.discretizationType(toppra::DiscretizationType::Collocation);
  const toppra::GeometricPathPtr path = turn(kPi);
  const Vector gridpoints = Vector::LinSpaced(5, 0, kPi);
  Vectors a, b, c, g;
  toppra::Matrices F;
  toppra::Bounds ubound, xbound;
  constraint.allocateParams(gridpoints.size(), a, b, c, F, g, ubound, xbound);
  constraint.computeParams(*path, gridpoints, a, b, c, F, g, ubound, xbound);
  ASSERT_EQ(F.size(), 1);
  ASSERT_EQ(F[0].rows(), 8);
  for (Eigen::Index k = 0; k < 8; ++k) EXPECT_NEAR(F[0].row(k).norm(), 1, 1e-12);
  EXPECT_NEAR(g[0][0], std::cos(kPi / 8), 1e-12);
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_NEAR(a[i][0], 0, 1e-12);
    EXPECT_NEAR(a[i][1], r / limit, 1e-12);
    EXPECT_NEAR(b[i][0], r / limit, 1e-12);
    EXPECT_NEAR(b[i][1], 0, 1e-12);
    EXPECT_EQ(c[i].norm(), 0);
  }
}

TEST(CartesianAccelerationNorm, StraightLineBangBang) {
  // Rest to rest over length L with acceleration a: T = 2 sqrt(L / a), and the
  // inner polygon gives the full limit along the tangent.
  const value_type length = 3., limit = 1.5;
  Vector direction(3);
  direction << 1, 2, 2;
  for (int sides : {4, 16}) {
    auto constraint = std::make_shared<AccelerationNorm>(pointRobot, limit, sides);
    const Solution solution = solve(line(direction, length), {constraint}, kIntervals);
    EXPECT_NEAR(solution.duration, 2 * std::sqrt(length / limit), 1e-9)
        << "sides " << sides;
    EXPECT_LE(peaks(solution, pointRobot, kSamples).second, limit * (1 + 1e-9));
  }
}

TEST(CartesianAccelerationNorm, CircleCorneringSpeed) {
  // Constant joint rate on a circle of radius r: the speed is capped at
  // sqrt(a r), which the inner polygon approaches since its corner lies on the
  // centripetal axis.
  const value_type r = 0.5, limit = 2.;
  const value_type cap = std::sqrt(limit * r);
  const toppra::GeometricPathPtr path = turn(2 * kPi);
  const Kinematics kinematics = arm(r);
  auto constraint = std::make_shared<AccelerationNorm>(kinematics, limit, 16);
  const Solution solution = solve(path, {constraint}, kIntervals);

  const auto peak = peaks(solution, kinematics, kSamples);
  EXPECT_LE(peak.first, cap * (1 + 1e-9));
  EXPECT_LE(peak.second, limit * (1 + 1e-9));

  // Speed at mid-arc.
  Vector times(1);
  times << solution.duration / 2;
  const Vector qd = solution.trajectory->eval(times, 1)[0];
  EXPECT_GT(r * std::abs(qd[0]), 0.995 * cap);
}

TEST(CartesianAccelerationNorm, CircleWithSpeedLimit) {
  // With a speed limit below sqrt(a r) the steady speed is the speed limit.
  const value_type r = 0.5, limit = 2., speed_limit = 0.6;
  const Kinematics kinematics = arm(r);
  const toppra::GeometricPathPtr path = turn(2 * kPi);
  toppra::LinearConstraintPtrs constraints{
      std::make_shared<AccelerationNorm>(kinematics, limit, 16),
      std::make_shared<VelocityNorm>(kinematics, speed_limit)};
  const Solution solution = solve(path, constraints, kIntervals);
  Vector times(1);
  times << solution.duration / 2;
  const Vector qd = solution.trajectory->eval(times, 1)[0];
  EXPECT_NEAR(r * std::abs(qd[0]), speed_limit, 1e-9);
  const auto peak = peaks(solution, kinematics, kSamples);
  EXPECT_LE(peak.first, speed_limit * (1 + 1e-9));
  EXPECT_LE(peak.second, limit * (1 + 1e-9));
}

TEST(CartesianAccelerationNorm, DurationNonIncreasingInSides) {
  const value_type limit = 2.;
  struct Case {
    toppra::GeometricPathPtr path;
    Kinematics kinematics;
    value_type tolerance;  // on sampled violations between grid points
  };
  const std::vector<Case> cases{
      {turn(2 * kPi), arm(0.5), 1e-9},
      {curve(), pointRobot, 1e-3},
  };
  for (const Case& test : cases) {
    value_type previous = std::numeric_limits<value_type>::infinity();
    for (int sides : {4, 8, 16, 32, 64}) {
      auto constraint =
          std::make_shared<AccelerationNorm>(test.kinematics, limit, sides);
      const Solution solution = solve(test.path, {constraint}, kIntervals);
      EXPECT_LE(solution.duration, previous * (1 + 1e-9)) << "sides " << sides;
      previous = solution.duration;
      EXPECT_LE(peaks(solution, test.kinematics, kSamples).second,
                limit * (1 + test.tolerance))
          << "sides " << sides;
    }
  }
}

TEST(CartesianAccelerationNorm, VaryingLimit) {
  // Straight line of length L, limit a on the first half and 2a on the second:
  // accelerate with a to the middle (v_m^2 = a L), accelerate with 2a for L / 8
  // more (v_p^2 = 3 a L / 2), then brake with 2a. 160 intervals put both
  // switches on grid points.
  const value_type length = 2., limit = 1.;
  Vector direction(3);
  direction << 1, 0, 0;
  auto constraint = std::make_shared<VaryingAccelerationNorm>(pointRobot, limit, 0.499);
  const Solution solution = solve(line(direction, length), {constraint}, 160);
  const value_type v_m = std::sqrt(limit * length);
  const value_type v_p = std::sqrt(1.5 * limit * length);
  const value_type expected =
      v_m / limit + (v_p - v_m) / (2 * limit) + v_p / (2 * limit);
  EXPECT_NEAR(solution.duration, expected, 1e-9);
}
