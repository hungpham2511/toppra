#include <toppra/constraint/cartesian_acceleration_norm.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <toppra/geometric_path.hpp>

namespace toppra {
namespace constraint {

std::ostream& CartesianAccelerationNorm::print (std::ostream& os) const
{
  os << "CartesianAccelerationNorm\n";
  return LinearConstraint::print(os) <<
    "    Acceleration norm limit: " << m_limit << "\n"
    "    Polygon sides: " << nbSides() << "\n"
    "    Exact norm: " << (exactNorm() ? "yes" : "no") << "\n";
}

void CartesianAccelerationNorm::check (int sides)
{
  if (sides < 4 || sides % 4 != 0)
    throw std::invalid_argument("The number of polygon sides should be a "
        "positive multiple of 4.");
  if (!(m_limit > 0))
    throw std::invalid_argument("Acceleration limit should be positive.");
  if (m_S.rows() != 6 || m_S.cols() != 6)
    throw std::invalid_argument("S matrix should be of size 6x6.");
}

namespace {
/// The S-norm of a vector, robust to a slightly indefinite S due to round-off.
value_type normS (const Matrix& S, const Vector& x)
{
  return std::sqrt(std::max(value_type(0), x.dot(S * x)));
}
} // namespace

void CartesianAccelerationNorm::computeParams_impl(const GeometricPath& path,
        const Vector& gridpoints,
        Vectors& a, Vectors& b, Vectors& c,
        Matrices& F, Vectors& g,
        Bounds&, Bounds&)
{
  Eigen::Index N_1 = gridpoints.size();

  // The polygon in the coordinates z of the acceleration divided by its limit.
  // Its normals point at the odd multiples of pi / N, so that its corners lie
  // on the axes of z.
  const Eigen::Index sides = nbSides();
  const value_type pi = std::acos(value_type(-1));
  const value_type half_angle = pi / static_cast<value_type>(sides);
  for (Eigen::Index k = 0; k < sides; ++k) {
    const value_type angle = static_cast<value_type>(2 * k + 1) * half_angle;
    F[0](k, 0) = std::cos(angle);
    F[0](k, 1) = std::sin(angle);
  }
  g[0].setConstant(std::cos(half_angle));

  Vector q(path.configSize()), qs(path.dof()), qss(path.dof()), v(6), acc(6),
         across(6);
  for (Eigen::Index i = 0; i < N_1; ++i) {
    computeAccelerationLimit(gridpoints[i]);
    if (!(m_limit > 0))
      throw std::invalid_argument("Acceleration limit should be positive.");
    const value_type scale = 1. / m_limit;

    q = path.eval_single (gridpoints[i], 0);
    qs = path.eval_single (gridpoints[i], 1);
    qss = path.eval_single (gridpoints[i], 2);
    computeVelocityAndAcceleration(q, qs, qss, v, acc);

    // Split acc into its part along v and its part across v, in the S metric.
    const value_type v_norm = normS(m_S, v);
    value_type along = 0;
    across = acc;
    if (v_norm > 0) {
      along = acc.dot(m_S * v) / v_norm;
      across.noalias() -= (along / v_norm) * v;
    }

    a[i] << 0, scale * v_norm;
    b[i] << scale * normS(m_S, across), scale * along;
    c[i].setZero();
  }
}

} // namespace constraint
} // namespace toppra
