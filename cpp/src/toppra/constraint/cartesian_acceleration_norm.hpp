#ifndef TOPPRA_CONSTRAINT_CARTESIAN_ACCELERATION_NORM_HPP
#define TOPPRA_CONSTRAINT_CARTESIAN_ACCELERATION_NORM_HPP

#include <toppra/constraint.hpp>

namespace toppra {
namespace constraint {

/**
\brief A cartesian acceleration constraint class.

Given a path \f$ q(s) \f$, this class constrains the norm
\f$ ||\dot v||_S = \sqrt{\dot v^T S \dot v} \leq limit \f$ of the acceleration
\f$ \dot v \f$ of a frame. With \f$ v_s = J(q) q' \f$ the frame velocity per unit
path velocity and \f$ a_s = dv_s/ds = J(q) q'' + \dot J(q, q') q' \f$ its
derivative along the path,

\f[ \dot v = a_s \dot{s}^2 + v_s \ddot{s} = a_s x + v_s u . \f]

Whatever the dimension of the frame velocity, \f$ \dot v \f$ lies in the plane
spanned by \f$ v_s \f$ and \f$ a_s \f$. With \f$ e_1 = v_s / ||v_s||_S \f$ and
\f$ a_s = \alpha e_1 + \beta e_2 \f$, where \f$ e_2 \f$ is \f$ S \f$-orthogonal to
\f$ e_1 \f$ and \f$ ||e_2||_S = 1 \f$, the acceleration has the coordinates

\f[ z = (\beta x, \; \alpha x + ||v_s||_S u) \f]

in the orthonormal basis \f$ (e_2, e_1) \f$: the first is centripetal, the second
tangential, and \f$ ||\dot v||_S = ||z|| \f$. The limit is therefore a disc in
\f$ z \f$. It is approximated from the inside by a regular polygon with
\f$ N \f$ sides whose corners lie on the axes of \f$ z \f$:

\f{eqnarray}
    \frac{1}{limit} \begin{pmatrix} 0 \\ ||v_s||_S \end{pmatrix} u
  + \frac{1}{limit} \begin{pmatrix} \beta \\ \alpha \end{pmatrix} x &= w \\
    n_k^T w & \leq \cos(\pi / N), \quad
    n_k = \left(\cos\frac{(2k+1)\pi}{N}, \sin\frac{(2k+1)\pi}{N}\right),
    \quad k = 0, \dots, N-1
\f}

Properties of this approximation:
- the limit is never exceeded at the grid points;
- purely tangential (e.g. on a straight segment) and purely centripetal
  (e.g. a sustained corner) accelerations get the full limit, because \f$ N \f$
  is a multiple of four and the corners of the polygon lie on both axes;
- mixed accelerations lose at most \f$ 1 - \cos(\pi / N) \f$ of the limit
  (1.9% for the default \f$ N = 16 \f$);
- the corners of the \f$ N \f$-gon are corners of the \f$ 2N \f$-gon, so the
  feasible set grows, and the duration cannot increase, when \f$ N \f$ is doubled.

The coordinates are computed from the vectors directly rather than from a
factorization of the quadratic form \f$ ||a_s x + v_s u||_S^2 \f$: on straight
segments that form is singular and its factor would divide round-off by
round-off.

The constraint is a norm bound, \f$ ||w|| \leq 1 \f$ (see
LinearConstraint::hasNormBound). With LinearConstraint::exactNorm set, a solver
that supports it enforces the disc itself rather than the polygon, so that mixed
accelerations get the full limit too.

Since the matrix \f$ F \f$ and the vector \f$ g \f$ do not depend on the limit,
they are constant along the path also when the limit varies. To use a varying
limit or selection matrix, derive the class and set \ref m_limit and \ref m_S in
\ref computeAccelerationLimit. An infinite limit leaves the acceleration
unconstrained at that grid point.

A derived class implements \ref computeVelocityAndAcceleration. A common choice
for \f$ S \f$ is a diagonal selection of the translational (or the rotational)
part of the frame velocity.
*/
class CartesianAccelerationNorm : public LinearConstraint {
  public:
    virtual std::ostream& print(std::ostream& os) const;

    /// The number of sides of the polygon approximating the limit.
    Eigen::Index nbSides() const { return nbConstraints(); }

  protected:
    /**
      \brief Constructor for constant acceleration limit.
      \param S the 6x6 symmetric positive semi-definite selection matrix.
      \param limit the limit on \f$ ||\dot v||_S \f$ (not its square).
      \param sides the number of sides of the polygon, a positive multiple of 4.
      */
    CartesianAccelerationNorm (const Matrix& S, const double& limit,
        int sides = 16)
      : LinearConstraint (sides, 2, true, false, false)
      , m_limit (limit)
      , m_S (S)
    {
      m_normBound = 1;
      check(sides);
    }

    /**
      \brief Constructor for varying acceleration limit.
      \param sides the number of sides of the polygon, a positive multiple of 4.
      \note Attributes \ref m_S and \ref m_limit **must** be computed in
      \ref computeAccelerationLimit
      */
    explicit CartesianAccelerationNorm (int sides = 16)
      : LinearConstraint (sides, 2, true, false, false)
      , m_limit (1.)
      , m_S (Matrix::Identity(6,6))
    {
      m_normBound = 1;
      check(sides);
    }

    /**
      \brief Pure abstract method to compute the frame velocity and acceleration.

      Implementations compute the frame velocity and acceleration of a robot at
      configuration \c q moving with joint velocity \c qdot and joint
      acceleration \c qddot. With \c qdot \f$ = q'(s) \f$ and \c qddot
      \f$ = q''(s) \f$ these are \f$ v_s \f$ and \f$ a_s \f$.

      \param q the current configuration
      \param qdot the joint velocity
      \param qddot the joint acceleration
      \retval v the 6D frame velocity \f$ J(q) \dot q \f$
      \retval a the 6D frame acceleration
        \f$ J(q) \ddot q + \dot J(q, \dot q) \dot q \f$, i.e. the time derivative of
        \c v. Its translational part is the classical acceleration of the frame
        origin.
      */
    virtual void computeVelocityAndAcceleration (const Vector& q,
        const Vector& qdot, const Vector& qddot, Vector& v, Vector& a) = 0;

    /**
      \brief Computes the acceleration limit at path position \c s.

      The result must be stored into attributes
      CartesianAccelerationNorm::m_limit and, if it varies,
      CartesianAccelerationNorm::m_S.
      */
    virtual void computeAccelerationLimit(value_type s) { (void)s; }

    /// The acceleration limit
    value_type m_limit;
    /// The selection matrix
    Matrix m_S;

  private:
    void check(int sides);

    void computeParams_impl(const GeometricPath& path,
        const Vector& gridpoints,
        Vectors& a, Vectors& b, Vectors& c,
        Matrices& F, Vectors& g,
        Bounds& ubound, Bounds& xbound);
}; // class CartesianAccelerationNorm
} // namespace constraint
} // namespace toppra

#endif
