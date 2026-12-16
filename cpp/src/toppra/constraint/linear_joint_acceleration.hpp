#ifndef TOPPRA_CONSTRAINT_LINEAR_JOINT_ACCELERATION_HPP
#define TOPPRA_CONSTRAINT_LINEAR_JOINT_ACCELERATION_HPP

#include <toppra/constraint.hpp>

namespace toppra {
namespace constraint {

/**
\brief A Joint Acceleration Constraint class.

This class implements the case of constant acceleration limits but can be
derived to achieve varying acceleration limits. E.g.
\code
class LinearJointAccelerationVarying : public LinearJointAcceleration {
public:
  LinearJointAccelerationVarying(...) : LinearJointAcceleration (nDof) {}
protected:
  void computeAccelerationLimits(value_type s)
  {
    m_lower = ...;
    m_upper = ...;
  }
};
\endcode
*/
class LinearJointAcceleration : public LinearConstraint {
  public:
    LinearJointAcceleration (const Vector& lowerAlimit, const Vector& upperAlimit)
      : LinearConstraint (lowerAlimit.size() * 2, lowerAlimit.size(), true, false, false)
      , m_lower (lowerAlimit)
      , m_upper (upperAlimit)
    {
      check();
    }

    virtual std::ostream& print(std::ostream& os) const;

  protected:
    /**
      \brief Constructor for derived classes with varying limits.

      The limits are left to zero: they are set by
      LinearJointAcceleration::computeAccelerationLimits at each gridpoint.
      */
    LinearJointAcceleration (const int nDof)
      : LinearConstraint (nDof * 2, nDof, false, false, false)
      , m_lower (Vector::Zero(nDof))
      , m_upper (Vector::Zero(nDof))
    {}

    /**
      \brief Computes the acceleration limits at path parameter \c s.

      It is called once per gridpoint, with the gridpoint value (the path
      parameter, not a time). The result must be stored into attributes
      LinearJointAcceleration::m_lower and LinearJointAcceleration::m_upper.
      */
    virtual void computeAccelerationLimits(value_type s) { (void)s; }

    /// The lower acceleration limits
    Vector m_lower;
    /// The upper acceleration limits
    Vector m_upper;

  private:
    void check();

    void computeParams_impl(const GeometricPath& path,
        const Vector& gridpoints,
        Vectors& a, Vectors& b, Vectors& c,
        Matrices& F, Vectors& g,
        Bounds& ubound, Bounds& xbound);

}; // class LinearJointAcceleration
} // namespace constraint
} // namespace toppra

#endif
