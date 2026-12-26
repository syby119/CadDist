#pragma once

#include "Type.h"

#include <limits>
#include <type_traits>

static_assert(std::is_same_v<NurbsSurface, ggm::TRationalBsplineSurface<Scalar4, Scalar3>>);
static_assert(sizeof(ScalarBits) == sizeof(Scalar));
#if CADDIST_USE_DOUBLE
static_assert(std::is_same_v<Scalar, double>);
static_assert(std::is_same_v<Scalar2, double2>);
static_assert(std::is_same_v<Scalar3, double3>);
#else
static_assert(std::is_same_v<Scalar, float>);
static_assert(std::is_same_v<Scalar2, float2>);
static_assert(std::is_same_v<Scalar3, float3>);
#endif

// Roundoff allowance in unit-scale analytic fixtures; distance/coordinate
// scaling is applied by the individual assertions where needed.
__host__ __device__ inline constexpr Scalar testTolerance(Scalar requested) {
    Scalar roundoff = 64 * std::numeric_limits<Scalar>::epsilon();
    return requested > roundoff ? requested : roundoff;
}
