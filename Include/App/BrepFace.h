#pragma once

#include "Type.h"

#include <utility>
#include <vector>

struct BRepFace {
public:
    using bv = OrientedBox;

    uint32_t tag;
    uint32_t uDegree;
    uint32_t vDegree;
    std::vector<double3> ctrlpts;
    std::vector<double> weights;
    std::vector<double> uknots;
    std::vector<double> vknots;
    std::vector<double2> uvs;
    // One entry per UV triangle, in file order: (sup ||Suu||, sup ||Suv||, sup ||Svv||).
    std::vector<double3> secondDerivativeBounds;
    std::vector<bv> bvs;
    // for render purpose
    std::vector<float3> positions;
    std::vector<float3> normals;

    // Check the array lengths before passing raw pointers to a GGM constructor.
    std::pair<uint32_t, uint32_t> getControlPointCounts() const;
};
