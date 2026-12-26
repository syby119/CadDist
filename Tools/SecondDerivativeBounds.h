#pragma once

#include "App/BrepFace.h"
#include <filesystem>

// Offline preprocessing only. UVs are clamped to the natural knot domain in
// face.uvs; bounds use those corrected UV triangles. Bounds cover limits from
// the patch's UV interior at continuous knot boundaries; degenerate domains
// and potentially discontinuous knots retain GGM's two-sided convention.
std::vector<double3> computeSecondDerivativeBounds(BRepFace& face);

// Recompute only saved bounds in an existing .ibrep2. Every other byte is
// preserved, including OBBs and UVs. Input/output must be different files.
void recomputeIBrepBounds(std::filesystem::path const& input, std::filesystem::path const& output);

// Convert .ibrep to .ibrep2 with one (||Suu||, ||Suv||, ||Svv||) bound per triangle.
// The input is preserved. Existing bounds sections in the output are replaced.
void extendIBrep(std::filesystem::path const& input, std::filesystem::path const& output);
