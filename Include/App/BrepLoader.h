#pragma once

#include "BrepFace.h"
#include <filesystem>

// Runtime loading accepts .ibrep2 and requires secondDerivativeBounds after every face's normals.
std::vector<BRepFace> loadBrepModel(std::filesystem::path const& path);

// Geometry-only .ibrep import for the offline converter; ignores existing derivative bounds.
std::vector<BRepFace> loadBrepGeometry(std::filesystem::path const& path);
