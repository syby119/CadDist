#pragma once

#include "CadUntrimModel.h"

#include <filesystem>

// Read a triangular CADUTPCH v1 partition without OCCT or the original BREP.
// Throws std::runtime_error for malformed files or any quadrilateral patches.
CadUntrimModel loadCadUntrimModel(std::filesystem::path const& path);
