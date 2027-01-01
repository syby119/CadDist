#pragma once

#include "Type.h"

struct BRepFace;

// Construct an owning host surface in the configured query precision.
NurbsSurface makeNurbsSurface(BRepFace const& face);
