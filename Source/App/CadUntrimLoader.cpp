#include "App/CadUntrimLoader.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

namespace {
using namespace caduntrim;

static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);
static_assert(std::endian::native == std::endian::little || std::endian::native == std::endian::big);

void require(bool valid, char const* reason) {
    if (!valid) {
        throw std::runtime_error(std::string("Invalid CADUTPCH file: ") + reason);
    }
}

// All fields are packed little-endian scalars, independent of host struct layout.
struct Reader {
    std::span<char const> bytes;

    template <typename T>
    T scalar() {
        require(bytes.size() >= sizeof(T), "truncated record");
        std::array<char, sizeof(T)> raw;
        std::memcpy(raw.data(), bytes.data(), raw.size());
        bytes = bytes.subspan(raw.size());
        if constexpr (std::endian::native == std::endian::big) {
            std::reverse(raw.begin(), raw.end());
        }
        return std::bit_cast<T>(raw);
    }

    uint32_t u32() {
        return scalar<uint32_t>();
    }

    void reserved() {
        require(u32() == 0, "nonzero reserved field");
    }

    double real() {
        auto value = scalar<double>();
        require(std::isfinite(value), "non-finite value");
        return value;
    }

    template <size_t N>
    std::array<double, N> reals() {
        std::array<double, N> values;
        for (auto& value : values) {
            value = real();
        }
        return values;
    }
};

enum SectionId {
    Faces,
    GeometryIndex,
    QPatches,
    RPatches,
    CPatches,
    HPatches,
    TPatches,
    Coefficients,
    Payload,
    SectionCount
};
constexpr size_t headerSize = 16 + 16 * SectionCount;

struct Section {
    std::span<char const> bytes;
    size_t count;
};

std::array<Section, SectionCount> readDirectory(std::span<char const> file) {
    constexpr size_t strides[] = {104, 16, 48, 40, 56, 56, 56, 48, 1};
    size_t position = headerSize;
    require(std::memcmp(file.data(), "CADUTPCH", 8) == 0, "incorrect magic");
    Reader header{file.subspan(8)};
    require(header.u32() == 1, "unsupported version");
    require(header.u32() == SectionCount, "wrong section count");

    std::array<Section, SectionCount> sections;
    for (size_t i = 0; i < sections.size(); ++i) {
        auto offset = header.scalar<uint64_t>();
        auto count = header.scalar<uint64_t>();
        require(offset == position && count <= (file.size() - position) / strides[i], "invalid section extent");
        size_t length = size_t(count) * strides[i];
        sections[i] = {file.subspan(position, length), size_t(count)};
        position += length;
    }
    require(position == file.size(), "unexpected trailing bytes");
    require(sections[Faces].count && sections[GeometryIndex].count, "missing faces or geometry");
    require(!sections[QPatches].count && !sections[RPatches].count, "triangular input required, found Q/R patches");
    return sections;
}

void readKnots(Reader& in, SplineAxis& axis, uint32_t count, bool bspline) {
    require(axis.degree > 0 && axis.poleCount > 0, "invalid spline dimensions");
    if (!bspline) {
        require(count == 0 && axis.poleCount - 1 == axis.degree, "invalid Bezier control net");
        return;
    }

    require(count >= 2 && count <= in.bytes.size() / 16, "invalid knot count");
    axis.knots.reserve(count);
    uint64_t sum = 0;
    for (uint32_t i = 0; i < count; ++i) {
        Knot knot{in.real(), in.u32()};
        in.reserved();
        require(knot.multiplicity && (i == 0 || knot.value > axis.knots.back().value), "invalid spline knots");
        axis.knots.push_back(knot);
        sum += knot.multiplicity;
    }
    // OCCT stores one period of independent poles. Both end knots describe the same seam.
    if (axis.periodic) {
        require(axis.knots.front().multiplicity == axis.knots.back().multiplicity, "inconsistent periodic seam");
    }
    uint64_t extra = axis.periodic ? axis.knots.front().multiplicity : uint64_t(axis.degree) + 1;
    require(sum == axis.poleCount + extra, "knot multiplicities do not match control point count");
}

ControlNet readNet(Reader& in, Kind kind, uint32_t flags) {
    bool surface = kind == Kind::BezierSurface || kind == Kind::BSplineSurface;
    bool bspline = kind == Kind::BSplineCurve || kind == Kind::BSplineSurface;
    ControlNet net{};
    net.u.periodic = (flags & 1) != 0;
    net.v.periodic = (flags & 2) != 0;
    net.u.degree = in.u32();
    net.v.degree = in.u32();
    net.u.poleCount = in.u32();
    net.v.poleCount = in.u32();
    auto uCount = in.u32();
    auto vCount = in.u32();
    readKnots(in, net.u, uCount, bspline);
    if (surface) {
        readKnots(in, net.v, vCount, bspline);
    }
    else {
        require(net.v.degree == 0 && net.v.poleCount == 1 && vCount == 0, "invalid curve V axis");
    }

    uint64_t count = uint64_t(net.u.poleCount) * net.v.poleCount;
    require(count <= in.bytes.size() / (surface ? 32 : 24), "truncated control net");
    net.poles.reserve(size_t(count));
    for (uint64_t i = 0; i < count; ++i) {
        Point point{in.real(), in.real(), surface ? in.real() : 0.0};
        double weight = in.real();
        require(weight > 0, "nonpositive control point weight");
        net.poles.push_back({point, weight});
    }
    return net;
}

Geometry readGeometry(Reader& in, Kind kind, uint32_t flags) {
    uint32_t allowed = kind == Kind::BSplineSurface ? 3 : kind == Kind::BSplineCurve ? 1 : 0;
    require((flags & ~allowed) == 0, "unknown geometry flags");
    if (kind >= Kind::Line && kind <= Kind::Hyperbola) {
        AnalyticCurve curve{};
        curve.origin = in.reals<2>();
        curve.xAxis = in.reals<2>();
        if (kind != Kind::Line) {
            curve.yAxis = in.reals<2>();
            curve.a = in.real();
            if (kind == Kind::Ellipse || kind == Kind::Hyperbola) {
                curve.b = in.real();
            }
        }
        return {kind, curve};
    }
    if (kind >= Kind::Plane && kind <= Kind::Torus) {
        AnalyticSurface surface{in.reals<3>(), in.reals<3>(), in.reals<3>(), in.reals<3>(), 0, 0};
        if (kind != Kind::Plane) {
            surface.a = in.real();
        }
        if (kind == Kind::Cone || kind == Kind::Torus) {
            surface.b = in.real();
        }
        return {kind, surface};
    }
    require(
        kind == Kind::BezierCurve || kind == Kind::BSplineCurve || kind == Kind::BezierSurface ||
            kind == Kind::BSplineSurface,
        "unsupported geometry type");
    return {kind, readNet(in, kind, flags)};
}

template <typename Record>
void readRecords(Section section, std::vector<Record>& records, auto decode) {
    Reader in{section.bytes};
    records.reserve(section.count);
    for (size_t i = 0; i < section.count; ++i) {
        decode(in, records.emplace_back());
    }
    require(in.bytes.empty(), "unexpected record size");
}

CadUntrimModel decodeModel(std::span<char const> file) {
    auto sections = readDirectory(file);
    CadUntrimModel model;

    // Geometry offsets are relative to the payload. Records are packed in ID order.
    Reader payload{sections[Payload].bytes};
    readRecords(sections[GeometryIndex], model.geometry, [&](Reader& in, Geometry& geometry) {
        auto kind = static_cast<Kind>(in.u32());
        auto flags = in.u32();
        auto offset = in.scalar<uint64_t>();
        require(offset == sections[Payload].count - payload.bytes.size(), "invalid geometry offset");
        geometry = readGeometry(payload, kind, flags);
    });
    require(payload.bytes.empty(), "unexpected geometry data");

    readRecords(sections[Faces], model.faces, [&](Reader& in, Face& face) {
        face.surface = in.u32();
        require(
            face.surface < model.geometry.size() && model.geometry[face.surface].kind >= Kind::Plane,
            "invalid support surface reference");
        in.reserved();
        face.placement = in.reals<12>();
    });
    readRecords(sections[Coefficients], model.coefficients, [](Reader& in, BernsteinRow& row) { row = in.reals<6>(); });

    std::vector<bool> used(model.faces.size());
    auto triangle = [&](Reader& in, auto& patch) {
        patch.face = in.u32();
        require(patch.face < used.size(), "invalid triangle face reference");
        used[patch.face] = true;
        auto reversed = in.u32();
        require(reversed <= 1, "invalid triangle orientation");
        patch.reversed = reversed != 0;
    };
    auto coefficients = [&](Reader& in) {
        BernsteinRange rows{in.u32(), in.u32()};
        require(
            rows.count && uint64_t(rows.start) + rows.count <= model.coefficients.size(),
            "invalid Bernstein row range");
        return rows;
    };
    auto side = [&](Reader& in, uint32_t curve) {
        require(curve < model.geometry.size() && model.geometry[curve].kind < Kind::Plane, "invalid pcurve reference");
        Side result{curve, in.real(), in.real()};
        require(result.start != result.end, "empty pcurve range");
        return result;
    };

    readRecords(sections[CPatches], model.cPatches, [&](Reader& in, CPatchRecord& patch) {
        triangle(in, patch);
        patch.coefficients = coefficients(in);
        auto first = in.u32();
        auto second = in.u32();
        patch.first = side(in, first);
        patch.second = side(in, second);
    });
    readRecords(sections[HPatches], model.hPatches, [&](Reader& in, HPatchRecord& patch) {
        triangle(in, patch);
        patch.coefficients = coefficients(in);
        auto boundary = in.u32();
        in.reserved();
        patch.apex = in.reals<2>();
        patch.boundary = side(in, boundary);
    });
    readRecords(sections[TPatches], model.tPatches, [&](Reader& in, TPatchRecord& patch) {
        triangle(in, patch);
        for (auto& vertex : patch.vertices) {
            vertex = in.reals<2>();
        }
    });
    require(std::find(used.begin(), used.end(), false) == used.end(), "face without triangles");
    return model;
}

} // namespace

CadUntrimModel loadCadUntrimModel(std::filesystem::path const& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("Cannot open CadUntrim file: " + path.string());
    }
    std::streamoff length = input.tellg();
    require(
        length >= std::streamoff(headerSize) && uint64_t(length) <= std::vector<char>().max_size(),
        "invalid file size");
    std::vector<char> file(static_cast<size_t>(length));
    if (!input.seekg(0).read(file.data(), length)) {
        throw std::runtime_error("Cannot read CadUntrim file: " + path.string());
    }
    return decodeModel(file);
}
