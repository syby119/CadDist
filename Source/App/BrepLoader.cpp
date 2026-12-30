#include "App/BrepLoader.h"

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace {

constexpr std::string_view whitespace = " \t\r";

template <typename T>
bool parseScalar(std::string_view text, T& value) {
    auto first = text.find_first_not_of(whitespace);
    if (first == std::string_view::npos) {
        return false;
    }

    auto begin = text.data() + first;
    auto end = text.data() + text.find_last_not_of(whitespace) + 1;
    auto result = std::from_chars(begin, end, value);
    if (result.ptr != end) {
        return false;
    }
    if constexpr (std::is_same_v<T, float>) {
        // Display vectors may contain a finite double that rounds to zero in float.
        if (result.ec == std::errc::result_out_of_range) {
            double wide{};
            auto parsed = std::from_chars(begin, end, wide);
            if (parsed.ec == std::errc{} && parsed.ptr == end &&
                std::abs(wide) < std::numeric_limits<float>::denorm_min()) {
                value = static_cast<float>(wide);
                return value == 0;
            }
        }
    }
    return result.ec == std::errc{};
}

template <typename Vec>
Vec parseVector(std::string_view text) {
    // Strip trailing whitespace once, including the CR in Windows files.
    text = text.substr(0, text.find_last_not_of(whitespace) + 1);
    if (!text.starts_with('[') || !text.ends_with(']')) {
        throw std::runtime_error("Invalid IBrep vector: " + std::string(text));
    }
    auto fields = text.substr(1, text.size() - 2);
    auto readComponent = [&](auto& component) {
        auto comma = fields.find(',');
        if (comma == std::string_view::npos || !parseScalar(fields.substr(0, comma), component)) {
            throw std::runtime_error("Invalid IBrep vector: " + std::string(text));
        }
        fields.remove_prefix(comma + 1);
    };

    Vec v{};
    readComponent(v.x);
    if constexpr (std::is_same_v<Vec, double2>) {
        if (!parseScalar(fields, v.y) || !std::isfinite(v.x) || !std::isfinite(v.y)) {
            throw std::runtime_error("Invalid UV coordinates: " + std::string(text));
        }
    }
    else {
        readComponent(v.y);
        if (!parseScalar(fields, v.z)) {
            throw std::runtime_error("Invalid IBrep vector: " + std::string(text));
        }
    }
    return v;
}

class FaceReader {
public:
    explicit FaceReader(std::istream& input)
        : m_input(input) {}

    BRepFace read(bool geometryOnly) {
        BRepFace face{};
        expect("+ type:");
        face.tag = count("+ tag:");
        face.uDegree = count("+ uDegree:");
        face.vDegree = count("+ vDegree:");
        face.ctrlpts = vectors<double3>(count("+ ctrlpts: # Writing"));
        face.weights = scalars(count("+ weights: # Writing"));
        face.uknots = knots("+ uKnotCnt:", "+ uKnots:");
        face.vknots = knots("+ vKnotCnt:", "+ vKnots:");

        auto uvCount = count("+ uvCnt:");
        expect("+ uvs:");
        face.uvs = vectors<double2>(uvCount);
        auto pointCount = readBoxesAndPointCount(face.bvs);
        face.positions = vectors<float3>(pointCount);
        face.normals = vectors<float3>(count("+ normals: #"));
        if (!geometryOnly) {
            readBounds(face);
        }
        return face;
    }

private:
    std::istream& m_input;
    std::string m_line;

    std::string_view nextLine() {
        if (!std::getline(m_input, m_line)) {
            throw std::runtime_error("Unexpected end of IBrep face");
        }
        return m_line;
    }

    // The returned view is consumed before the next line is read.
    std::string_view expect(std::string_view prefix) {
        auto line = nextLine();
        if (!line.starts_with(prefix)) {
            throw std::runtime_error("Expected IBrep field " + std::string(prefix));
        }
        return line.substr(prefix.size());
    }

    static int parseCount(std::string_view text) {
        // Counts may be followed by units or exporter comments.
        int value = std::stoi(std::string(text));
        if (value < 0) {
            throw std::runtime_error("Negative IBrep count");
        }
        return value;
    }

    int count(std::string_view prefix) {
        return parseCount(expect(prefix));
    }

    std::vector<double> scalars(int n) {
        std::vector<double> values;
        values.reserve(n);
        for (int i = 0; i < n; ++i) {
            // The scalar extends to the end of the null-terminated input line.
            values.push_back(std::atof(expect("    + ").data()));
        }
        return values;
    }

    std::vector<double> knots(std::string_view countField, std::string_view dataField) {
        auto n = count(countField);
        expect(dataField);
        return scalars(n);
    }

    template <typename Vec>
    std::vector<Vec> vectors(int n) {
        std::vector<Vec> values;
        values.reserve(n);
        for (int i = 0; i < n; ++i) {
            values.push_back(parseVector<Vec>(expect("    + ")));
        }
        return values;
    }

    int readBoxesAndPointCount(std::vector<OrientedBox>& boxes) {
        // OBBs are optional and some exporters omit degenerate records. Stop at
        // the Points header even when the advertised count is larger.
        auto line = nextLine();
        if (line.starts_with("+ obbs: # Number of OBBs should match number of triangles (")) {
            while ((line = nextLine()).starts_with("    + obb")) {
                OrientedBox box;
                box.center = parseVector<float3>(expect("        + origin: "));
                box.axes[0] = parseVector<float3>(expect("        + xAxis: "));
                box.axes[1] = parseVector<float3>(expect("        + yAxis: "));
                box.axes[2] = parseVector<float3>(expect("        + zAxis: "));
                box.halfExtents = parseVector<float3>(expect("        + halfExtent: "));
                boxes.push_back(box);
            }
        }
        constexpr std::string_view points = "+ Points: #";
        if (!line.starts_with(points)) {
            throw std::runtime_error("Cannot find points or OBB section");
        }
        return parseCount(line.substr(points.size()));
    }

    void readBounds(BRepFace& face) {
        auto n = count("+ secondDerivativeBounds:");
        if (face.uvs.size() % 3 != 0 || face.uvs.size() != face.positions.size() ||
            static_cast<size_t>(n) != face.uvs.size() / 3) {
            throw std::runtime_error("secondDerivativeBounds count must match the triangle count");
        }
        face.secondDerivativeBounds.reserve(n);
        for (int i = 0; i < n; ++i) {
            auto bound = parseVector<double3>(expect("    + "));
            if (!std::isfinite(bound.x) || !std::isfinite(bound.y) || !std::isfinite(bound.z) || bound.x < 0 ||
                bound.y < 0 || bound.z < 0) {
                throw std::runtime_error("Invalid secondDerivativeBounds value");
            }
            face.secondDerivativeBounds.push_back(bound);
        }
    }
};

std::vector<BRepFace> loadBrepFaces(std::filesystem::path const& path, bool geometryOnly) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open file " + path.string());
    }

    FaceReader reader(input);
    std::vector<BRepFace> faces;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.starts_with("Face")) {
            continue;
        }
        auto face = reader.read(geometryOnly);
        // The GPU surface table is indexed by tag, independent of file order.
        size_t index = face.tag;
        if (index >= faces.size()) {
            faces.resize(index + 1);
        }
        faces[index] = std::move(face);
    }
    return faces;
}

} // namespace

std::vector<BRepFace> loadBrepModel(std::filesystem::path const& path) {
    if (path.extension() != ".ibrep2") {
        throw std::runtime_error("Application input must have the .ibrep2 extension: " + path.string());
    }
    return loadBrepFaces(path, false);
}

std::vector<BRepFace> loadBrepGeometry(std::filesystem::path const& path) {
    if (path.extension() != ".ibrep") {
        throw std::runtime_error("Converter input must have the .ibrep extension: " + path.string());
    }
    return loadBrepFaces(path, true);
}
