#include "App/BrepLoader.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

// IBrep face tags index the surface table used by all patch records.
static size_t getFaceSlotCount(std::filesystem::path const& path) {
    std::ifstream file{path, std::ios::binary | std::ios::ate};
    if (!file) {
        throw std::runtime_error("Cannot open file " + path.string());
    }

    size_t count = 0;
    std::string line;
    file.seekg(0);
    while (std::getline(file, line)) {
        if (line.starts_with("+ tag:")) {
            auto tag = std::stoul(line.substr(6));
            count = std::max(count, size_t(tag) + 1);
        }
    }
    return count;
}

template <typename Vec2>
    requires requires(Vec2 v) {
        { v.x };
        { v.y };
    }
static Vec2 parseVec2(std::string_view vec2) noexcept {
    Vec2 v{0, 0};

    auto firstCommaPos{vec2.find_first_of(",", 1)};
    if (firstCommaPos == std::string::npos) [[unlikely]] {
        return v;
    }

    bool success{true};
    std::from_chars_result ret;
    ret = std::from_chars(vec2.data(), vec2.data() + firstCommaPos, v.x);
    success = success && (ret.ec == std::errc());
    ret = std::from_chars(vec2.data() + firstCommaPos + 2, vec2.data() + vec2.size(), v.y);
    success = success && (ret.ec == std::errc());

    if (!success) [[unlikely]] {
        std::cerr << "Cannot parse vec2: " << vec2 << std::endl;
    }

    return v;
}

template <typename Vec3>
    requires requires(Vec3 v) {
        { v.x };
        { v.y };
        { v.z };
    }
static Vec3 parseVec3(std::string_view vec3) {
    Vec3 v{0, 0, 0};

    // Existing callers pass the bracket contents; CRLF input can leave a closing bracket.
    while (!vec3.empty() && (vec3.back() == ' ' || vec3.back() == '\t' || vec3.back() == '\r')) {
        vec3.remove_suffix(1);
    }
    if (!vec3.empty() && vec3.back() == ']') {
        vec3.remove_suffix(1);
    }
    auto firstCommaPos = vec3.find(',');
    auto lastCommaPos = vec3.rfind(',');
    if (firstCommaPos == std::string_view::npos || firstCommaPos == lastCommaPos ||
        vec3.find(',', firstCommaPos + 1) != lastCommaPos) {
        throw std::runtime_error("Cannot parse vec3: " + std::string(vec3));
    }

    auto parseScalar = [](std::string_view text, auto& value) {
        auto first = text.find_first_not_of(" \t\r");
        if (first == std::string_view::npos) {
            return false;
        }
        text = text.substr(first, text.find_last_not_of(" \t\r") - first + 1);
        auto ret = std::from_chars(text.data(), text.data() + text.size(), value);
        if constexpr (std::is_same_v<std::remove_reference_t<decltype(value)>, float>) {
            // Display vectors are stored as float, but IBRep writes double.
            // A finite component smaller than float's range may round to zero;
            // retain strict rejection of overflow and malformed input.
            if (ret.ec == std::errc::result_out_of_range && ret.ptr == text.data() + text.size()) {
                double wide{};
                auto parsed = std::from_chars(text.data(), text.data() + text.size(), wide);
                if (parsed.ec == std::errc() && parsed.ptr == text.data() + text.size() && std::isfinite(wide) &&
                    std::abs(wide) < std::numeric_limits<float>::denorm_min()) {
                    value = static_cast<float>(wide);
                    return value == 0;
                }
            }
        }
        return ret.ec == std::errc() && ret.ptr == text.data() + text.size();
    };
    if (!parseScalar(vec3.substr(0, firstCommaPos), v.x) ||
        !parseScalar(vec3.substr(firstCommaPos + 1, lastCommaPos - firstCommaPos - 1), v.y) ||
        !parseScalar(vec3.substr(lastCommaPos + 1), v.z)) {
        throw std::runtime_error("Cannot parse vec3: " + std::string(vec3));
    }
    return v;
}

static BRepFace parseFace(std::ifstream& fp, bool geometryOnly) {
    BRepFace face{};

    constexpr char typePrefix[] = "+ type:";
    constexpr char tagPrefix[] = "+ tag:";
    constexpr char uDegreePrefix[] = "+ uDegree:";
    constexpr char vDegreePrefix[] = "+ vDegree:";
    constexpr char ctrlptsPrefix[] = "+ ctrlpts: # Writing";
    constexpr char ctrlptsDataPrefix[] = "    + [";
    constexpr char weightsPrefix[] = "+ weights: # Writing";
    constexpr char weightsDataPrefix[] = "    + ";
    constexpr char uKnotCntPrefix[] = "+ uKnotCnt:";
    constexpr char uKnotsPrefix[] = "+ uKnots:";
    constexpr char uKnotsDataPrefix[] = "    + ";
    constexpr char vKnotCntPrefix[] = "+ vKnotCnt:";
    constexpr char vKnotsPrefix[] = "+ vKnots:";
    constexpr char vKnotsDataPrefix[] = "    + ";
    constexpr char uvCntPrefix[] = "+ uvCnt:";
    constexpr char uvsPrefix[] = "+ uvs:";
    constexpr char uvsDataPrefix[] = "    + [";
    constexpr char obbsPrefix[] = "+ obbs: # Number of OBBs should match number of triangles (";
    constexpr char obbOriginPrefix[] = "        + origin: [";
    constexpr char obbXAxisPrefix[] = "        + xAxis: [";
    constexpr char obbYAxisPrefix[] = "        + yAxis: [";
    constexpr char obbZAxisPrefix[] = "        + zAxis: [";
    constexpr char obbHalfExtentsPrefix[] = "        + halfExtent: [";
    constexpr char pointsPrefix[] = "+ Points: #";
    constexpr char pointsDataPrefix[] = "    + [";
    constexpr char normalsPrefix[] = "+ normals: #";
    constexpr char normalsDataPrefix[] = "    + [";
    constexpr char secondDerivativeBoundsPrefix[] = "+ secondDerivativeBounds:";
    constexpr char secondDerivativeBoundsDataPrefix[] = "    + [";

    std::string line;
    // type
    if (std::getline(fp, line) && line.starts_with(typePrefix)) {
        // do nothing;
    }
    else {
        throw std::runtime_error("Cannot find type of the face");
    }

    // tag
    if (std::getline(fp, line) && line.starts_with(tagPrefix)) {
        face.tag = std::atoi(line.data() + sizeof(tagPrefix));
    }
    else {
        throw std::runtime_error("Cannot find tag of the face");
    }

    // uDegree
    if (std::getline(fp, line) && line.starts_with(uDegreePrefix)) {
        face.uDegree = std::atoi(line.data() + sizeof(uDegreePrefix));
    }
    else {
        throw std::runtime_error("Cannot find uDegree of the face");
    }

    // vDegree
    if (std::getline(fp, line) && line.starts_with(vDegreePrefix)) {
        face.vDegree = std::atoi(line.data() + sizeof(vDegreePrefix));
    }
    else {
        throw std::runtime_error("Cannot find vDegree of the face");
    }

    // ctrlpts
    if (std::getline(fp, line) && line.starts_with(ctrlptsPrefix)) {
        constexpr size_t start = sizeof(ctrlptsPrefix);
        size_t end = line.find(" ", sizeof(ctrlptsPrefix));
        int ptCnt = std::stoi(line.substr(start, end));
        face.ctrlpts.reserve(ptCnt);
        for (int i = 0; i < ptCnt; ++i) {
            if (std::getline(fp, line)) {
                constexpr size_t prefixLen = sizeof(ctrlptsDataPrefix);
                std::string_view sv{line.data() + prefixLen - 1, line.size() - prefixLen};
                face.ctrlpts.push_back(parseVec3<double3>(sv));
            }
        }
    }
    else {
        throw std::runtime_error("Cannot find ctrlpts of the face");
    }

    // weights
    if (std::getline(fp, line) && line.starts_with(weightsPrefix)) {
        constexpr size_t start = sizeof(ctrlptsPrefix);
        size_t end = line.find(" ", sizeof(ctrlptsPrefix));
        int weightCnt = std::stoi(line.substr(start, end));
        face.weights.reserve(weightCnt);
        for (int i = 0; i < weightCnt; ++i) {
            if (std::getline(fp, line)) {
                constexpr size_t prefixLen = sizeof(weightsDataPrefix);
                face.weights.push_back(std::atof(line.data() + prefixLen - 1));
            }
        }
    }
    else {
        throw std::runtime_error("Cannot find weights of the face");
    }

    // uKnotCnt & uKnots
    if (std::getline(fp, line) && line.starts_with(uKnotCntPrefix)) {
        constexpr size_t start = sizeof(uKnotCntPrefix);
        size_t end = line.find(" ", sizeof(uKnotCntPrefix));
        int uKnotCnt = std::stoi(line.substr(start, end));
        face.uknots.reserve(uKnotCnt);

        if (std::getline(fp, line) && line.starts_with(uKnotsPrefix)) {
            for (int i = 0; i < uKnotCnt; ++i) {
                if (std::getline(fp, line)) {
                    constexpr size_t prefixLen = sizeof(uKnotsDataPrefix);
                    face.uknots.push_back(std::atof(line.data() + prefixLen - 1));
                }
            }
        }
        else {
            throw std::runtime_error("Cannot find uKnots of the face");
        }
    }
    else {
        throw std::runtime_error("Cannot find uKnotCnt of the face");
    }

    // vKnotCnt & vKnots
    if (std::getline(fp, line) && line.starts_with(vKnotCntPrefix)) {
        constexpr size_t start = sizeof(vKnotCntPrefix);
        size_t end = line.find(" ", sizeof(vKnotCntPrefix));
        int vKnotCnt = std::stoi(line.substr(start, end));
        face.vknots.reserve(vKnotCnt);

        if (std::getline(fp, line) && line.starts_with(vKnotsPrefix)) {
            for (int i = 0; i < vKnotCnt; ++i) {
                if (std::getline(fp, line)) {
                    constexpr size_t prefixLen = sizeof(vKnotsDataPrefix);
                    face.vknots.push_back(std::atof(line.data() + prefixLen - 1));
                }
            }
        }
        else {
            throw std::runtime_error("Cannot find vKnots of the face");
        }
    }
    else {
        throw std::runtime_error("Cannot find vKnotCnt of the face");
    }

    // uvCnt & uvs
    if (std::getline(fp, line) && line.starts_with(uvCntPrefix)) {
        constexpr size_t start = sizeof(uvCntPrefix);
        size_t end = line.find(" ", sizeof(uvCntPrefix));
        int uvCnt = std::stoi(line.substr(start, end));
        face.uvs.reserve(uvCnt);

        if (std::getline(fp, line) && line.starts_with(uvsPrefix)) {
            for (int i = 0; i < uvCnt; ++i) {
                if (std::getline(fp, line)) {
                    constexpr size_t prefixLen = sizeof(uvsDataPrefix);
                    std::string_view sv{line.data() + prefixLen - 1, line.size() - prefixLen};
                    face.uvs.push_back(parseVec2<double2>(sv));
                }
            }
        }
        else {
            throw std::runtime_error("Cannot find uvs of the face");
        }
    }
    else {
        throw std::runtime_error("Cannot find uvCnt of the face");
    }

    // Some exporters omit degenerate patches while retaining the advertised OBB count.
    // Read actual records up to the Points section instead of consuming triangle data.
    auto sectionStart = fp.tellg();
    if (!std::getline(fp, line)) {
        throw std::runtime_error("Cannot find points or OBB section");
    }
    if (line.starts_with(pointsPrefix)) {
        fp.seekg(sectionStart);
    }
    else if (!line.starts_with(obbsPrefix)) {
        throw std::runtime_error("Cannot find points or OBB section");
    }
    else {
        for (;;) {
            auto position = fp.tellg();
            if (!std::getline(fp, line)) {
                throw std::runtime_error("Unexpected end of OBB section");
            }
            if (line.starts_with(pointsPrefix)) {
                fp.seekg(position);
                break;
            }
            if (!line.starts_with("    + obb")) {
                throw std::runtime_error("Invalid OBB record");
            }
            auto readVector = [&](char const* prefix) {
                if (!std::getline(fp, line) || !line.starts_with(prefix)) {
                    throw std::runtime_error("Missing OBB field: " + std::string(prefix));
                }
                auto start = std::char_traits<char>::length(prefix);
                return parseVec3<float3>(std::string_view(line).substr(start, line.size() - start - 1));
            };
            OrientedBox box;
            box.center = readVector(obbOriginPrefix);
            box.axes[0] = readVector(obbXAxisPrefix);
            box.axes[1] = readVector(obbYAxisPrefix);
            box.axes[2] = readVector(obbZAxisPrefix);
            box.halfExtents = readVector(obbHalfExtentsPrefix);
            face.bvs.push_back(box);
        }
    }

    // points
    if (std::getline(fp, line) && line.starts_with(pointsPrefix)) {
        constexpr size_t start = sizeof(pointsPrefix);
        size_t end = line.find(" ", sizeof(pointsPrefix));
        int ptCnt = std::stoi(line.substr(start, end));
        face.positions.reserve(ptCnt);
        for (int i = 0; i < ptCnt; ++i) {
            if (std::getline(fp, line)) {
                constexpr size_t prefixLen = sizeof(pointsDataPrefix);
                std::string_view sv{line.data() + prefixLen - 1, line.size() - prefixLen};
                face.positions.push_back(parseVec3<float3>(sv));
            }
        }
    }
    else {
        throw std::runtime_error("Cannot find points of the face");
    }

    // normals
    if (std::getline(fp, line) && line.starts_with(normalsPrefix)) {
        constexpr size_t start = sizeof(pointsPrefix);
        size_t end = line.find(" ", sizeof(pointsPrefix));
        int normalCnt = std::stoi(line.substr(start, end));
        face.normals.reserve(normalCnt);
        for (int i = 0; i < normalCnt; ++i) {
            if (std::getline(fp, line)) {
                constexpr size_t prefixLen = sizeof(normalsDataPrefix);
                std::string_view sv{line.data() + prefixLen - 1, line.size() - prefixLen};
                face.normals.push_back(parseVec3<float3>(sv));
            }
        }
    }
    else {
        throw std::runtime_error("Cannot find normals of the face");
    }

    // Only the offline converter imports geometry from files without derivative bounds.
    if (geometryOnly) {
        return face;
    }

    // secondDerivativeBounds
    if (std::getline(fp, line) && line.starts_with(secondDerivativeBoundsPrefix)) {
        constexpr size_t start = sizeof(secondDerivativeBoundsPrefix);
        int boundCnt = std::stoi(line.substr(start));
        if (boundCnt < 0 || face.uvs.size() % 3 != 0 || face.uvs.size() != face.positions.size() ||
            static_cast<size_t>(boundCnt) != face.uvs.size() / 3) {
            throw std::runtime_error("secondDerivativeBounds count must match the triangle count");
        }
        face.secondDerivativeBounds.reserve(boundCnt);
        for (int i = 0; i < boundCnt; ++i) {
            if (std::getline(fp, line) && line.starts_with(secondDerivativeBoundsDataPrefix)) {
                constexpr size_t prefixLen = sizeof(secondDerivativeBoundsDataPrefix);
                auto end = line.find_last_not_of(" \t\r");
                if (end == std::string::npos || line[end] != ']') {
                    throw std::runtime_error("Invalid secondDerivativeBounds record");
                }
                std::string_view sv{line.data() + prefixLen - 1, end - prefixLen + 1};
                auto bound = parseVec3<double3>(sv);
                if (!std::isfinite(bound.x) || !std::isfinite(bound.y) || !std::isfinite(bound.z) || bound.x < 0 ||
                    bound.y < 0 || bound.z < 0) {
                    throw std::runtime_error("Invalid secondDerivativeBounds value");
                }
                face.secondDerivativeBounds.push_back(bound);
            }
            else {
                throw std::runtime_error("Cannot find secondDerivativeBounds record");
            }
        }
    }
    else {
        throw std::runtime_error("Cannot find secondDerivativeBounds of the face");
    }

    return face;
}

// Keep physical byte positions: the parser rewinds after optional sections,
// and Windows text-mode offsets are unreliable for LF-only input.
static void readBrepFaces(std::filesystem::path const& path, std::vector<BRepFace>& faces, bool geometryOnly) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open file " + path.string());
    }
    std::string line;
    while (std::getline(input, line)) {
        if (!line.starts_with("Face")) {
            continue;
        }
        auto face = parseFace(input, geometryOnly);
        // File order can differ from tag order. Preserve the tag-based table
        // expected by triangleToSurface instead of appending parsed faces.
        auto index = face.tag;
        faces.at(index) = std::move(face);
    }
}

static std::vector<BRepFace> loadBrepFaces(std::filesystem::path const& path, bool geometryOnly) {
    std::vector<BRepFace> faces;
    // Tags are table indices, so reserve through the largest tag, including holes.
    size_t faceCount = getFaceSlotCount(path);
    if (faceCount == 0) {
        return faces;
    }

    faces.resize(faceCount);

    readBrepFaces(path, faces, geometryOnly);

    return faces;
}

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
