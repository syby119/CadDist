#include "App/BrepLoader.h"
#include "SecondDerivativeBounds.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

static void require(bool condition, char const* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static void near(double value, double expected) {
    require(std::isfinite(value) && std::abs(value - expected) < 1e-10, "Derivative bound value mismatch");
}

template <typename Function>
static void rejects(Function function) {
    bool rejected = false;
    try {
        function();
    }
    catch (std::runtime_error const&) {
        rejected = true;
    }
    require(rejected, "Invalid derivative bound input was accepted");
}

static BRepFace polynomialFace() {
    // S=(t^2,t*s,s^2), t=(u-2)/2, s=(v+1)/3. Bounds must use u,v, not t,s.
    BRepFace face{};
    face.uDegree = face.vDegree = 2;
    face.uknots = {2, 2, 2, 4, 4, 4};
    face.vknots = {-1, -1, -1, 2, 2, 2};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            face.ctrlpts.push_back({i == 2 ? 1.0 : 0.0, 0.25 * i * j, j == 2 ? 1.0 : 0.0});
            face.weights.push_back(1);
        }
    }
    face.uvs = {{2, -1}, {4, -1}, {2, 2}, {4, 2}, {2, 2}, {4, -1}};
    face.positions.resize(face.uvs.size());
    face.normals.resize(face.uvs.size());
    return face;
}

static BRepFace rationalFace() {
    // x=4*t/(1+t), y=2*(v+1)/3. ||Suu||=2/(1+t)^3; the other second derivatives vanish.
    BRepFace face{};
    face.tag = 1;
    face.uDegree = face.vDegree = 1;
    face.uknots = {2, 2, 4, 4};
    face.vknots = {-1, -1, 2, 2};
    face.ctrlpts = {{0, 0, 0}, {0, 2, 0}, {2, 0, 0}, {2, 2, 0}};
    face.weights = {1, 1, 2, 2};
    face.uvs = {{2, -1}, {2.5, -1}, {2, 2}, {3.5, -1}, {4, -1}, {4, 2}};
    face.positions.resize(face.uvs.size());
    face.normals.resize(face.uvs.size());
    return face;
}

static void boundaryCellTests() {
    // The left patch is x=0. The C1-connected, very narrow right patch is
    // x=((u-1)/h)^2, with Suu=2/h^2. A triangle ending at u=1 does not traverse
    // that right patch, although GGM's general closed-domain query includes it.
    double h = 1e-6;
    BRepFace face{};
    face.uDegree = 2;
    face.vDegree = 1;
    face.uknots = {0, 0, 0, 1, 1 + h, 1 + h, 1 + h};
    face.vknots = {0, 0, 1, 1};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            face.ctrlpts.push_back({i == 3 ? 1.0 : 0.0, double(j), 0});
            face.weights.push_back(1);
        }
    }
    auto query = [&](double2 a, double2 b, double2 c) {
        face.uvs = {a, b, c};
        face.positions.resize(3);
        return computeSecondDerivativeBounds(face).front();
    };
    near(query({0, 0}, {1, 0}, {1, 1}).x, 0);
    face.weights[2] = face.weights[3] = 0.7;
    face.weights[4] = face.weights[5] = 0.9;
    near(query({0, 0}, {1, 0}, {1, 1}).x, 0);
    std::fill(face.weights.begin(), face.weights.end(), 1);
    auto crossing = query({0, 0}, {1 + h, 0}, {1, 1});
    require(crossing.x > 1e12, "A real intersection with the narrow cell was excluded");
    auto thin = query({1, 0}, {std::nextafter(1.0, 2.0), 0}, {1, 1});
    require(thin.x > 1e12, "A strictly positive-width triangle was treated as a boundary touch");
    require(query({0, 0}, {1, 0}, {1, 0}).x > 1e12, "A degenerate segment lost GGM's two-sided knot convention");
    require(query({1, 0}, {1, 0}, {1, 0}).x > 1e12, "A point domain lost GGM's two-sided knot convention");
    // Distinct double knots can merge in float. Retain the conservative path
    // if that turns the float representation into a potential discontinuity.
    face.uknots = {0, 0, 0, 1, 1 + 1e-9, 1 + 1e-9, 1 + 1e-9};
    require(query({0, 0}, {1, 0}, {1, 1}).x > 1e18, "Float-merged knot multiplicity was ignored");
    // Full knot multiplicity can encode a jump. Do not infer continuity from
    // sampled values or discard its boundary-only neighboring cell.
    face.uknots = {0, 0, 0, 1, 1, 1, 1 + h, 1 + h, 1 + h};
    face.ctrlpts.clear();
    face.weights.clear();
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 2; ++j) {
            face.ctrlpts.push_back({i == 5 ? 1.0 : 0.0, double(j), 0});
            face.weights.push_back(1);
        }
    }
    require(query({0, 0}, {1, 0}, {1, 1}).x > 1e12, "Potentially discontinuous knots were given a one-sided bound");
}

static void writeFace(std::ostream& out, BRepFace const& face) {
    out << "Face\n+ type: NURBS\n+ tag: " << face.tag << "\n+ uDegree: " << face.uDegree
        << "\n+ vDegree: " << face.vDegree << "\n+ ctrlpts: # Writing " << face.ctrlpts.size() << " points\n";
    for (auto p : face.ctrlpts) {
        out << "    + [" << p.x << ", " << p.y << ", " << p.z << "]\n";
    }
    out << "+ weights: # Writing " << face.weights.size() << " weights\n";
    for (auto w : face.weights) {
        out << "    + " << w << '\n';
    }
    out << "+ uKnotCnt: " << face.uknots.size() << "\n+ uKnots:\n";
    for (auto knot : face.uknots) {
        out << "    + " << knot << '\n';
    }
    out << "+ vKnotCnt: " << face.vknots.size() << "\n+ vKnots:\n";
    for (auto knot : face.vknots) {
        out << "    + " << knot << '\n';
    }
    out << "+ uvCnt: " << face.uvs.size() << "\n+ uvs:\n";
    for (auto uv : face.uvs) {
        out << "    + [" << uv.x << ", " << uv.y << "]\n";
    }
    // Both bounds and conversion must work without an OBB section.
    out << "+ Points: # " << face.positions.size() << " points\n";
    for (auto p : face.positions) {
        out << "    + [" << p.x << ", " << p.y << ", " << p.z << "]\n";
    }
    out << "+ normals: # " << face.normals.size() << " normals\n";
    for (auto n : face.normals) {
        out << "    + [" << n.x << ", " << n.y << ", " << n.z << "]\n";
    }
    out << '\n';
}

static std::string readFile(std::filesystem::path const& path) {
    std::ifstream input(path);
    require(bool(input), "Cannot read test fixture");
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

static std::string withoutBoundRecords(std::filesystem::path const& path) {
    std::ifstream input(path, std::ios::binary);
    require(bool(input), "Cannot read binary preservation fixture");
    std::ostringstream output;
    std::string line;
    while (std::getline(input, line)) {
        output << line;
        if (!input.eof()) {
            output << '\n';
        }
        if (line.starts_with("+ secondDerivativeBounds:")) {
            auto count = std::stoull(line.substr(std::string("+ secondDerivativeBounds:").size()));
            for (size_t i = 0; i < count; ++i) {
                require(bool(std::getline(input, line)), "Truncated preservation fixture");
            }
        }
    }
    return output.str();
}

static void invalidFile(std::string const& contents) {
    {
        std::ofstream file("invalid.ibrep2");
        file << contents;
    }
    rejects([] { loadBrepModel("invalid.ibrep2"); });
}

static void displayUnderflowTests() {
    std::ostringstream fixture;
    fixture << std::setprecision(17);
    writeFace(fixture, polynomialFace());
    auto text = fixture.str();
    auto pole = text.find("    + [", text.find("+ ctrlpts:"));
    text.replace(pole, text.find('\n', pole) - pole, "    + [5e-46, 0, 0]");
    for (auto const* section : {"+ Points:", "+ normals:"}) {
        auto first = text.find("    + [", text.find(section));
        text.replace(
            first, text.find('\n', first) - first, "    + [5.0045573915282866e-46, -1, -7.5526329779579909e-48]");
    }
    {
        std::ofstream file("display-underflow.ibrep");
        file << text;
    }
    auto geometry = loadBrepGeometry("display-underflow.ibrep");
    require(geometry[0].ctrlpts[0].x == 5e-46, "Double NURBS controls were narrowed to float");
    require(
        geometry[0].positions[0].x == 0 && geometry[0].normals[0].z == 0 && std::signbit(geometry[0].normals[0].z) &&
            geometry[0].normals[0].y == -1,
        "Display underflow did not preserve float conversion or the zero sign");
    extendIBrep("display-underflow.ibrep", "display-underflow.ibrep2");
    auto model = loadBrepModel("display-underflow.ibrep2");
    require(model[0].secondDerivativeBounds.size() == 2, "Underflow fixture lost derivative bounds");
    require(
        readFile("display-underflow.ibrep") == text &&
            readFile("display-underflow.ibrep2").find("5.0045573915282866e-46") != std::string::npos,
        "Conversion changed the original double display values");
    for (auto const* invalid : {"1e100", "5e-46x"}) {
        auto malformed = text;
        auto first = malformed.find("5.0045573915282866e-46");
        malformed.replace(first, std::string("5.0045573915282866e-46").size(), invalid);
        {
            std::ofstream file("display-overflow.ibrep");
            file << malformed;
        }
        rejects([] { loadBrepGeometry("display-overflow.ibrep"); });
    }
}

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Pass the repository data directory");
        displayUnderflowTests();
        boundaryCellTests();
        auto polynomial = polynomialFace();
        auto polynomialBounds = computeSecondDerivativeBounds(polynomial);
        require(polynomialBounds.size() == 2, "Missing polynomial triangle bounds");
        for (auto bound : polynomialBounds) {
            near(bound.x, 0.5);
            near(bound.y, 1.0 / 6.0);
            near(bound.z, 2.0 / 9.0);
        }
        auto rational = rationalFace();
        auto rationalBounds = computeSecondDerivativeBounds(rational);
        require(rationalBounds.size() == 2, "Missing rational triangle bounds");
        require(rationalBounds[0].x >= 2 - 1e-10, "Rational second derivative underestimated");
        require(rationalBounds[1].x < rationalBounds[0].x, "Bounds ignored the local UV triangle");
        for (int triangle = 0; triangle < 2; ++triangle) {
            auto a = rational.uvs[3 * triangle];
            auto b = rational.uvs[3 * triangle + 1];
            auto c = rational.uvs[3 * triangle + 2];
            for (int i = 0; i <= 16; ++i) {
                for (int j = 0; i + j <= 16; ++j) {
                    double u = a.x + (b.x - a.x) * i / 16 + (c.x - a.x) * j / 16;
                    double t = (u - 2) / 2;
                    require(
                        2 / std::pow(1 + t, 3) <= rationalBounds[triangle].x + 1e-10,
                        "Rational derivative exceeds its triangle bound");
                }
            }
            near(rationalBounds[triangle].y, 0);
            near(rationalBounds[triangle].z, 0);
        }
        {
            std::ofstream file("original.ibrep");
            file << std::setprecision(17);
            // File order differs from tag order, so the converter must associate sections by tag.
            writeFace(file, rational);
            writeFace(file, polynomial);
        }
        auto original = readFile("original.ibrep");
        rejects([] { loadBrepModel("original.ibrep"); });
        rejects([] { extendIBrep("original.ibrep", "invalid-output.ibrep"); });
        {
            std::ofstream missing("missing-bounds.ibrep2");
            missing << original;
        }
        rejects([] { loadBrepModel("missing-bounds.ibrep2"); });
        auto legacy = loadBrepGeometry("original.ibrep");
        require(
            legacy[0].secondDerivativeBounds.empty() && legacy[1].secondDerivativeBounds.empty(),
            "Geometry-only import unexpectedly read derivative bounds");
        extendIBrep("original.ibrep", "bounded.ibrep2");
        auto loaded = loadBrepModel("bounded.ibrep2");
        for (size_t face = 0; face < loaded.size(); ++face) {
            auto expected = face == 0 ? polynomialBounds : rationalBounds;
            require(loaded[face].secondDerivativeBounds.size() == 2, "Bounds file count mismatch");
            for (size_t triangle = 0; triangle < 2; ++triangle) {
                auto actual = loaded[face].secondDerivativeBounds[triangle];
                require(
                    actual.x == expected[triangle].x && actual.y == expected[triangle].y &&
                        actual.z == expected[triangle].z,
                    "Bounds lost precision or triangle correspondence");
            }
        }
        require(readFile("original.ibrep") == original, "Converter modified the original IBrep");
        rejects([] { extendIBrep("bounded.ibrep2", "invalid-output.ibrep2"); });
        rejects([] { loadBrepGeometry("bounded.ibrep2"); });
        extendIBrep("original.ibrep", "regenerated.ibrep2");
        auto bounded = readFile("bounded.ibrep2");
        // An unreadable UV must never turn into a different patch at (0, 0).
        auto uv = bounded.find('[', bounded.find("+ uvs:"));
        auto uvEnd = bounded.find('\n', uv);
        for (auto record : {"[1]", "[1,]", "[nan, 0]", "[1, 2.0oops]", "[1, 2, 3]", "[1, 2"}) {
            auto invalid = bounded;
            invalid.replace(uv, uvEnd - uv, record);
            invalidFile(invalid);
        }
        auto compact = bounded;
        compact.replace(uv, uvEnd - uv, "[2,-1]");
        {
            std::ofstream file("compact.ibrep2");
            file << compact;
        }
        auto firstUV = loadBrepModel("compact.ibrep2").front().uvs.front();
        near(firstUV.x, 2);
        near(firstUV.y, -1);
        require(readFile("regenerated.ibrep2") == bounded, "Repeated conversion changed the output");
        recomputeIBrepBounds("bounded.ibrep2", "recomputed.ibrep2");
        require(
            readFile("recomputed.ibrep2") == bounded,
            "Bounds-only recomputation changed unchanged geometry or records");
        rejects([] { recomputeIBrepBounds("bounded.ibrep2", "bounded.ibrep2"); });
        // Force both byte formats, even on Windows where text output normally emits CRLF.
        std::string crlf;
        for (char ch : bounded) {
            if (ch == '\n') {
                crlf += '\r';
            }
            crlf += ch;
        }
        for (auto const& fixture :
             {std::pair{"line-endings-lf.ibrep2", bounded}, std::pair{"line-endings-crlf.ibrep2", crlf}}) {
            {
                std::ofstream file(fixture.first, std::ios::binary);
                file << fixture.second;
            }
            auto parsed = loadBrepModel(fixture.first);
            require(parsed.size() == loaded.size(), "Line endings changed the face count");
            for (size_t face = 0; face < parsed.size(); ++face) {
                require(
                    parsed[face].positions.size() == loaded[face].positions.size(),
                    "Line endings broke Points parsing");
                require(
                    parsed[face].secondDerivativeBounds.size() == loaded[face].secondDerivativeBounds.size(),
                    "Line endings broke derivative bound parsing");
                for (size_t triangle = 0; triangle < parsed[face].secondDerivativeBounds.size(); ++triangle) {
                    auto actual = parsed[face].secondDerivativeBounds[triangle];
                    auto expected = loaded[face].secondDerivativeBounds[triangle];
                    near(actual.x, expected.x);
                    near(actual.y, expected.y);
                    near(actual.z, expected.z);
                }
            }
        }
        rejects([] { extendIBrep("original.ibrep", "original.ibrep"); });
        auto header = bounded.find("+ secondDerivativeBounds:");
        auto record = bounded.find("    + [", header);
        // A missing section must fail for either face, including the last face at EOF.
        auto sectionEnd = bounded.find('\n', bounded.find('\n', record) + 1) + 1;
        auto missingFirst = bounded;
        missingFirst.erase(header, sectionEnd - header);
        invalidFile(missingFirst);
        auto lastHeader = bounded.rfind("+ secondDerivativeBounds:");
        invalidFile(bounded.substr(0, lastHeader));
        auto misnamed = bounded;
        misnamed.replace(header, std::string("+ secondDerivativeBounds:").size(), "+ unexpectedField:");
        invalidFile(misnamed);
        for (auto value : {"[-1, 0, 0]", "[nan, 0, 0]", "[1e999, 0, 0]", "[1, 2]", "[1, 2, 3] extra"}) {
            auto invalid = bounded;
            invalid.replace(record, invalid.find('\n', record) - record, "    + " + std::string(value));
            invalidFile(invalid);
        }
        auto invalid = bounded;
        invalid.replace(header, invalid.find('\n', header) - header, "+ secondDerivativeBounds: 3");
        invalidFile(invalid);
        invalidFile(bounded.substr(0, record));

        // Only the offline converter clamps endpoints, and saves the correction in its output.
        polynomial.uvs[0].x = 2 - 4.95e-7;
        {
            std::ofstream file("rounded.ibrep");
            file << std::setprecision(17);
            writeFace(file, polynomial);
        }
        near(loadBrepGeometry("rounded.ibrep")[0].uvs[0].x, polynomial.uvs[0].x);
        extendIBrep("rounded.ibrep", "rounded-output.ibrep2");
        near(loadBrepModel("rounded-output.ibrep2")[0].uvs[0].x, 2);
        polynomial.uvs[0].x = 2 - 6e-7;
        auto clamped = computeSecondDerivativeBounds(polynomial);
        near(polynomial.uvs[0].x, 2);
        near(clamped[0].x, 0.5);
        near(clamped[0].y, 1.0 / 6);
        near(clamped[0].z, 2.0 / 9);
        rational.uvs[0].x = rational.uvs[2].x = 1;
        auto rationalClamped = computeSecondDerivativeBounds(rational);
        near(rational.uvs[0].x, 2);
        near(rational.uvs[2].x, 2);
        require(rationalClamped[0].x >= 2 - 1e-9, "Clamped rational derivative underestimated");
        rational.weights[0] = 0;
        rejects([&] { computeSecondDerivativeBounds(rational); });

        for (auto name : {"spin1.ibrep", "spin2.ibrep"}) {
            auto input = std::filesystem::path(argv[1]) / name;
            auto source = readFile(input);
            auto output = std::filesystem::path(name);
            output.replace_extension(".ibrep2");
            extendIBrep(input, output);
            size_t count = 0;
            for (auto const& face : loadBrepModel(output)) {
                require(face.secondDerivativeBounds.size() == face.uvs.size() / 3, "Sample bounds count mismatch");
                count += face.secondDerivativeBounds.size();
            }
            require(count == 918, "Unexpected sample triangle count");
            require(readFile(input) == source, "Converter modified a bundled sample");
            auto existing = input;
            existing.replace_extension(".ibrep2");
            auto boundsOnlyOutput = std::filesystem::path("bounds-only-" + std::string(name));
            boundsOnlyOutput.replace_extension(".ibrep2");
            recomputeIBrepBounds(existing, boundsOnlyOutput);
            require(
                withoutBoundRecords(existing) == withoutBoundRecords(boundsOnlyOutput),
                "Bounds-only recomputation changed OBBs, UVs or other geometry bytes");
        }
        std::cout << "Offline conversion and bounds loading checks passed\n";
    }
    catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
