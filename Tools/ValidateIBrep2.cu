#include "App/BrepLoader.h"
#include "Type.h"
#include "Gpu/Buffer/Buffer.h"
#include "Gpu/Utility.h"

#include <GGM/Common/DeviceGeometry.h>
#include <GGM/Surface/RationalBezierSurface.h>
#include <GGM/Algorithm/Subdivide/BsplineBezierExtraction.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <vector>

constexpr int gridDivisions = 8;
constexpr int randomSamples = 32;
constexpr int gridSamples = (gridDivisions + 1) * (gridDivisions + 2) / 2;
constexpr int samplesPerTriangle = gridSamples + 1 + randomSamples;
constexpr double absoluteTolerance = 1e-8;
constexpr double relativeTolerance = 1e-8;

using ValidationSurface = ggm::TRationalBsplineSurface<Double4, double3>;
using BezierPatch = ggm::TRationalBezierSurface<Double4, double3>;

struct SampleMaximum {
    double3 norms{};
    int3 indices{};
    uint32_t nonfinite{};
    double3 powerNorms{};
    uint32_t powerNonfinite{};
};

__host__ __device__ static uint32_t randomBits(uint32_t& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

__host__ __device__ static double2
sampleUV(double2 a, double2 b, double2 c, size_t triangle, uint32_t face, int sample) {
    double r = 0, s = 0;
    if (sample < gridSamples) {
        int index = 0;
        for (int i = 0; i <= gridDivisions; ++i) {
            for (int j = 0; j <= gridDivisions - i; ++j) {
                if (index++ == sample) {
                    r = double(i) / gridDivisions;
                    s = double(j) / gridDivisions;
                }
            }
        }
    }
    else if (sample == gridSamples) {
        r = s = 1.0 / 3;
    }
    else {
        uint32_t state = (0x9e3779b9u ^ uint32_t(triangle + 1) * 747796405u ^ (face + 1) * 2891336453u) | 1u;
        for (int i = gridSamples; i < sample; ++i) {
            r = double(randomBits(state)) / 4294967296.0;
            s = double(randomBits(state)) / 4294967296.0;
        }
        if (r + s > 1) {
            r = 1 - r;
            s = 1 - s;
        }
    }
    return {a.x + r * (b.x - a.x) + s * (c.x - a.x), a.y + r * (b.y - a.y) + s * (c.y - a.y)};
}

__global__ static void sampleDerivatives(
    ValidationSurface const* surface,
    double2 const* uvs,
    size_t count,
    uint32_t face,
    BezierPatch const* const* patches,
    SampleMaximum* output) {
    size_t triangle = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (triangle >= count) {
        return;
    }
    SampleMaximum maximum;
    double* maxima = &maximum.norms.x;
    double* powerMaxima = &maximum.powerNorms.x;
    int* indices = &maximum.indices.x;
    uint32_t const uCount = surface->getUControlPointCount();
    uint32_t const vCount = surface->getVControlPointCount();
    uint32_t const p = surface->getUDegree();
    uint32_t const q = surface->getVDegree();
    auto const* uKnots = surface->getUKnots();
    auto const* vKnots = surface->getVKnots();
    for (int sample = 0; sample < samplesPerTriangle; ++sample) {
        auto uv = sampleUV(uvs[3 * triangle], uvs[3 * triangle + 1], uvs[3 * triangle + 2], triangle, face, sample);
        double3 derivatives[3];
        surface->getSecondDerivatives(uv.x, uv.y, derivatives);
        for (int derivative = 0; derivative < 3; ++derivative) {
            auto d = derivatives[derivative];
            double norm = hypot(hypot(d.x, d.y), d.z);
            if (!isfinite(norm)) {
                ++maximum.powerNonfinite;
            }
            else {
                powerMaxima[derivative] = fmax(powerMaxima[derivative], norm);
            }
        }
        uint32_t i = ggm::findKnotSpanIndex(uCount, p, uKnots, uv.x);
        uint32_t j = ggm::findKnotSpanIndex(vCount, q, vKnots, uv.y);
        double uscale = 1 / (uKnots[i + 1] - uKnots[i]);
        double vscale = 1 / (vKnots[j + 1] - vKnots[j]);
        size_t patchIndex = size_t(i - p) * (vCount - q) + (j - q);
        patches[patchIndex]->getSecondDerivatives(
            (uv.x - uKnots[i]) * uscale, (uv.y - vKnots[j]) * vscale, derivatives);
        derivatives[0] = ggm::mul(uscale * uscale, derivatives[0]);
        derivatives[1] = ggm::mul(uscale * vscale, derivatives[1]);
        derivatives[2] = ggm::mul(vscale * vscale, derivatives[2]);
        for (int derivative = 0; derivative < 3; ++derivative) {
            auto d = derivatives[derivative];
            double norm = hypot(hypot(d.x, d.y), d.z);
            if (!isfinite(norm)) {
                ++maximum.nonfinite;
            }
            else if (norm > maxima[derivative]) {
                maxima[derivative] = norm;
                indices[derivative] = sample;
            }
        }
    }
    output[triangle] = maximum;
}

struct WorstSample {
    uint32_t face{};
    size_t triangle{};
    int derivative{};
    double2 uv{};
    double actual{}, bound{}, excess{}, tolerance{};
};

// Independent reference for ill-conditioned narrow spans: form homogeneous derivative
// control nets BEFORE evaluation, then use long-double de Casteljau and the quotient rule.
// This avoids subtracting nearly equal, already-rounded evaluated points.
using ReferencePoint = std::array<long double, 4>;
using ReferenceNet = std::vector<ReferencePoint>;

static ReferencePoint evaluateNet(ReferenceNet const& net, int p, int q, long double u, long double v) {
    std::vector<ReferencePoint> rows(p + 1), work(q + 1);
    for (int i = 0; i <= p; ++i) {
        for (int j = 0; j <= q; ++j) {
            work[j] = net[i * (q + 1) + j];
        }
        for (int level = q; level > 0; --level) {
            for (int j = 0; j < level; ++j) {
                for (int k = 0; k < 4; ++k) {
                    work[j][k] += v * (work[j + 1][k] - work[j][k]);
                }
            }
        }
        rows[i] = work[0];
    }
    for (int level = p; level > 0; --level) {
        for (int i = 0; i < level; ++i) {
            for (int k = 0; k < 4; ++k) {
                rows[i][k] += u * (rows[i + 1][k] - rows[i][k]);
            }
        }
    }
    return rows[0];
}

static ReferenceNet derivativeNet(ReferenceNet const& net, int p, int q, bool alongU, long double width) {
    int degree = alongU ? p : q;
    int dp = alongU ? std::max(0, p - 1) : p;
    int dq = alongU ? q : std::max(0, q - 1);
    ReferenceNet result(size_t(dp + 1) * (dq + 1));
    if (degree == 0) {
        return result;
    }
    for (int i = 0; i <= dp; ++i) {
        for (int j = 0; j <= dq; ++j) {
            auto const& a = net[i * (q + 1) + j];
            auto const& b = net[(i + (alongU ? 1 : 0)) * (q + 1) + j + (alongU ? 0 : 1)];
            for (int k = 0; k < 4; ++k) {
                result[i * (dq + 1) + j][k] = degree * (b[k] - a[k]) / width;
            }
        }
    }
    return result;
}

struct ReferencePatch {
    int p{}, q{};
    long double u0{}, v0{}, du{}, dv{};
    std::array<ReferenceNet, 6> nets;
    ReferencePatch(Double4 const* points, int pu, int pv, double ua, double ub, double va, double vb)
        : p(pu)
        , q(pv)
        , u0(ua)
        , v0(va)
        , du(static_cast<long double>(ub) - ua)
        , dv(static_cast<long double>(vb) - va) {
        nets[0].resize(size_t(p + 1) * (q + 1));
        for (size_t i = 0; i < nets[0].size(); ++i) {
            auto point = points[i];
            nets[0][i] = {point.x, point.y, point.z, point.w};
        }
        nets[1] = derivativeNet(nets[0], p, q, true, du);
        nets[2] = derivativeNet(nets[0], p, q, false, dv);
        nets[3] = derivativeNet(nets[1], p - 1, q, true, du);
        nets[4] = derivativeNet(nets[1], p - 1, q, false, dv);
        nets[5] = derivativeNet(nets[2], p, q - 1, false, dv);
    }
    double3 evaluate(double2 uv) const {
        long double u = (static_cast<long double>(uv.x) - u0) / du;
        long double v = (static_cast<long double>(uv.y) - v0) / dv;
        auto h = evaluateNet(nets[0], p, q, u, v);
        auto hu = evaluateNet(nets[1], p - 1, q, u, v);
        auto hv = evaluateNet(nets[2], p, q - 1, u, v);
        auto huu = evaluateNet(nets[3], std::max(0, p - 2), q, u, v);
        auto huv = evaluateNet(nets[4], p - 1, q - 1, u, v);
        auto hvv = evaluateNet(nets[5], p, std::max(0, q - 2), u, v);
        long double sums[3]{};
        for (int k = 0; k < 3; ++k) {
            long double r = h[k] / h[3];
            long double ru = (hu[k] - hu[3] * r) / h[3];
            long double rv = (hv[k] - hv[3] * r) / h[3];
            long double a = (huu[k] - huu[3] * r - 2 * hu[3] * ru) / h[3];
            long double b = (huv[k] - huv[3] * r - hu[3] * rv - hv[3] * ru) / h[3];
            long double c = (hvv[k] - hvv[3] * r - 2 * hv[3] * rv) / h[3];
            sums[0] += a * a;
            sums[1] += b * b;
            sums[2] += c * c;
        }
        return {double(std::sqrt(sums[0])), double(std::sqrt(sums[1])), double(std::sqrt(sums[2]))};
    }
};

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: validateIBrep2 <model.ibrep2> <report.json>\n";
        return 1;
    }
    try {
        auto faces = loadBrepModel(argv[1]);
        if (faces.empty()) {
            throw std::runtime_error("Cannot validate an empty model");
        }
        uint64_t triangles = 0, violations = 0, nonfinite = 0, powerViolations = 0, powerNonfinite = 0;
        uint64_t bernsteinViolations = 0, bernsteinNonfinite = 0, referenceTriangles = 0;
        double3 maxSampled{}, maxBound{};
        WorstSample worst;
        for (size_t faceIndex = 0; faceIndex < faces.size(); ++faceIndex) {
            auto const& face = faces[faceIndex];
            size_t count = face.secondDerivativeBounds.size();
            if (count == 0) {
                continue;
            }
            auto [uCount, vCount] = face.getControlPointCounts();
            uint32_t p = face.uDegree, q = face.vDegree;
            ValidationSurface surface{
                face.ctrlpts.data(), face.weights.data(), face.uknots.data(), face.vknots.data(), uCount, vCount, p, q
            };
            auto deviceSurface = surface.toDevice();
            if (!deviceSurface) {
                throw std::runtime_error("Cannot upload GGM surface for face " + std::to_string(face.tag));
            }
            size_t patchSize = size_t(p + 1) * (q + 1);
            bool constantWeights = std::all_of(
                face.weights.begin(), face.weights.end(), [&](double w) { return w == face.weights.front(); });
            auto const* points = surface.getControlPoints();
            std::vector<Double4> normalized;
            if (constantWeights) {
                normalized.reserve(face.ctrlpts.size());
                for (auto point : face.ctrlpts) {
                    normalized.push_back({point.x, point.y, point.z, 1});
                }
                points = normalized.data();
            }

            // findKnotSpanIndex skips empty spans. Keep the same cell indices for the host recheck.
            size_t cellCount = size_t(uCount - p) * (vCount - q);
            std::vector<Double4> patches(cellCount * patchSize);
            std::vector<ggm::DeviceGeometry<BezierPatch>> owners(cellCount);
            std::vector<BezierPatch*> pointers(cellCount);
            std::vector<double> Eu(size_t(p + 1) * (p + 1)), Ev(size_t(q + 1) * (q + 1));
            for (uint32_t i = p; i < uCount; ++i) {
                if (face.uknots[i + 1] <= face.uknots[i]) {
                    continue;
                }
                for (uint32_t j = q; j < vCount; ++j) {
                    if (face.vknots[j + 1] <= face.vknots[j]) {
                        continue;
                    }
                    size_t index = size_t(i - p) * (vCount - q) + (j - q);
                    ggm::extractBezierPatch(
                        points,
                        vCount,
                        face.uknots.data(),
                        int(p),
                        int(i),
                        face.vknots.data(),
                        int(q),
                        int(j),
                        Eu.data(),
                        Ev.data(),
                        patches.data() + index * patchSize);
                    if (constantWeights) {
                        // A polynomial surface has W=1 exactly; extraction row-sum roundoff
                        // must not introduce artificial rational denominator derivatives.
                        for (size_t k = 0; k < patchSize; ++k) {
                            patches[index * patchSize + k].w = 1;
                        }
                    }
                    owners[index] = BezierPatch{patches.data() + index * patchSize, p, q}.toDevice();
                    if (!owners[index]) {
                        throw std::runtime_error("Cannot upload Bezier patch for face " + std::to_string(face.tag));
                    }
                    pointers[index] = owners[index].get();
                }
            }
            gpu::Buffer<BezierPatch*> devicePatches(cellCount);
            devicePatches.copyFromHost(pointers.data());
            gpu::Buffer<double2> uvs(face.uvs.size());
            uvs.copyFromHost(face.uvs.data());
            gpu::Buffer<SampleMaximum> deviceMaxima(count);
            sampleDerivatives<<<static_cast<unsigned>((count + 127) / 128), 128>>>(
                deviceSurface.get(), uvs.data(), count, face.tag, devicePatches.data(), deviceMaxima.data());
            CHECK_CUDA(cudaGetLastError());
            std::vector<SampleMaximum> maxima(count);
            deviceMaxima.copyToHost(maxima.data());
            std::unordered_map<size_t, ReferencePatch> referencePatches;
            for (size_t triangle = 0; triangle < count; ++triangle) {
                auto& maximum = maxima[triangle];
                bernsteinNonfinite += maximum.nonfinite;
                bool recheck = maximum.nonfinite != 0;
                for (int k = 0; k < 3; ++k) {
                    double bound = (&face.secondDerivativeBounds[triangle].x)[k];
                    if ((&maximum.norms.x)[k] > bound + absoluteTolerance + relativeTolerance * bound) {
                        ++bernsteinViolations;
                        recheck = true;
                    }
                    if ((&maximum.powerNorms.x)[k] > bound + absoluteTolerance + relativeTolerance * bound ||
                        maximum.powerNonfinite != 0) {
                        recheck = true;
                    }
                }
                if (recheck) {
                    ++referenceTriangles;
                    maximum.norms = {};
                    maximum.indices = {};
                    maximum.nonfinite = 0;
                    for (int sample = 0; sample < samplesPerTriangle; ++sample) {
                        auto uv = sampleUV(
                            face.uvs[3 * triangle],
                            face.uvs[3 * triangle + 1],
                            face.uvs[3 * triangle + 2],
                            triangle,
                            face.tag,
                            sample);
                        auto i = ggm::findKnotSpanIndex(uCount, p, face.uknots.data(), uv.x);
                        auto j = ggm::findKnotSpanIndex(vCount, q, face.vknots.data(), uv.y);
                        size_t index = size_t(i - p) * (vCount - q) + (j - q);
                        auto found = referencePatches.find(index);
                        if (found == referencePatches.end()) {
                            found = referencePatches
                                        .try_emplace(
                                            index,
                                            patches.data() + index * patchSize,
                                            int(p),
                                            int(q),
                                            face.uknots[i],
                                            face.uknots[i + 1],
                                            face.vknots[j],
                                            face.vknots[j + 1])
                                        .first;
                        }
                        auto norms = found->second.evaluate(uv);
                        for (int k = 0; k < 3; ++k) {
                            double norm = (&norms.x)[k];
                            if (!std::isfinite(norm)) {
                                ++maximum.nonfinite;
                            }
                            else if (norm > (&maximum.norms.x)[k]) {
                                (&maximum.norms.x)[k] = norm;
                                (&maximum.indices.x)[k] = sample;
                            }
                        }
                    }
                }
                nonfinite += maximum.nonfinite;
                powerNonfinite += maximum.powerNonfinite;
                double const* actual = &maximum.norms.x;
                double const* bound = &face.secondDerivativeBounds[triangle].x;
                int const* indices = &maximum.indices.x;
                for (int derivative = 0; derivative < 3; ++derivative) {
                    (&maxSampled.x)[derivative] = std::max((&maxSampled.x)[derivative], actual[derivative]);
                    (&maxBound.x)[derivative] = std::max((&maxBound.x)[derivative], bound[derivative]);
                    double tolerance = absoluteTolerance + relativeTolerance * bound[derivative];
                    double excess = actual[derivative] - bound[derivative];
                    if (excess > tolerance) {
                        ++violations;
                    }
                    if ((&maximum.powerNorms.x)[derivative] > bound[derivative] + tolerance) {
                        ++powerViolations;
                    }
                    if (excess > worst.excess) {
                        worst = {
                            face.tag,
                            triangle,
                            derivative,
                            sampleUV(
                                face.uvs[3 * triangle],
                                face.uvs[3 * triangle + 1],
                                face.uvs[3 * triangle + 2],
                                triangle,
                                face.tag,
                                indices[derivative]),
                            actual[derivative],
                            bound[derivative],
                            excess,
                            tolerance
                        };
                    }
                }
            }
            triangles += count;
            if ((faceIndex + 1) % 100 == 0 || faceIndex + 1 == faces.size()) {
                std::cerr << "Sampled faces " << faceIndex + 1 << '/' << faces.size() << ", triangles " << triangles
                          << '\n';
            }
        }
        bool passed = violations == 0 && nonfinite == 0 && triangles > 0;
        std::ofstream report(argv[2]);
        if (!report) {
            throw std::runtime_error("Cannot open report file");
        }
        char const* names[]{"uu", "uv", "vv"};
        report << std::setprecision(17) << "{\n  \"file\": " << std::quoted(argv[1])
               << ",\n  \"evaluator\": \"GGM knot-patch Bernstein derivatives with independent long-double "
                  "derivative-net recheck of flagged triangles\""
               << ",\n  \"diagnostic_evaluator\": \"GGM TRationalBsplineSurface::getSecondDerivatives (power basis)\""
               << ",\n  \"grid_divisions\": " << gridDivisions
               << ",\n  \"random_samples_per_triangle\": " << randomSamples
               << ",\n  \"samples_per_triangle\": " << samplesPerTriangle
               << ",\n  \"absolute_tolerance\": " << absoluteTolerance
               << ",\n  \"relative_tolerance\": " << relativeTolerance << ",\n  \"faces\": " << faces.size()
               << ",\n  \"triangles\": " << triangles << ",\n  \"sample_points\": " << triangles * samplesPerTriangle
               << ",\n  \"derivative_comparisons\": " << triangles * samplesPerTriangle * 3
               << ",\n  \"violating_triangle_derivatives\": " << violations
               << ",\n  \"nonfinite_sample_derivatives\": " << nonfinite
               << ",\n  \"power_basis_violating_triangle_derivatives\": " << powerViolations
               << ",\n  \"power_basis_nonfinite_sample_derivatives\": " << powerNonfinite
               << ",\n  \"bernstein_basis_violating_triangle_derivatives_before_recheck\": " << bernsteinViolations
               << ",\n  \"bernstein_basis_nonfinite_sample_derivatives_before_recheck\": " << bernsteinNonfinite
               << ",\n  \"high_precision_rechecked_triangles\": " << referenceTriangles
               << ",\n  \"high_precision_reference_sample_points\": " << referenceTriangles * samplesPerTriangle
               << ",\n  \"reference_mantissa_bits\": " << std::numeric_limits<long double>::digits
               << ",\n  \"max_absolute_excess\": " << worst.excess << ",\n  \"worst_sample\": {\"face\": " << worst.face
               << ", \"triangle\": " << worst.triangle << ", \"derivative\": \"" << names[worst.derivative]
               << "\", \"uv\": [" << worst.uv.x << ", " << worst.uv.y << "], \"actual_norm\": " << worst.actual
               << ", \"bound\": " << worst.bound << ", \"excess\": " << worst.excess
               << ", \"tolerance\": " << worst.tolerance << '}' << ",\n  \"max_sampled_norms\": [" << maxSampled.x
               << ", " << maxSampled.y << ", " << maxSampled.z << ']' << ",\n  \"max_bounds\": [" << maxBound.x << ", "
               << maxBound.y << ", " << maxBound.z << ']' << ",\n  \"passed\": " << (passed ? "true" : "false")
               << "\n}\n";
        report.close();
        if (!report) {
            throw std::runtime_error("Cannot finish report file");
        }
        std::cout << (passed ? "PASS " : "FAIL ") << argv[1] << ": " << triangles << " triangles, "
                  << triangles * samplesPerTriangle << " sampled points, " << violations
                  << " violating triangle derivatives, " << nonfinite << " nonfinite derivatives\n";
        return passed ? 0 : 2;
    }
    catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
