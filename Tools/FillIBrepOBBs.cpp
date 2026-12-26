// Offline sampling-based OBB reconstruction.
#include "App/BrepLoader.h"
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using Point = Eigen::Vector3d;
constexpr int fitDivisions = 32;   // 561 surface points per UV triangle.
constexpr int checkDivisions = 64; // 2145 independently evaluated grid points.
constexpr double relativePadding = 0.01;
constexpr double storagePadding = 16 * std::numeric_limits<float>::epsilon();

struct Workspace {
    std::vector<double> bu, bv, left, right;
    Workspace(unsigned pu, unsigned pv)
        : bu(pu + 1)
        , bv(pv + 1)
        , left(std::max(pu, pv) + 1)
        , right(std::max(pu, pv) + 1) {}
};

struct HostSurface {
    BRepFace const& face;
    unsigned nu, nv;
    std::vector<double4> controls;
    explicit HostSurface(BRepFace const& f)
        : face(f)
        , nu(unsigned(f.uknots.size()) - f.uDegree - 1)
        , nv(unsigned(f.vknots.size()) - f.vDegree - 1) {
        if (face.ctrlpts.size() != size_t(nu) * nv || face.weights.size() != face.ctrlpts.size()) {
            throw std::runtime_error("Invalid surface control counts");
        }
        controls.resize(face.ctrlpts.size());
        for (size_t i = 0; i < controls.size(); ++i) {
            auto p = face.ctrlpts[i];
            double w = face.weights[i];
            if (!(w > 0) || !std::isfinite(w)) {
                throw std::runtime_error("Invalid surface weight");
            }
            controls[i] = {p.x * w, p.y * w, p.z * w, w};
        }
    }
    static unsigned span(std::vector<double> const& knots, unsigned degree, unsigned count, double x) {
        if (x >= knots[count]) {
            return count - 1;
        }
        auto p = std::upper_bound(knots.begin() + degree, knots.begin() + count + 1, x);
        return unsigned(p - knots.begin() - 1);
    }
    static void basis(
        std::vector<double> const& knots,
        unsigned degree,
        unsigned s,
        double x,
        std::vector<double>& values,
        Workspace& work) {
        values[0] = 1;
        for (unsigned j = 1; j <= degree; ++j) {
            work.left[j] = x - knots[s + 1 - j];
            work.right[j] = knots[s + j] - x;
            double saved = 0;
            for (unsigned r = 0; r < j; ++r) {
                double denominator = work.right[r + 1] + work.left[j - r];
                double term = denominator > 0 ? values[r] / denominator : 0;
                values[r] = saved + work.right[r + 1] * term;
                saved = work.left[j - r] * term;
            }
            values[j] = saved;
        }
    }
    Point point(double u, double v, Workspace& work) const {
        // Preserve knot endpoints when barycentric interpolation rounds outwards.
        u = std::clamp(u, face.uknots[face.uDegree], face.uknots[nu]);
        v = std::clamp(v, face.vknots[face.vDegree], face.vknots[nv]);
        unsigned su = span(face.uknots, face.uDegree, nu, u);
        unsigned sv = span(face.vknots, face.vDegree, nv, v);
        basis(face.uknots, face.uDegree, su, u, work.bu, work);
        basis(face.vknots, face.vDegree, sv, v, work.bv, work);
        double4 sum{};
        for (unsigned i = 0; i <= face.uDegree; ++i) {
            for (unsigned j = 0; j <= face.vDegree; ++j) {
                auto c = controls[size_t(su - face.uDegree + i) * nv + sv - face.vDegree + j];
                double w = work.bu[i] * work.bv[j];
                sum.x += w * c.x;
                sum.y += w * c.y;
                sum.z += w * c.z;
                sum.w += w * c.w;
            }
        }
        Point p(sum.x / sum.w, sum.y / sum.w, sum.z / sum.w);
        if (!p.allFinite()) {
            throw std::runtime_error("Nonfinite sampled surface point");
        }
        return p;
    }
};

static Point fromFloat(float3 p) {
    return {p.x, p.y, p.z};
}
static float3 toFloat(Point const& p) {
    return {float(p.x()), float(p.y()), float(p.z())};
}

static Point sample(HostSurface const& surface, double2 const* uv, int i, int j, int divisions, Workspace& work) {
    double r = double(i) / divisions, s = double(j) / divisions;
    return surface.point(
        uv[0].x + r * (uv[1].x - uv[0].x) + s * (uv[2].x - uv[0].x),
        uv[0].y + r * (uv[1].y - uv[0].y) + s * (uv[2].y - uv[0].y),
        work);
}

static OrientedBox fitBox(std::vector<Point> const& points) {
    Point mean = Point::Zero();
    for (auto const& p : points) {
        mean += p;
    }
    mean /= points.size();
    Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
    for (auto const& p : points) {
        Point d = p - mean;
        covariance.noalias() += d * d.transpose();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solve(covariance);
    if (solve.info() != Eigen::Success) {
        throw std::runtime_error("PCA failed");
    }
    Eigen::Matrix3d axes;
    axes.col(0) = solve.eigenvectors().col(2).normalized();
    axes.col(1) = solve.eigenvectors().col(1).normalized();
    axes.col(2) = axes.col(0).cross(axes.col(1)).normalized();
    axes.col(1) = axes.col(2).cross(axes.col(0)).normalized();
    Point lo = Point::Constant(std::numeric_limits<double>::infinity()), hi = -lo;
    for (auto const& p : points) {
        Point local = axes.transpose() * (p - mean);
        lo = lo.cwiseMin(local);
        hi = hi.cwiseMax(local);
    }
    OrientedBox result{};
    result.center = toFloat(mean + axes * ((lo + hi) * 0.5));
    for (int i = 0; i < 3; ++i) {
        result.axes[i] = toFloat(axes.col(i));
        axes.col(i) = fromFloat(result.axes[i]);
    }
    Eigen::Matrix3d inverse = axes.inverse();
    Point extent = Point::Zero();
    double scale = 1;
    for (auto const& p : points) {
        Point d = p - fromFloat(result.center);
        // Account for the actual stored float axes, including their tiny loss of orthogonality.
        extent = extent.cwiseMax((axes.transpose() * d).cwiseAbs()).cwiseMax((inverse * d).cwiseAbs());
        scale = std::max(scale, p.cwiseAbs().maxCoeff());
    }
    for (int i = 0; i < 3; ++i) {
        double target = extent[i] * (1 + relativePadding) + storagePadding * scale;
        float f = float(target);
        if (double(f) < target) {
            f = std::nextafter(f, std::numeric_limits<float>::infinity());
        }
        (&result.halfExtents.x)[i] = f;
    }
    return result;
}

struct CheckBox {
    Point center, extent;
    Eigen::Matrix3d projection, inverse;
    explicit CheckBox(OrientedBox const& b)
        : center(fromFloat(b.center))
        , extent(fromFloat(b.halfExtents)) {
        Eigen::Matrix3d axes;
        for (int i = 0; i < 3; ++i) {
            axes.col(i) = fromFloat(b.axes[i]);
        }
        projection = axes.transpose();
        inverse = axes.inverse();
    }
    double excess(Point const& p) const {
        Point d = p - center;
        return std::max(
            ((projection * d).cwiseAbs() - extent).maxCoeff(), ((inverse * d).cwiseAbs() - extent).maxCoeff());
    }
};

static void writeBoxes(std::ostream& out, BRepFace const& face, std::string const& newline) {
    out << "+ obbs: # Number of OBBs should match number of triangles (" << face.bvs.size() << ')' << newline;
    auto vector = [&](char const* field, float3 p) {
        out << "        + " << field << ": [" << p.x << ", " << p.y << ", " << p.z << ']' << newline;
    };
    for (auto const& b : face.bvs) {
        out << "    + obb" << newline;
        vector("origin", b.center);
        vector("xAxis", b.axes[0]);
        vector("yAxis", b.axes[1]);
        vector("zAxis", b.axes[2]);
        vector("halfExtent", b.halfExtents);
    }
}

static void
rewrite(std::filesystem::path const& input, std::filesystem::path const& output, std::vector<BRepFace> const& faces) {
    if (std::filesystem::absolute(input).lexically_normal() == std::filesystem::absolute(output).lexically_normal()) {
        throw std::runtime_error("Use a separate output path");
    }
    std::ifstream in(input, std::ios::binary);
    std::ofstream out(output, std::ios::binary);
    out << std::setprecision(std::numeric_limits<float>::max_digits10);
    std::string line;
    BRepFace const* face = nullptr;
    std::string newline = "\n";
    bool skipping = false;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            newline = "\r\n";
        }
        if (line.starts_with("+ tag:")) {
            face = &faces.at(std::stoul(line.substr(6)));
        }
        if (line.starts_with("+ obbs:")) {
            skipping = true;
            continue;
        }
        if (line.starts_with("+ Points:")) {
            if (!face) {
                throw std::runtime_error("Points precede face tag");
            }
            skipping = false;
            writeBoxes(out, *face, newline);
        }
        if (!skipping) {
            out << line << '\n';
        }
    }
    if (!in.eof() || !out) {
        throw std::runtime_error("IBrep2 rewrite failed");
    }
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            throw std::runtime_error("Usage: fillIBrepOBBs <input.ibrep2> <output.ibrep2>");
        }
        auto faces = loadBrepModel(argv[1]);
        if (faces.empty()) {
            throw std::runtime_error("Empty model");
        }
        size_t triangles = 0, violations = 0;
        double maximumExcess = -std::numeric_limits<double>::infinity();
        for (auto& face : faces) {
            if (face.uvs.size() % 3 || face.positions.size() != face.uvs.size()) {
                throw std::runtime_error("Invalid triangle counts");
            }
            HostSurface surface(face);
            size_t count = face.uvs.size() / 3;
            face.bvs.resize(count);
            std::exception_ptr failure;
            std::atomic<bool> failed{false};
#ifdef _OPENMP
#pragma omp parallel num_threads(8)
#endif
            {
                Workspace work(face.uDegree, face.vDegree);
                std::vector<Point> points;
                points.reserve((fitDivisions + 1) * (fitDivisions + 2) / 2 + 3);
                size_t localViolations = 0;
                double localExcess = -std::numeric_limits<double>::infinity();
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 8)
#endif
                for (std::ptrdiff_t t = 0; t < std::ptrdiff_t(count); ++t) {
                    if (failed.load(std::memory_order_relaxed)) {
                        continue;
                    }
                    try {
                        points.clear();
                        auto uv = face.uvs.data() + 3 * t;
                        for (int i = 0; i <= fitDivisions; ++i) {
                            for (int j = 0; i + j <= fitDivisions; ++j) {
                                points.push_back(sample(surface, uv, i, j, fitDivisions, work));
                            }
                        }
                        for (int i = 0; i < 3; ++i) {
                            points.push_back(fromFloat(face.positions[3 * t + i]));
                        }
                        auto box = fitBox(points);
                        CheckBox check(box);
                        double excess = -std::numeric_limits<double>::infinity();
                        for (int i = 0; i <= checkDivisions; ++i) {
                            for (int j = 0; i + j <= checkDivisions; ++j) {
                                excess =
                                    std::max(excess, check.excess(sample(surface, uv, i, j, checkDivisions, work)));
                            }
                        }
                        for (int i = 0; i < 3; ++i) {
                            excess = std::max(excess, check.excess(fromFloat(face.positions[3 * t + i])));
                        }
                        if (excess > 0) {
                            ++localViolations;
                        }
                        localExcess = std::max(localExcess, excess);
                        face.bvs[t] = box;
                    }
                    catch (...) {
#ifdef _OPENMP
#pragma omp critical
#endif
                        {
                            failure = std::current_exception();
                            failed.store(true, std::memory_order_relaxed);
                        }
                    }
                }
#ifdef _OPENMP
#pragma omp critical
#endif
                {
                    violations += localViolations;
                    maximumExcess = std::max(maximumExcess, localExcess);
                }
            }
            if (failure) {
                std::rethrow_exception(failure);
            }
            triangles += count;
            if ((face.tag + 1) % 100 == 0 || face.tag + 1 == faces.size()) {
                std::cerr << "Computed and checked OBBs for faces " << face.tag + 1 << '/' << faces.size()
                          << ", triangles=" << triangles << ", violations=" << violations << '\n';
            }
        }
        std::cout << std::setprecision(17) << "fit_samples_per_triangle=" << (fitDivisions + 1) * (fitDivisions + 2) / 2
                  << " check_samples_per_triangle=" << (checkDivisions + 1) * (checkDivisions + 2) / 2
                  << " relative_padding=" << relativePadding << " float_margin_multiplier=16"
                  << " faces=" << faces.size() << " triangles=" << triangles << " violating_triangles=" << violations
                  << " max_excess=" << maximumExcess << '\n';
        if (violations) {
            throw std::runtime_error("Dense-grid coverage check failed; output not written");
        }
        rewrite(argv[1], argv[2], faces);
        std::cout << "Saved " << argv[2] << '\n';
    }
    catch (std::exception const& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
