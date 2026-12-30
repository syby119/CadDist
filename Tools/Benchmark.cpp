#include "App/DistanceQuery.h"
#include "Distance/PatchPairQueue.cuh"
#include "Gpu/Buffer/Buffer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct BenchmarkConfig {
    int runs;
    int warmups;
    bool repeatHeavy;
    std::vector<Options> settings;
};

static Scalar parseTolerance(std::string const& text) {
    size_t consumed = 0;
    double const requested = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(requested) || requested < 0 ||
        requested > std::numeric_limits<Scalar>::max()) {
        throw std::invalid_argument("Invalid relative tolerance");
    }

    // Rounding to float must not increase the caller's error budget.
    Scalar tolerance = static_cast<Scalar>(requested);
    if (static_cast<double>(tolerance) > requested) {
        tolerance = std::nextafter(tolerance, Scalar(0));
    }
    if (requested > 0 && tolerance == 0) {
        throw std::invalid_argument("Relative tolerance underflows the selected precision");
    }
    return tolerance;
}

static int parseLimit(std::string const& text, int minimum, char const* error) {
    size_t consumed = 0;
    int value = std::stoi(text, &consumed);
    if (consumed != text.size() || value < minimum) {
        throw std::invalid_argument(error);
    }
    return value;
}

static std::vector<std::string> splitList(char const* text, char const* emptyError) {
    std::istringstream input(text);
    std::vector<std::string> values;
    for (std::string token; std::getline(input, token, ',');) {
        values.push_back(token);
    }
    if (values.empty()) {
        throw std::invalid_argument(emptyError);
    }
    return values;
}

static BenchmarkConfig parseArguments(int argc, char** argv) {
    if (argc < 3 || argc > 10) {
        throw std::invalid_argument(
            "Usage: benchmark <a.ibrep2> <b.ibrep2> [runs=50] [max-iterations=1000] [warmups=2] "
            "[capacities=adaptive] [fw-budgets=50] [repeat-heavy=1] [relative-tolerance=1e-6]");
    }
    int runs = argc > 3 ? std::stoi(argv[3]) : 50;
    int warmups = argc > 5 ? std::stoi(argv[5]) : 2;
    int repeatHeavy = argc > 8 ? std::stoi(argv[8]) : 1;
    Options options;
    if (argc > 4) {
        options.maxIterations = std::stoi(argv[4]);
    }
    if (argc > 9) {
        options.relativeTolerance = parseTolerance(argv[9]);
    }
    if (runs <= 0 || warmups < 0 || (repeatHeavy != 0 && repeatHeavy != 1)) {
        throw std::invalid_argument("Invalid benchmark arguments");
    }

    std::vector<Options> capacities;
    for (auto const& text : splitList(argc > 6 ? argv[6] : "adaptive", "Empty capacity list")) {
        auto setting = options;
        setting.adaptiveQueueCapacity = text == "adaptive";
        if (!setting.adaptiveQueueCapacity) {
            setting.queueCapacity = parseLimit(text, 1, "Invalid queue capacity");
        }
        capacities.push_back(setting);
    }

    BenchmarkConfig config{runs, warmups, repeatHeavy != 0, {}};
    std::vector<int> budgets{options.fwIterations};
    if (argc > 7) {
        budgets.clear();
        for (auto const& text : splitList(argv[7], "Empty FW budget list")) {
            budgets.push_back(parseLimit(text, 0, "Invalid FW budget"));
        }
    }
    for (auto setting : capacities) {
        for (int budget : budgets) {
            setting.fwIterations = budget;
            config.settings.push_back(setting);
        }
    }
    return config;
}

struct Sample {
    Result result;
    double wallMs;
    double otherMs;
    Scalar witnessDistance;
    bool timingValid;
    bool witnessValid;
    bool intervalValid;
    bool toleranceValid;

    bool valid() const {
        return result.status != DistanceStatus::InvalidInput && result.status != DistanceStatus::NumericalFailure &&
               timingValid && witnessValid && intervalValid && toleranceValid;
    }
};

static bool verifyWitness(Result const& r, SurfaceDistanceWitness const& witness) {
    auto samePoint = [](Scalar3 a, Scalar3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
    constexpr auto epsilon = std::numeric_limits<Scalar>::epsilon();
    Scalar allowance = 128 * epsilon * std::fmax(Scalar(1), std::fabs(r.upperBound));
    double dx = double(r.pointA.x) - r.pointB.x;
    double dy = double(r.pointA.y) - r.pointB.y;
    double dz = double(r.pointA.z) - r.pointB.z;
    double squared = dx * dx + dy * dy + dz * dz;
    double squaredAllowance = 32 * epsilon * std::fmax(1.0, squared);
    return std::isfinite(witness.distance) && std::fabs(witness.distance - r.upperBound) <= allowance &&
           samePoint(r.pointA, witness.pointA) && samePoint(r.pointB, witness.pointB) &&
           std::isfinite(r.distanceSquared) && std::fabs(double(r.distanceSquared) - squared) <= squaredAllowance;
}

static Sample measure(DistanceQueryApp& app, Options const& options, gpu::Buffer<SurfaceDistanceWitness, 1>& buffer) {
    using Clock = std::chrono::steady_clock;
    auto started = Clock::now();
    auto r = app.run(options);
    double wall = std::chrono::duration<double, std::milli>(Clock::now() - started).count();

    // Only CPU times contribute to wall time. Reevaluate the witness outside the timed query.
    double other = wall - double(r.localTimeMs) - double(r.globalTimeMs);
    double allowance = 8 * std::numeric_limits<float>::epsilon() * std::fmax(1.0, wall);
    auto validTime = [](float ms) { return std::isfinite(ms) && ms >= 0; };
    reevaluateSurfaceDistanceWitness(r.closest, app.gpuModelA(), app.gpuModelB(), buffer.data());
    SurfaceDistanceWitness witness;
    buffer.copyToHost(&witness);
    Scalar gap = r.upperBound == r.lowerBound
                     ? Scalar(0)
                     : std::nextafter(r.upperBound - r.lowerBound, std::numeric_limits<Scalar>::infinity());
    return {
        .result = r,
        .wallMs = wall,
        .otherMs = other,
        .witnessDistance = witness.distance,
        .timingValid = validTime(r.localTimeMs) && validTime(r.globalTimeMs) && validTime(r.localGpuTimeMs) &&
                       validTime(r.globalGpuTimeMs) && std::isfinite(other) && other >= -allowance,
        .witnessValid = verifyWitness(r, witness),
        .intervalValid = std::isfinite(r.lowerBound) && r.lowerBound >= 0 && std::isfinite(r.upperBound) &&
                         r.lowerBound <= r.upperBound,
        .toleranceValid = r.status != DistanceStatus::Converged || gap <= r.distanceTolerance,
    };
}

static void writeSample(int run, Options const& options, Sample const& sample) {
    auto field = [](char const* key) -> std::ostream& { return std::cout << ",\"" << key << "\":"; };
    auto number = [](Scalar value) {
        if (std::isfinite(value)) {
            std::cout << value;
        }
        else {
            std::cout << "null";
        }
    };
    auto point = [&](char const* key, Scalar3 p) {
        field(key) << '[';
        number(p.x);
        std::cout << ',';
        number(p.y);
        std::cout << ',';
        number(p.z);
        std::cout << ']';
    };
    auto distance = [&](char const* key, Scalar value) {
        field(key);
        number(value);
    };

    auto const& r = sample.result;
    std::cout << "BENCH {\"run\":" << run;
    field("precision") << std::quoted(CADDIST_USE_DOUBLE ? "double" : "float");
    field("status") << std::quoted(distanceStatusName(r.status));
    field("total_ms") << r.totalTimeMs;
    field("local_ms") << r.localTimeMs;
    field("global_ms") << r.globalTimeMs;
    field("wall_ms") << sample.wallMs;
    field("timing_schema") << 2;
    field("timing_valid") << sample.timingValid;
    field("other_ms") << sample.otherMs;
    field("local_cuda_ms") << r.localGpuTimeMs;
    field("global_cuda_ms") << r.globalGpuTimeMs;
    field("queue_capacity") << r.queueCapacity;
    field("queue_capacity_limit") << options.queueCapacity;
    field("global_fw_iterations") << options.fwIterations;
    field("capacity_mode") << std::quoted(options.adaptiveQueueCapacity ? "adaptive" : "fixed");
    field("initial_pairs") << r.initialPairCount;
    field("active_pairs") << r.activePairCount;
    field("initial_batches") << r.initialBatchCount;
    field("replayed_batches") << r.replayedBatchCount;
    field("spilled_pairs") << r.spilledPairCount;
    field("pending_pairs") << r.pendingPairCount;
    field("peak_resident_pairs") << r.peakResidentPairCount;
    field("iterations") << r.iterations;
    field("seed_accepted") << r.initialGuessAccepted;
    field("precision_count") << r.precisionCount;
    field("invalid_count") << r.invalidCount;
    field("local_seed_pairs") << r.localSeedPairCount;
    field("local_seed_pruned") << r.localSeedPrunedCount;
    field("local_seed_evaluated") << r.localSeedEvaluatedCount;
    field("local_input_pairs") << r.localInputPairCount;
    field("reused_local_pairs") << r.reusedLocalPairCount;
    field("recovered_pairs") << r.recoveredPairCount;
    field("certified_excluded_pairs") << r.certifiedExcludedPairCount;
    field("coverage_verified") << r.localCoverageVerified;
    field("pruning_inherited") << r.localPruningInherited;
    field("inherited_excluded_pairs") << r.inheritedExcludedPairCount;
    field("triangle_a") << r.closest.triangleA;
    field("triangle_b") << r.closest.triangleB;
    field("bary_a") << '[' << r.closest.baryA.x << ',' << r.closest.baryA.y << ']';
    field("bary_b") << '[' << r.closest.baryB.x << ',' << r.closest.baryB.y << ']';
    field("witness_valid") << sample.witnessValid;
    field("interval_valid") << sample.intervalValid;
    field("tolerance_valid") << sample.toleranceValid;
    field("model_scale") << r.modelScale;
    field("relative_tolerance") << options.relativeTolerance;
    distance("distance_tolerance", r.distanceTolerance);
    distance("witness_distance", sample.witnessDistance);
    field("local_failed") << r.localInitializationFailed;
    distance("seed_distance", r.initialGuessDistance);
    distance("initial_upper", r.initialUpperBound);
    distance("lower", r.lowerBound);
    distance("upper", r.upperBound);
    distance("distance_squared", r.distanceSquared);
    point("point_a", r.pointA);
    point("point_b", r.pointB);
    std::cout << "}\n" << std::flush;
}

int main(int argc, char** argv) {
    try {
        auto config = parseArguments(argc, argv);
        DistanceQueryApp app(argv[1], argv[2]);
        for (auto const& options : config.settings) {
            app.reserveQueryMemory(options);
        }
        gpu::Buffer<SurfaceDistanceWitness, 1> witnessBuffer;
        std::cout << std::setprecision(std::numeric_limits<Scalar>::max_digits10);

        bool allValid = true;
        for (int run = -config.warmups; run < config.runs; ++run) {
            bool heavy = false;
            for (auto const& options : config.settings) {
                auto sample = measure(app, options, witnessBuffer);
                writeSample(run, options, sample);
                allValid = allValid && sample.valid();
                heavy = heavy || sample.wallMs > 10'000;
            }
            if (run >= 0 && heavy && !config.repeatHeavy) {
                break;
            }
            // Alternate the order between runs to reduce cache and clock bias.
            std::reverse(config.settings.begin(), config.settings.end());
        }
        return allValid ? 0 : 2;
    }
    catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
