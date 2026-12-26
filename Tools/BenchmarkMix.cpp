#include "App/DistanceQuery.h"
#include "Distance/PatchPairQueue.cuh"
#include "Gpu/Buffer/Buffer.h"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 10) {
            throw std::invalid_argument(
                "Usage: benchmarkMix <a.ibrep2> <b.ibrep2> [runs=50] [max-iterations=1000] [warmups=2] "
                "[capacities=adaptive] [fw-budgets=50] [repeat-heavy=1] [relative-tolerance=1e-6]");
        }
        int runs = argc > 3 ? std::stoi(argv[3]) : 50;
        int warmups = argc > 5 ? std::stoi(argv[5]) : 2;
        int repeatHeavy = argc > 8 ? std::stoi(argv[8]) : 1;
        MixOptions options;
        if (argc > 4) {
            options.maxIterations = std::stoi(argv[4]);
        }
        if (argc > 9) {
            std::string const text = argv[9];
            size_t consumed = 0;
            double const requested = std::stod(text, &consumed);
            if (consumed != text.size() || !std::isfinite(requested) || requested < 0 ||
                requested > std::numeric_limits<Scalar>::max()) {
                throw std::invalid_argument("Invalid relative tolerance");
            }
            options.relativeTolerance = static_cast<Scalar>(requested);
            // Keep an externally allocated error budget when narrowing to float.
            if (static_cast<double>(options.relativeTolerance) > requested) {
                options.relativeTolerance = std::nextafter(options.relativeTolerance, Scalar(0));
            }
            if (requested > 0 && options.relativeTolerance == 0) {
                throw std::invalid_argument("Relative tolerance underflows the selected precision");
            }
        }
        if (runs <= 0 || warmups < 0 || (repeatHeavy != 0 && repeatHeavy != 1)) {
            throw std::invalid_argument("Invalid benchmark arguments");
        }
        struct CapacitySetting {
            int limit;
            bool adaptive;
        };
        std::vector<CapacitySetting> capacities{{options.queueCapacity, options.adaptiveQueueCapacity}};
        if (argc > 6) {
            capacities.clear();
            std::istringstream input(argv[6]);
            std::string value;
            while (std::getline(input, value, ',')) {
                if (value == "adaptive") {
                    capacities.push_back({options.queueCapacity, true});
                    continue;
                }
                size_t consumed = 0;
                int capacity = std::stoi(value, &consumed);
                if (capacity <= 0 || consumed != value.size()) {
                    throw std::invalid_argument("Invalid queue capacity");
                }
                capacities.push_back({capacity, false});
            }
            if (capacities.empty()) {
                throw std::invalid_argument("Empty capacity list");
            }
        }
        std::vector<int> fwBudgets{options.fwIterations};
        if (argc > 7) {
            fwBudgets.clear();
            std::istringstream input(argv[7]);
            std::string value;
            while (std::getline(input, value, ',')) {
                size_t consumed = 0;
                int budget = std::stoi(value, &consumed);
                if (budget < 0 || consumed != value.size()) {
                    throw std::invalid_argument("Invalid FW budget");
                }
                fwBudgets.push_back(budget);
            }
            if (fwBudgets.empty()) {
                throw std::invalid_argument("Empty FW budget list");
            }
        }
        struct QuerySetting {
            CapacitySetting capacity;
            int fwIterations;
        };
        std::vector<QuerySetting> settings;
        for (auto capacity : capacities) {
            for (int budget : fwBudgets) {
                settings.push_back({capacity, budget});
            }
        }
        DistanceQueryApp app(argv[1], argv[2]);
        // Reserve each requested working set before the timed loop. This
        // changes only allocation capacity, never the algorithm's queue limit.
        for (auto const& setting : settings) {
            auto reserveOptions = options;
            reserveOptions.queueCapacity = setting.capacity.limit;
            reserveOptions.adaptiveQueueCapacity = setting.capacity.adaptive;
            app.reserveQueryMemory(reserveOptions);
        }
        gpu::Buffer<SurfaceDistanceWitness, 1> witnessBuffer;
        std::cout << std::setprecision(std::numeric_limits<Scalar>::max_digits10);
        auto number = [](auto value) {
            if (std::isfinite(value)) {
                std::cout << value;
            }
            else {
                std::cout << "null";
            }
        };
        bool allValid = true;
        for (int run = -warmups; run < runs; ++run) {
            bool heavyQuery = false;
            // Compare query settings with one model load and alternate order to
            // reduce cache/clock bias. All queries still start from scratch.
            for (size_t i = 0; i < settings.size(); ++i) {
                size_t index = (run + warmups) % 2 ? settings.size() - 1 - i : i;
                options.queueCapacity = settings[index].capacity.limit;
                options.adaptiveQueueCapacity = settings[index].capacity.adaptive;
                options.fwIterations = settings[index].fwIterations;
                auto started = std::chrono::steady_clock::now();
                auto r = app.runMix(options);
                double wall =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
                double other = wall - double(r.localTimeMs) - double(r.globalTimeMs);
                double timingAllowance = 8 * std::numeric_limits<float>::epsilon() * std::fmax(1.0, wall);
                bool timingValid = std::isfinite(r.localTimeMs) && r.localTimeMs >= 0 &&
                                   std::isfinite(r.globalTimeMs) && r.globalTimeMs >= 0 &&
                                   std::isfinite(r.localGpuTimeMs) && r.localGpuTimeMs >= 0 &&
                                   std::isfinite(r.globalGpuTimeMs) && r.globalGpuTimeMs >= 0 && std::isfinite(other) &&
                                   other >= -timingAllowance;
                reevaluateSurfaceDistanceWitness(r.closest, app.gpuModelA(), app.gpuModelB(), witnessBuffer.data());
                SurfaceDistanceWitness witness;
                witnessBuffer.copyToHost(&witness);
                Scalar allowance =
                    128 * std::numeric_limits<Scalar>::epsilon() * std::fmax(Scalar(1), std::fabs(r.upperBound));
                double dx = double(r.pointA.x) - r.pointB.x;
                double dy = double(r.pointA.y) - r.pointB.y;
                double dz = double(r.pointA.z) - r.pointB.z;
                double distanceSquared = dx * dx + dy * dy + dz * dz;
                double squaredAllowance = 32 * std::numeric_limits<Scalar>::epsilon() * std::fmax(1.0, distanceSquared);
                bool witnessValid = std::isfinite(witness.distance) &&
                                    std::fabs(witness.distance - r.upperBound) <= allowance &&
                                    r.pointA.x == witness.pointA.x && r.pointA.y == witness.pointA.y &&
                                    r.pointA.z == witness.pointA.z && r.pointB.x == witness.pointB.x &&
                                    r.pointB.y == witness.pointB.y && r.pointB.z == witness.pointB.z &&
                                    std::isfinite(r.distanceSquared) &&
                                    std::fabs(double(r.distanceSquared) - distanceSquared) <= squaredAllowance;
                bool intervalValid = std::isfinite(r.lowerBound) && r.lowerBound >= 0 && std::isfinite(r.upperBound) &&
                                     r.lowerBound <= r.upperBound;
                bool converged = r.status == DistanceStatus::Converged;
                Scalar gap = r.upperBound == r.lowerBound
                                 ? Scalar(0)
                                 : std::nextafter(r.upperBound - r.lowerBound, std::numeric_limits<Scalar>::infinity());
                bool toleranceValid = !converged || gap <= r.distanceTolerance;
                bool statusValid =
                    r.status != DistanceStatus::InvalidInput && r.status != DistanceStatus::NumericalFailure;
                allValid = allValid && witnessValid && intervalValid && toleranceValid && statusValid && timingValid;
                std::cout << "BENCH_MIX {\"run\":" << run << ",\"mode\":" << std::quoted("mix") << ",\"precision\":\""
                          << (CADDIST_USE_DOUBLE ? "double" : "float")
                          << "\",\"status\":" << std::quoted(distanceStatusName(r.status))
                          << ",\"total_ms\":" << r.totalTimeMs << ",\"local_ms\":" << r.localTimeMs
                          << ",\"global_ms\":" << r.globalTimeMs << ",\"wall_ms\":" << wall
                          << ",\"timing_schema\":2,\"timing_valid\":" << timingValid << ",\"other_ms\":" << other
                          << ",\"local_cuda_ms\":" << r.localGpuTimeMs << ",\"global_cuda_ms\":" << r.globalGpuTimeMs
                          << ",\"queue_capacity\":" << r.queueCapacity
                          << ",\"queue_capacity_limit\":" << options.queueCapacity
                          << ",\"global_fw_iterations\":" << options.fwIterations << ",\"capacity_mode\":\""
                          << (options.adaptiveQueueCapacity ? "adaptive" : "fixed") << '"'
                          << ",\"initial_pairs\":" << r.initialPairCount << ",\"active_pairs\":" << r.activePairCount
                          << ",\"initial_batches\":" << r.initialBatchCount
                          << ",\"replayed_batches\":" << r.replayedBatchCount
                          << ",\"spilled_pairs\":" << r.spilledPairCount << ",\"pending_pairs\":" << r.pendingPairCount
                          << ",\"peak_resident_pairs\":" << r.peakResidentPairCount
                          << ",\"iterations\":" << r.iterations << ",\"seed_accepted\":" << r.initialGuessAccepted
                          << ",\"precision_count\":" << r.precisionCount << ",\"invalid_count\":" << r.invalidCount
                          << ",\"local_seed_pairs\":" << r.localSeedPairCount
                          << ",\"local_seed_pruned\":" << r.localSeedPrunedCount
                          << ",\"local_seed_evaluated\":" << r.localSeedEvaluatedCount
                          << ",\"local_input_pairs\":" << r.localInputPairCount
                          << ",\"reused_local_pairs\":" << r.reusedLocalPairCount
                          << ",\"recovered_pairs\":" << r.recoveredPairCount
                          << ",\"certified_excluded_pairs\":" << r.certifiedExcludedPairCount
                          << ",\"coverage_verified\":" << r.localCoverageVerified
                          << ",\"pruning_inherited\":" << r.localPruningInherited
                          << ",\"inherited_excluded_pairs\":" << r.inheritedExcludedPairCount
                          << ",\"triangle_a\":" << r.closest.triangleA << ",\"triangle_b\":" << r.closest.triangleB
                          << ",\"bary_a\":[" << r.closest.baryA.x << ',' << r.closest.baryA.y << ']' << ",\"bary_b\":["
                          << r.closest.baryB.x << ',' << r.closest.baryB.y << ']'
                          << ",\"witness_valid\":" << witnessValid << ",\"interval_valid\":" << intervalValid
                          << ",\"tolerance_valid\":" << toleranceValid << ",\"model_scale\":" << r.modelScale
                          << ",\"relative_tolerance\":" << options.relativeTolerance << ",\"distance_tolerance\":";
                number(r.distanceTolerance);
                std::cout << ",\"witness_distance\":";
                number(witness.distance);
                std::cout << ",\"local_failed\":" << r.localInitializationFailed << ",\"seed_distance\":";
                number(r.initialGuessDistance);
                std::cout << ",\"initial_upper\":";
                number(r.initialUpperBound);
                std::cout << ",\"lower\":";
                number(r.lowerBound);
                std::cout << ",\"upper\":";
                number(r.upperBound);
                std::cout << ",\"distance_squared\":";
                number(r.distanceSquared);
                auto point = [&](Scalar3 p) {
                    std::cout << '[';
                    number(p.x);
                    std::cout << ',';
                    number(p.y);
                    std::cout << ',';
                    number(p.z);
                    std::cout << ']';
                };
                std::cout << ",\"point_a\":";
                point(r.pointA);
                std::cout << ",\"point_b\":";
                point(r.pointB);
                std::cout << "}\n" << std::flush;
                // Explicit repeat-heavy=0 retains the optional shortcut for long
                // queries. The default completes every requested measurement.
                heavyQuery = heavyQuery || wall > 10000;
            }
            if (run >= 0 && heavyQuery && !repeatHeavy) {
                break;
            }
        }
        return allValid ? 0 : 2;
    }
    catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
