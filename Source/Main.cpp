#include "App/DistanceQuery.h"

#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>

int main(int argc, char** argv) {
    // Accept the optional Mix suffix used in existing command lines.
    if ((argc == 2 || argc == 4) && std::string_view(argv[argc - 1]) == "mix") {
        --argc;
    }
    if (argc != 1 && argc != 3) {
        std::cerr << "Usage: CadDist [<a.ibrep2> <b.ibrep2>] [mix]\n";
        return 1;
    }

    try {
        DistanceQueryApp app(
            argc == 3 ? argv[1] : CADDIST_ASSET_DIR "/spin1.ibrep2",
            argc == 3 ? argv[2] : CADDIST_ASSET_DIR "/spin2.ibrep2");
        auto const result = app.runMix();
        std::cout << std::setprecision(std::numeric_limits<Scalar>::max_digits10) << "Method: Mix ("
                  << (CADDIST_USE_DOUBLE ? "double" : "float") << ")\n"
                  << "Domain: IBrep2 UV triangles (original trim error excluded)\n"
                  << "Status: " << distanceStatusName(result.status) << '\n';
        if (result.status == DistanceStatus::InvalidInput || result.status == DistanceStatus::NumericalFailure) {
            return 1;
        }
        std::cout << "Distance interval: [" << result.lowerBound << ", " << result.upperBound << "]\n"
                  << "Gap: " << result.upperBound - result.lowerBound << '\n'
                  << "Distance tolerance: " << result.distanceTolerance << '\n'
                  << "Distance squared: " << result.distanceSquared << '\n'
                  << "Point A: (" << result.pointA.x << ", " << result.pointA.y << ", " << result.pointA.z << ")\n"
                  << "Point B: (" << result.pointB.x << ", " << result.pointB.y << ", " << result.pointB.z << ")\n"
                  << "Subdivision rounds: " << result.iterations << '\n'
                  << "Query time: " << result.totalTimeMs << " ms\n";
        return result.status == DistanceStatus::Converged ? 0 : 2;
    }
    catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
