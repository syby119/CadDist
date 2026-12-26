#include "SecondDerivativeBounds.h"
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    bool recompute = argc == 4 && std::string(argv[1]) == "--recompute-bounds";
    if (argc != 3 && !recompute) {
        std::cerr << "Usage: extendIBrep <input.ibrep> <output.ibrep2>\n"
                     "       extendIBrep --recompute-bounds <input.ibrep2> <output.ibrep2>\n";
        return 1;
    }
    try {
        if (recompute) {
            recomputeIBrepBounds(argv[2], argv[3]);
        }
        else {
            extendIBrep(argv[1], argv[2]);
        }
        std::cout << "Saved triangle second derivative bounds to " << argv[recompute ? 3 : 2] << '\n';
    }
    catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
