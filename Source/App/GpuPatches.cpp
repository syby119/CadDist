#include "App/GpuPatches.h"
#include "App/CadUntrimModel.h"

#include <stdexcept>
#include <vector>

namespace {

template <typename T>
void upload(gpu::Buffer<T>& device, auto const& records, auto convert) {
    if (records.empty()) {
        return;
    }
    std::vector<T> host;
    host.reserve(records.size());
    for (auto const& record : records) {
        host.push_back(convert(record));
    }
    device.reallocate(host.size());
    device.copyFromHost(host.data());
}

} // namespace

GpuPatches::GpuPatches(CadUntrimModel const& model) {
    // Resolve face indices once on the host. No surface table is needed on the device.
    auto const surfaces = uploadSurfaces(model);
    upload(m_coefficients, model.coefficients, [](caduntrim::BernsteinRow const& row) {
        return BernsteinMap::Row{{row[0], row[1], row[2]}, {row[3], row[4], row[5]}};
    });

    // C and H rows can interleave across faces. Resolve each range against the
    // device allocation so kernels need neither host pointers nor file indices.
    auto map = [&](caduntrim::BernsteinRange range) {
        if (!range.count || uint64_t(range.start) + range.count > m_coefficients.size()) {
            throw std::invalid_argument("Invalid patch coefficient range");
        }
        return BernsteinMap{m_coefficients.data() + range.start, range.count};
    };
    upload(m_cPatches, model.cPatches, [&](auto const& patch) {
        return CPatch{map(patch.coefficients), surfaces.at(patch.face)};
    });
    upload(m_hPatches, model.hPatches, [&](auto const& patch) {
        return HPatch{map(patch.coefficients), surfaces.at(patch.face)};
    });
    upload(m_tPatches, model.tPatches, [&](auto const& patch) {
        auto point = [](caduntrim::UV const& p) { return double2{p[0], p[1]}; };
        auto const& [p, a, b] = patch.vertices;
        return TPatch{{point(p), point(a), point(b)}, surfaces.at(patch.face)};
    });
}
