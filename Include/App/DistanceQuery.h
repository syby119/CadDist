#pragma once

#include "Query/Options.h"
#include "Query/Result.h"

#include <memory>
#include <string>

class LocalDistanceWorkspace;
class GlobalDistanceWorkspace;

class DistanceQueryApp {
public:
    DistanceQueryApp(std::string const& ibrep1, std::string const& ibrep2);
    ~DistanceQueryApp() noexcept;

    DistanceQueryApp(DistanceQueryApp const&) = delete;
    DistanceQueryApp& operator=(DistanceQueryApp const&) = delete;

    // Query the NURBS patches over the stored UV triangles.
    Result run(Options const& options = {});

    // Borrowed model descriptors in the BVH ordering used by all query stages.
    // The application owns the arrays; kernel inputs enforce element constness.
    ModelData const& gpuModelA() const noexcept;
    ModelData const& gpuModelB() const noexcept;

    // The constructor reserves the default working set. Reserve a larger set
    // here before timing; queries retain any additional capacity they need.
    // One application/workspace must not execute concurrent queries.
    void reserveQueryMemory(Options const& options = {}, size_t localCandidateCapacity = 1u << 20);

private:
    // Keep ownership separate from the ModelData views passed to kernels.
    struct GpuModel;
    std::unique_ptr<GpuModel> m_modelA;
    std::unique_ptr<GpuModel> m_modelB;

    // Each stage retains its own device storage across synchronous queries.
    std::unique_ptr<LocalDistanceWorkspace> m_localWorkspace;
    std::unique_ptr<GlobalDistanceWorkspace> m_globalWorkspace;
};
