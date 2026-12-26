#pragma once

#include "Query/MixOptions.h"
#include "Query/MixResult.h"

#include <memory>
#include <string>

class LocalCandidateCache;
class LocalDistanceWorkspace;
class GlobalDistanceWorkspace;

class DistanceQueryApp {
public:
    DistanceQueryApp(std::string const& ibrep1, std::string const& ibrep2);
    ~DistanceQueryApp() noexcept;

    DistanceQueryApp(DistanceQueryApp const&) = delete;
    DistanceQueryApp& operator=(DistanceQueryApp const&) = delete;

    // Query the NURBS patches over the stored UV triangles.
    MixResult runMix(MixOptions const& options = {});

    // Borrowed model descriptors in the BVH ordering used by all query stages.
    // The application owns the arrays; kernel inputs enforce element constness.
    ModelData const& gpuModelA() const noexcept;
    ModelData const& gpuModelB() const noexcept;

    // The constructor reserves the default working set. Reserve a larger set
    // here before timing; queries retain any additional capacity they need.
    // One application/workspace must not execute concurrent queries.
    void reserveQueryMemory(MixOptions const& options = {}, size_t localCandidateCapacity = 1u << 20);

private:
    // Raw GPU allocations for one model, all in the same BVH ordering.
    // The application owns these pointers and releases them through releaseModel.
    ModelData m_modelA;
    ModelData m_modelB;

    // Persistent query workspaces and Local-to-Global handoff.
    std::unique_ptr<LocalDistanceWorkspace> m_localWorkspace;
    std::unique_ptr<LocalCandidateCache> m_localCandidateCache;
    std::unique_ptr<GlobalDistanceWorkspace> m_globalWorkspace;

private:
    static void loadModel(ModelData& model, std::string const& path);
    static void releaseModel(ModelData& model) noexcept;

    void release() noexcept;
};
