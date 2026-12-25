#include <hipblaslt/hipblaslt-ext.hpp>

#include <array>
#include <cstdint>
#include <map>
#include <string>

namespace {
constexpr int n = 5376;
constexpr int k = 3584;

class Plan {
    hipblasLtHandle_t handle{};
    hipblasLtMatmulDesc_t desc{};
    hipblasLtMatmulPreference_t pref{};
    std::array<hipblasLtMatrixLayout_t, 3> layouts{};
    hipblasLtMatmulAlgo_t algo{};
    bool ready = false;

public:
    explicit Plan(int64_t m) {
        const hipblasOperation_t trans = HIPBLAS_OP_T;
        const size_t workspace = 0;
        if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&layouts[0], HIP_R_16BF, k, n, k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&layouts[1], HIP_R_16BF, k, m, k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&layouts[2], HIP_R_16BF, n, m, n) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &workspace, sizeof(workspace)) != HIPBLAS_STATUS_SUCCESS) {
            return;
        }
        hipblasLtMatmulHeuristicResult_t result{};
        int count = 0;
        if (hipblasLtMatmulAlgoGetHeuristic(handle, desc, layouts[0], layouts[1], layouts[2],
                                            layouts[2], pref, 1, &result, &count) != HIPBLAS_STATUS_SUCCESS ||
            count != 1 || result.state != HIPBLAS_STATUS_SUCCESS || result.workspaceSize != 0) {
            return;
        }
        algo = result.algo;
        const auto name = hipblaslt_ext::getSolutionNameFromAlgo(handle, algo);
        ready = name.find("MT256x256x64") != std::string::npos;
    }

    ~Plan() {
        if (pref) hipblasLtMatmulPreferenceDestroy(pref);
        for (auto layout : layouts) {
            if (layout) hipblasLtMatrixLayoutDestroy(layout);
        }
        if (desc) hipblasLtMatmulDescDestroy(desc);
        if (handle) hipblasLtDestroy(handle);
    }

    int run(const void* x, const void* w, void* out, hipStream_t stream) const {
        if (!ready) return 0;
        const float alpha = 1, beta = 0;
        const auto status = hipblasLtMatmul(handle, desc, &alpha, w, layouts[0], x, layouts[1],
                                            &beta, out, layouts[2], out, layouts[2], &algo,
                                            nullptr, 0, stream);
        return status == HIPBLAS_STATUS_SUCCESS ? 1 : -1;
    }
};
}

extern "C" int h3_outproj(int device, int64_t m, const void* x, const void* w, void* out, hipStream_t stream) {
    try {
        static thread_local std::map<int, std::map<int64_t, Plan>> plans;
        auto& by_rows = plans[device];
        auto plan = by_rows.find(m);
        if (plan == by_rows.end()) {
            if (by_rows.size() >= 16) by_rows.erase(by_rows.begin());
            plan = by_rows.try_emplace(m, m).first;
        }
        return plan->second.run(x, w, out, stream);
    } catch (...) {
        return -1;
    }
}
