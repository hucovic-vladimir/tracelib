#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace tracelib {

struct NliPrediction {
    float contradiction;
    float entailment;
    float neutral;
    int labelId;
};

struct NliTextPair {
    std::string_view premise;
    std::string_view hypothesis;
};

class OnnxNliDeberta {
public:
    explicit OnnxNliDeberta(
        std::string modelPath,
        std::string tokenizerPath,
        std::size_t maxSequenceLength = 64
    );
    ~OnnxNliDeberta();

    OnnxNliDeberta(const OnnxNliDeberta&) = delete;
    OnnxNliDeberta& operator=(const OnnxNliDeberta&) = delete;
    OnnxNliDeberta(OnnxNliDeberta&&) noexcept;
    OnnxNliDeberta& operator=(OnnxNliDeberta&&) noexcept;

    NliPrediction predict(std::string_view premise, std::string_view hypothesis) const;
    std::vector<NliPrediction> predictBatch(const std::vector<NliTextPair>& pairs) const;

    std::size_t maxSequenceLength() const;
    const std::vector<std::string>& inputNames() const;
    const std::vector<std::string>& outputNames() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}
