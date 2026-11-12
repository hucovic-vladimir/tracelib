// ONNX wrapper for DeBERTa natural language inference model
// Author: Vladimir Hucovic
// FIT VUT 2026

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace tracelib {

struct NLIPrediction {
    float contradiction;
    float entailment;
    float neutral;
    int labelId;
};

struct NLITextPair {
    std::string_view premise;
    std::string_view hypothesis;
};

struct NLILabelOrder {
    int contradiction = 0;
    int entailment = 1;
    int neutral = 2;
};

class ONNXNLIDeberta {
public:
    explicit ONNXNLIDeberta(
        std::string modelPath,
        std::string tokenizerPath,
        std::size_t maxSequenceLength = 64,
        NLILabelOrder labelOrder = {}
    );
    ~ONNXNLIDeberta();

    ONNXNLIDeberta(const ONNXNLIDeberta&) = delete;
    ONNXNLIDeberta& operator=(const ONNXNLIDeberta&) = delete;
    ONNXNLIDeberta(ONNXNLIDeberta&&) noexcept;
    ONNXNLIDeberta& operator=(ONNXNLIDeberta&&) noexcept;

    NLIPrediction predict(std::string_view premise, std::string_view hypothesis) const;
    std::vector<NLIPrediction> predictBatch(const std::vector<NLITextPair>& pairs) const;

    std::size_t maxSequenceLength() const;
    const std::vector<std::string>& inputNames() const;
    const std::vector<std::string>& outputNames() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}
