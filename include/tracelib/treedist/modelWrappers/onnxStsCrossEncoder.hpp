// ONNX wrapper for semantic textual similarity cross-encoder model
// Author: Vladimir Hucovic
// FIT VUT 2026

#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace tracelib {

struct STSTextPair {
    std::string_view left;
    std::string_view right;
};

class ONNXSTSCrossEncoder {
public:
    explicit ONNXSTSCrossEncoder(
        std::string modelPath,
        std::string tokenizerPath,
        std::size_t maxSequenceLength = 64
    );
    ~ONNXSTSCrossEncoder();

    ONNXSTSCrossEncoder(const ONNXSTSCrossEncoder&) = delete;
    ONNXSTSCrossEncoder& operator=(const ONNXSTSCrossEncoder&) = delete;
    ONNXSTSCrossEncoder(ONNXSTSCrossEncoder&&) noexcept;
    ONNXSTSCrossEncoder& operator=(ONNXSTSCrossEncoder&&) noexcept;

    float score(std::string_view left, std::string_view right) const;
    std::vector<float> scoreBatch(const std::vector<STSTextPair>& pairs) const;
    float logit(std::string_view left, std::string_view right) const;
    std::vector<float> logitBatch(const std::vector<STSTextPair>& pairs) const;

    std::size_t maxSequenceLength() const;
    const std::vector<std::string>& inputNames() const;
    const std::vector<std::string>& outputNames() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}
