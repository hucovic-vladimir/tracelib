// ONNX wrapper for semantic textual similarity cross-encoder model
// Author: Vladimir Hucovic
// FIT VUT 2026

#include "tracelib/treedist/modelWrappers/onnxStsCrossEncoder.hpp"

#include "tracelib/treedist/modelWrappers/detail/onnxTextRuntime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tracelib {
namespace {

void appendEncodedTensor(
        std::vector<int64_t>& output,
        const std::vector<int64_t>& values,
        std::size_t maxSequenceLength
        ) {
    if (values.size() != maxSequenceLength) {
        throw std::runtime_error("Encoded pair tensor length does not match maxSequenceLength.");
    }
    output.insert(output.end(), values.begin(), values.end());
}

float sigmoid(float value) {
    if (!std::isfinite(value)) {
        throw std::runtime_error("Invalid STS cross-encoder logit.");
    }
    if (value >= 0.0F) {
        const float z = std::exp(-value);
        return 1.0F / (1.0F + z);
    }
    const float z = std::exp(value);
    return z / (1.0F + z);
}

float scoreFromLogit(float value) {
    const float score = sigmoid(value);
    if (!std::isfinite(score)) {
        throw std::runtime_error("Invalid STS cross-encoder score.");
    }
    return std::clamp(score, 0.0F, 1.0F);
}

}

struct ONNXSTSCrossEncoder::Impl {
    Impl(std::string modelPath, std::string tokenizerPath, std::size_t maxSequenceLength)
        : maxSequenceLength(maxSequenceLength),
          runtime(std::move(modelPath), std::move(tokenizerPath), "tracelib_onnx_sts_cross_encoder") {
        if (this->maxSequenceLength == 0) {
            throw std::invalid_argument("maxSequenceLength must be greater than zero.");
        }
        if (!runtime.hasInputName("input_ids") || !runtime.hasInputName("attention_mask")) {
            throw std::runtime_error("STS cross-encoder ONNX model must accept input_ids and attention_mask inputs.");
        }
    }

    std::size_t maxSequenceLength;
    detail::ONNXTextRuntime runtime;
};

ONNXSTSCrossEncoder::ONNXSTSCrossEncoder(
        std::string modelPath,
        std::string tokenizerPath,
        std::size_t maxSequenceLength
        ) : impl(std::make_unique<Impl>(std::move(modelPath), std::move(tokenizerPath), maxSequenceLength)) {}

ONNXSTSCrossEncoder::~ONNXSTSCrossEncoder() = default;

ONNXSTSCrossEncoder::ONNXSTSCrossEncoder(ONNXSTSCrossEncoder&&) noexcept = default;

ONNXSTSCrossEncoder& ONNXSTSCrossEncoder::operator=(ONNXSTSCrossEncoder&&) noexcept = default;

float ONNXSTSCrossEncoder::score(std::string_view left, std::string_view right) const {
    const std::vector<float> scores = scoreBatch({{left, right}});
    return scores.front();
}

std::vector<float> ONNXSTSCrossEncoder::scoreBatch(const std::vector<STSTextPair>& pairs) const {
    std::vector<float> logits = logitBatch(pairs);
    for (float& logit : logits) {
        logit = scoreFromLogit(logit);
    }
    return logits;
}

float ONNXSTSCrossEncoder::logit(std::string_view left, std::string_view right) const {
    const std::vector<float> logits = logitBatch({{left, right}});
    return logits.front();
}

std::vector<float> ONNXSTSCrossEncoder::logitBatch(const std::vector<STSTextPair>& pairs) const {
    if (pairs.empty()) {
        return {};
    }

    const std::size_t batchSize = pairs.size();
    const std::size_t maxSequenceLength = impl->maxSequenceLength;
    const bool hasTokenTypeIds = impl->runtime.hasInputName("token_type_ids");

    std::vector<int64_t> inputIds;
    std::vector<int64_t> attentionMask;
    std::vector<int64_t> tokenTypeIds;
    inputIds.reserve(batchSize * maxSequenceLength);
    attentionMask.reserve(batchSize * maxSequenceLength);
    if (hasTokenTypeIds) {
        tokenTypeIds.reserve(batchSize * maxSequenceLength);
    }

    for (const STSTextPair& pair : pairs) {
        const detail::EncodedTextPair encoded = impl->runtime.encodePair(pair.left, pair.right, maxSequenceLength);
        appendEncodedTensor(inputIds, encoded.inputIds, maxSequenceLength);
        appendEncodedTensor(attentionMask, encoded.attentionMask, maxSequenceLength);
        if (hasTokenTypeIds) {
            appendEncodedTensor(tokenTypeIds, encoded.tokenTypeIds, maxSequenceLength);
        }
    }

    std::vector<detail::Int64TensorInput> inputs{
        {"input_ids", &inputIds, batchSize, maxSequenceLength},
        {"attention_mask", &attentionMask, batchSize, maxSequenceLength}
    };
    if (hasTokenTypeIds) {
        inputs.push_back({"token_type_ids", &tokenTypeIds, batchSize, maxSequenceLength});
    }

    std::vector<Ort::Value> outputs = impl->runtime.run(inputs);

    const auto shapeInfo = outputs.front().GetTensorTypeAndShapeInfo();
    const std::vector<int64_t> outputShape = shapeInfo.GetShape();
    const float* logits = outputs.front().GetTensorData<float>();

    std::vector<float> rawLogits;
    rawLogits.reserve(batchSize);
    if (outputShape.size() == 2) {
        if (outputShape[0] != static_cast<int64_t>(batchSize) || (outputShape[1] != 1 && outputShape[1] != 2)) {
            throw std::runtime_error("Expected first STS cross-encoder output to have shape [batch_size, 1] or [batch_size, 2].");
        }
        for (std::size_t index = 0; index < batchSize; ++index) {
            const float logit = outputShape[1] == 1 ? logits[index] : logits[index * 2 + 1];
            if (!std::isfinite(logit)) {
                throw std::runtime_error("Invalid STS cross-encoder logit.");
            }
            rawLogits.push_back(logit);
        }
        return rawLogits;
    }

    if (outputShape.size() == 1) {
        if (outputShape[0] != static_cast<int64_t>(batchSize)) {
            throw std::runtime_error("Expected first STS cross-encoder output to have shape [batch_size].");
        }
        for (std::size_t index = 0; index < batchSize; ++index) {
            if (!std::isfinite(logits[index])) {
                throw std::runtime_error("Invalid STS cross-encoder logit.");
            }
            rawLogits.push_back(logits[index]);
        }
        return rawLogits;
    }

    throw std::runtime_error("Expected first STS cross-encoder output to have shape [batch_size, 1], [batch_size, 2], or [batch_size].");
}

std::size_t ONNXSTSCrossEncoder::maxSequenceLength() const {
    return impl->maxSequenceLength;
}

const std::vector<std::string>& ONNXSTSCrossEncoder::inputNames() const {
    return impl->runtime.inputNames();
}

const std::vector<std::string>& ONNXSTSCrossEncoder::outputNames() const {
    return impl->runtime.outputNames();
}

}
