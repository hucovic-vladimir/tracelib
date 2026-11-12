// ONNX wrapper for DeBERTa natural language inference model
// Author: Vladimir Hucovic
// FIT VUT 2026

#include "tracelib/treedist/modelWrappers/onnxNliDeberta.hpp"

#include "tracelib/treedist/modelWrappers/detail/onnxTextRuntime.hpp"

#include <algorithm>
#include <array>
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

std::array<float, 3> softmax3(const float* logits) {
    const float maxLogit = std::max({logits[0], logits[1], logits[2]});
    const std::array<float, 3> expValues{
        std::exp(logits[0] - maxLogit),
        std::exp(logits[1] - maxLogit),
        std::exp(logits[2] - maxLogit)
    };
    const float sum = expValues[0] + expValues[1] + expValues[2];
    if (!std::isfinite(sum) || sum <= 0.0F) {
        throw std::runtime_error("Invalid NLI logits.");
    }
    return {expValues[0] / sum, expValues[1] / sum, expValues[2] / sum};
}

int argmax3(const std::array<float, 3>& values) {
    return static_cast<int>(std::max_element(values.begin(), values.end()) - values.begin());
}

void validateLabelOrder(NLILabelOrder labelOrder) {
    const std::array<int, 3> labels{
        labelOrder.contradiction,
        labelOrder.entailment,
        labelOrder.neutral
    };
    for (const int label : labels) {
        if (label < 0 || label > 2) {
            throw std::invalid_argument("NLI label indexes must be in the range [0, 2].");
        }
    }
    if (labelOrder.contradiction == labelOrder.entailment
        || labelOrder.contradiction == labelOrder.neutral
        || labelOrder.entailment == labelOrder.neutral) {
        throw std::invalid_argument("NLI label indexes must be unique.");
    }
}

NLIPrediction makePrediction(const float* logits, NLILabelOrder labelOrder) {
    const std::array<float, 3> probabilities = softmax3(logits);
    return {
        probabilities[static_cast<std::size_t>(labelOrder.contradiction)],
        probabilities[static_cast<std::size_t>(labelOrder.entailment)],
        probabilities[static_cast<std::size_t>(labelOrder.neutral)],
        argmax3(probabilities)
    };
}

}

struct ONNXNLIDeberta::Impl {
    Impl(
            std::string modelPath,
            std::string tokenizerPath,
            std::size_t maxSequenceLength,
            NLILabelOrder labelOrder
            )
        : maxSequenceLength(maxSequenceLength),
          labelOrder(labelOrder),
          runtime(std::move(modelPath), std::move(tokenizerPath), "tracelib_onnx_nli_deberta") {
        if (this->maxSequenceLength == 0) {
            throw std::invalid_argument("maxSequenceLength must be greater than zero.");
        }
        validateLabelOrder(this->labelOrder);
        if (!runtime.hasInputName("input_ids") || !runtime.hasInputName("attention_mask")) {
            throw std::runtime_error("NLI ONNX model must accept input_ids and attention_mask inputs.");
        }
    }

    std::size_t maxSequenceLength;
    NLILabelOrder labelOrder;
    detail::ONNXTextRuntime runtime;
};

ONNXNLIDeberta::ONNXNLIDeberta(
        std::string modelPath,
        std::string tokenizerPath,
        std::size_t maxSequenceLength,
        NLILabelOrder labelOrder
        ) : impl(std::make_unique<Impl>(
            std::move(modelPath),
            std::move(tokenizerPath),
            maxSequenceLength,
            labelOrder
        )) {}

ONNXNLIDeberta::~ONNXNLIDeberta() = default;

ONNXNLIDeberta::ONNXNLIDeberta(ONNXNLIDeberta&&) noexcept = default;

ONNXNLIDeberta& ONNXNLIDeberta::operator=(ONNXNLIDeberta&&) noexcept = default;

NLIPrediction ONNXNLIDeberta::predict(std::string_view premise, std::string_view hypothesis) const {
    const std::vector<NLIPrediction> predictions = predictBatch({{premise, hypothesis}});
    return predictions.front();
}

std::vector<NLIPrediction> ONNXNLIDeberta::predictBatch(const std::vector<NLITextPair>& pairs) const {
    if (pairs.empty()) {
        return {};
    }

    const bool hasTokenTypeIds = impl->runtime.hasInputName("token_type_ids");
    const std::size_t batchSize = pairs.size();
    const std::size_t maxSequenceLength = impl->maxSequenceLength;

    std::vector<int64_t> inputIds;
    std::vector<int64_t> attentionMask;
    std::vector<int64_t> tokenTypeIds;
    inputIds.reserve(batchSize * maxSequenceLength);
    attentionMask.reserve(batchSize * maxSequenceLength);
    if (hasTokenTypeIds) {
        tokenTypeIds.reserve(batchSize * maxSequenceLength);
    }

    for (const NLITextPair& pair : pairs) {
        const detail::EncodedTextPair encoded = impl->runtime.encodePair(
            pair.premise,
            pair.hypothesis,
            maxSequenceLength
        );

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
    if (outputShape.size() != 2 || outputShape[0] != static_cast<int64_t>(batchSize) || outputShape[1] != 3) {
        throw std::runtime_error("Expected first NLI ONNX output to have shape [batch_size, 3].");
    }

    const float* logits = outputs.front().GetTensorData<float>();
    std::vector<NLIPrediction> predictions;
    predictions.reserve(batchSize);
    for (std::size_t index = 0; index < batchSize; ++index) {
        predictions.push_back(makePrediction(logits + index * 3, impl->labelOrder));
    }
    return predictions;
}

std::size_t ONNXNLIDeberta::maxSequenceLength() const {
    return impl->maxSequenceLength;
}

const std::vector<std::string>& ONNXNLIDeberta::inputNames() const {
    return impl->runtime.inputNames();
}

const std::vector<std::string>& ONNXNLIDeberta::outputNames() const {
    return impl->runtime.outputNames();
}

}
