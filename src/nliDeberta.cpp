#include "tracelib/nliDeberta.hpp"

#include "tracelib/detail/onnxTextRuntime.hpp"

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

constexpr int64_t clsTokenId = 1;
constexpr int64_t sepTokenId = 2;

std::vector<int64_t> stripBoundaryTokens(const std::vector<int32_t>& tokenIds) {
    std::size_t begin = 0;
    std::size_t end = tokenIds.size();
    if (begin < end && tokenIds[begin] == clsTokenId) {
        ++begin;
    }
    if (begin < end && tokenIds[end - 1] == sepTokenId) {
        --end;
    }

    std::vector<int64_t> stripped;
    stripped.reserve(end - begin);
    for (std::size_t index = begin; index < end; ++index) {
        stripped.push_back(static_cast<int64_t>(tokenIds[index]));
    }
    return stripped;
}

struct PairedInput {
    std::vector<int64_t> tokenIds;
    std::vector<int64_t> tokenTypeIds;
};

PairedInput makePairedInput(
        const std::vector<int32_t>& premiseTokenIds,
        const std::vector<int32_t>& hypothesisTokenIds,
        std::size_t maxSequenceLength
        ) {
    if (maxSequenceLength < 3) {
        throw std::invalid_argument("maxSequenceLength must be at least 3 for paired NLI input.");
    }

    const std::vector<int64_t> premise = stripBoundaryTokens(premiseTokenIds);
    const std::vector<int64_t> hypothesis = stripBoundaryTokens(hypothesisTokenIds);

    PairedInput paired;
    paired.tokenIds.reserve(3 + premise.size() + hypothesis.size());
    paired.tokenTypeIds.reserve(3 + premise.size() + hypothesis.size());

    paired.tokenIds.push_back(clsTokenId);
    paired.tokenTypeIds.push_back(0);

    for (const int64_t id : premise) {
        paired.tokenIds.push_back(id);
        paired.tokenTypeIds.push_back(0);
    }

    paired.tokenIds.push_back(sepTokenId);
    paired.tokenTypeIds.push_back(0);

    for (const int64_t id : hypothesis) {
        paired.tokenIds.push_back(id);
        paired.tokenTypeIds.push_back(1);
    }

    paired.tokenIds.push_back(sepTokenId);
    paired.tokenTypeIds.push_back(1);

    if (paired.tokenIds.size() > maxSequenceLength) {
        paired.tokenIds.resize(maxSequenceLength);
        paired.tokenTypeIds.resize(maxSequenceLength);
        paired.tokenIds.back() = sepTokenId;
    }

    return paired;
}

void appendPaddedInputIds(
        std::vector<int64_t>& output,
        const std::vector<int64_t>& tokenIds,
        std::size_t maxSequenceLength
        ) {
    const std::size_t offset = output.size();
    output.resize(offset + maxSequenceLength, 0);
    const std::size_t count = std::min(tokenIds.size(), maxSequenceLength);
    std::copy_n(tokenIds.begin(), count, output.begin() + static_cast<std::ptrdiff_t>(offset));
}

void appendAttentionMask(
        std::vector<int64_t>& output,
        std::size_t tokenCount,
        std::size_t maxSequenceLength
        ) {
    const std::size_t offset = output.size();
    output.resize(offset + maxSequenceLength, 0);
    std::fill_n(
        output.begin() + static_cast<std::ptrdiff_t>(offset),
        std::min(tokenCount, maxSequenceLength),
        1
    );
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

NliPrediction makePrediction(const float* logits) {
    const std::array<float, 3> probabilities = softmax3(logits);
    return {
        probabilities[0],
        probabilities[1],
        probabilities[2],
        argmax3(probabilities)
    };
}

}

struct OnnxNliDeberta::Impl {
    Impl(std::string modelPath, std::string tokenizerPath, std::size_t maxSequenceLength)
        : maxSequenceLength(maxSequenceLength),
          runtime(std::move(modelPath), std::move(tokenizerPath), "tracelib_onnx_nli_deberta") {
        if (this->maxSequenceLength == 0) {
            throw std::invalid_argument("maxSequenceLength must be greater than zero.");
        }
        if (!runtime.hasInputName("input_ids") || !runtime.hasInputName("attention_mask")) {
            throw std::runtime_error("NLI ONNX model must accept input_ids and attention_mask inputs.");
        }
    }

    std::size_t maxSequenceLength;
    detail::OnnxTextRuntime runtime;
};

OnnxNliDeberta::OnnxNliDeberta(
        std::string modelPath,
        std::string tokenizerPath,
        std::size_t maxSequenceLength
        ) : impl(std::make_unique<Impl>(std::move(modelPath), std::move(tokenizerPath), maxSequenceLength)) {}

OnnxNliDeberta::~OnnxNliDeberta() = default;

OnnxNliDeberta::OnnxNliDeberta(OnnxNliDeberta&&) noexcept = default;

OnnxNliDeberta& OnnxNliDeberta::operator=(OnnxNliDeberta&&) noexcept = default;

NliPrediction OnnxNliDeberta::predict(std::string_view premise, std::string_view hypothesis) const {
    const std::vector<NliPrediction> predictions = predictBatch({{premise, hypothesis}});
    return predictions.front();
}

std::vector<NliPrediction> OnnxNliDeberta::predictBatch(const std::vector<NliTextPair>& pairs) const {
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

    for (const NliTextPair& pair : pairs) {
        const PairedInput paired = makePairedInput(
            impl->runtime.encode(pair.premise),
            impl->runtime.encode(pair.hypothesis),
            maxSequenceLength
        );

        appendPaddedInputIds(inputIds, paired.tokenIds, maxSequenceLength);
        appendAttentionMask(attentionMask, paired.tokenIds.size(), maxSequenceLength);
        if (hasTokenTypeIds) {
            appendPaddedInputIds(tokenTypeIds, paired.tokenTypeIds, maxSequenceLength);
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
    std::vector<NliPrediction> predictions;
    predictions.reserve(batchSize);
    for (std::size_t index = 0; index < batchSize; ++index) {
        predictions.push_back(makePrediction(logits + index * 3));
    }
    return predictions;
}

std::size_t OnnxNliDeberta::maxSequenceLength() const {
    return impl->maxSequenceLength;
}

const std::vector<std::string>& OnnxNliDeberta::inputNames() const {
    return impl->runtime.inputNames();
}

const std::vector<std::string>& OnnxNliDeberta::outputNames() const {
    return impl->runtime.outputNames();
}

}
