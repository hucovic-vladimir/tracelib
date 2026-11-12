// ONNX Runtime utilities for text model tokenization and inference
// Author: Vladimir Hucovic
// FIT VUT 2026

#pragma once

#include <onnxruntime_cxx_api.h>
#include <tokenizers_cpp.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace tracelib::detail {

struct Int64TensorInput {
    std::string_view name;
    const std::vector<int64_t>* values;
    std::size_t batchSize = 1;
    std::size_t sequenceLength = 0;
};

struct EncodedTextPair {
    std::vector<int64_t> inputIds;
    std::vector<int64_t> attentionMask;
    std::vector<int64_t> tokenTypeIds;
    bool hasNativeTokenTypeIds = false;
};

std::string readFile(const std::string& path);
std::vector<int64_t> makePaddedInputIds(const std::vector<int32_t>& tokenIds, std::size_t maxSequenceLength);
std::vector<int64_t> makePaddedInputIds(const std::vector<int64_t>& tokenIds, std::size_t maxSequenceLength);
std::vector<int64_t> makeAttentionMask(std::size_t tokenCount, std::size_t maxSequenceLength);

class ONNXTextRuntime {
public:
    ONNXTextRuntime(std::string modelPath, std::string tokenizerPath, std::string logId);

    ONNXTextRuntime(const ONNXTextRuntime&) = delete;
    ONNXTextRuntime& operator=(const ONNXTextRuntime&) = delete;
    ONNXTextRuntime(ONNXTextRuntime&&) noexcept = default;
    ONNXTextRuntime& operator=(ONNXTextRuntime&&) noexcept = default;

    std::vector<int32_t> encode(std::string_view text) const;
    EncodedTextPair encodePair(std::string_view left, std::string_view right, std::size_t maxSequenceLength) const;
    std::vector<Ort::Value> run(const std::vector<Int64TensorInput>& tensors) const;

    int64_t padTokenId() const;
    bool hasInputName(std::string_view name) const;
    const std::vector<std::string>& inputNames() const;
    const std::vector<std::string>& outputNames() const;

private:
    std::unique_ptr<tokenizers::Tokenizer> tokenizer;
    Ort::Env env;
    Ort::SessionOptions sessionOptions;
    mutable Ort::Session session;
    std::vector<std::string> inputNamesValue;
    std::vector<std::string> outputNamesValue;
    int64_t padTokenIdValue = 0;
};

}
