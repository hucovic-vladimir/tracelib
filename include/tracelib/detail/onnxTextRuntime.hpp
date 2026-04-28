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

std::string readFile(const std::string& path);
std::vector<int64_t> makePaddedInputIds(const std::vector<int32_t>& tokenIds, std::size_t maxSequenceLength);
std::vector<int64_t> makePaddedInputIds(const std::vector<int64_t>& tokenIds, std::size_t maxSequenceLength);
std::vector<int64_t> makeAttentionMask(std::size_t tokenCount, std::size_t maxSequenceLength);

class OnnxTextRuntime {
public:
    OnnxTextRuntime(std::string modelPath, std::string tokenizerPath, std::string logId);

    OnnxTextRuntime(const OnnxTextRuntime&) = delete;
    OnnxTextRuntime& operator=(const OnnxTextRuntime&) = delete;
    OnnxTextRuntime(OnnxTextRuntime&&) noexcept = default;
    OnnxTextRuntime& operator=(OnnxTextRuntime&&) noexcept = default;

    std::vector<int32_t> encode(std::string_view text) const;
    std::vector<Ort::Value> run(const std::vector<Int64TensorInput>& tensors) const;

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
};

}
