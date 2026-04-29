#pragma once 

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace tracelib {

class OnnxTextEmbedder {
public:
    explicit OnnxTextEmbedder(
        std::string modelPath,
        std::string tokenizerPath,
        std::size_t maxSequenceLength = 32
    );
    ~OnnxTextEmbedder();

    OnnxTextEmbedder(const OnnxTextEmbedder&) = delete;
    OnnxTextEmbedder& operator=(const OnnxTextEmbedder&) = delete;
    OnnxTextEmbedder(OnnxTextEmbedder&&) noexcept;
    OnnxTextEmbedder& operator=(OnnxTextEmbedder&&) noexcept;

    std::vector<float> embedText(std::string_view text) const;
    std::vector<std::vector<float>> embedTexts(const std::vector<std::string_view>& texts) const;
    std::vector<float> embedFunctionName(std::string_view functionName) const;
    std::vector<std::vector<float>> embedFunctionNames(const std::vector<std::string_view>& functionNames) const;

    std::size_t maxSequenceLength() const;
    const std::vector<std::string>& inputNames() const;
    const std::vector<std::string>& outputNames() const;

    static std::string normalizeFunctionName(std::string_view functionName);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

float cosineSimilarity(const std::vector<float>& left, const std::vector<float>& right);
float cosineDistance(const std::vector<float>& left, const std::vector<float>& right);

}
