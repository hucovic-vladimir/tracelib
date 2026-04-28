#include "tracelib/functionNameEmbedding.hpp"

#include "tracelib/detail/onnxTextRuntime.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace tracelib {
	namespace {

		bool isSeparator(char value) {
			switch (value) {
				case '_':
				case '-':
				case ':':
				case '.':
				case '/':
				case '\\':
				case '<':
				case '>':
				case ',':
				case ' ':
				case '\t':
					return true;
				default:
					return false;
			}
		}

		bool isUpper(char value) {
			return std::isupper(static_cast<unsigned char>(value)) != 0;
		}

		bool isLower(char value) {
			return std::islower(static_cast<unsigned char>(value)) != 0;
		}

		bool isAlpha(char value) {
			return std::isalpha(static_cast<unsigned char>(value)) != 0;
		}

		bool isDigit(char value) {
			return std::isdigit(static_cast<unsigned char>(value)) != 0;
		}

		char toLower(char value) {
			return static_cast<char>(std::tolower(static_cast<unsigned char>(value)));
		}

		bool shouldSplitBefore(std::string_view text, std::size_t index) {
			if (index == 0) {
				return false;
			}

			const char previous = text[index - 1];
			const char current = text[index];
			const char next = index + 1 < text.size() ? text[index + 1] : '\0';

			if (isSeparator(previous) || isSeparator(current)) {
				return false;
			}

			if (isUpper(current) && (isLower(previous) || isDigit(previous))) {
				return true;
			}
			if (isUpper(previous) && isUpper(current) && isLower(next)) {
				return true;
			}
			if (isDigit(current) && isAlpha(previous)) {
				return true;
			}
			return isAlpha(current) && isDigit(previous);
		}

		void normalizeInPlace(std::vector<float>& embedding) {
			const float norm = std::sqrt(std::inner_product(
						embedding.begin(),
						embedding.end(),
						embedding.begin(),
						0.0F
			));

			if (!std::isfinite(norm) || norm <= 0.0F) {
				throw std::runtime_error("Invalid embedding norm.");
			}

			for (float& value : embedding) {
				value /= norm;
			}
		}

		std::vector<float> meanPoolAndNormalize(
				const float* tokenEmbeddings,
				const std::vector<int64_t>& attentionMask,
				std::size_t sequenceLength,
				std::size_t hiddenDimension
				) {
			std::vector<float> embedding(hiddenDimension, 0.0F);
			float tokenCount = 0.0F;

			for (std::size_t tokenIndex = 0; tokenIndex < sequenceLength; ++tokenIndex) {
				if (attentionMask[tokenIndex] == 0) {
					continue;
				}
				tokenCount += 1.0F;
				for (std::size_t hiddenIndex = 0; hiddenIndex < hiddenDimension; ++hiddenIndex) {
					embedding[hiddenIndex] += tokenEmbeddings[tokenIndex * hiddenDimension + hiddenIndex];
				}
			}

			if (tokenCount <= 0.0F) {
				throw std::runtime_error("No valid tokens for mean pooling.");
			}

			for (float& value : embedding) {
				value /= tokenCount;
			}

			normalizeInPlace(embedding);
			return embedding;
		}
	}

	struct OnnxTextEmbedder::Impl {
		Impl(std::string modelPath, std::string tokenizerPath, std::size_t maxSequenceLength)
			: maxSequenceLength(maxSequenceLength),
			runtime(std::move(modelPath), std::move(tokenizerPath), "tracelib_onnx_text_embedder") {
				if (this->maxSequenceLength == 0) {
					throw std::invalid_argument("maxSequenceLength must be greater than zero.");
				}
			}

		std::size_t maxSequenceLength;
		detail::OnnxTextRuntime runtime;
	};

	OnnxTextEmbedder::OnnxTextEmbedder(
			std::string modelPath,
			std::string tokenizerPath,
			std::size_t maxSequenceLength
			) : impl(std::make_unique<Impl>(std::move(modelPath), std::move(tokenizerPath), maxSequenceLength)) {}

	OnnxTextEmbedder::~OnnxTextEmbedder() = default;

	OnnxTextEmbedder::OnnxTextEmbedder(OnnxTextEmbedder&&) noexcept = default;

	OnnxTextEmbedder& OnnxTextEmbedder::operator=(OnnxTextEmbedder&&) noexcept = default;

	std::vector<float> OnnxTextEmbedder::embedText(std::string_view text) const {
		const std::vector<int32_t> tokenIds = impl->runtime.encode(text);

		std::vector<int64_t> inputIds = detail::makePaddedInputIds(tokenIds, impl->maxSequenceLength);
		std::vector<int64_t> attentionMask = detail::makeAttentionMask(tokenIds.size(), impl->maxSequenceLength);
		std::vector<int64_t> tokenTypeIds(impl->maxSequenceLength, 0);

		std::vector<Ort::Value> outputs = impl->runtime.run({
			{"input_ids", &inputIds},
			{"attention_mask", &attentionMask},
			{"token_type_ids", &tokenTypeIds}
		});

		const auto shapeInfo = outputs.front().GetTensorTypeAndShapeInfo();
		const std::vector<int64_t> outputShape = shapeInfo.GetShape();
		const float* outputData = outputs.front().GetTensorData<float>();

		if (outputShape.size() == 2) {
			if (outputShape[0] != 1 || outputShape[1] <= 0) {
				throw std::runtime_error("Expected first ONNX output to have shape [1, embedding_dimension].");
			}

			const std::size_t embeddingDimension = static_cast<std::size_t>(outputShape[1]);

			std::vector<float> embedding(
					outputData,
					outputData + embeddingDimension
					);

			normalizeInPlace(embedding);

			return embedding;
		}

		if (outputShape.size() == 3) {
			if (outputShape[0] != 1 || outputShape[1] <= 0 || outputShape[2] <= 0) {
				throw std::runtime_error("Expected first ONNX output to have shape [1, sequence_length, hidden_dimension].");
			}

			return meanPoolAndNormalize(
					outputData,
					attentionMask,
					static_cast<std::size_t>(outputShape[1]),
					static_cast<std::size_t>(outputShape[2])
					);
		}

		throw std::runtime_error(
				"Expected first ONNX output to have shape [1, embedding_dimension] "
				"or [1, sequence_length, hidden_dimension]."
				);
	}

	std::vector<float> OnnxTextEmbedder::embedFunctionName(std::string_view functionName) const {
		return embedText(normalizeFunctionName(functionName));
	}

	std::size_t OnnxTextEmbedder::maxSequenceLength() const {
		return impl->maxSequenceLength;
	}

	const std::vector<std::string>& OnnxTextEmbedder::inputNames() const {
		return impl->runtime.inputNames();
	}

	const std::vector<std::string>& OnnxTextEmbedder::outputNames() const {
		return impl->runtime.outputNames();
	}

	std::string OnnxTextEmbedder::normalizeFunctionName(std::string_view functionName) {
		std::string normalized;
		normalized.reserve(functionName.size() + 8);

		bool lastWasSpace = true;
		for (std::size_t index = 0; index < functionName.size(); ++index) {
			const char current = functionName[index];
			if (isSeparator(current)) {
				if (!lastWasSpace) {
					normalized.push_back(' ');
					lastWasSpace = true;
				}
				continue;
			}

			if (shouldSplitBefore(functionName, index) && !lastWasSpace) {
				normalized.push_back(' ');
			}
			normalized.push_back(toLower(current));
			lastWasSpace = false;
		}

		if (!normalized.empty() && normalized.back() == ' ') {
			normalized.pop_back();
		}
		return normalized;
	}

	float cosineSimilarity(const std::vector<float>& left, const std::vector<float>& right) {
		if (left.size() != right.size()) {
			throw std::invalid_argument("Cosine similarity requires vectors with equal dimensions.");
		}
		return std::inner_product(left.begin(), left.end(), right.begin(), 0.0F);
	}

	float cosineDistance(const std::vector<float>& left, const std::vector<float>& right) {
		return 1.0F - cosineSimilarity(left, right);
	}

}
