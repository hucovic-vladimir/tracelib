// ONNX wrapper for text embedding models with configurable pooling
// Author: Vladimir Hucovic
// FIT VUT 2026

#include "tracelib/treedist/modelWrappers/onnxTextEmbedder.hpp"

#include "tracelib/treedist/modelWrappers/detail/onnxTextRuntime.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string_view>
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
				const int64_t* attentionMask,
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

		std::vector<float> clsPoolAndNormalize(
				const float* tokenEmbeddings,
				std::size_t hiddenDimension
				) {
			std::vector<float> embedding(tokenEmbeddings, tokenEmbeddings + hiddenDimension);
			normalizeInPlace(embedding);
			return embedding;
		}

		int findOutputIndex(const std::vector<std::string>& outputNames, std::string_view outputName) {
			for(std::size_t index = 0; index < outputNames.size(); ++index) {
				if(outputNames[index] == outputName) {
					return static_cast<int>(index);
				}
			}
			return -1;
		}

		std::size_t trimTrailingPadding(const std::vector<int32_t>& tokenIds, int64_t padTokenId) {
			std::size_t tokenCount = tokenIds.size();
			while(tokenCount > 0 && static_cast<int64_t>(tokenIds[tokenCount - 1]) == padTokenId) {
				--tokenCount;
			}
			return tokenCount;
		}

		std::vector<int64_t> makePaddedInputIds(
				const std::vector<int32_t>& tokenIds,
				std::size_t maxSequenceLength,
				int64_t padTokenId
				) {
			std::vector<int64_t> inputIds(maxSequenceLength, padTokenId);
			const std::size_t count = std::min(tokenIds.size(), maxSequenceLength);
			for(std::size_t index = 0; index < count; ++index) {
				inputIds[index] = static_cast<int64_t>(tokenIds[index]);
			}
			return inputIds;
		}
	}

	struct ONNXTextEmbedder::Impl {
		Impl(
			std::string modelPath,
			std::string tokenizerPath,
			std::size_t maxSequenceLength,
			EmbeddingPooling pooling
		)
			: maxSequenceLength(maxSequenceLength),
			pooling(pooling),
			runtime(std::move(modelPath), std::move(tokenizerPath), "tracelib_onnx_text_embedder") {
				if (this->maxSequenceLength == 0) {
					throw std::invalid_argument("maxSequenceLength must be greater than zero.");
				}
			}

		std::size_t maxSequenceLength;
		EmbeddingPooling pooling;
		detail::ONNXTextRuntime runtime;
	};

	ONNXTextEmbedder::ONNXTextEmbedder(
			std::string modelPath,
			std::string tokenizerPath,
			std::size_t maxSequenceLength,
			EmbeddingPooling pooling
			) : impl(std::make_unique<Impl>(
				std::move(modelPath),
				std::move(tokenizerPath),
				maxSequenceLength,
				pooling
			)) {}

	ONNXTextEmbedder::~ONNXTextEmbedder() = default;

	ONNXTextEmbedder::ONNXTextEmbedder(ONNXTextEmbedder&&) noexcept = default;

	ONNXTextEmbedder& ONNXTextEmbedder::operator=(ONNXTextEmbedder&&) noexcept = default;

	std::vector<float> ONNXTextEmbedder::embedText(std::string_view text) const {
		std::vector<std::string_view> texts{text};
		return embedTexts(texts).front();
	}

	std::vector<std::vector<float>> ONNXTextEmbedder::embedTexts(const std::vector<std::string_view>& texts) const {
		if(texts.empty()) {
			return {};
		}

		const std::size_t batchSize = texts.size();
		const std::size_t sequenceLength = impl->maxSequenceLength;
		std::vector<int64_t> inputIds{};
		std::vector<int64_t> attentionMask{};
		std::vector<int64_t> tokenTypeIds(batchSize * sequenceLength, 0);
		inputIds.reserve(batchSize * sequenceLength);
		attentionMask.reserve(batchSize * sequenceLength);

		for(std::string_view text : texts) {
			const std::vector<int32_t> tokenIds = impl->runtime.encode(text);
			const std::size_t tokenCount = trimTrailingPadding(tokenIds, impl->runtime.padTokenId());
			std::vector<int64_t> paddedInputIds = makePaddedInputIds(
				tokenIds,
				sequenceLength,
				impl->runtime.padTokenId()
			);
			std::vector<int64_t> paddedAttentionMask = detail::makeAttentionMask(tokenCount, sequenceLength);
			inputIds.insert(inputIds.end(), paddedInputIds.begin(), paddedInputIds.end());
			attentionMask.insert(attentionMask.end(), paddedAttentionMask.begin(), paddedAttentionMask.end());
		}

		std::vector<Ort::Value> outputs = impl->runtime.run({
			{"input_ids", &inputIds, batchSize, sequenceLength},
			{"attention_mask", &attentionMask, batchSize, sequenceLength},
			{"token_type_ids", &tokenTypeIds, batchSize, sequenceLength}
		});

		const Ort::Value* selectedOutput = &outputs.front();
		if(impl->pooling == EmbeddingPooling::SentenceEmbedding) {
			const int sentenceEmbeddingOutputIndex = findOutputIndex(impl->runtime.outputNames(), "sentence_embedding");
			if(sentenceEmbeddingOutputIndex < 0) {
				throw std::runtime_error("SentenceEmbedding pooling requires a sentence_embedding ONNX output.");
			}
			selectedOutput = &outputs[static_cast<std::size_t>(sentenceEmbeddingOutputIndex)];
		}

		const auto shapeInfo = selectedOutput->GetTensorTypeAndShapeInfo();
		const std::vector<int64_t> outputShape = shapeInfo.GetShape();
		const float* outputData = selectedOutput->GetTensorData<float>();

		if (outputShape.size() == 2) {
			if(impl->pooling == EmbeddingPooling::Cls) {
				throw std::runtime_error("Cls pooling requires a token embedding ONNX output with shape [batch_size, sequence_length, hidden_dimension].");
			}
			if (outputShape[0] != static_cast<int64_t>(batchSize) || outputShape[1] <= 0) {
				throw std::runtime_error("Expected first ONNX output to have shape [batch_size, embedding_dimension].");
			}

			const std::size_t embeddingDimension = static_cast<std::size_t>(outputShape[1]);
			std::vector<std::vector<float>> embeddings{};
			embeddings.reserve(batchSize);
			for(std::size_t batchIndex = 0; batchIndex < batchSize; ++batchIndex) {
				const float* rowBegin = outputData + batchIndex * embeddingDimension;
				std::vector<float> embedding(rowBegin, rowBegin + embeddingDimension);
				normalizeInPlace(embedding);
				embeddings.push_back(std::move(embedding));
			}

			return embeddings;
		}

		if (outputShape.size() == 3) {
			if(impl->pooling == EmbeddingPooling::SentenceEmbedding) {
				throw std::runtime_error("SentenceEmbedding pooling requires an ONNX output with shape [batch_size, embedding_dimension].");
			}
			if (outputShape[0] != static_cast<int64_t>(batchSize) || outputShape[1] <= 0 || outputShape[2] <= 0) {
				throw std::runtime_error("Expected first ONNX output to have shape [batch_size, sequence_length, hidden_dimension].");
			}

			const std::size_t outputSequenceLength = static_cast<std::size_t>(outputShape[1]);
			const std::size_t hiddenDimension = static_cast<std::size_t>(outputShape[2]);
			if(outputSequenceLength > sequenceLength) {
				throw std::runtime_error("ONNX output sequence length exceeds input sequence length.");
			}

			std::vector<std::vector<float>> embeddings{};
			embeddings.reserve(batchSize);
			for(std::size_t batchIndex = 0; batchIndex < batchSize; ++batchIndex) {
				const float* batchTokenEmbeddings = outputData + batchIndex * outputSequenceLength * hiddenDimension;
				if(impl->pooling == EmbeddingPooling::Cls) {
					embeddings.push_back(clsPoolAndNormalize(batchTokenEmbeddings, hiddenDimension));
				} else {
					embeddings.push_back(meanPoolAndNormalize(
						batchTokenEmbeddings,
						attentionMask.data() + batchIndex * sequenceLength,
						outputSequenceLength,
						hiddenDimension
					));
				}
			}

			return embeddings;
		}

		throw std::runtime_error(
				"Expected first ONNX output to have shape [batch_size, embedding_dimension] "
				"or [batch_size, sequence_length, hidden_dimension]."
				);
	}

	std::vector<float> ONNXTextEmbedder::embedFunctionName(std::string_view functionName) const {
		return embedText(normalizeFunctionName(functionName));
	}

	std::vector<std::vector<float>> ONNXTextEmbedder::embedFunctionNames(
		const std::vector<std::string_view>& functionNames
	) const {
		std::vector<std::string> normalizedNames{};
		normalizedNames.reserve(functionNames.size());
		std::vector<std::string_view> normalizedViews{};
		normalizedViews.reserve(functionNames.size());

		for(std::string_view functionName : functionNames) {
			normalizedNames.push_back(normalizeFunctionName(functionName));
			normalizedViews.push_back(normalizedNames.back());
		}

		return embedTexts(normalizedViews);
	}

	std::size_t ONNXTextEmbedder::maxSequenceLength() const {
		return impl->maxSequenceLength;
	}

	EmbeddingPooling ONNXTextEmbedder::pooling() const {
		return impl->pooling;
	}

	const std::vector<std::string>& ONNXTextEmbedder::inputNames() const {
		return impl->runtime.inputNames();
	}

	const std::vector<std::string>& ONNXTextEmbedder::outputNames() const {
		return impl->runtime.outputNames();
	}

	std::string ONNXTextEmbedder::normalizeFunctionName(std::string_view functionName) {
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
