#include "tracelib/functionNameEmbedding.hpp"

#include <onnxruntime_cxx_api.h>
#include <tokenizers_cpp.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <stdexcept>

namespace tracelib {
	namespace {

		std::string readFile(const std::string& path) {
			std::ifstream input(path, std::ios::binary);
			if (!input) {
				throw std::runtime_error("Failed to open file: " + path);
			}

			input.seekg(0, std::ios::end);
			const auto size = input.tellg();
			input.seekg(0, std::ios::beg);

			std::string data(static_cast<std::size_t>(size), '\0');
			input.read(data.data(), size);
			return data;
		}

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

		std::vector<std::string> getInputNames(Ort::Session& session, Ort::AllocatorWithDefaultOptions& allocator) {
			std::vector<std::string> names;
			names.reserve(session.GetInputCount());
			for (std::size_t index = 0; index < session.GetInputCount(); ++index) {
				names.emplace_back(session.GetInputNameAllocated(index, allocator).get());
			}
			return names;
		}

		std::vector<std::string> getOutputNames(Ort::Session& session, Ort::AllocatorWithDefaultOptions& allocator) {
			std::vector<std::string> names;
			names.reserve(session.GetOutputCount());
			for (std::size_t index = 0; index < session.GetOutputCount(); ++index) {
				names.emplace_back(session.GetOutputNameAllocated(index, allocator).get());
			}
			return names;
		}

		std::vector<int64_t> makeInputIds(const std::vector<int32_t>& tokenIds, std::size_t maxSequenceLength) {
			std::vector<int64_t> inputIds(maxSequenceLength, 0);
			const std::size_t count = std::min(tokenIds.size(), maxSequenceLength);
			for (std::size_t index = 0; index < count; ++index) {
				inputIds[index] = static_cast<int64_t>(tokenIds[index]);
			}
			return inputIds;
		}

		std::vector<int64_t> makeAttentionMask(std::size_t tokenCount, std::size_t maxSequenceLength) {
			std::vector<int64_t> attentionMask(maxSequenceLength, 0);
			std::fill_n(attentionMask.begin(), std::min(tokenCount, maxSequenceLength), 1);
			return attentionMask;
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

			if (tokenCount > 0.0F) {
				for (float& value : embedding) {
					value /= tokenCount;
				}
			}

			const float norm = std::sqrt(std::inner_product(embedding.begin(), embedding.end(), embedding.begin(), 0.0F));
			if (norm > 0.0F) {
				for (float& value : embedding) {
					value /= norm;
				}
			}

			return embedding;
		}

	}

	struct OnnxTextEmbedder::Impl {
		Impl(std::string modelPath, std::string tokenizerPath, std::size_t maxSequenceLength)
			: maxSequenceLength(maxSequenceLength),
			tokenizer(tokenizers::Tokenizer::FromBlobJSON(readFile(tokenizerPath))),
			env(ORT_LOGGING_LEVEL_WARNING, "tracelib_onxx_text_embedder"),
			sessionOptions(),
			session(nullptr) {
				if (this->maxSequenceLength == 0) {
					throw std::invalid_argument("maxSequenceLength must be greater than zero.");
				}
				if (!tokenizer) {
					throw std::runtime_error("Failed to construct tokenizer from: " + tokenizerPath);
				}

				sessionOptions.SetIntraOpNumThreads(1);
				sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
				session = Ort::Session(env, modelPath.c_str(), sessionOptions);

				Ort::AllocatorWithDefaultOptions allocator{};
				inputNames = getInputNames(session, allocator);
				outputNames = getOutputNames(session, allocator);
				if (inputNames.empty() || outputNames.empty()) {
					throw std::runtime_error("Expected the ONNX model to have at least one input and one output.");
				}
			}

		std::size_t maxSequenceLength;
		std::unique_ptr<tokenizers::Tokenizer> tokenizer;
		Ort::Env env;
		Ort::SessionOptions sessionOptions;
		Ort::Session session;
		std::vector<std::string> inputNames;
		std::vector<std::string> outputNames;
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
		const std::vector<int32_t> tokenIds = impl->tokenizer->Encode(std::string{text});
		if (tokenIds.empty()) {
			throw std::runtime_error("Tokenizer returned no token ids.");
		}

		std::vector<int64_t> inputIds = makeInputIds(tokenIds, impl->maxSequenceLength);
		std::vector<int64_t> attentionMask = makeAttentionMask(tokenIds.size(), impl->maxSequenceLength);
		std::vector<int64_t> tokenTypeIds(impl->maxSequenceLength, 0);
		const std::array<int64_t, 2> inputShape{1, static_cast<int64_t>(impl->maxSequenceLength)};

		Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
		std::unordered_map<std::string, Ort::Value> tensors;
		tensors.emplace(
				"input_ids",
				Ort::Value::CreateTensor<int64_t>(
					memoryInfo,
					inputIds.data(),
					inputIds.size(),
					inputShape.data(),
					inputShape.size()
					)
				);
		tensors.emplace(
				"attention_mask",
				Ort::Value::CreateTensor<int64_t>(
					memoryInfo,
					attentionMask.data(),
					attentionMask.size(),
					inputShape.data(),
					inputShape.size()
					)
				);
		tensors.emplace(
				"token_type_ids",
				Ort::Value::CreateTensor<int64_t>(
					memoryInfo,
					tokenTypeIds.data(),
					tokenTypeIds.size(),
					inputShape.data(),
					inputShape.size()
					)
				);

		std::vector<const char*> inputNamePointers;
		std::vector<Ort::Value> inputTensors;
		inputNamePointers.reserve(impl->inputNames.size());
		inputTensors.reserve(impl->inputNames.size());
		for (const std::string& name : impl->inputNames) {
			auto tensorIt = tensors.find(name);
			if (tensorIt == tensors.end()) {
				throw std::runtime_error("Unsupported model input: " + name);
			}
			inputNamePointers.push_back(name.c_str());
			inputTensors.push_back(std::move(tensorIt->second));
		}

		std::vector<const char*> outputNamePointers;
		outputNamePointers.reserve(impl->outputNames.size());
		for (const std::string& name : impl->outputNames) {
			outputNamePointers.push_back(name.c_str());
		}

		std::vector<Ort::Value> outputs = impl->session.Run(
				Ort::RunOptions{nullptr},
				inputNamePointers.data(),
				inputTensors.data(),
				inputTensors.size(),
				outputNamePointers.data(),
				outputNamePointers.size()
				);
		if (outputs.empty()) {
			throw std::runtime_error("ONNX Runtime returned no outputs.");
		}

		const auto shapeInfo = outputs.front().GetTensorTypeAndShapeInfo();
		const std::vector<int64_t> outputShape = shapeInfo.GetShape();
		if (outputShape.size() != 3 || outputShape[0] != 1 || outputShape[1] <= 0 || outputShape[2] <= 0) {
			throw std::runtime_error("Expected first ONNX output to have shape [1, sequence_length, hidden_dimension].");
		}

		const float* tokenEmbeddings = outputs.front().GetTensorData<float>();
		return meanPoolAndNormalize(
				tokenEmbeddings,
				attentionMask,
				static_cast<std::size_t>(outputShape[1]),
				static_cast<std::size_t>(outputShape[2])
				);
	}

	std::vector<float> OnnxTextEmbedder::embedFunctionName(std::string_view functionName) const {
		return embedText(normalizeFunctionName(functionName));
	}

	std::size_t OnnxTextEmbedder::maxSequenceLength() const {
		return impl->maxSequenceLength;
	}

	const std::vector<std::string>& OnnxTextEmbedder::inputNames() const {
		return impl->inputNames;
	}

	const std::vector<std::string>& OnnxTextEmbedder::outputNames() const {
		return impl->outputNames;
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
