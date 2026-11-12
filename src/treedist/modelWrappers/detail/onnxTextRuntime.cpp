// ONNX Runtime utilities for text model tokenization and inference
// Author: Vladimir Hucovic
// FIT VUT 2026

#include "tracelib/treedist/modelWrappers/detail/onnxTextRuntime.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace tracelib::detail {
	namespace {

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

		const Int64TensorInput* findTensor(std::string_view name, const std::vector<Int64TensorInput>& tensors) {
			for (const Int64TensorInput& tensor : tensors) {
				if (tensor.name == name) {
					return &tensor;
				}
			}
			return nullptr;
		}

		int64_t detectPadTokenId(tokenizers::Tokenizer& tokenizer) {
			for (const char* token : {"[PAD]", "<pad>", "<|padding|>"}) {
				const int32_t id = tokenizer.TokenToId(token);
				if (id >= 0) {
					return static_cast<int64_t>(id);
				}
			}
			return 0;
		}

		std::vector<int64_t> copyAndPad(
				const std::vector<int32_t>& values,
				std::size_t maxSequenceLength,
				int64_t padValue
				) {
			std::vector<int64_t> result(maxSequenceLength, padValue);
			const std::size_t count = std::min(values.size(), maxSequenceLength);
			for (std::size_t index = 0; index < count; ++index) {
				result[index] = static_cast<int64_t>(values[index]);
			}
			return result;
		}

	}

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

	std::vector<int64_t> makePaddedInputIds(const std::vector<int32_t>& tokenIds, std::size_t maxSequenceLength) {
		std::vector<int64_t> inputIds(maxSequenceLength, 0);
		const std::size_t count = std::min(tokenIds.size(), maxSequenceLength);
		for (std::size_t index = 0; index < count; ++index) {
			inputIds[index] = static_cast<int64_t>(tokenIds[index]);
		}
		return inputIds;
	}

	std::vector<int64_t> makePaddedInputIds(const std::vector<int64_t>& tokenIds, std::size_t maxSequenceLength) {
		std::vector<int64_t> inputIds(maxSequenceLength, 0);
		const std::size_t count = std::min(tokenIds.size(), maxSequenceLength);
		std::copy_n(tokenIds.begin(), count, inputIds.begin());
		return inputIds;
	}

	std::vector<int64_t> makeAttentionMask(std::size_t tokenCount, std::size_t maxSequenceLength) {
		std::vector<int64_t> attentionMask(maxSequenceLength, 0);
		std::fill_n(attentionMask.begin(), std::min(tokenCount, maxSequenceLength), 1);
		return attentionMask;
	}

	ONNXTextRuntime::ONNXTextRuntime(std::string modelPath, std::string tokenizerPath, std::string logId)
		: tokenizer(tokenizers::Tokenizer::FromBlobJSON(readFile(tokenizerPath))),
		env(ORT_LOGGING_LEVEL_WARNING, logId.c_str()),
		sessionOptions(),
		session(nullptr) {
			if (!tokenizer) {
				throw std::runtime_error("Failed to construct tokenizer from: " + tokenizerPath);
			}
			padTokenIdValue = detectPadTokenId(*tokenizer);

			sessionOptions.SetIntraOpNumThreads(8);
			sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
			session = Ort::Session(env, modelPath.c_str(), sessionOptions);

			Ort::AllocatorWithDefaultOptions allocator{};
			inputNamesValue = getInputNames(session, allocator);
			outputNamesValue = getOutputNames(session, allocator);
			if (inputNamesValue.empty() || outputNamesValue.empty()) {
				throw std::runtime_error("Expected the ONNX model to have at least one input and one output.");
			}
		}

	std::vector<int32_t> ONNXTextRuntime::encode(std::string_view text) const {
		std::vector<int32_t> tokenIds = tokenizer->Encode(std::string{text});
		if (tokenIds.empty()) {
			throw std::runtime_error("Tokenizer returned no token ids.");
		}
		return tokenIds;
	}

	EncodedTextPair ONNXTextRuntime::encodePair(
			std::string_view left,
			std::string_view right,
			std::size_t maxSequenceLength
			) const {
		if (maxSequenceLength == 0) {
			throw std::invalid_argument("maxSequenceLength must be greater than zero.");
		}

		tokenizers::TokenizerPairEncoding encoded = tokenizer->EncodePair(std::string{left}, std::string{right});
		if (encoded.token_ids.empty()) {
			throw std::runtime_error("Tokenizer returned no token ids for text pair.");
		}
		if (!encoded.attention_mask.empty() && encoded.attention_mask.size() != encoded.token_ids.size()) {
			throw std::runtime_error("Tokenizer returned a pair attention mask with an unexpected length.");
		}
		if (!encoded.token_type_ids.empty() && encoded.token_type_ids.size() != encoded.token_ids.size()) {
			throw std::runtime_error("Tokenizer returned pair token type ids with an unexpected length.");
		}

		const std::size_t tokenCount = std::min(encoded.token_ids.size(), maxSequenceLength);
		EncodedTextPair result;
		result.inputIds = copyAndPad(encoded.token_ids, maxSequenceLength, padTokenIdValue);
		if (encoded.attention_mask.empty()) {
			result.attentionMask = makeAttentionMask(tokenCount, maxSequenceLength);
		} else {
			result.attentionMask = copyAndPad(encoded.attention_mask, maxSequenceLength, 0);
		}
		result.tokenTypeIds = copyAndPad(encoded.token_type_ids, maxSequenceLength, 0);
		result.hasNativeTokenTypeIds = !encoded.token_type_ids.empty();
		return result;
	}

	std::vector<Ort::Value> ONNXTextRuntime::run(const std::vector<Int64TensorInput>& tensors) const {
		Ort::MemoryInfo memoryInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

		std::vector<const char*> inputNamePointers;
		std::vector<Ort::Value> inputTensors;
		inputNamePointers.reserve(inputNamesValue.size());
		inputTensors.reserve(inputNamesValue.size());

		for (const std::string& name : inputNamesValue) {
			const Int64TensorInput* tensor = findTensor(name, tensors);
			if (tensor == nullptr) {
				throw std::runtime_error("Unsupported model input: " + name);
			}
			if (tensor->values == nullptr || tensor->values->empty()) {
				throw std::runtime_error("Input tensor is empty: " + name);
			}
			if (tensor->batchSize == 0) {
				throw std::runtime_error("Input tensor batch size is zero: " + name);
			}

			const std::vector<int64_t>& values = *tensor->values;
			const std::size_t sequenceLength = tensor->sequenceLength == 0 ? values.size() : tensor->sequenceLength;
			if (sequenceLength == 0) {
				throw std::runtime_error("Input tensor sequence length is zero: " + name);
			}
			if (values.size() != tensor->batchSize * sequenceLength) {
				throw std::runtime_error("Input tensor shape does not match flat values size: " + name);
			}

			const std::array<int64_t, 2> inputShape{
				static_cast<int64_t>(tensor->batchSize),
					static_cast<int64_t>(sequenceLength)
			};
			inputNamePointers.push_back(name.c_str());
			inputTensors.push_back(Ort::Value::CreateTensor<int64_t>(
						memoryInfo,
						const_cast<int64_t*>(values.data()),
						values.size(),
						inputShape.data(),
						inputShape.size()
						));
		}

		std::vector<const char*> outputNamePointers;
		outputNamePointers.reserve(outputNamesValue.size());
		for (const std::string& name : outputNamesValue) {
			outputNamePointers.push_back(name.c_str());
		}

		std::vector<Ort::Value> outputs = session.Run(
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
		return std::move(outputs);
	}

	bool ONNXTextRuntime::hasInputName(std::string_view name) const {
		return std::find(inputNamesValue.begin(), inputNamesValue.end(), name) != inputNamesValue.end();
	}

	int64_t ONNXTextRuntime::padTokenId() const {
		return padTokenIdValue;
	}

	const std::vector<std::string>& ONNXTextRuntime::inputNames() const {
		return inputNamesValue;
	}

	const std::vector<std::string>& ONNXTextRuntime::outputNames() const {
		return outputNamesValue;
	}

}
