#include "tracelib/detail/onnxTextRuntime.hpp"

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

	OnnxTextRuntime::OnnxTextRuntime(std::string modelPath, std::string tokenizerPath, std::string logId)
		: tokenizer(tokenizers::Tokenizer::FromBlobJSON(readFile(tokenizerPath))),
		env(ORT_LOGGING_LEVEL_WARNING, logId.c_str()),
		sessionOptions(),
		session(nullptr) {
			if (!tokenizer) {
				throw std::runtime_error("Failed to construct tokenizer from: " + tokenizerPath);
			}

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

	std::vector<int32_t> OnnxTextRuntime::encode(std::string_view text) const {
		std::vector<int32_t> tokenIds = tokenizer->Encode(std::string{text});
		if (tokenIds.empty()) {
			throw std::runtime_error("Tokenizer returned no token ids.");
		}
		return tokenIds;
	}

	std::vector<Ort::Value> OnnxTextRuntime::run(const std::vector<Int64TensorInput>& tensors) const {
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

	bool OnnxTextRuntime::hasInputName(std::string_view name) const {
		return std::find(inputNamesValue.begin(), inputNamesValue.end(), name) != inputNamesValue.end();
	}

	const std::vector<std::string>& OnnxTextRuntime::inputNames() const {
		return inputNamesValue;
	}

	const std::vector<std::string>& OnnxTextRuntime::outputNames() const {
		return outputNamesValue;
	}

}
