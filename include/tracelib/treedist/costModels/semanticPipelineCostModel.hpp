// Pipeline cost model combining semantic and syntactic function name similarity
// Author: Vladimir Hucovic
// FIT VUT 2026

#pragma once

#include <tracelib/treedist/common.hpp>
#include <tracelib/callingContextTree.hpp>

#include <memory>
#include <string_view>
#include <unordered_set>

struct FunctionNamePresence {
	std::unordered_set<std::string_view> leftNames;
	std::unordered_set<std::string_view> rightNames;
};

template <class NodeData>
FunctionNamePresence collectFunctionNamePresence(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree
) {
	FunctionNamePresence presence{};
	for(auto it = leftTree.preOrderBegin(); it != leftTree.preOrderEnd(); ++it) {
		CCTNode<NodeData>* node = *it;
		if(node != nullptr) {
			presence.leftNames.emplace(node->functionName);
		}
	}
	for(auto it = rightTree.preOrderBegin(); it != rightTree.preOrderEnd(); ++it) {
		CCTNode<NodeData>* node = *it;
		if(node != nullptr) {
			presence.rightNames.emplace(node->functionName);
		}
	}
	return presence;
}

struct PresenceCostModelConfig {
	unsigned long baseCost = 1UL;
};

template <class NodeData>
auto makePresenceCostModel(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree,
	PresenceCostModelConfig config = {}
) {
	auto presence = std::make_shared<FunctionNamePresence>(
		collectFunctionNamePresence(leftTree, rightTree)
	);
	const unsigned long baseCost = config.baseCost;
	auto insertDelete = [baseCost](const CCTNode<NodeData>& node) -> unsigned long {
		return baseCost;
	};

	return CostModel{
		insertDelete,
		insertDelete,
		[presence](const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) -> unsigned long {
			if(sameNodeLabel(left, right)) {
				return 0UL;
			}
			const bool rightExistsInLeft = presence->leftNames.count(right.functionName) > 0;
			const bool leftExistsInRight = presence->rightNames.count(left.functionName) > 0;
			if(rightExistsInLeft || leftExistsInRight) {
				return left.subtreeSize + right.subtreeSize + 1;
			}
			return 1UL;
		}
	};
}

#include <tracelib/treedist/modelWrappers/onnxTextEmbedder.hpp>
#include <tracelib/treedist/modelWrappers/onnxNliDeberta.hpp>
#include <tracelib/treedist/costModels/levenshteinFunctionNameCost.hpp>

#include <algorithm>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// --- Shared embedding infrastructure ---

inline std::vector<std::string> splitIntoSortedWords(std::string_view functionName) {
	std::string normalized = tracelib::ONNXTextEmbedder::normalizeFunctionName(functionName);
	std::vector<std::string> words;
	std::istringstream stream{normalized};
	std::string word;
	while(stream >> word) {
		words.push_back(std::move(word));
	}
	std::sort(words.begin(), words.end());
	return words;
}

inline bool isWordSubset(const std::vector<std::string>& a, const std::vector<std::string>& b) {
	if(a.size() == b.size()) {
		return false;
	}
	if(a.size() < b.size()) {
		return std::includes(b.begin(), b.end(), a.begin(), a.end());
	}
	return std::includes(a.begin(), a.end(), b.begin(), b.end());
}

inline bool isMajorityContained(const std::vector<std::string>& a, const std::vector<std::string>& b) {
	const auto& smaller = a.size() <= b.size() ? a : b;
	const auto& larger  = a.size() <= b.size() ? b : a;
	if(smaller.empty()) return false;
	std::size_t matchCount = 0;
	for(const auto& word : smaller) {
		if(std::binary_search(larger.begin(), larger.end(), word)) {
			++matchCount;
		}
	}
	return matchCount * 2 > smaller.size();
}

struct SemanticPipelineState {
	std::unordered_set<std::string_view> leftNames;
	std::unordered_set<std::string_view> rightNames;
	std::unordered_map<std::string, std::vector<float>> embeddings;
	std::unordered_map<std::string, std::vector<std::string>> wordSets;
};

template <class NodeData>
SemanticPipelineState buildSemanticPipelineState(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree,
	tracelib::ONNXTextEmbedder& embedder
) {
	SemanticPipelineState state{};
	for(auto it = leftTree.preOrderBegin(); it != leftTree.preOrderEnd(); ++it) {
		CCTNode<NodeData>* node = *it;
		if(node != nullptr) {
			state.leftNames.emplace(node->functionName);
		}
	}
	for(auto it = rightTree.preOrderBegin(); it != rightTree.preOrderEnd(); ++it) {
		CCTNode<NodeData>* node = *it;
		if(node != nullptr) {
			state.rightNames.emplace(node->functionName);
		}
	}

	std::vector<std::string_view> uniqueNames;
	for(std::string_view name : state.leftNames) {
		if(state.rightNames.count(name) == 0) {
			uniqueNames.push_back(name);
		}
	}
	for(std::string_view name : state.rightNames) {
		if(state.leftNames.count(name) == 0) {
			uniqueNames.push_back(name);
		}
	}

	if(!uniqueNames.empty()) {
		//std::cerr << "[SemanticPipeline] Embedding " << uniqueNames.size() << " unique names:\n";
		for(std::string_view name : uniqueNames) {
			//std::cerr << "  - \"" << name << "\"\n";
		}
		std::vector<std::vector<float>> vectors = embedder.embedFunctionNames(uniqueNames);
		for(std::size_t i = 0; i < uniqueNames.size(); ++i) {
			state.embeddings.emplace(std::string{uniqueNames[i]}, std::move(vectors[i]));
		}
	}

	for(std::string_view name : uniqueNames) {
		state.wordSets.emplace(std::string{name}, splitIntoSortedWords(name));
	}

	return state;
}

// Model 1: Word containment + Levenshtein

struct WordLevCostConfig {
	unsigned long baseCost = 1UL;
	float levenshteinThreshold = 0.4F;
};

struct WordLevState {
	std::unordered_set<std::string_view> leftNames;
	std::unordered_set<std::string_view> rightNames;
	std::unordered_map<std::string, std::vector<std::string>> wordSets;
	std::unordered_map<std::string, std::string> normalizedNameCache;

	const std::string& getNormalizedName(const std::string& name) {
		auto it = normalizedNameCache.find(name);
		if(it != normalizedNameCache.end()) {
			return it->second;
		}
		auto [inserted, _] = normalizedNameCache.emplace(
			name, tracelib::ONNXTextEmbedder::normalizeFunctionName(name)
		);
		return inserted->second;
	}
};

template <class NodeData>
WordLevState buildWordLevState(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree
) {
	WordLevState state{};
	for(auto it = leftTree.preOrderBegin(); it != leftTree.preOrderEnd(); ++it) {
		CCTNode<NodeData>* node = *it;
		if(node != nullptr) {
			state.leftNames.emplace(node->functionName);
		}
	}
	for(auto it = rightTree.preOrderBegin(); it != rightTree.preOrderEnd(); ++it) {
		CCTNode<NodeData>* node = *it;
		if(node != nullptr) {
			state.rightNames.emplace(node->functionName);
		}
	}

	for(std::string_view name : state.leftNames) {
		if(state.rightNames.count(name) == 0) {
			state.wordSets.emplace(std::string{name}, splitIntoSortedWords(name));
			state.normalizedNameCache.emplace(
				std::string{name},
				tracelib::ONNXTextEmbedder::normalizeFunctionName(name)
			);
		}
	}
	for(std::string_view name : state.rightNames) {
		if(state.leftNames.count(name) == 0) {
			state.wordSets.emplace(std::string{name}, splitIntoSortedWords(name));
			state.normalizedNameCache.emplace(
				std::string{name},
				tracelib::ONNXTextEmbedder::normalizeFunctionName(name)
			);
		}
	}

	return state;
}

template <class NodeData>
auto makeWordLevCostModel(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree,
	WordLevCostConfig config = {}
) {
	auto state = std::make_shared<WordLevState>(
		buildWordLevState(leftTree, rightTree)
	);
	const unsigned long baseCost = config.baseCost;
	const float levThreshold = config.levenshteinThreshold;
	auto insertDelete = [baseCost](const CCTNode<NodeData>& node) -> unsigned long {
		return baseCost;
	};

	return CostModel{
		insertDelete,
		insertDelete,
		[state, levThreshold](const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) -> unsigned long {
			if(sameNodeLabel(left, right)) {
				return 0UL;
			}
			const unsigned long maxCost = left.subtreeSize + right.subtreeSize + 1;
			const bool rightExistsInLeft = state->leftNames.count(right.functionName) > 0;
			const bool leftExistsInRight = state->rightNames.count(left.functionName) > 0;
			if(rightExistsInLeft || leftExistsInRight) {
				return maxCost;
			}

			// Gate 1: majority word containment
			auto leftWords = state->wordSets.find(left.functionName);
			auto rightWords = state->wordSets.find(right.functionName);
			if(leftWords != state->wordSets.end() && rightWords != state->wordSets.end()) {
				const auto& smaller = leftWords->second.size() <= rightWords->second.size()
					? leftWords->second : rightWords->second;
				const auto& larger = leftWords->second.size() <= rightWords->second.size()
					? rightWords->second : leftWords->second;
				if(!smaller.empty()) {
					std::size_t matchCount = 0;
					for(const auto& word : smaller) {
						if(std::binary_search(larger.begin(), larger.end(), word)) {
							++matchCount;
						}
					}
					if(matchCount * 2 > smaller.size()) {
						const float score = static_cast<float>(matchCount) / static_cast<float>(smaller.size());
						return static_cast<unsigned long>(
							static_cast<float>(maxCost) - score * (static_cast<float>(maxCost) - 1.0F)
						);
					}
				}
			}

			// Gate 2: Levenshtein ratio
			const std::string& leftNorm = state->getNormalizedName(left.functionName);
			const std::string& rightNorm = state->getNormalizedName(right.functionName);
			const std::size_t maxLen = std::max(leftNorm.size(), rightNorm.size());
			if(maxLen > 0) {
				const unsigned long dist = computeLevenshteinDistance(leftNorm, rightNorm);
				const float ratio = static_cast<float>(dist) / static_cast<float>(maxLen);
				if(ratio < levThreshold) {
					const float score = 1.0F - ratio;
					return static_cast<unsigned long>(
						static_cast<float>(maxCost) - score * (static_cast<float>(maxCost) - 1.0F)
					);
				}
			}

			return maxCost;
		}
	};
}

// Model 2: Word containment + Levenshtein + Embedding

struct WordLevEmbCostConfig {
	unsigned long baseCost = 1UL;
	float levenshteinThreshold = 0.4F;
	float embeddingThreshold = 0.6F;
};

template <class NodeData>
auto makeWordLevEmbCostModel(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree,
	tracelib::ONNXTextEmbedder& embedder,
	WordLevEmbCostConfig config = {}
) {
	auto state = std::make_shared<SemanticPipelineState>(
		buildSemanticPipelineState(leftTree, rightTree, embedder)
	);
	const unsigned long baseCost = config.baseCost;
	const float levThreshold = config.levenshteinThreshold;
	const float embThreshold = config.embeddingThreshold;
	auto insertDelete = [baseCost](const CCTNode<NodeData>& node) -> unsigned long {
		return baseCost;
	};

	return CostModel{
		insertDelete,
		insertDelete,
		[state, levThreshold, embThreshold](const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) -> unsigned long {
			if(sameNodeLabel(left, right)) {
				return 0UL;
			}
			const unsigned long maxCost = left.subtreeSize + right.subtreeSize + 1;
			const bool rightExistsInLeft = state->leftNames.count(right.functionName) > 0;
			const bool leftExistsInRight = state->rightNames.count(left.functionName) > 0;
			if(rightExistsInLeft || leftExistsInRight) {
				return maxCost;
			}

			// Gate 1: majority word containment
			auto leftWords = state->wordSets.find(left.functionName);
			auto rightWords = state->wordSets.find(right.functionName);
			if(leftWords != state->wordSets.end() && rightWords != state->wordSets.end()) {
				const auto& smaller = leftWords->second.size() <= rightWords->second.size()
					? leftWords->second : rightWords->second;
				const auto& larger = leftWords->second.size() <= rightWords->second.size()
					? rightWords->second : leftWords->second;
				if(!smaller.empty()) {
					std::size_t matchCount = 0;
					for(const auto& word : smaller) {
						if(std::binary_search(larger.begin(), larger.end(), word)) {
							++matchCount;
						}
					}
					if(matchCount * 2 > smaller.size()) {
						const float score = static_cast<float>(matchCount) / static_cast<float>(smaller.size());
						return static_cast<unsigned long>(
							static_cast<float>(maxCost) - score * (static_cast<float>(maxCost) - 1.0F)
						);
					}
				}
			}

			// Gate 2: Levenshtein ratio
			const std::string leftNorm = tracelib::ONNXTextEmbedder::normalizeFunctionName(left.functionName);
			const std::string rightNorm = tracelib::ONNXTextEmbedder::normalizeFunctionName(right.functionName);
			const std::size_t maxLen = std::max(leftNorm.size(), rightNorm.size());
			if(maxLen > 0) {
				const unsigned long dist = computeLevenshteinDistance(leftNorm, rightNorm);
				const float ratio = static_cast<float>(dist) / static_cast<float>(maxLen);
				if(ratio < levThreshold) {
					const float score = 1.0F - ratio;
					return static_cast<unsigned long>(
						static_cast<float>(maxCost) - score * (static_cast<float>(maxCost) - 1.0F)
					);
				}
			}

			// Gate 3: embedding cosine similarity
			auto leftIt = state->embeddings.find(left.functionName);
			auto rightIt = state->embeddings.find(right.functionName);
			if(leftIt != state->embeddings.end() && rightIt != state->embeddings.end()) {
				const float sim = tracelib::cosineSimilarity(leftIt->second, rightIt->second);
				if(sim >= embThreshold) {
					return static_cast<unsigned long>(
						static_cast<float>(maxCost) - sim * (static_cast<float>(maxCost) - 1.0F)
					);
				}
			}

			return maxCost;
		}
	};
}

struct NliPipelineState {
	std::unordered_set<std::string_view> leftNames;
	std::unordered_set<std::string_view> rightNames;
	std::unordered_map<std::string, std::vector<float>> embeddings;

	tracelib::ONNXNLIDeberta* nliModel = nullptr;
	std::unordered_map<std::string, std::string> normalizedNameCache;
	std::unordered_map<std::string, float> nliScoreCache;
	std::unordered_map<std::string, std::vector<std::string>> wordSets;

	const std::string& getNormalizedName(const std::string& name) {
		auto it = normalizedNameCache.find(name);
		if(it != normalizedNameCache.end()) {
			return it->second;
		}
		auto [inserted, _] = normalizedNameCache.emplace(
			name, tracelib::ONNXTextEmbedder::normalizeFunctionName(name)
		);
		return inserted->second;
	}

	float getNliScore(const std::string& leftName, const std::string& rightName) {
		std::string key = leftName < rightName
			? leftName + '\0' + rightName
			: rightName + '\0' + leftName;
		auto it = nliScoreCache.find(key);
		if(it != nliScoreCache.end()) {
			return it->second;
		}
		const std::string& leftNorm = getNormalizedName(leftName);
		const std::string& rightNorm = getNormalizedName(rightName);
		const std::string leftPremise = "The function performs " + leftNorm;
		const std::string rightHypothesis = "The function performs " + rightNorm;
		tracelib::NLIPrediction pred = nliModel->predict(leftPremise, rightHypothesis);
		const float denom = pred.entailment + pred.contradiction;
		const float score = denom > 0.0F ? pred.entailment / denom : 0.5F;
		//std::cerr << "[NLI] \"" << leftName << "\" vs \"" << rightName
		//          << "\" E=" << pred.entailment << " C=" << pred.contradiction
		//          << " N=" << pred.neutral << " score=" << score << "\n";
		nliScoreCache.emplace(std::move(key), score);
		return score;
	}
};

inline void precomputeNliScores(
	NliPipelineState& state,
	float embeddingGateThreshold,
	float levenshteinThreshold = -1.0F,
	bool useMajorityGate = false
) {
	std::vector<std::string> leftOnly;
	std::vector<std::string> rightOnly;
	for(const auto& name : state.leftNames) {
		if(state.rightNames.count(name) == 0) {
			leftOnly.emplace_back(name);
		}
	}
	for(const auto& name : state.rightNames) {
		if(state.leftNames.count(name) == 0) {
			rightOnly.emplace_back(name);
		}
	}

	struct PendingPair {
		std::string leftName;
		std::string rightName;
		std::string premise;
		std::string hypothesis;
	};
	std::vector<PendingPair> pending;

	for(const auto& leftName : leftOnly) {
		for(const auto& rightName : rightOnly) {
			bool gatePass = false;

			if(useMajorityGate) {
				auto leftWords = state.wordSets.find(leftName);
				auto rightWords = state.wordSets.find(rightName);
				if(leftWords != state.wordSets.end() && rightWords != state.wordSets.end()) {
					if(isMajorityContained(leftWords->second, rightWords->second)) {
						gatePass = true;
					}
				}
			}

			if(!gatePass && levenshteinThreshold >= 0.0F) {
				const std::string& leftNorm = state.getNormalizedName(leftName);
				const std::string& rightNorm = state.getNormalizedName(rightName);
				const std::size_t maxLen = std::max(leftNorm.size(), rightNorm.size());
				if(maxLen > 0) {
					const unsigned long dist = computeLevenshteinDistance(leftNorm, rightNorm);
					const float ratio = static_cast<float>(dist) / static_cast<float>(maxLen);
					if(ratio < levenshteinThreshold) {
						gatePass = true;
					}
				}
			}

			if(!gatePass) {
				auto leftIt = state.embeddings.find(leftName);
				auto rightIt = state.embeddings.find(rightName);
				if(leftIt != state.embeddings.end() && rightIt != state.embeddings.end()) {
					const float sim = tracelib::cosineSimilarity(leftIt->second, rightIt->second);
					if(sim >= embeddingGateThreshold) {
						gatePass = true;
					}
				}
			}

			if(gatePass) {
				const std::string& leftNorm = state.getNormalizedName(leftName);
				const std::string& rightNorm = state.getNormalizedName(rightName);
				pending.push_back(PendingPair{
					leftName, rightName,
					"The function performs " + leftNorm,
					"The function performs " + rightNorm
				});
			}
		}
	}

	if(pending.empty()) {
		//std::cerr << "[NLI] Batch-precomputed 0 scores\n";
		return;
	}

	std::vector<tracelib::NLITextPair> batch;
	batch.reserve(pending.size());
	for(const auto& p : pending) {
		batch.push_back(tracelib::NLITextPair{p.premise, p.hypothesis});
	}

	std::vector<tracelib::NLIPrediction> predictions = state.nliModel->predictBatch(batch);

	for(std::size_t i = 0; i < pending.size(); ++i) {
		const auto& p = pending[i];
		const auto& pred = predictions[i];
		const float denom = pred.entailment + pred.contradiction;
		const float score = denom > 0.0F ? pred.entailment / denom : 0.5F;
		std::string key = p.leftName < p.rightName
			? p.leftName + '\0' + p.rightName
			: p.rightName + '\0' + p.leftName;
		//std::cerr << "[NLI] \"" << p.leftName << "\" vs \"" << p.rightName
		//          << "\" E=" << pred.entailment << " C=" << pred.contradiction
		//         << " N=" << pred.neutral << " score=" << score << "\n";
		state.nliScoreCache.emplace(std::move(key), score);
	}
	//std::cerr << "[NLI] Batch-precomputed " << pending.size() << " scores\n";
}

// Model 3: Cascade NLI (majority-containment -> Levenshtein -> embedding -> NLI)

struct CascadeNliCostConfig {
	unsigned long baseCost = 1UL;
	float levenshteinThreshold = 0.4F;
	float embeddingGateThreshold = 0.6F;
};

template <class NodeData>
auto makeCascadeNliCostModel(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree,
	tracelib::ONNXTextEmbedder& embedder,
	tracelib::ONNXNLIDeberta& nliModel,
	CascadeNliCostConfig config = {}
) {
	auto baseState = buildSemanticPipelineState(leftTree, rightTree, embedder);
	auto state = std::make_shared<NliPipelineState>(NliPipelineState{
		std::move(baseState.leftNames),
		std::move(baseState.rightNames),
		std::move(baseState.embeddings),
		&nliModel,
		{},
		{},
		std::move(baseState.wordSets)
	});
	const unsigned long baseCost = config.baseCost;
	const float levThreshold = config.levenshteinThreshold;
	const float embThreshold = config.embeddingGateThreshold;

	precomputeNliScores(*state, embThreshold, levThreshold, true);

	auto insertDelete = [baseCost](const CCTNode<NodeData>& node) -> unsigned long {
		return baseCost;
	};

	return CostModel{
		insertDelete,
		insertDelete,
		[state, levThreshold, embThreshold](const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) -> unsigned long {
			if(sameNodeLabel(left, right)) {
				return 0UL;
			}
			const unsigned long maxCost = left.subtreeSize + right.subtreeSize + 1;
			const bool rightExistsInLeft = state->leftNames.count(right.functionName) > 0;
			const bool leftExistsInRight = state->rightNames.count(left.functionName) > 0;
			if(rightExistsInLeft || leftExistsInRight) {
				return maxCost;
			}

			bool gatePass = false;

			// Gate 1: majority word containment
			auto leftWords = state->wordSets.find(left.functionName);
			auto rightWords = state->wordSets.find(right.functionName);
			if(leftWords != state->wordSets.end() && rightWords != state->wordSets.end()) {
				if(isMajorityContained(leftWords->second, rightWords->second)) {
					gatePass = true;
				}
			}

			// Gate 2: Levenshtein on normalized names
			if(!gatePass) {
				const std::string& leftNorm = state->getNormalizedName(left.functionName);
				const std::string& rightNorm = state->getNormalizedName(right.functionName);
				const std::size_t maxLen = std::max(leftNorm.size(), rightNorm.size());
				if(maxLen > 0) {
					const unsigned long dist = computeLevenshteinDistance(leftNorm, rightNorm);
					const float ratio = static_cast<float>(dist) / static_cast<float>(maxLen);
					if(ratio < levThreshold) {
						gatePass = true;
					}
				}
			}

			// Gate 3: embedding cosine similarity
			if(!gatePass) {
				auto leftIt = state->embeddings.find(left.functionName);
				auto rightIt = state->embeddings.find(right.functionName);
				if(leftIt != state->embeddings.end() && rightIt != state->embeddings.end()) {
					const float sim = tracelib::cosineSimilarity(leftIt->second, rightIt->second);
					if(sim >= embThreshold) {
						gatePass = true;
					}
				}
			}

			if(!gatePass) {
				return maxCost;
			}

			const float score = state->getNliScore(left.functionName, right.functionName);
			const auto cost = static_cast<unsigned long>(
				static_cast<float>(maxCost) - score * (static_cast<float>(maxCost) - 1.0F)
			);
			return cost;
		}
	};
}
