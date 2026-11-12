// Semantic update cost computation using NLI model predictions
// Author: Vladimir Hucovic
// FIT VUT 2026

#pragma once

#include <tracelib/treedist/common.hpp>
#include <tracelib/treedist/modelWrappers/onnxNliDeberta.hpp>
#include <tracelib/callingContextTree.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

struct SemanticUpdateCostModelConfig {
	unsigned long insertDeleteCost = 1000UL;
	unsigned long maxUpdateCost = 3000UL;
	float contradictionDisqualifyThreshold = 0.5F;
	float entailmentCostGamma = 0.5F;
	std::size_t batchSize = 64;
	std::size_t maxSequenceLength = 64;
};

unsigned long computeSemanticUpdateCost(
	const tracelib::NLIPrediction& prediction,
	SemanticUpdateCostModelConfig config = {}
);

namespace semanticUpdateCostDetail {

struct SemanticNamePair {
	std::string first;
	std::string second;

	SemanticNamePair(std::string_view leftName, std::string_view rightName);
};

bool operator==(const SemanticNamePair& left, const SemanticNamePair& right);

struct SemanticNamePairHash {
	std::size_t operator()(const SemanticNamePair& pair) const noexcept;
};

class LazySemanticUpdateCostCache {
public:
	LazySemanticUpdateCostCache(
		tracelib::ONNXNLIDeberta& nliModel,
		SemanticUpdateCostModelConfig config = {}
	);

	LazySemanticUpdateCostCache(
		std::shared_ptr<tracelib::ONNXNLIDeberta> nliModel,
		SemanticUpdateCostModelConfig config = {}
	);

	unsigned long updateCost(std::string_view leftName, std::string_view rightName);

private:
	std::string normalizedName(std::string_view name);

	std::shared_ptr<tracelib::ONNXNLIDeberta> ownedNliModel{};
	tracelib::ONNXNLIDeberta* nliModelPtr = nullptr;
	SemanticUpdateCostModelConfig config{};
	std::unordered_map<std::string, std::string> normalizedNames{};
	std::unordered_map<SemanticNamePair, unsigned long, SemanticNamePairHash> updateCosts{};
};

template <class CachePtr>
auto makeLazySemanticCostModel(CachePtr updateCosts, unsigned long insertDeleteCost) {
	return CostModel{
		[insertDeleteCost](const auto&) -> unsigned long {
			return insertDeleteCost;
		},
		[insertDeleteCost](const auto&) -> unsigned long {
			return insertDeleteCost;
		},
		[updateCosts = std::move(updateCosts)](const auto& left, const auto& right) -> unsigned long {
			return updateCosts->updateCost(left.functionName, right.functionName);
		}
	};
}

} // namespace semanticUpdateCostDetail

template <class NodeData>
auto makeSemanticUpdateCostModel(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree,
	tracelib::ONNXNLIDeberta& nliModel,
	SemanticUpdateCostModelConfig config = {}
) {
	const unsigned long insertDeleteCost = config.insertDeleteCost;
	(void)leftTree;
	(void)rightTree;
	auto updateCosts = std::make_shared<semanticUpdateCostDetail::LazySemanticUpdateCostCache>(
		nliModel,
		config
	);

	return semanticUpdateCostDetail::makeLazySemanticCostModel(std::move(updateCosts), insertDeleteCost);
}

template <class NodeData>
auto makeSemanticUpdateCostModel(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree,
	const std::string& modelPath,
	const std::string& tokenizerPath,
	SemanticUpdateCostModelConfig config = {}
) {
	const unsigned long insertDeleteCost = config.insertDeleteCost;
	(void)leftTree;
	(void)rightTree;
	auto nliModel = std::make_shared<tracelib::ONNXNLIDeberta>(
		modelPath,
		tokenizerPath,
		config.maxSequenceLength
	);
	auto updateCosts = std::make_shared<semanticUpdateCostDetail::LazySemanticUpdateCostCache>(
		std::move(nliModel),
		config
	);

	return semanticUpdateCostDetail::makeLazySemanticCostModel(std::move(updateCosts), insertDeleteCost);
}
