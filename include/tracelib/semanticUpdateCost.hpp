#pragma once

#include <tracelib/apted/common.hpp>
#include <tracelib/callingContextTree.hpp>
#include <tracelib/nliDeberta.hpp>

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
	const tracelib::NliPrediction& prediction,
	SemanticUpdateCostModelConfig config = {}
);

namespace semantic_update_cost_detail {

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
		tracelib::OnnxNliDeberta& nliModel,
		SemanticUpdateCostModelConfig config = {}
	);

	LazySemanticUpdateCostCache(
		std::shared_ptr<tracelib::OnnxNliDeberta> nliModel,
		SemanticUpdateCostModelConfig config = {}
	);

	unsigned long updateCost(std::string_view leftName, std::string_view rightName);

private:
	std::string normalizedName(std::string_view name);

	std::shared_ptr<tracelib::OnnxNliDeberta> ownedNliModel_{};
	tracelib::OnnxNliDeberta* nliModel_ = nullptr;
	SemanticUpdateCostModelConfig config_{};
	std::unordered_map<std::string, std::string> normalizedNames_{};
	std::unordered_map<SemanticNamePair, unsigned long, SemanticNamePairHash> updateCosts_{};
};

template <class CachePtr>
auto makeLazySemanticAptedCostModel(CachePtr updateCosts, unsigned long insertDeleteCost) {
	return AptedCostModel{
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

} // namespace semantic_update_cost_detail

template <class NodeData>
auto makeSemanticUpdateCostModel(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree,
	tracelib::OnnxNliDeberta& nliModel,
	SemanticUpdateCostModelConfig config = {}
) {
	const unsigned long insertDeleteCost = config.insertDeleteCost;
	(void)leftTree;
	(void)rightTree;
	auto updateCosts = std::make_shared<semantic_update_cost_detail::LazySemanticUpdateCostCache>(
		nliModel,
		config
	);

	return semantic_update_cost_detail::makeLazySemanticAptedCostModel(std::move(updateCosts), insertDeleteCost);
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
	auto nliModel = std::make_shared<tracelib::OnnxNliDeberta>(
		modelPath,
		tokenizerPath,
		config.maxSequenceLength
	);
	auto updateCosts = std::make_shared<semantic_update_cost_detail::LazySemanticUpdateCostCache>(
		std::move(nliModel),
		config
	);

	return semantic_update_cost_detail::makeLazySemanticAptedCostModel(std::move(updateCosts), insertDeleteCost);
}
