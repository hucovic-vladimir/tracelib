#pragma once

#include <tracelib/apted/common.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

struct LevenshteinFunctionNameCostModelConfig {
	unsigned long insertDeleteCost = 100UL;
	unsigned long maxUpdateCost = std::numeric_limits<unsigned long>::max();
	long double replaceThreshold = 0.5L;
};

struct PrecomputedFunctionNameUpdateCosts {
	std::unordered_map<std::string_view, std::size_t> indexByName{};
	std::vector<unsigned long> values{};
	std::size_t dimension = 0;

	unsigned long lookupByIndex(std::size_t leftIndex, std::size_t rightIndex) const {
		return values.at(leftIndex * dimension + rightIndex);
	}
};

inline unsigned long computeLevenshteinDistance(std::string_view left, std::string_view right) {
	if(left.size() > right.size()) {
		std::swap(left, right);
	}

	std::vector<unsigned long> previous(right.size() + 1);
	std::vector<unsigned long> current(right.size() + 1);
	std::iota(previous.begin(), previous.end(), 0UL);

	for(std::size_t leftIndex = 0; leftIndex < left.size(); ++leftIndex) {
		current[0] = static_cast<unsigned long>(leftIndex + 1);
		for(std::size_t rightIndex = 0; rightIndex < right.size(); ++rightIndex) {
			const unsigned long substitutionCost = left[leftIndex] == right[rightIndex] ? 0UL : 1UL;
			current[rightIndex + 1] = std::min(
				{
					previous[rightIndex + 1] + 1UL,
					current[rightIndex] + 1UL,
					previous[rightIndex] + substitutionCost
				}
			);
		}
		std::swap(previous, current);
	}

	return previous.back();
}

inline unsigned long scaleNormalizedNameDistanceCost(
	unsigned long distance,
	std::size_t maxLength,
	unsigned long maxCost
) {
	if(distance == 0 || maxLength == 0 || maxCost == 0) {
		return 0UL;
	}
	return (distance * maxCost + static_cast<unsigned long>(maxLength) - 1UL) /
		static_cast<unsigned long>(maxLength);
}

inline long double computeRelativeLengthGap(std::size_t leftLength, std::size_t rightLength) {
	const std::size_t maxLength = std::max(leftLength, rightLength);
	if(maxLength == 0) {
		return 0.0L;
	}
	const std::size_t minLength = std::min(leftLength, rightLength);
	return static_cast<long double>(maxLength - minLength) / static_cast<long double>(maxLength);
}

inline unsigned long computeLevenshteinFunctionNameUpdateCost(
	std::string_view leftName,
	std::string_view rightName,
	LevenshteinFunctionNameCostModelConfig config = {}
) {
	const unsigned long insertDeleteCost = config.insertDeleteCost;
	const unsigned long replacementCost = insertDeleteCost + insertDeleteCost;
	const unsigned long maxUpdateCost =
		replacementCost == 0UL ? 0UL : std::min(config.maxUpdateCost, replacementCost - 1UL);
	const long double replaceThreshold = std::clamp(config.replaceThreshold, 0.0L, 1.0L);

	if(leftName == rightName) {
		return 0UL;
	}

	const std::size_t leftLength = leftName.size();
	const std::size_t rightLength = rightName.size();
	const std::size_t maxLength = std::max(leftLength, rightLength);
	const long double lengthGapRatio = computeRelativeLengthGap(leftLength, rightLength);
	if(lengthGapRatio >= replaceThreshold) {
		return replacementCost;
	}

	const unsigned long distance = computeLevenshteinDistance(leftName, rightName);
	const long double normalizedDistance =
		maxLength == 0 ? 0.0L : static_cast<long double>(distance) / static_cast<long double>(maxLength);
	if(normalizedDistance >= replaceThreshold) {
		return replacementCost;
	}
	if(maxUpdateCost == 0UL || replaceThreshold <= 0.0L) {
		return replacementCost;
	}

	const long double scaledDistance =
		(normalizedDistance / replaceThreshold) * static_cast<long double>(maxUpdateCost);
	return std::min(
		maxUpdateCost,
		static_cast<unsigned long>(std::ceil(scaledDistance))
	);
}

inline auto makeLevenshteinFunctionNameCostModel(
	LevenshteinFunctionNameCostModelConfig config = {}
) {
	const unsigned long insertDeleteCost = config.insertDeleteCost;

	return AptedCostModel{
		[insertDeleteCost](const auto&) -> unsigned long {
			return insertDeleteCost;
		},
		[insertDeleteCost](const auto&) -> unsigned long {
			return insertDeleteCost;
		},
		[config](const auto& left, const auto& right) -> unsigned long {
			return computeLevenshteinFunctionNameUpdateCost(
				std::string_view{left.functionName},
				std::string_view{right.functionName},
				config
			);
		}
	};
}

template <class NodeData>
void collectUniqueFunctionNames(
	CCTree<NodeData>& tree,
	std::unordered_map<std::string_view, std::size_t>& indexByName,
	std::vector<std::string_view>& names
) {
	for(auto it = tree.preOrderBegin(); it != tree.preOrderEnd(); ++it) {
		CCTNode<NodeData>* node = *it;
		if(node == nullptr) {
			continue;
		}

		const std::string_view name{node->functionName};
		if(indexByName.contains(name)) {
			continue;
		}
		indexByName.emplace(name, names.size());
		names.push_back(name);
	}
}

template <class NodeData>
std::vector<std::size_t> buildFunctionNameIndexByPostOrder(
	CCTree<NodeData>& tree,
	const PrecomputedFunctionNameUpdateCosts& table
) {
	std::vector<std::size_t> nameIndexByPostOrder(tree.getNumberOfNodes(), 0U);
	for(auto it = tree.postOrderBegin(); it != tree.postOrderEnd(); ++it) {
		CCTNode<NodeData>* node = *it;
		if(node == nullptr) {
			continue;
		}
		const auto nameIt = table.indexByName.find(std::string_view{node->functionName});
		if(nameIt == table.indexByName.end()) {
			throw std::out_of_range("Missing precomputed Levenshtein cost for function name.");
		}
		nameIndexByPostOrder[node->postOrderId] = nameIt->second;
	}
	return nameIndexByPostOrder;
}

template <class NodeData>
PrecomputedFunctionNameUpdateCosts precomputeLevenshteinFunctionNameUpdateCosts(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree,
	LevenshteinFunctionNameCostModelConfig config = {}
) {
	PrecomputedFunctionNameUpdateCosts table{};
	std::vector<std::string_view> names{};
	collectUniqueFunctionNames(leftTree, table.indexByName, names);
	collectUniqueFunctionNames(rightTree, table.indexByName, names);

	table.dimension = names.size();
	table.values.assign(table.dimension * table.dimension, 0UL);
	for(std::size_t leftIndex = 0; leftIndex < table.dimension; ++leftIndex) {
		table.values[leftIndex * table.dimension + leftIndex] = 0UL;
		for(std::size_t rightIndex = leftIndex + 1; rightIndex < table.dimension; ++rightIndex) {
			const unsigned long cost = computeLevenshteinFunctionNameUpdateCost(
				names[leftIndex],
				names[rightIndex],
				config
			);
			table.values[leftIndex * table.dimension + rightIndex] = cost;
			table.values[rightIndex * table.dimension + leftIndex] = cost;
		}
	}

	return table;
}

template <class NodeData>
auto makeLevenshteinFunctionNameCostModel(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree,
	LevenshteinFunctionNameCostModelConfig config = {}
) {
	const unsigned long insertDeleteCost = config.insertDeleteCost;
	leftTree.assignPostOrderIds();
	rightTree.assignPostOrderIds();
	auto precomputedCosts = std::make_shared<PrecomputedFunctionNameUpdateCosts>(
		precomputeLevenshteinFunctionNameUpdateCosts(leftTree, rightTree, config)
	);
	auto leftNameIndexByPostOrder = std::make_shared<std::vector<std::size_t>>(
		buildFunctionNameIndexByPostOrder(leftTree, *precomputedCosts)
	);
	auto rightNameIndexByPostOrder = std::make_shared<std::vector<std::size_t>>(
		buildFunctionNameIndexByPostOrder(rightTree, *precomputedCosts)
	);

	return AptedCostModel{
		[insertDeleteCost](const auto&) -> unsigned long {
			return insertDeleteCost;
		},
		[insertDeleteCost](const auto&) -> unsigned long {
			return insertDeleteCost;
		},
		[precomputedCosts, leftNameIndexByPostOrder, rightNameIndexByPostOrder](
			const auto& left,
			const auto& right
		) -> unsigned long {
			// The inner TED loops call updateCost extremely often. Looking up function
			// names in an unordered_map<string_view,...> here still hashes and compares
			// strings on every call, which dominated runtime. We precompute one stable
			// name id per node (indexed by postorder) so the hot path becomes a single
			// matrix lookup into the already precomputed rename-cost table.
			const std::size_t leftIndex = leftNameIndexByPostOrder->at(left.postOrderId);
			const std::size_t rightIndex = rightNameIndexByPostOrder->at(right.postOrderId);
			return precomputedCosts->lookupByIndex(leftIndex, rightIndex);
		}
	};
}
