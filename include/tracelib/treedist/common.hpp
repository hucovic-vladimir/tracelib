// Common type definitions and concepts for tree edit distance cost models
// Author: Vladimir Hucovic
// FIT VUT 2026

#ifndef TRACELIB_TREEDIST_COMMON_HPP
#define TRACELIB_TREEDIST_COMMON_HPP

#include <tracelib/callingContextTree.hpp>
#include <tracelib/treedist/tedEnums.hpp>

#include <concepts>
#include <functional>
#include <string_view>
#include <unordered_map>

template<class NodeData>
using EditOperation = Operation<CCTNode<NodeData>>;

template<class InsertCostFn, class DeleteCostFn, class UpdateCostFn>
struct CostModel {
	InsertCostFn insertCost;
	DeleteCostFn deleteCost;
	UpdateCostFn updateCost;
};

template<class InsertCostFn, class DeleteCostFn, class UpdateCostFn>
CostModel(InsertCostFn, DeleteCostFn, UpdateCostFn) -> CostModel<InsertCostFn, DeleteCostFn, UpdateCostFn>;

template<class NodeData, class CostModel>
concept CostModelFor = requires(
	const CostModel& costModel,
	const CCTNode<NodeData>& left,
	const CCTNode<NodeData>& right
) {
	{ std::invoke(costModel.insertCost, right) } -> std::convertible_to<unsigned long>;
	{ std::invoke(costModel.deleteCost, left) } -> std::convertible_to<unsigned long>;
	{ std::invoke(costModel.updateCost, left, right) } -> std::convertible_to<unsigned long>;
};

template <class NodeData>
inline bool sameNodeLabel(const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) {
	if(left.functionNameId != 0U && right.functionNameId != 0U) {
		return left.functionNameId == right.functionNameId;
	}
	return left.functionName == right.functionName;
}

template <class NodeData>
void assignFunctionNameIds(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree
) {
	std::unordered_map<std::string_view, unsigned int> idsByName{};
	unsigned int nextId = 1U;
	auto assignTree = [&](CCTree<NodeData>& tree) {
		for(auto it = tree.preOrderBegin(); it != tree.preOrderEnd(); ++it) {
			CCTNode<NodeData>* node = *it;
			if(node == nullptr) {
				continue;
			}
			const std::string_view name{node->functionName};
			auto [found, inserted] = idsByName.emplace(name, nextId);
			if(inserted) {
				++nextId;
			}
			node->functionNameId = found->second;
		}
	};
	assignTree(leftTree);
	assignTree(rightTree);
}


using tedDetail::Side;
using tedDetail::PathType;

namespace tedDetail {

enum class ForestDecision : unsigned char {
	TERMINAL,
	DELETE_LEFT_ROOT,
	INSERT_LEFT_ROOT,
	MATCH_WHOLE_TREE
};

inline ForestDecision chooseForestDecision(
	unsigned long deleteCandidate,
	unsigned long insertCandidate,
	unsigned long matchCandidate
) {
	if(deleteCandidate <= insertCandidate && deleteCandidate <= matchCandidate) {
		return ForestDecision::DELETE_LEFT_ROOT;
	}
	if(insertCandidate <= matchCandidate) {
		return ForestDecision::INSERT_LEFT_ROOT;
	}
	return ForestDecision::MATCH_WHOLE_TREE;
}

template <class NodeData, class CostModel>
unsigned long costInsert(const CostModel& costModel, const CCTNode<NodeData>& node) {
	return static_cast<unsigned long>(std::invoke(costModel.insertCost, node));
}

template <class NodeData, class CostModel>
unsigned long costDelete(const CostModel& costModel, const CCTNode<NodeData>& node) {
	return static_cast<unsigned long>(std::invoke(costModel.deleteCost, node));
}

template <class NodeData, class CostModel>
unsigned long costMatch(const CostModel& costModel, const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) {
	return static_cast<unsigned long>(std::invoke(costModel.updateCost, left, right));
}

// Java APTED keeps the global delta table in the original (F x G) orientation
// even when the recursive decomposition temporarily executes an SPF with the
// operand order swapped.
template <class NodeData, class CostModel>
unsigned long orientedDeleteCost(const CostModel& costModel, const CCTNode<NodeData>& node, bool treesSwapped) {
	return treesSwapped ? costInsert(costModel, node) : costDelete(costModel, node);
}

template <class NodeData, class CostModel>
unsigned long orientedInsertCost(const CostModel& costModel, const CCTNode<NodeData>& node, bool treesSwapped) {
	return treesSwapped ? costDelete(costModel, node) : costInsert(costModel, node);
}

template <class NodeData, class CostModel>
unsigned long orientedMatchCost(
	const CostModel& costModel,
	const CCTNode<NodeData>& left,
	const CCTNode<NodeData>& right,
	bool treesSwapped
) {
	return treesSwapped ? costMatch(costModel, right, left) : costMatch(costModel, left, right);
}

} // namespace tedDetail

#endif // TRACELIB_TREEDIST_COMMON_HPP
