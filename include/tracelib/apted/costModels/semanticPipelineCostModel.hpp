#pragma once

#include <tracelib/apted/common.hpp>
#include <tracelib/callingContextTree.hpp>

#include <memory>
#include <string_view>
#include <unordered_set>

struct SemanticPipelineCostModelConfig {
	unsigned long baseCost = 1UL;
};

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

template <class NodeData>
auto makeSemanticPipelineCostModel(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree,
	SemanticPipelineCostModelConfig config = {}
) {
	auto presence = std::make_shared<FunctionNamePresence>(
		collectFunctionNamePresence(leftTree, rightTree)
	);
	const unsigned long baseCost = config.baseCost;

	return AptedCostModel{
		[baseCost](const CCTNode<NodeData>& node) -> unsigned long {
			return node.subtreeSize * baseCost;
		},
		[baseCost](const CCTNode<NodeData>& node) -> unsigned long {
			return node.subtreeSize * baseCost;
		},
		[presence, baseCost](const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) -> unsigned long {
			if(sameNodeLabel(left, right)) {
				return 0UL;
			}
			const bool rightExistsInLeft = presence->leftNames.count(right.functionName) > 0;
			const bool leftExistsInRight = presence->rightNames.count(left.functionName) > 0;
			if(rightExistsInLeft || leftExistsInRight) {
				return (left.subtreeSize + right.subtreeSize) * baseCost;
			}
			// TODO: plug in semantic similarity computation
			return 1UL;
		}
	};
}
