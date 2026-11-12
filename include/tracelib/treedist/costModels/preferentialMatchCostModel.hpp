// Cost model preferring matches by penalizing insert/delete proportionally to subtree size
// Author: Vladimir Hucovic
// FIT VUT 2026

#pragma once

#include <tracelib/treedist/common.hpp>

template <class NodeData>
inline auto makePreferentialMatchCostModel(unsigned long baseCost = 1UL) {
	return CostModel{
		[baseCost](const CCTNode<NodeData>& node) -> unsigned long {
			return node.subtreeSize * baseCost;
		},
		[baseCost](const CCTNode<NodeData>& node) -> unsigned long {
			return node.subtreeSize * baseCost;
		},
		[](const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) -> unsigned long {
			return sameNodeLabel(left, right) ? 0UL : 1UL;
		}
	};
}
