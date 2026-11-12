// Single-path function implementation for tree edit distance computation
// Author: Vladimir Hucovic
// FIT VUT 2026

#ifndef TRACELIB_TREEDIST_TED_SINGLE_PATH_IMPL_HPP
#define TRACELIB_TREEDIST_TED_SINGLE_PATH_IMPL_HPP

namespace tedDetail {

template <class NodeData, class CostModel>
unsigned long TED<NodeData, CostModel>::getBoundaryDeltaValue(
	const TreeIndexer<NodeData>& leftIndexer,
	int leftPreL,
	const TreeIndexer<NodeData>& rightIndexer,
	int rightPreL,
	bool treesSwapped
) {
	if(leftIndexer.data.sizes[leftPreL] == 1 && rightIndexer.data.sizes[rightPreL] == 1) {
		return 0UL;
	}
	if(leftIndexer.data.sizes[leftPreL] == 1) {
		const CCTNode<NodeData>& rightRoot = *rightIndexer.preLToNode[rightPreL];
		return treesSwapped
			? rightIndexer.preLToSumDelCost[rightPreL] - costDelete(costModel, rightRoot)
			: rightIndexer.preLToSumInsCost[rightPreL] - costInsert(costModel, rightRoot);
	}
	if(rightIndexer.data.sizes[rightPreL] == 1) {
		const CCTNode<NodeData>& leftRoot = *leftIndexer.preLToNode[leftPreL];
		return treesSwapped
			? leftIndexer.preLToSumInsCost[leftPreL] - costInsert(costModel, leftRoot)
			: leftIndexer.preLToSumDelCost[leftPreL] - costDelete(costModel, leftRoot);
	}

	CCTNode<NodeData>* leftNode = leftIndexer.preLToNode[leftPreL];
	CCTNode<NodeData>* rightNode = rightIndexer.preLToNode[rightPreL];
	if(!distanceTable.containsOriented(*leftNode, *rightNode, treesSwapped)) {
		throw std::out_of_range("Boundary-path delta table is not bound for a subtree pair.");
	}
	return distanceTable.readOriented(*leftNode, *rightNode, treesSwapped);
}

template <class NodeData, class CostModel>
unsigned long TED<NodeData, CostModel>::spf1(
	const TreeIndexer<NodeData>& leftIndexer,
	int leftPreL,
	const TreeIndexer<NodeData>& rightIndexer,
	int rightPreL
) {
	const int leftSize = leftIndexer.data.sizes[leftPreL];
	const int rightSize = rightIndexer.data.sizes[rightPreL];
	CCTNode<NodeData>& leftRoot = *leftIndexer.preLToNode[leftPreL];
	CCTNode<NodeData>& rightRoot = *rightIndexer.preLToNode[rightPreL];

	if(leftSize == 1 && rightSize == 1) {
		distanceTable.writeOriented(leftRoot, rightRoot, 0UL);
		return std::min(
			costMatch(costModel, leftRoot, rightRoot),
			costDelete(costModel, leftRoot) + costInsert(costModel, rightRoot)
		);
	}

	if(leftSize == 1) {
		const unsigned long subtreeInsertCost = rightIndexer.preLToSumInsCost[rightPreL];
		distanceTable.writeOriented(
			leftRoot,
			rightRoot,
			subtreeInsertCost - costInsert(costModel, rightRoot)
		);

		unsigned long minCost = subtreeInsertCost + costDelete(costModel, leftRoot);
		for(int rightNodePreL = rightPreL; rightNodePreL < rightPreL + rightSize; ++rightNodePreL) {
			CCTNode<NodeData>& rightNode = *rightIndexer.preLToNode[rightNodePreL];
			const unsigned long candidateCost =
				subtreeInsertCost -
				costInsert(costModel, rightNode) +
				costMatch(costModel, leftRoot, rightNode);
			minCost = std::min(minCost, candidateCost);
		}
		return minCost;
	}

	const unsigned long subtreeDeleteCost = leftIndexer.preLToSumDelCost[leftPreL];
	distanceTable.writeOriented(
		leftRoot,
		rightRoot,
		subtreeDeleteCost - costDelete(costModel, leftRoot)
	);

	unsigned long minCost = subtreeDeleteCost + costInsert(costModel, rightRoot);
	for(int leftNodePreL = leftPreL; leftNodePreL < leftPreL + leftSize; ++leftNodePreL) {
		CCTNode<NodeData>& leftNode = *leftIndexer.preLToNode[leftNodePreL];
		const unsigned long candidateCost =
			subtreeDeleteCost -
			costDelete(costModel, leftNode) +
			costMatch(costModel, leftNode, rightRoot);
		minCost = std::min(minCost, candidateCost);
	}
	return minCost;
}

template <class NodeData, class CostModel>
int TED<NodeData, CostModel>::computeKeyRoots(
	const TreeIndexer<NodeData>& indexer,
	int subtreeRootNode,
	int pathID,
	std::vector<int>& keyRoots,
	int index
) {
	keyRoots[index++] = subtreeRootNode;
	int pathNode = pathID;
	while(pathNode > subtreeRootNode) {
		int parent = indexer.data.parents[pathNode];
		for(int child : indexer.data.children[parent]) {
			if(child != pathNode) {
				index = computeKeyRoots(indexer, child, indexer.preLToLld[child], keyRoots, index);
			}
		}
		pathNode = parent;
	}
	return index;
}

template <class NodeData, class CostModel>
int TED<NodeData, CostModel>::computeRevKeyRoots(
	const TreeIndexer<NodeData>& indexer,
	int subtreeRootNode,
	int pathID,
	std::vector<int>& revKeyRoots,
	int index
) {
	revKeyRoots[index++] = subtreeRootNode;
	int pathNode = pathID;
	while(pathNode > subtreeRootNode) {
		int parent = indexer.data.parents[pathNode];
		for(int child : indexer.data.children[parent]) {
			if(child != pathNode) {
				index = computeRevKeyRoots(indexer, child, indexer.preLToRld[child], revKeyRoots, index);
			}
		}
		pathNode = parent;
	}
	return index;
}

template <class NodeData, class CostModel>
void TED<NodeData, CostModel>::treeEditDistLeft(
	const TreeIndexer<NodeData>& leftIndexer,
	const TreeIndexer<NodeData>& rightIndexer,
	int leftSubtree,
	int rightSubtree,
	FlatMatrix<unsigned long>& forestdist,
	bool treesSwapped
) {
	int leftPostL = leftIndexer.data.preLToPostL[leftSubtree];
	int rightPostL = rightIndexer.data.preLToPostL[rightSubtree];
	int leftPostOffset = leftIndexer.postLToLld[leftPostL] - 1;
	int rightPostOffset = rightIndexer.postLToLld[rightPostL] - 1;
	auto deleteCost = [&](const CCTNode<NodeData>& node) {
		return orientedDeleteCost(costModel, node, treesSwapped);
	};
	auto insertCost = [&](const CCTNode<NodeData>& node) {
		return orientedInsertCost(costModel, node, treesSwapped);
	};
	auto renameCost = [&](const CCTNode<NodeData>& leftNode, const CCTNode<NodeData>& rightNode) {
		return orientedMatchCost(costModel, leftNode, rightNode, treesSwapped);
	};

	forestdist[0][0] = 0;
	for(int row = 1; row <= leftPostL - leftPostOffset; ++row) {
		forestdist[row][0] = forestdist[row - 1][0] + deleteCost(*leftIndexer.preLToNode[leftIndexer.data.postLToPreL[row + leftPostOffset]]);
	}
	for(int col = 1; col <= rightPostL - rightPostOffset; ++col) {
		forestdist[0][col] = forestdist[0][col - 1] + insertCost(*rightIndexer.preLToNode[rightIndexer.data.postLToPreL[col + rightPostOffset]]);
	}

	for(int row = 1; row <= leftPostL - leftPostOffset; ++row) {
		for(int col = 1; col <= rightPostL - rightPostOffset; ++col) {
			int leftPreL = leftIndexer.data.postLToPreL[row + leftPostOffset];
				int rightPreL = rightIndexer.data.postLToPreL[col + rightPostOffset];
				CCTNode<NodeData>* leftNode = leftIndexer.preLToNode[leftPreL];
				CCTNode<NodeData>* rightNode = rightIndexer.preLToNode[rightPreL];

				unsigned long currentRenameCost = renameCost(*leftNode, *rightNode);
				unsigned long deleteCandidate = forestdist[row - 1][col] + deleteCost(*leftNode);
				unsigned long insertCandidate = forestdist[row][col - 1] + insertCost(*rightNode);
				unsigned long matchCandidate = 0;

				bool currentForestsAreSubtrees =
					leftIndexer.postLToLld[row + leftPostOffset] == leftIndexer.postLToLld[leftPostL] &&
					rightIndexer.postLToLld[col + rightPostOffset] == rightIndexer.postLToLld[rightPostL];
				if(currentForestsAreSubtrees) {
					matchCandidate = forestdist[row - 1][col - 1] + currentRenameCost;
					distanceTable.writeOriented(*leftNode, *rightNode, forestdist[row - 1][col - 1], treesSwapped);
				}
				else {
					matchCandidate =
						forestdist[leftIndexer.postLToLld[row + leftPostOffset] - 1 - leftPostOffset][rightIndexer.postLToLld[col + rightPostOffset] - 1 - rightPostOffset] +
						getBoundaryDeltaValue(leftIndexer, leftPreL, rightIndexer, rightPreL, treesSwapped) +
						currentRenameCost;
				}

			ForestDecision decision = chooseForestDecision(deleteCandidate, insertCandidate, matchCandidate);
			switch(decision) {
				case ForestDecision::DELETE_LEFT_ROOT:
					forestdist[row][col] = deleteCandidate;
					break;
				case ForestDecision::INSERT_LEFT_ROOT:
					forestdist[row][col] = insertCandidate;
					break;
				case ForestDecision::MATCH_WHOLE_TREE:
					forestdist[row][col] = matchCandidate;
					break;
				case ForestDecision::TERMINAL:
					break;
			}
		}
	}
}

template <class NodeData, class CostModel>
void TED<NodeData, CostModel>::treeEditDistRight(
	const TreeIndexer<NodeData>& leftIndexer,
	const TreeIndexer<NodeData>& rightIndexer,
	int leftSubtree,
	int rightSubtree,
	FlatMatrix<unsigned long>& forestdist,
	bool treesSwapped
) {
	int leftPostR = leftIndexer.data.preLToPostR[leftSubtree];
	int rightPostR = rightIndexer.data.preLToPostR[rightSubtree];
	int leftPostOffset = leftIndexer.postRToRld[leftPostR] - 1;
	int rightPostOffset = rightIndexer.postRToRld[rightPostR] - 1;
	auto deleteCost = [&](const CCTNode<NodeData>& node) {
		return orientedDeleteCost(costModel, node, treesSwapped);
	};
	auto insertCost = [&](const CCTNode<NodeData>& node) {
		return orientedInsertCost(costModel, node, treesSwapped);
	};
	auto renameCost = [&](const CCTNode<NodeData>& leftNode, const CCTNode<NodeData>& rightNode) {
		return orientedMatchCost(costModel, leftNode, rightNode, treesSwapped);
	};

	forestdist[0][0] = 0;
	for(int row = 1; row <= leftPostR - leftPostOffset; ++row) {
		forestdist[row][0] = forestdist[row - 1][0] + deleteCost(*leftIndexer.preLToNode[leftIndexer.data.postRToPreL[row + leftPostOffset]]);
	}
	for(int col = 1; col <= rightPostR - rightPostOffset; ++col) {
		forestdist[0][col] = forestdist[0][col - 1] + insertCost(*rightIndexer.preLToNode[rightIndexer.data.postRToPreL[col + rightPostOffset]]);
	}

	for(int row = 1; row <= leftPostR - leftPostOffset; ++row) {
		for(int col = 1; col <= rightPostR - rightPostOffset; ++col) {
			int leftPreL = leftIndexer.data.postRToPreL[row + leftPostOffset];
				int rightPreL = rightIndexer.data.postRToPreL[col + rightPostOffset];
				CCTNode<NodeData>* leftNode = leftIndexer.preLToNode[leftPreL];
				CCTNode<NodeData>* rightNode = rightIndexer.preLToNode[rightPreL];

				unsigned long currentRenameCost = renameCost(*leftNode, *rightNode);
				unsigned long deleteCandidate = forestdist[row - 1][col] + deleteCost(*leftNode);
				unsigned long insertCandidate = forestdist[row][col - 1] + insertCost(*rightNode);
				unsigned long matchCandidate = 0;

				bool currentForestsAreSubtrees =
					leftIndexer.postRToRld[row + leftPostOffset] == leftIndexer.postRToRld[leftPostR] &&
					rightIndexer.postRToRld[col + rightPostOffset] == rightIndexer.postRToRld[rightPostR];
				if(currentForestsAreSubtrees) {
					matchCandidate = forestdist[row - 1][col - 1] + currentRenameCost;
					distanceTable.writeOriented(*leftNode, *rightNode, forestdist[row - 1][col - 1], treesSwapped);
				}
				else {
					matchCandidate =
						forestdist[leftIndexer.postRToRld[row + leftPostOffset] - 1 - leftPostOffset][rightIndexer.postRToRld[col + rightPostOffset] - 1 - rightPostOffset] +
						getBoundaryDeltaValue(leftIndexer, leftPreL, rightIndexer, rightPreL, treesSwapped) +
						currentRenameCost;
				}

			ForestDecision decision = chooseForestDecision(deleteCandidate, insertCandidate, matchCandidate);
			switch(decision) {
				case ForestDecision::DELETE_LEFT_ROOT:
					forestdist[row][col] = deleteCandidate;
					break;
				case ForestDecision::INSERT_LEFT_ROOT:
					forestdist[row][col] = insertCandidate;
					break;
				case ForestDecision::MATCH_WHOLE_TREE:
					forestdist[row][col] = matchCandidate;
					break;
				case ForestDecision::TERMINAL:
					break;
			}
		}
	}
}

template <class NodeData, class CostModel>
unsigned long TED<NodeData, CostModel>::spfLeft(
	TreeIndexer<NodeData>& leftIndexer,
	TreeIndexer<NodeData>& rightIndexer,
	bool treesSwapped
) {
	int leftCurrent = leftIndexer.getCurrentNode();
	int rightCurrent = rightIndexer.getCurrentNode();

	spfStorage.prepareForestDist(
		static_cast<std::size_t>(leftIndexer.data.sizes[leftCurrent]),
		static_cast<std::size_t>(rightIndexer.data.sizes[rightCurrent])
	);
	std::vector<int>& keyRoots = spfStorage.keyRoots;
	int firstKeyRoot = computeKeyRoots(
		rightIndexer,
		rightCurrent,
		rightIndexer.preLToLld[rightCurrent],
		keyRoots,
		0
	);

	FlatMatrix<unsigned long>& forestdist = spfStorage.forestdist;
	for(int keyRootIndex = firstKeyRoot - 1; keyRootIndex >= 0; --keyRootIndex) {
		treeEditDistLeft(
			leftIndexer,
			rightIndexer,
			leftCurrent,
			keyRoots[keyRootIndex],
			forestdist,
			treesSwapped
		);
	}
	return forestdist[leftIndexer.data.sizes[leftCurrent]][rightIndexer.data.sizes[rightCurrent]];
}

template <class NodeData, class CostModel>
unsigned long TED<NodeData, CostModel>::spfRight(
	TreeIndexer<NodeData>& leftIndexer,
	TreeIndexer<NodeData>& rightIndexer,
	bool treesSwapped
) {
	int leftCurrent = leftIndexer.getCurrentNode();
	int rightCurrent = rightIndexer.getCurrentNode();

	spfStorage.prepareForestDist(
		static_cast<std::size_t>(leftIndexer.data.sizes[leftCurrent]),
		static_cast<std::size_t>(rightIndexer.data.sizes[rightCurrent])
	);
	std::vector<int>& revKeyRoots = spfStorage.keyRoots;
	int firstKeyRoot = computeRevKeyRoots(
		rightIndexer,
		rightCurrent,
		rightIndexer.preLToRld[rightCurrent],
		revKeyRoots,
		0
	);

	FlatMatrix<unsigned long>& forestdist = spfStorage.forestdist;
	for(int keyRootIndex = firstKeyRoot - 1; keyRootIndex >= 0; --keyRootIndex) {
		treeEditDistRight(
			leftIndexer,
			rightIndexer,
			leftCurrent,
			revKeyRoots[keyRootIndex],
			forestdist,
			treesSwapped
		);
	}
	return forestdist[leftIndexer.data.sizes[leftCurrent]][rightIndexer.data.sizes[rightCurrent]];
}

template <class NodeData, class CostModel>
void TED<NodeData, CostModel>::updateForwardNextArray(int lnForNode, int node, int currentSubtreePreL, std::vector<int>& nextInForwardOrder) {
	if(lnForNode >= currentSubtreePreL) {
		nextInForwardOrder[node] = nextInForwardOrder[lnForNode];
		nextInForwardOrder[lnForNode] = node;
	}
	else {
		nextInForwardOrder[node] = nextInForwardOrder[nextInForwardOrder.size() - 1];
		nextInForwardOrder[nextInForwardOrder.size() - 1] = node;
	}
}

template <class NodeData, class CostModel>
void TED<NodeData, CostModel>::updateTraversalNextArray(int lnForNode, int node, const std::vector<int>& nextInForwardOrder, std::vector<int>& nextInTraversal) {
	nextInTraversal[node] = lnForNode;
	if(nextInForwardOrder[node] > -1) {
		nextInTraversal[nextInForwardOrder[node]] = node;
	}
}

template <class NodeData, class CostModel>
std::vector<CCTNode<NodeData>*> TED<NodeData, CostModel>::getRelevantSubtreesForEncodedPath(
	const TreeIndexer<NodeData>& indexer,
	int subtreeRootPreL,
	int pathLeafPreL
) {
	std::vector<int> pathNodes{};
	int current = pathLeafPreL;
	while(true) {
		pathNodes.push_back(current);
		if(current == subtreeRootPreL) {
			break;
		}
		current = indexer.data.parents[current];
		if(current < 0) {
			throw std::logic_error("Encoded strategy path leaf is outside current subtree.");
		}
	}
	std::reverse(pathNodes.begin(), pathNodes.end());

	std::vector<CCTNode<NodeData>*> relevantSubtrees{};
	for(std::size_t pathIndex = 0; pathIndex < pathNodes.size(); ++pathIndex) {
		const int pathNode = pathNodes[pathIndex];
		const int nextPathNode = pathIndex + 1 < pathNodes.size() ? pathNodes[pathIndex + 1] : -1;
		for(int childPreL : indexer.data.children[pathNode]) {
			if(childPreL != nextPathNode) {
				relevantSubtrees.push_back(indexer.preLToNode[childPreL]);
			}
		}
	}
	return relevantSubtrees;
}

template <class NodeData, class CostModel>
unsigned long TED<NodeData, CostModel>::spfInner(
	TreeIndexer<NodeData>& leftIndexer,
	TreeIndexer<NodeData>& rightIndexer,
	int pathLeafPreL,
	PathType pathType,
	bool treesSwapped
) {
	int currentSubtreePreL1 = leftIndexer.getCurrentNode();
	int currentSubtreePreL2 = rightIndexer.getCurrentNode();
	int subtreeSize1 = leftIndexer.data.sizes[currentSubtreePreL1];
	int subtreeSize2 = rightIndexer.data.sizes[currentSubtreePreL2];
	spfStorage.prepareInnerPath(
		static_cast<std::size_t>(subtreeSize1),
		static_cast<std::size_t>(subtreeSize2),
		static_cast<std::size_t>(std::max(leftIndexer.getSize(), rightIndexer.getSize()))
	);

	SpfInnerContext ctx{};
	ctx.currentSubtreePreL2 = currentSubtreePreL2;
	ctx.subtreeSize2 = subtreeSize2;
	ctx.rightBasePreL = currentSubtreePreL2;
	ctx.rightBasePreR = rightIndexer.data.preLToPreR[currentSubtreePreL2];
	ctx.startPathNode = -1;
	ctx.endPathNode = pathLeafPreL;

	while(ctx.endPathNode >= currentSubtreePreL1) {
		ctx.leftBasePreL = ctx.endPathNode;
		ctx.leftBasePreR = leftIndexer.data.preLToPreR[ctx.endPathNode];
		ctx.endPathNodePreR = leftIndexer.data.preLToPreR[ctx.endPathNode];
		ctx.startPathNodePreR = ctx.startPathNode == -1 ? std::numeric_limits<int>::max() : leftIndexer.data.preLToPreR[ctx.startPathNode];
		ctx.endPathNodeParent = leftIndexer.data.parents[ctx.endPathNode];
		ctx.endPathNodeParentPreR = ctx.endPathNodeParent == -1 ? std::numeric_limits<int>::max() : leftIndexer.data.preLToPreR[ctx.endPathNodeParent];
		ctx.leftPart = ctx.startPathNode - ctx.endPathNode > 1;
		ctx.rightPart = ctx.startPathNode >= 0 && ctx.startPathNodePreR - ctx.endPathNodePreR > 1;

		if(pathType == PathType::RIGHT || (pathType == PathType::INNER && ctx.leftPart)) {
			spfInnerRightDecomposition(leftIndexer, rightIndexer, pathType, treesSwapped, ctx);
		}
		if(pathType == PathType::LEFT || (pathType == PathType::INNER && ctx.rightPart) || (pathType == PathType::INNER && !ctx.leftPart && !ctx.rightPart)) {
			spfInnerLeftDecomposition(leftIndexer, rightIndexer, pathType, treesSwapped, ctx);
		}

		ctx.startPathNode = ctx.endPathNode;
		ctx.endPathNode = leftIndexer.data.parents[ctx.endPathNode];
	}
	return ctx.minCost;
}

template <class NodeData, class CostModel>
void TED<NodeData, CostModel>::spfInnerRightDecomposition(
	TreeIndexer<NodeData>& leftIndexer,
	TreeIndexer<NodeData>& rightIndexer,
	PathType pathType,
	bool treesSwapped,
	SpfInnerContext& ctx
) {
	auto getDeltaValue = [&](int leftPreL, int rightPreL) -> unsigned long {
		return getBoundaryDeltaValue(leftIndexer, leftPreL, rightIndexer, rightPreL, treesSwapped);
	};
	auto setDeltaValue = [&](int leftPreL, int rightPreL, unsigned long value) {
		CCTNode<NodeData>* leftNode = leftIndexer.preLToNode[leftPreL];
		CCTNode<NodeData>* rightNode = rightIndexer.preLToNode[rightPreL];
		distanceTable.writeOriented(*leftNode, *rightNode, value, treesSwapped);
	};
	auto deleteCostFn = [&](const CCTNode<NodeData>& node) -> unsigned long {
		return orientedDeleteCost(costModel, node, treesSwapped);
	};
	auto insertCostFn = [&](const CCTNode<NodeData>& node) -> unsigned long {
		return orientedInsertCost(costModel, node, treesSwapped);
	};
	auto renameCostFn = [&](const CCTNode<NodeData>& leftNode, const CCTNode<NodeData>& rightNode) -> unsigned long {
		return orientedMatchCost(costModel, leftNode, rightNode, treesSwapped);
	};
	auto subtreeDeleteCostFn = [&](const TreeIndexer<NodeData>& indexer, int preL) -> unsigned long {
		return treesSwapped ? indexer.preLToSumInsCost[preL] : indexer.preLToSumDelCost[preL];
	};
	auto subtreeInsertCostFn = [&](const TreeIndexer<NodeData>& indexer, int preL) -> unsigned long {
		return treesSwapped ? indexer.preLToSumDelCost[preL] : indexer.preLToSumInsCost[preL];
	};

	FlatMatrix<unsigned long>& subtreePathDist = spfStorage.subtreePathDist;
	FlatMatrix<unsigned long>& pathDist = spfStorage.pathDist;
	std::vector<unsigned long>& parentForestCosts = spfStorage.parentForestCosts;
	std::vector<int>& nextInForwardOrder = spfStorage.nextInForwardOrder;
	std::vector<int>& nextInTraversal = spfStorage.nextInTraversal;

	unsigned long minCost = 0;
	unsigned long deleteCand = 0;
	unsigned long insertCand = 0;
	unsigned long matchCand = 0;
	unsigned long currentForestCost2 = 0;
	int currentForestSize2 = 0;
	CCTNode<NodeData>* leftPathNode = nullptr;
	CCTNode<NodeData>* rightNode = nullptr;
	unsigned char deleteSource, matchSource;
	unsigned long* deleteRow = nullptr;
	unsigned long* insertRow = nullptr;
	unsigned long* matchRow = nullptr;
	unsigned long* writeRow = nullptr;
	enum class SpfAChoice : unsigned char { DELETE_NODE, INSERT_NODE, MATCH_NODE };
	SpfAChoice choice = SpfAChoice::DELETE_NODE;

	int leftFirstPreL, leftFirstPreR, leftLastPreL, leftLastPreR;
	int rightLastPreR, rightFirstPreR, rightFirstPreL, rightLastPreL;
	int rightPreR_inPreL, rightPreRMinus1_inPreL, parentOfRightPreR_inPreL;
	int leftPreL_inPreR, leftSubtreeSize;
	bool fForestIsTree, leftIsConsecutivePathNode, leftIsLeftSiblingOfPathNode;

	if(ctx.startPathNode == -1) {
		leftFirstPreR = ctx.endPathNodePreR;
		leftFirstPreL = ctx.endPathNode;
	}
	else {
		leftFirstPreR = ctx.startPathNodePreR;
		leftFirstPreL = ctx.startPathNode - 1;
	}
	leftLastPreR = -1;
	if(!ctx.rightPart) {
		leftLastPreR = ctx.endPathNodePreR;
	}
	rightLastPreR = rightIndexer.data.preLToPreR[ctx.currentSubtreePreL2];
	rightFirstPreR = (rightLastPreR + ctx.subtreeSize2) - 1;
	leftLastPreL = ctx.rightPart ? ctx.endPathNode + 1 : ctx.endPathNode;
	nextInForwardOrder[nextInForwardOrder.size() - 1] = -1;
	for(int i = ctx.currentSubtreePreL2; i < ctx.currentSubtreePreL2 + ctx.subtreeSize2; ++i) {
		nextInForwardOrder[static_cast<std::size_t>(i)] = -1;
		nextInTraversal[static_cast<std::size_t>(i)] = -1;
	}
	int tmpForestSize1 = ctx.currentForestSize1;
	unsigned long tmpForestCost1 = ctx.currentForestCost1;

	for(int rightPreR = rightFirstPreR; rightPreR >= rightLastPreR; --rightPreR) {
		rightFirstPreL = rightIndexer.data.preRToPreL[rightPreR];
		rightPreR_inPreL = rightIndexer.data.preRToPreL[rightPreR];
		rightPreRMinus1_inPreL = rightPreR <= rightIndexer.data.preLToPreR[ctx.currentSubtreePreL2] ? std::numeric_limits<int>::max() : rightIndexer.data.preRToPreL[rightPreR - 1];
		parentOfRightPreR_inPreL = rightIndexer.data.parents[rightPreR_inPreL];
		if(pathType == PathType::RIGHT) {
			if(rightFirstPreL == ctx.currentSubtreePreL2 || rightPreRMinus1_inPreL != parentOfRightPreR_inPreL) {
				rightLastPreL = rightFirstPreL;
			}
			else {
				rightLastPreL = rightIndexer.data.parents[rightFirstPreL] + 1;
			}
		}
		else {
			rightLastPreL = rightFirstPreL == ctx.currentSubtreePreL2 ? rightFirstPreL : ctx.currentSubtreePreL2 + 1;
		}
		updateForwardNextArray(rightIndexer.preLToLn[rightFirstPreL], rightFirstPreL, ctx.currentSubtreePreL2, nextInForwardOrder);
		updateTraversalNextArray(rightIndexer.preLToLn[rightFirstPreL], rightFirstPreL, nextInForwardOrder, nextInTraversal);
		int leftPreR = leftFirstPreR;
		ctx.currentForestSize1 = tmpForestSize1;
		ctx.currentForestCost1 = tmpForestCost1;

		for(int leftPreL = leftFirstPreL; leftPreL >= leftLastPreL; --leftPreL) {
			if(leftPreL == leftLastPreL && !ctx.rightPart) {
				leftPreR = leftLastPreR;
			}
			leftPathNode = leftIndexer.preLToNode[leftPreL];
			ctx.currentForestSize1++;
				ctx.currentForestCost1 += deleteCostFn(*leftPathNode);
				currentForestSize2 = rightIndexer.data.sizes[rightFirstPreL];
				currentForestCost2 = subtreeInsertCostFn(rightIndexer, rightFirstPreL);
			leftPreL_inPreR = leftIndexer.data.preLToPreR[leftPreL];
			fForestIsTree = leftPreL_inPreR == leftPreR;
			leftSubtreeSize = leftIndexer.data.sizes[leftPreL];
			leftIsConsecutivePathNode = ctx.startPathNode - leftPreL == 1;
			leftIsLeftSiblingOfPathNode = leftPreL + leftSubtreeSize == ctx.startPathNode;
			deleteRow = pathDist[static_cast<std::size_t>((leftPreL + 1) - ctx.leftBasePreL)];
			insertRow = pathDist[static_cast<std::size_t>(leftPreL - ctx.leftBasePreL)];
			matchRow = pathDist[0];
			writeRow = pathDist[static_cast<std::size_t>(leftPreL - ctx.leftBasePreL)];
			deleteSource = 1;
			matchSource = 1;
			if(fForestIsTree) {
				if(leftSubtreeSize == 1) {
					deleteSource = 3;
				}
				else if(leftIsConsecutivePathNode) {
					deleteSource = 2;
				}
				matchCand = 0;
				matchSource = 2;
			}
			else {
				if(leftIsConsecutivePathNode) {
					deleteSource = 2;
				}
					matchCand = ctx.currentForestCost1 - subtreeDeleteCostFn(leftIndexer, leftPreL);
				if(leftIsLeftSiblingOfPathNode) {
					matchSource = 3;
				}
			}
			if(matchSource == 1) {
				matchRow = pathDist[static_cast<std::size_t>((leftPreL + leftSubtreeSize) - ctx.leftBasePreL)];
			}

				int rightPreL = rightFirstPreL;
				choice = SpfAChoice::DELETE_NODE;
				switch(deleteSource) {
					case 1: deleteCand = deleteRow[static_cast<std::size_t>(rightPreL - ctx.rightBasePreL)]; break;
					case 2: deleteCand = subtreePathDist[static_cast<std::size_t>(rightPreL - ctx.rightBasePreL)][static_cast<std::size_t>(rightPreR - ctx.rightBasePreR)]; break;
					default: deleteCand = currentForestCost2; break;
				}
				deleteCand += deleteCostFn(*leftPathNode);
			minCost = deleteCand;
			if(currentForestSize2 == 1) {
				insertCand = ctx.currentForestCost1;
			}
			else {
				insertCand = parentForestCosts[static_cast<std::size_t>(leftPreL)];
			}
					insertCand += insertCostFn(*rightIndexer.preLToNode[rightPreL]);
				if(insertCand < minCost) {
					minCost = insertCand;
					choice = SpfAChoice::INSERT_NODE;
				}
				if(matchCand < minCost) {
					matchCand += getDeltaValue(leftPreL, rightPreL);
					if(matchCand < minCost) {
							matchCand += renameCostFn(*leftPathNode, *rightIndexer.preLToNode[rightPreL]);
						if(matchCand < minCost) {
							minCost = matchCand;
							choice = SpfAChoice::MATCH_NODE;
						}
					}
				}
				writeRow[static_cast<std::size_t>(rightPreL - ctx.rightBasePreL)] = minCost;
				rightPreL = nextInTraversal[static_cast<std::size_t>(rightPreL)];

				while(rightPreL >= rightLastPreL) {
					currentForestSize2++;
						currentForestCost2 += insertCostFn(*rightIndexer.preLToNode[rightPreR_inPreL]);
						choice = SpfAChoice::DELETE_NODE;
						switch(deleteSource) {
							case 1: deleteCand = deleteRow[static_cast<std::size_t>(rightPreL - ctx.rightBasePreL)] + deleteCostFn(*leftPathNode); break;
							case 2: deleteCand = subtreePathDist[static_cast<std::size_t>(rightPreL - ctx.rightBasePreL)][static_cast<std::size_t>(rightPreR - ctx.rightBasePreR)] + deleteCostFn(*leftPathNode); break;
							default: deleteCand = currentForestCost2 + deleteCostFn(*leftPathNode); break;
						}
						insertCand = insertRow[static_cast<std::size_t>(nextInForwardOrder[static_cast<std::size_t>(rightPreL)] - ctx.rightBasePreL)] + insertCostFn(*rightIndexer.preLToNode[rightPreL]);
					minCost = deleteCand;
					if(insertCand < minCost) {
						minCost = insertCand;
						choice = SpfAChoice::INSERT_NODE;
					}
					matchCand = getDeltaValue(leftPreL, rightPreL);
					if(matchCand < minCost) {
						switch(matchSource) {
						case 1:
							matchCand += matchRow[static_cast<std::size_t>(nextInForwardOrder[static_cast<std::size_t>((rightPreL + rightIndexer.data.sizes[rightPreL]) - 1)] - ctx.rightBasePreL)];
							break;
						case 2:
								matchCand += currentForestCost2 - subtreeInsertCostFn(rightIndexer, rightPreL);
							break;
						default:
							matchCand += subtreePathDist[static_cast<std::size_t>(nextInForwardOrder[static_cast<std::size_t>((rightPreL + rightIndexer.data.sizes[rightPreL]) - 1)] - ctx.rightBasePreL)][static_cast<std::size_t>(rightPreR - ctx.rightBasePreR)];
							break;
						}
						if(matchCand < minCost) {
							rightNode = rightIndexer.preLToNode[rightPreL];
								matchCand += renameCostFn(*leftPathNode, *rightNode);
							if(matchCand < minCost) {
								minCost = matchCand;
								choice = SpfAChoice::MATCH_NODE;
							}
						}
					}
					writeRow[static_cast<std::size_t>(rightPreL - ctx.rightBasePreL)] = minCost;
					rightPreL = nextInTraversal[static_cast<std::size_t>(rightPreL)];
				}
		}

			if(rightPreRMinus1_inPreL == parentOfRightPreR_inPreL) {
				if(!ctx.rightPart) {
					if(ctx.leftPart) {
						setDeltaValue(ctx.endPathNode, parentOfRightPreR_inPreL, pathDist[static_cast<std::size_t>((leftLastPreL + 1) - ctx.leftBasePreL)][static_cast<std::size_t>((rightPreRMinus1_inPreL + 1) - ctx.rightBasePreL)]);							}
					if(ctx.endPathNode > 0 && ctx.endPathNode == ctx.endPathNodeParent + 1 && ctx.endPathNodePreR == ctx.endPathNodeParentPreR + 1) {
						setDeltaValue(ctx.endPathNodeParent, parentOfRightPreR_inPreL, pathDist[static_cast<std::size_t>(leftLastPreL - ctx.leftBasePreL)][static_cast<std::size_t>((rightPreRMinus1_inPreL + 1) - ctx.rightBasePreL)]);							}
				}
				for(int leftPreL = leftFirstPreL; leftPreL >= leftLastPreL; --leftPreL) {
					parentForestCosts[static_cast<std::size_t>(leftPreL)] = pathDist[static_cast<std::size_t>(leftPreL - ctx.leftBasePreL)][static_cast<std::size_t>((parentOfRightPreR_inPreL + 1) - ctx.rightBasePreL)];						}
			}
			for(int rightPreL = rightFirstPreL; rightPreL >= rightLastPreL; rightPreL = nextInTraversal[static_cast<std::size_t>(rightPreL)]) {
				subtreePathDist[static_cast<std::size_t>(rightPreL - ctx.rightBasePreL)][static_cast<std::size_t>(rightPreR - ctx.rightBasePreR)] = pathDist[static_cast<std::size_t>(leftLastPreL - ctx.leftBasePreL)][static_cast<std::size_t>(rightPreL - ctx.rightBasePreL)];					}
		}
	ctx.minCost = minCost;
}

template <class NodeData, class CostModel>
void TED<NodeData, CostModel>::spfInnerLeftDecomposition(
	TreeIndexer<NodeData>& leftIndexer,
	TreeIndexer<NodeData>& rightIndexer,
	PathType pathType,
	bool treesSwapped,
	SpfInnerContext& ctx
) {
	auto getDeltaValue = [&](int leftPreL, int rightPreL) -> unsigned long {
		return getBoundaryDeltaValue(leftIndexer, leftPreL, rightIndexer, rightPreL, treesSwapped);
	};
	auto setDeltaValue = [&](int leftPreL, int rightPreL, unsigned long value) {
		CCTNode<NodeData>* leftNode = leftIndexer.preLToNode[leftPreL];
		CCTNode<NodeData>* rightNode = rightIndexer.preLToNode[rightPreL];
		distanceTable.writeOriented(*leftNode, *rightNode, value, treesSwapped);
	};
	auto deleteCostFn = [&](const CCTNode<NodeData>& node) -> unsigned long {
		return orientedDeleteCost(costModel, node, treesSwapped);
	};
	auto insertCostFn = [&](const CCTNode<NodeData>& node) -> unsigned long {
		return orientedInsertCost(costModel, node, treesSwapped);
	};
	auto renameCostFn = [&](const CCTNode<NodeData>& leftNode, const CCTNode<NodeData>& rightNode) -> unsigned long {
		return orientedMatchCost(costModel, leftNode, rightNode, treesSwapped);
	};
	auto subtreeDeleteCostFn = [&](const TreeIndexer<NodeData>& indexer, int preL) -> unsigned long {
		return treesSwapped ? indexer.preLToSumInsCost[preL] : indexer.preLToSumDelCost[preL];
	};
	auto subtreeInsertCostFn = [&](const TreeIndexer<NodeData>& indexer, int preL) -> unsigned long {
		return treesSwapped ? indexer.preLToSumDelCost[preL] : indexer.preLToSumInsCost[preL];
	};

	FlatMatrix<unsigned long>& subtreePathDist = spfStorage.subtreePathDist;
	FlatMatrix<unsigned long>& pathDist = spfStorage.pathDist;
	std::vector<unsigned long>& parentForestCosts = spfStorage.parentForestCosts;
	std::vector<int>& nextInForwardOrder = spfStorage.nextInForwardOrder;
	std::vector<int>& nextInTraversal = spfStorage.nextInTraversal;

	unsigned long minCost = 0;
	unsigned long deleteCand = 0;
	unsigned long insertCand = 0;
	unsigned long matchCand = 0;
	unsigned long currentForestCost2 = 0;
	int currentForestSize2 = 0;
	unsigned char deleteSource, matchSource;
	unsigned long* deleteRow = nullptr;
	unsigned long* insertRow = nullptr;
	unsigned long* matchRow = nullptr;
	unsigned long* writeRow = nullptr;
	unsigned long* deleteTRow = nullptr;
	unsigned long* matchTRow = nullptr;
	enum class SpfAChoice : unsigned char { DELETE_NODE, INSERT_NODE, MATCH_NODE };
	SpfAChoice choice = SpfAChoice::DELETE_NODE;

	int leftFirstPreL, leftFirstPreR, leftLastPreL, leftLastPreR;
	int rightLastPreL, rightFirstPreL, rightLastPreR, rightFirstPreR;
	int rightPreLMinus1_inPreR, parentOfRightPreL, parentOfRightPreL_inPreR;
	int leftPreR_inPreL, rightSubtreeSize, rightFirstPreR_inPreL;
	bool fForestIsTree, rightIsConsecutivePathNode, rightIsRightSiblingOfPathNode;

	if(ctx.startPathNode == -1) {
		leftFirstPreL = ctx.endPathNode;
		leftFirstPreR = leftIndexer.data.preLToPreR[ctx.endPathNode];
	}
	else {
		leftFirstPreR = leftIndexer.data.preLToPreR[ctx.startPathNode] - 1;
		leftFirstPreL = ctx.endPathNode + 1;
	}
	leftLastPreL = ctx.endPathNode;
	rightLastPreL = ctx.currentSubtreePreL2;
	rightFirstPreL = (rightLastPreL + ctx.subtreeSize2) - 1;
	leftLastPreR = leftIndexer.data.preLToPreR[ctx.endPathNode];
	nextInForwardOrder[nextInForwardOrder.size() - 1] = -1;
	for(int i = ctx.currentSubtreePreL2; i < ctx.currentSubtreePreL2 + ctx.subtreeSize2; ++i) {
		nextInForwardOrder[static_cast<std::size_t>(i)] = -1;
		nextInTraversal[static_cast<std::size_t>(i)] = -1;
	}
	int tmpForestSize1 = ctx.currentForestSize1;
	unsigned long tmpForestCost1 = ctx.currentForestCost1;

	for(int rightPreL = rightFirstPreL; rightPreL >= rightLastPreL; --rightPreL) {
		rightFirstPreR = rightIndexer.data.preLToPreR[rightPreL];
		updateForwardNextArray(rightIndexer.preRToLn[rightFirstPreR], rightFirstPreR, rightIndexer.data.preLToPreR[ctx.currentSubtreePreL2], nextInForwardOrder);
		updateTraversalNextArray(rightIndexer.preRToLn[rightFirstPreR], rightFirstPreR, nextInForwardOrder, nextInTraversal);
		int leftPreL = leftFirstPreL;
		rightPreLMinus1_inPreR = rightPreL <= ctx.currentSubtreePreL2 ? std::numeric_limits<int>::max() : rightIndexer.data.preLToPreR[rightPreL - 1];
		parentOfRightPreL = rightIndexer.data.parents[rightPreL];
		parentOfRightPreL_inPreR = parentOfRightPreL == -1 ? -1 : rightIndexer.data.preLToPreR[parentOfRightPreL];
		ctx.currentForestSize1 = tmpForestSize1;
		ctx.currentForestCost1 = tmpForestCost1;
		if(pathType == PathType::LEFT) {
			if(rightPreL == ctx.currentSubtreePreL2) {
				rightLastPreR = rightFirstPreR;
			}
			else if(rightIndexer.data.children[parentOfRightPreL][0] != rightPreL) {
				rightLastPreR = rightFirstPreR;
			}
			else {
				rightLastPreR = rightIndexer.data.preLToPreR[parentOfRightPreL] + 1;
			}
		}
		else {
			rightLastPreR = rightFirstPreR == rightIndexer.data.preLToPreR[ctx.currentSubtreePreL2] ? rightFirstPreR : rightIndexer.data.preLToPreR[ctx.currentSubtreePreL2];
		}

		for(int leftPreR = leftFirstPreR; leftPreR >= leftLastPreR; --leftPreR) {
			if(leftPreR == leftLastPreR) {
				leftPreL = leftLastPreL;
			}
			leftPreR_inPreL = leftIndexer.data.preRToPreL[leftPreR];
			CCTNode<NodeData>* rightPathNode = leftIndexer.preLToNode[leftPreR_inPreL];
			ctx.currentForestSize1++;
				ctx.currentForestCost1 += deleteCostFn(*rightPathNode);
				currentForestSize2 = rightIndexer.data.sizes[rightPreL];
				currentForestCost2 = subtreeInsertCostFn(rightIndexer, rightPreL);
			rightSubtreeSize = leftIndexer.data.sizes[leftPreR_inPreL];
			if(ctx.startPathNode > 0) {
				rightIsConsecutivePathNode = ctx.startPathNodePreR - leftPreR == 1;
				rightIsRightSiblingOfPathNode = leftPreR + rightSubtreeSize == ctx.startPathNodePreR;
			}
			else {
				rightIsConsecutivePathNode = false;
				rightIsRightSiblingOfPathNode = false;
			}
			fForestIsTree = leftPreR_inPreL == leftPreL;
			deleteRow = pathDist[static_cast<std::size_t>((leftPreR + 1) - ctx.leftBasePreR)];
			insertRow = pathDist[static_cast<std::size_t>(leftPreR - ctx.leftBasePreR)];
			matchRow = pathDist[0];
			writeRow = pathDist[static_cast<std::size_t>(leftPreR - ctx.leftBasePreR)];
			deleteTRow = subtreePathDist[static_cast<std::size_t>(rightPreL - ctx.rightBasePreL)];
			matchTRow = subtreePathDist[static_cast<std::size_t>(rightPreL - ctx.rightBasePreL)];
			deleteSource = 1;
			matchSource = 1;
			if(fForestIsTree) {
				if(rightSubtreeSize == 1) {
					deleteSource = 3;
				}
				else if(rightIsConsecutivePathNode) {
					deleteSource = 2;
				}
				matchCand = 0;
				matchSource = 2;
			}
			else {
				if(rightIsConsecutivePathNode) {
					deleteSource = 2;
				}
					matchCand = ctx.currentForestCost1 - subtreeDeleteCostFn(leftIndexer, leftPreR_inPreL);
				if(rightIsRightSiblingOfPathNode) {
					matchSource = 3;
				}
			}
			if(matchSource == 1) {
				matchRow = pathDist[static_cast<std::size_t>((leftPreR + rightSubtreeSize) - ctx.leftBasePreR)];
			}
			if(currentForestSize2 == 1) {
				insertCand = ctx.currentForestCost1;
			}
			else {
				insertCand = parentForestCosts[static_cast<std::size_t>(leftPreR)];
			}
				int rightPreR = rightFirstPreR;
				rightFirstPreR_inPreL = rightIndexer.data.preRToPreL[rightFirstPreR];
				currentForestSize2++;
				choice = SpfAChoice::DELETE_NODE;
				switch(deleteSource) {
					case 1: deleteCand = deleteRow[static_cast<std::size_t>(rightPreR - ctx.rightBasePreR)]; break;
					case 2: deleteCand = deleteTRow[static_cast<std::size_t>(rightPreR - ctx.rightBasePreR)]; break;
					default: deleteCand = currentForestCost2; break;
				}
					deleteCand += deleteCostFn(*rightPathNode);
				minCost = deleteCand;
					insertCand += insertCostFn(*rightIndexer.preLToNode[rightFirstPreR_inPreL]);
				if(insertCand < minCost) {
					minCost = insertCand;
					choice = SpfAChoice::INSERT_NODE;
				}
				if(matchCand < minCost) {
					matchCand += getDeltaValue(leftPreR_inPreL, rightFirstPreR_inPreL);
					if(matchCand < minCost) {
							matchCand += renameCostFn(*rightPathNode, *rightIndexer.preLToNode[rightFirstPreR_inPreL]);
						if(matchCand < minCost) {
							minCost = matchCand;
							choice = SpfAChoice::MATCH_NODE;
						}
					}
				}
				writeRow[static_cast<std::size_t>(rightPreR - ctx.rightBasePreR)] = minCost;
				rightPreR = nextInTraversal[static_cast<std::size_t>(rightPreR)];

				while(rightPreR >= rightLastPreR) {
					int rightPreR_inPreL = rightIndexer.data.preRToPreL[rightPreR];
					currentForestSize2++;
						currentForestCost2 += insertCostFn(*rightIndexer.preLToNode[rightPreR_inPreL]);
						choice = SpfAChoice::DELETE_NODE;
						switch(deleteSource) {
							case 1: deleteCand = deleteRow[static_cast<std::size_t>(rightPreR - ctx.rightBasePreR)] + deleteCostFn(*rightPathNode); break;
							case 2: deleteCand = deleteTRow[static_cast<std::size_t>(rightPreR - ctx.rightBasePreR)] + deleteCostFn(*rightPathNode); break;
							default: deleteCand = currentForestCost2 + deleteCostFn(*rightPathNode); break;
						}
						insertCand = insertRow[static_cast<std::size_t>(nextInForwardOrder[static_cast<std::size_t>(rightPreR)] - ctx.rightBasePreR)] + insertCostFn(*rightIndexer.preLToNode[rightPreR_inPreL]);
					minCost = deleteCand;
					if(insertCand < minCost) {
						minCost = insertCand;
						choice = SpfAChoice::INSERT_NODE;
					}
					matchCand = getDeltaValue(leftPreR_inPreL, rightPreR_inPreL);
					if(matchCand < minCost) {
						switch(matchSource) {
						case 1:
							matchCand += matchRow[static_cast<std::size_t>(nextInForwardOrder[static_cast<std::size_t>((rightPreR + rightIndexer.data.sizes[rightPreR_inPreL]) - 1)] - ctx.rightBasePreR)];
							break;
						case 2:
								matchCand += currentForestCost2 - subtreeInsertCostFn(rightIndexer, rightPreR_inPreL);
							break;
						default:
							matchCand += matchTRow[static_cast<std::size_t>(nextInForwardOrder[static_cast<std::size_t>((rightPreR + rightIndexer.data.sizes[rightPreR_inPreL]) - 1)] - ctx.rightBasePreR)];
							break;
						}
						if(matchCand < minCost) {
								matchCand += renameCostFn(*rightPathNode, *rightIndexer.preLToNode[rightPreR_inPreL]);
							if(matchCand < minCost) {
								minCost = matchCand;
								choice = SpfAChoice::MATCH_NODE;
							}
						}
					}
					writeRow[static_cast<std::size_t>(rightPreR - ctx.rightBasePreR)] = minCost;
					rightPreR = nextInTraversal[static_cast<std::size_t>(rightPreR)];
				}
		}

			if(rightPreL > ctx.currentSubtreePreL2 && rightPreL - 1 == parentOfRightPreL) {
				if(ctx.rightPart) {
					setDeltaValue(ctx.endPathNode, parentOfRightPreL, pathDist[static_cast<std::size_t>((leftLastPreR + 1) - ctx.leftBasePreR)][static_cast<std::size_t>((rightPreLMinus1_inPreR + 1) - ctx.rightBasePreR)]);						}
				if(ctx.endPathNode > 0 && ctx.endPathNode == ctx.endPathNodeParent + 1 && ctx.endPathNodePreR == ctx.endPathNodeParentPreR + 1) {
					setDeltaValue(ctx.endPathNodeParent, parentOfRightPreL, pathDist[static_cast<std::size_t>(leftLastPreR - ctx.leftBasePreR)][static_cast<std::size_t>((rightPreLMinus1_inPreR + 1) - ctx.rightBasePreR)]);						}
				for(int leftPreR = leftFirstPreR; leftPreR >= leftLastPreR; --leftPreR) {
					parentForestCosts[static_cast<std::size_t>(leftPreR)] = pathDist[static_cast<std::size_t>(leftPreR - ctx.leftBasePreR)][static_cast<std::size_t>((parentOfRightPreL_inPreR + 1) - ctx.rightBasePreR)];						}
			}
			for(int rightPreR = rightFirstPreR; rightPreR >= rightLastPreR; rightPreR = nextInTraversal[static_cast<std::size_t>(rightPreR)]) {
				subtreePathDist[static_cast<std::size_t>(rightPreL - ctx.rightBasePreL)][static_cast<std::size_t>(rightPreR - ctx.rightBasePreR)] = pathDist[static_cast<std::size_t>(leftLastPreR - ctx.leftBasePreR)][static_cast<std::size_t>(rightPreR - ctx.rightBasePreR)];					}
		}
	ctx.minCost = minCost;
}

template <class NodeData, class CostModel>
unsigned long TED<NodeData, CostModel>::runDeltaSinglePath(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	PathType gammaType,
	int explicitPathLeafPreL,
	bool treesSwapped
) {
	TreeIndexer<NodeData>& leftIndexer = indexerCache.forSubtree(F, costModel);
	TreeIndexer<NodeData>& rightIndexer = indexerCache.forSubtree(G, costModel);

	if(gammaType == PathType::LEFT) {
		return spfLeft(leftIndexer, rightIndexer, treesSwapped);
	}
	if(gammaType == PathType::RIGHT) {
		return spfRight(leftIndexer, rightIndexer, treesSwapped);
	}

	if(explicitPathLeafPreL < 0) {
		throw std::invalid_argument("Inner paths require an explicit encoded path leaf.");
	}
	return spfInner(leftIndexer, rightIndexer, explicitPathLeafPreL, gammaType, treesSwapped);
}

} // namespace tedDetail

#endif // TRACELIB_TREEDIST_TED_SINGLE_PATH_IMPL_HPP
