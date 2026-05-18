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
unsigned long TED<NodeData, CostModel>::spfL(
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
unsigned long TED<NodeData, CostModel>::spfR(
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
unsigned long TED<NodeData, CostModel>::spfA(
	TreeIndexer<NodeData>& leftIndexer,
	TreeIndexer<NodeData>& rightIndexer,
	int pathLeafPreL,
	PathType pathType,
	bool treesSwapped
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

	CCTNode<NodeData>* leftPathNode = nullptr;
	int currentSubtreePreL1 = leftIndexer.getCurrentNode();
	int currentSubtreePreL2 = rightIndexer.getCurrentNode();
	int subtreeSize1 = leftIndexer.data.sizes[currentSubtreePreL1];
	int subtreeSize2 = rightIndexer.data.sizes[currentSubtreePreL2];
	spfStorage.prepareInnerPath(
		static_cast<std::size_t>(subtreeSize1),
		static_cast<std::size_t>(subtreeSize2),
		static_cast<std::size_t>(std::max(leftIndexer.getSize(), rightIndexer.getSize()))
	);
	FlatMatrix<unsigned long>& subtreePathDist = spfStorage.subtreePathDist;
	FlatMatrix<unsigned long>& pathDist = spfStorage.pathDist;
	std::vector<unsigned long>& parentForestCosts = spfStorage.parentForestCosts;
	std::vector<int>& nextInForwardOrder = spfStorage.nextInForwardOrder;
	std::vector<int>& nextInTraversal = spfStorage.nextInTraversal;

	unsigned long minCost = 0;
	unsigned long deleteCand = 0;
	unsigned long insertCand = 0;
	unsigned long matchCand = 0;
	unsigned long currentForestCost1 = 0;
	unsigned long currentForestCost2 = 0;
	unsigned long tmpForestCost1 = 0;
	int currentForestSize1 = 0;
	int currentForestSize2 = 0;
	int tmpForestSize1 = 0;
	int startPathNode = -1;
	int endPathNode = pathLeafPreL;
	int leftBasePreL = endPathNode;
	int rightBasePreL = currentSubtreePreL2;
	int leftBasePreR = leftIndexer.data.preLToPreR[endPathNode];
	int rightBasePreR = rightIndexer.data.preLToPreR[rightBasePreL];

	int leftLastPreR, leftLastPreL, endPathNode_in_preR, startPathNode_in_preR, parent_of_endPathNode, parent_of_endPathNode_in_preR;
	int leftFirstPreL, leftFirstPreR, rightLastPreR, rightFirstPreR, rightFirstPreL, rightPreR_inPreL, rightPreRMinus1_inPreL, parentOfRightPreR_inPreL, rightLastPreL;
	int leftPreL_inPreR, leftSubtreeSize, rightPreLMinus1_inPreR, parentOfRightPreL, parentOfRightPreL_inPreR, leftPreR_inPreL, rightSubtreeSize, rightFirstPreR_inPreL;
	bool leftPart, rightPart, fForestIsTree, leftIsConsecutivePathNode, leftIsLeftSiblingOfPathNode;
	bool rightIsConsecutivePathNode, rightIsRightSiblingOfPathNode;
	unsigned char deleteSource, matchSource;
	unsigned long* deleteRow = nullptr;
	unsigned long* insertRow = nullptr;
	unsigned long* matchRow = nullptr;
	unsigned long* writeRow = nullptr;
	unsigned long* deleteTRow = nullptr;
	unsigned long* matchTRow = nullptr;
	CCTNode<NodeData>* rightNode = nullptr;
	enum class SpfAChoice : unsigned char { DELETE_NODE, INSERT_NODE, MATCH_NODE };
	SpfAChoice choice = SpfAChoice::DELETE_NODE;

	while(endPathNode >= currentSubtreePreL1) {
		leftBasePreL = endPathNode;
		leftBasePreR = leftIndexer.data.preLToPreR[endPathNode];
		leftLastPreR = -1;
		leftLastPreL = -1;
		endPathNode_in_preR = leftIndexer.data.preLToPreR[endPathNode];
		startPathNode_in_preR = startPathNode == -1 ? std::numeric_limits<int>::max() : leftIndexer.data.preLToPreR[startPathNode];
		parent_of_endPathNode = leftIndexer.data.parents[endPathNode];
		parent_of_endPathNode_in_preR = parent_of_endPathNode == -1 ? std::numeric_limits<int>::max() : leftIndexer.data.preLToPreR[parent_of_endPathNode];
		leftPart = startPathNode - endPathNode > 1;
		rightPart = startPathNode >= 0 && startPathNode_in_preR - endPathNode_in_preR > 1;

		if(pathType == PathType::RIGHT || (pathType == PathType::INNER && leftPart)) {
			if(startPathNode == -1) {
				leftFirstPreR = endPathNode_in_preR;
				leftFirstPreL = endPathNode;
			}
			else {
				leftFirstPreR = startPathNode_in_preR;
				leftFirstPreL = startPathNode - 1;
			}
			if(!rightPart) {
				leftLastPreR = endPathNode_in_preR;
			}
			rightLastPreR = rightIndexer.data.preLToPreR[currentSubtreePreL2];
			rightFirstPreR = (rightLastPreR + subtreeSize2) - 1;
			leftLastPreL = rightPart ? endPathNode + 1 : endPathNode;
			nextInForwardOrder[nextInForwardOrder.size() - 1] = -1;
			for(int i = currentSubtreePreL2; i < currentSubtreePreL2 + subtreeSize2; ++i) {
				nextInForwardOrder[static_cast<std::size_t>(i)] = -1;
				nextInTraversal[static_cast<std::size_t>(i)] = -1;
			}
			tmpForestSize1 = currentForestSize1;
			tmpForestCost1 = currentForestCost1;

			for(int rightPreR = rightFirstPreR; rightPreR >= rightLastPreR; --rightPreR) {
				rightFirstPreL = rightIndexer.data.preRToPreL[rightPreR];
				rightPreR_inPreL = rightIndexer.data.preRToPreL[rightPreR];
				rightPreRMinus1_inPreL = rightPreR <= rightIndexer.data.preLToPreR[currentSubtreePreL2] ? std::numeric_limits<int>::max() : rightIndexer.data.preRToPreL[rightPreR - 1];
				parentOfRightPreR_inPreL = rightIndexer.data.parents[rightPreR_inPreL];
				if(pathType == PathType::RIGHT) {
					if(rightFirstPreL == currentSubtreePreL2 || rightPreRMinus1_inPreL != parentOfRightPreR_inPreL) {
						rightLastPreL = rightFirstPreL;
					}
					else {
						rightLastPreL = rightIndexer.data.parents[rightFirstPreL] + 1;
					}
				}
				else {
					rightLastPreL = rightFirstPreL == currentSubtreePreL2 ? rightFirstPreL : currentSubtreePreL2 + 1;
				}
				updateForwardNextArray(rightIndexer.preLToLn[rightFirstPreL], rightFirstPreL, currentSubtreePreL2, nextInForwardOrder);
				updateTraversalNextArray(rightIndexer.preLToLn[rightFirstPreL], rightFirstPreL, nextInForwardOrder, nextInTraversal);
				int leftPreR = leftFirstPreR;
				currentForestSize1 = tmpForestSize1;
				currentForestCost1 = tmpForestCost1;

				for(int leftPreL = leftFirstPreL; leftPreL >= leftLastPreL; --leftPreL) {
					if(leftPreL == leftLastPreL && !rightPart) {
						leftPreR = leftLastPreR;
					}
					leftPathNode = leftIndexer.preLToNode[leftPreL];
					currentForestSize1++;
						currentForestCost1 += deleteCostFn(*leftPathNode);
						currentForestSize2 = rightIndexer.data.sizes[rightFirstPreL];
						currentForestCost2 = subtreeInsertCostFn(rightIndexer, rightFirstPreL);
					leftPreL_inPreR = leftIndexer.data.preLToPreR[leftPreL];
					fForestIsTree = leftPreL_inPreR == leftPreR;
					leftSubtreeSize = leftIndexer.data.sizes[leftPreL];
					leftIsConsecutivePathNode = startPathNode - leftPreL == 1;
					leftIsLeftSiblingOfPathNode = leftPreL + leftSubtreeSize == startPathNode;
					deleteRow = pathDist[static_cast<std::size_t>((leftPreL + 1) - leftBasePreL)];
					insertRow = pathDist[static_cast<std::size_t>(leftPreL - leftBasePreL)];
					matchRow = pathDist[0];
					writeRow = pathDist[static_cast<std::size_t>(leftPreL - leftBasePreL)];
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
							matchCand = currentForestCost1 - subtreeDeleteCostFn(leftIndexer, leftPreL);
						if(leftIsLeftSiblingOfPathNode) {
							matchSource = 3;
						}
					}
					if(matchSource == 1) {
						matchRow = pathDist[static_cast<std::size_t>((leftPreL + leftSubtreeSize) - leftBasePreL)];
					}

						int rightPreL = rightFirstPreL;
						choice = SpfAChoice::DELETE_NODE;
						switch(deleteSource) {
							case 1: deleteCand = deleteRow[static_cast<std::size_t>(rightPreL - rightBasePreL)]; break;
							case 2: deleteCand = subtreePathDist[static_cast<std::size_t>(rightPreL - rightBasePreL)][static_cast<std::size_t>(rightPreR - rightBasePreR)]; break;
							default: deleteCand = currentForestCost2; break;
						}
						deleteCand += deleteCostFn(*leftPathNode);
					minCost = deleteCand;
					if(currentForestSize2 == 1) {
						insertCand = currentForestCost1;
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
						writeRow[static_cast<std::size_t>(rightPreL - rightBasePreL)] = minCost;						rightPreL = nextInTraversal[static_cast<std::size_t>(rightPreL)];

						while(rightPreL >= rightLastPreL) {
							currentForestSize2++;
								currentForestCost2 += insertCostFn(*rightIndexer.preLToNode[rightPreR_inPreL]);
								choice = SpfAChoice::DELETE_NODE;
								switch(deleteSource) {
									case 1: deleteCand = deleteRow[static_cast<std::size_t>(rightPreL - rightBasePreL)] + deleteCostFn(*leftPathNode); break;
									case 2: deleteCand = subtreePathDist[static_cast<std::size_t>(rightPreL - rightBasePreL)][static_cast<std::size_t>(rightPreR - rightBasePreR)] + deleteCostFn(*leftPathNode); break;
									default: deleteCand = currentForestCost2 + deleteCostFn(*leftPathNode); break;
								}
								insertCand = insertRow[static_cast<std::size_t>(nextInForwardOrder[static_cast<std::size_t>(rightPreL)] - rightBasePreL)] + insertCostFn(*rightIndexer.preLToNode[rightPreL]);
							minCost = deleteCand;
							if(insertCand < minCost) {
								minCost = insertCand;
								choice = SpfAChoice::INSERT_NODE;
							}
							matchCand = getDeltaValue(leftPreL, rightPreL);
							if(matchCand < minCost) {
								switch(matchSource) {
								case 1:
									matchCand += matchRow[static_cast<std::size_t>(nextInForwardOrder[static_cast<std::size_t>((rightPreL + rightIndexer.data.sizes[rightPreL]) - 1)] - rightBasePreL)];
									break;
								case 2:
										matchCand += currentForestCost2 - subtreeInsertCostFn(rightIndexer, rightPreL);
									break;
								default:
									matchCand += subtreePathDist[static_cast<std::size_t>(nextInForwardOrder[static_cast<std::size_t>((rightPreL + rightIndexer.data.sizes[rightPreL]) - 1)] - rightBasePreL)][static_cast<std::size_t>(rightPreR - rightBasePreR)];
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
							writeRow[static_cast<std::size_t>(rightPreL - rightBasePreL)] = minCost;							rightPreL = nextInTraversal[static_cast<std::size_t>(rightPreL)];
						}
				}

					if(rightPreRMinus1_inPreL == parentOfRightPreR_inPreL) {
						if(!rightPart) {
							if(leftPart) {
								setDeltaValue(endPathNode, parentOfRightPreR_inPreL, pathDist[static_cast<std::size_t>((leftLastPreL + 1) - leftBasePreL)][static_cast<std::size_t>((rightPreRMinus1_inPreL + 1) - rightBasePreL)]);							}
							if(endPathNode > 0 && endPathNode == parent_of_endPathNode + 1 && endPathNode_in_preR == parent_of_endPathNode_in_preR + 1) {
								setDeltaValue(parent_of_endPathNode, parentOfRightPreR_inPreL, pathDist[static_cast<std::size_t>(leftLastPreL - leftBasePreL)][static_cast<std::size_t>((rightPreRMinus1_inPreL + 1) - rightBasePreL)]);							}
						}
						for(int leftPreL = leftFirstPreL; leftPreL >= leftLastPreL; --leftPreL) {
							parentForestCosts[static_cast<std::size_t>(leftPreL)] = pathDist[static_cast<std::size_t>(leftPreL - leftBasePreL)][static_cast<std::size_t>((parentOfRightPreR_inPreL + 1) - rightBasePreL)];						}
					}
					for(int rightPreL = rightFirstPreL; rightPreL >= rightLastPreL; rightPreL = nextInTraversal[static_cast<std::size_t>(rightPreL)]) {
						subtreePathDist[static_cast<std::size_t>(rightPreL - rightBasePreL)][static_cast<std::size_t>(rightPreR - rightBasePreR)] = pathDist[static_cast<std::size_t>(leftLastPreL - leftBasePreL)][static_cast<std::size_t>(rightPreL - rightBasePreL)];					}
				}
			}

		if(pathType == PathType::LEFT || (pathType == PathType::INNER && rightPart) || (pathType == PathType::INNER && !leftPart && !rightPart)) {
			if(startPathNode == -1) {
				leftFirstPreL = endPathNode;
				leftFirstPreR = leftIndexer.data.preLToPreR[endPathNode];
			}
			else {
				leftFirstPreR = leftIndexer.data.preLToPreR[startPathNode] - 1;
				leftFirstPreL = endPathNode + 1;
			}
			leftLastPreL = endPathNode;
			rightLastPreL = currentSubtreePreL2;
			rightFirstPreL = (rightLastPreL + subtreeSize2) - 1;
			leftLastPreR = leftIndexer.data.preLToPreR[endPathNode];
			nextInForwardOrder[nextInForwardOrder.size() - 1] = -1;
			for(int i = currentSubtreePreL2; i < currentSubtreePreL2 + subtreeSize2; ++i) {
				nextInForwardOrder[static_cast<std::size_t>(i)] = -1;
				nextInTraversal[static_cast<std::size_t>(i)] = -1;
			}
			tmpForestSize1 = currentForestSize1;
			tmpForestCost1 = currentForestCost1;

			for(int rightPreL = rightFirstPreL; rightPreL >= rightLastPreL; --rightPreL) {
				rightFirstPreR = rightIndexer.data.preLToPreR[rightPreL];
				updateForwardNextArray(rightIndexer.preRToLn[rightFirstPreR], rightFirstPreR, rightIndexer.data.preLToPreR[currentSubtreePreL2], nextInForwardOrder);
				updateTraversalNextArray(rightIndexer.preRToLn[rightFirstPreR], rightFirstPreR, nextInForwardOrder, nextInTraversal);
				int leftPreL = leftFirstPreL;
				rightPreLMinus1_inPreR = rightPreL <= currentSubtreePreL2 ? std::numeric_limits<int>::max() : rightIndexer.data.preLToPreR[rightPreL - 1];
				parentOfRightPreL = rightIndexer.data.parents[rightPreL];
				parentOfRightPreL_inPreR = parentOfRightPreL == -1 ? -1 : rightIndexer.data.preLToPreR[parentOfRightPreL];
				currentForestSize1 = tmpForestSize1;
				currentForestCost1 = tmpForestCost1;
				if(pathType == PathType::LEFT) {
					if(rightPreL == currentSubtreePreL2) {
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
					rightLastPreR = rightFirstPreR == rightIndexer.data.preLToPreR[currentSubtreePreL2] ? rightFirstPreR : rightIndexer.data.preLToPreR[currentSubtreePreL2];
				}

				for(int leftPreR = leftFirstPreR; leftPreR >= leftLastPreR; --leftPreR) {
					if(leftPreR == leftLastPreR) {
						leftPreL = leftLastPreL;
					}
					leftPreR_inPreL = leftIndexer.data.preRToPreL[leftPreR];
					CCTNode<NodeData>* rightPathNode = leftIndexer.preLToNode[leftPreR_inPreL];
					currentForestSize1++;
						currentForestCost1 += deleteCostFn(*rightPathNode);
						currentForestSize2 = rightIndexer.data.sizes[rightPreL];
						currentForestCost2 = subtreeInsertCostFn(rightIndexer, rightPreL);
					rightSubtreeSize = leftIndexer.data.sizes[leftPreR_inPreL];
					if(startPathNode > 0) {
						rightIsConsecutivePathNode = startPathNode_in_preR - leftPreR == 1;
						rightIsRightSiblingOfPathNode = leftPreR + rightSubtreeSize == startPathNode_in_preR;
					}
					else {
						rightIsConsecutivePathNode = false;
						rightIsRightSiblingOfPathNode = false;
					}
					fForestIsTree = leftPreR_inPreL == leftPreL;
					deleteRow = pathDist[static_cast<std::size_t>((leftPreR + 1) - leftBasePreR)];
					insertRow = pathDist[static_cast<std::size_t>(leftPreR - leftBasePreR)];
					matchRow = pathDist[0];
					writeRow = pathDist[static_cast<std::size_t>(leftPreR - leftBasePreR)];
					deleteTRow = subtreePathDist[static_cast<std::size_t>(rightPreL - rightBasePreL)];
					matchTRow = subtreePathDist[static_cast<std::size_t>(rightPreL - rightBasePreL)];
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
							matchCand = currentForestCost1 - subtreeDeleteCostFn(leftIndexer, leftPreR_inPreL);
						if(rightIsRightSiblingOfPathNode) {
							matchSource = 3;
						}
					}
					if(matchSource == 1) {
						matchRow = pathDist[static_cast<std::size_t>((leftPreR + rightSubtreeSize) - leftBasePreR)];
					}
					if(currentForestSize2 == 1) {
						insertCand = currentForestCost1;
					}
					else {
						insertCand = parentForestCosts[static_cast<std::size_t>(leftPreR)];
					}
						int rightPreR = rightFirstPreR;
						rightFirstPreR_inPreL = rightIndexer.data.preRToPreL[rightFirstPreR];
						currentForestSize2++;
						choice = SpfAChoice::DELETE_NODE;
						switch(deleteSource) {
							case 1: deleteCand = deleteRow[static_cast<std::size_t>(rightPreR - rightBasePreR)]; break;
							case 2: deleteCand = deleteTRow[static_cast<std::size_t>(rightPreR - rightBasePreR)]; break;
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
						writeRow[static_cast<std::size_t>(rightPreR - rightBasePreR)] = minCost;						rightPreR = nextInTraversal[static_cast<std::size_t>(rightPreR)];

						while(rightPreR >= rightLastPreR) {
							rightPreR_inPreL = rightIndexer.data.preRToPreL[rightPreR];
							currentForestSize2++;
								currentForestCost2 += insertCostFn(*rightIndexer.preLToNode[rightPreR_inPreL]);
								choice = SpfAChoice::DELETE_NODE;
								switch(deleteSource) {
									case 1: deleteCand = deleteRow[static_cast<std::size_t>(rightPreR - rightBasePreR)] + deleteCostFn(*rightPathNode); break;
									case 2: deleteCand = deleteTRow[static_cast<std::size_t>(rightPreR - rightBasePreR)] + deleteCostFn(*rightPathNode); break;
									default: deleteCand = currentForestCost2 + deleteCostFn(*rightPathNode); break;
								}
								insertCand = insertRow[static_cast<std::size_t>(nextInForwardOrder[static_cast<std::size_t>(rightPreR)] - rightBasePreR)] + insertCostFn(*rightIndexer.preLToNode[rightPreR_inPreL]);
							minCost = deleteCand;
							if(insertCand < minCost) {
								minCost = insertCand;
								choice = SpfAChoice::INSERT_NODE;
							}
							matchCand = getDeltaValue(leftPreR_inPreL, rightPreR_inPreL);
							if(matchCand < minCost) {
								switch(matchSource) {
								case 1:
									matchCand += matchRow[static_cast<std::size_t>(nextInForwardOrder[static_cast<std::size_t>((rightPreR + rightIndexer.data.sizes[rightPreR_inPreL]) - 1)] - rightBasePreR)];
									break;
								case 2:
										matchCand += currentForestCost2 - subtreeInsertCostFn(rightIndexer, rightPreR_inPreL);
									break;
								default:
									matchCand += matchTRow[static_cast<std::size_t>(nextInForwardOrder[static_cast<std::size_t>((rightPreR + rightIndexer.data.sizes[rightPreR_inPreL]) - 1)] - rightBasePreR)];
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
							writeRow[static_cast<std::size_t>(rightPreR - rightBasePreR)] = minCost;							rightPreR = nextInTraversal[static_cast<std::size_t>(rightPreR)];
						}
				}

					if(rightPreL > currentSubtreePreL2 && rightPreL - 1 == parentOfRightPreL) {
						if(rightPart) {
							setDeltaValue(endPathNode, parentOfRightPreL, pathDist[static_cast<std::size_t>((leftLastPreR + 1) - leftBasePreR)][static_cast<std::size_t>((rightPreLMinus1_inPreR + 1) - rightBasePreR)]);						}
						if(endPathNode > 0 && endPathNode == parent_of_endPathNode + 1 && endPathNode_in_preR == parent_of_endPathNode_in_preR + 1) {
							setDeltaValue(parent_of_endPathNode, parentOfRightPreL, pathDist[static_cast<std::size_t>(leftLastPreR - leftBasePreR)][static_cast<std::size_t>((rightPreLMinus1_inPreR + 1) - rightBasePreR)]);						}
						for(int leftPreR = leftFirstPreR; leftPreR >= leftLastPreR; --leftPreR) {
							parentForestCosts[static_cast<std::size_t>(leftPreR)] = pathDist[static_cast<std::size_t>(leftPreR - leftBasePreR)][static_cast<std::size_t>((parentOfRightPreL_inPreR + 1) - rightBasePreR)];						}
					}
					for(int rightPreR = rightFirstPreR; rightPreR >= rightLastPreR; rightPreR = nextInTraversal[static_cast<std::size_t>(rightPreR)]) {
						subtreePathDist[static_cast<std::size_t>(rightPreL - rightBasePreL)][static_cast<std::size_t>(rightPreR - rightBasePreR)] = pathDist[static_cast<std::size_t>(leftLastPreR - leftBasePreR)][static_cast<std::size_t>(rightPreR - rightBasePreR)];					}
				}
			}

		startPathNode = endPathNode;
		endPathNode = leftIndexer.data.parents[endPathNode];
	}
	return minCost;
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
		return spfL(leftIndexer, rightIndexer, treesSwapped);
	}
	if(gammaType == PathType::RIGHT) {
		return spfR(leftIndexer, rightIndexer, treesSwapped);
	}

	if(explicitPathLeafPreL < 0) {
		throw std::invalid_argument("Inner paths require an explicit encoded path leaf.");
	}
	return spfA(leftIndexer, rightIndexer, explicitPathLeafPreL, gammaType, treesSwapped);
}

} // namespace tedDetail

#endif // TRACELIB_TREEDIST_TED_SINGLE_PATH_IMPL_HPP
