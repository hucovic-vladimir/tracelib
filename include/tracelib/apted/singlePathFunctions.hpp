#ifndef TRACELIB_APTED_SINGLE_PATH_FUNCTIONS_HPP
#define TRACELIB_APTED_SINGLE_PATH_FUNCTIONS_HPP

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include <tracelib/apted/boundaryPathIndexer.hpp>
#include <tracelib/apted/common.hpp>
#include <tracelib/apted/dpTable.hpp>

namespace aptedDetail::singlePath {

struct FlatWorkspaceMatrix {
	std::size_t rowCount = 0;
	std::size_t colCount = 0;
	std::vector<unsigned long> values{};

	void prepare(std::size_t rows, std::size_t cols) {
		rowCount = rows;
		colCount = cols;
		values.assign(rows * cols, 0UL);
	}

	unsigned long* operator[](std::size_t row) {
		return values.data() + row * colCount;
	}

	const unsigned long* operator[](std::size_t row) const {
		return values.data() + row * colCount;
	}
};

struct SinglePathScratch {
	std::vector<int> keyRoots{};
	FlatWorkspaceMatrix forestdist{};
	FlatWorkspaceMatrix s{};
	FlatWorkspaceMatrix t{};
	std::vector<unsigned long> q{};
	std::vector<int> fn{};
	std::vector<int> ft{};

	void prepareForestDist(std::size_t leftSize, std::size_t rightSize) {
		keyRoots.assign(rightSize, -1);
		forestdist.prepare(leftSize + 1, rightSize + 1);
	}

	void prepareInnerPath(std::size_t subtreeSize1, std::size_t subtreeSize2, std::size_t maxTreeSize) {
		s.prepare(subtreeSize1 + 1, subtreeSize2 + 1);
		t.prepare(subtreeSize2 + 1, subtreeSize2 + 1);
		q.assign(maxTreeSize + 1, 0);
		if(fn.size() < maxTreeSize + 2) {
			fn.resize(maxTreeSize + 2, -1);
		}
		if(ft.size() < maxTreeSize + 2) {
			ft.resize(maxTreeSize + 2, -1);
		}
	}
};

template <class NodeData, class Storage, class CostModel>
unsigned long getBoundaryDeltaValue(
	const TreeIndexer<NodeData>& leftIndexer,
	int leftPreL,
	const TreeIndexer<NodeData>& rightIndexer,
	int rightPreL,
	const DPTable<NodeData, Storage>& delta,
	const CostModel& costModel,
	bool treesSwapped = false
) {
	// APTED boundary delta represents the cost of editing the forests below both roots.
	// For single-node subtrees this is not "size - 1" under custom costs; it is the
	// accumulated subtree insert/delete cost without the root operation.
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
	if(!delta.containsOriented(*leftNode, *rightNode, treesSwapped)) {
		throw std::out_of_range("Boundary-path delta table is not bound for a subtree pair.");
	}
	return delta.readOriented(*leftNode, *rightNode, treesSwapped);
}

template <class NodeData, class Storage, class CostModel>
unsigned long spf1(
	const TreeIndexer<NodeData>& leftIndexer,
	int leftPreL,
	const TreeIndexer<NodeData>& rightIndexer,
	int rightPreL,
	DPTable<NodeData, Storage>& delta,
	const CostModel& costModel
) {
	const int leftSize = leftIndexer.data.sizes[leftPreL];
	const int rightSize = rightIndexer.data.sizes[rightPreL];
	CCTNode<NodeData>& leftRoot = *leftIndexer.preLToNode[leftPreL];
	CCTNode<NodeData>& rightRoot = *rightIndexer.preLToNode[rightPreL];

	if(leftSize == 1 && rightSize == 1) {
		delta.writeOriented(leftRoot, rightRoot, 0UL);
		return std::min(
			costMatch(costModel, leftRoot, rightRoot),
			costDelete(costModel, leftRoot) + costInsert(costModel, rightRoot)
		);
	}

	if(leftSize == 1) {
		const unsigned long subtreeInsertCost = rightIndexer.preLToSumInsCost[rightPreL];
		delta.writeOriented(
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
	delta.writeOriented(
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

template <class NodeData>
int computeKeyRoots(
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

template <class NodeData>
int computeRevKeyRoots(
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

template <class NodeData, class Storage, class CostModel>
void treeEditDistLeft(
	const TreeIndexer<NodeData>& leftIndexer,
	const TreeIndexer<NodeData>& rightIndexer,
	int leftSubtree,
	int rightSubtree,
	FlatWorkspaceMatrix& forestdist,
	DPTable<NodeData, Storage>& delta,
	const CostModel& costModel,
	bool treesSwapped = false
) {
	int i = leftIndexer.data.preLToPostL[leftSubtree];
	int j = rightIndexer.data.preLToPostL[rightSubtree];
	int ioff = leftIndexer.postLToLld[i] - 1;
	int joff = rightIndexer.postLToLld[j] - 1;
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
	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		forestdist[i1][0] = forestdist[i1 - 1][0] + deleteCost(*leftIndexer.preLToNode[leftIndexer.data.postLToPreL[i1 + ioff]]);
	}
	for(int j1 = 1; j1 <= j - joff; ++j1) {
		forestdist[0][j1] = forestdist[0][j1 - 1] + insertCost(*rightIndexer.preLToNode[rightIndexer.data.postLToPreL[j1 + joff]]);
	}

	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		for(int j1 = 1; j1 <= j - joff; ++j1) {
			int leftPreL = leftIndexer.data.postLToPreL[i1 + ioff];
				int rightPreL = rightIndexer.data.postLToPreL[j1 + joff];
				CCTNode<NodeData>* leftNode = leftIndexer.preLToNode[leftPreL];
				CCTNode<NodeData>* rightNode = rightIndexer.preLToNode[rightPreL];

				unsigned long currentRenameCost = renameCost(*leftNode, *rightNode);
				unsigned long deleteCandidate = forestdist[i1 - 1][j1] + deleteCost(*leftNode);
				unsigned long insertCandidate = forestdist[i1][j1 - 1] + insertCost(*rightNode);
				unsigned long matchCandidate = 0;

				bool currentForestsAreSubtrees =
					leftIndexer.postLToLld[i1 + ioff] == leftIndexer.postLToLld[i] &&
					rightIndexer.postLToLld[j1 + joff] == rightIndexer.postLToLld[j];
				if(currentForestsAreSubtrees) {
					matchCandidate = forestdist[i1 - 1][j1 - 1] + currentRenameCost;
					delta.writeOriented(*leftNode, *rightNode, forestdist[i1 - 1][j1 - 1], treesSwapped);
				}
				else {
					matchCandidate =
						forestdist[leftIndexer.postLToLld[i1 + ioff] - 1 - ioff][rightIndexer.postLToLld[j1 + joff] - 1 - joff] +
						getBoundaryDeltaValue(leftIndexer, leftPreL, rightIndexer, rightPreL, delta, costModel, treesSwapped) +
						currentRenameCost;
				}

			ForestDecision decision = chooseForestDecision(deleteCandidate, insertCandidate, matchCandidate);
			switch(decision) {
				case ForestDecision::DELETE_LEFT_ROOT:
					forestdist[i1][j1] = deleteCandidate;
					break;
				case ForestDecision::INSERT_LEFT_ROOT:
					forestdist[i1][j1] = insertCandidate;
					break;
				case ForestDecision::MATCH_WHOLE_TREE:
					forestdist[i1][j1] = matchCandidate;
					break;
				case ForestDecision::TERMINAL:
					break;
			}
		}
	}
}

template <class NodeData, class Storage, class CostModel>
void treeEditDistRight(
	const TreeIndexer<NodeData>& leftIndexer,
	const TreeIndexer<NodeData>& rightIndexer,
	int leftSubtree,
	int rightSubtree,
	FlatWorkspaceMatrix& forestdist,
	DPTable<NodeData, Storage>& delta,
	const CostModel& costModel,
	bool treesSwapped = false
) {
	int i = leftIndexer.data.preLToPostR[leftSubtree];
	int j = rightIndexer.data.preLToPostR[rightSubtree];
	int ioff = leftIndexer.postRToRld[i] - 1;
	int joff = rightIndexer.postRToRld[j] - 1;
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
	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		forestdist[i1][0] = forestdist[i1 - 1][0] + deleteCost(*leftIndexer.preLToNode[leftIndexer.data.postRToPreL[i1 + ioff]]);
	}
	for(int j1 = 1; j1 <= j - joff; ++j1) {
		forestdist[0][j1] = forestdist[0][j1 - 1] + insertCost(*rightIndexer.preLToNode[rightIndexer.data.postRToPreL[j1 + joff]]);
	}

	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		for(int j1 = 1; j1 <= j - joff; ++j1) {
			int leftPreL = leftIndexer.data.postRToPreL[i1 + ioff];
				int rightPreL = rightIndexer.data.postRToPreL[j1 + joff];
				CCTNode<NodeData>* leftNode = leftIndexer.preLToNode[leftPreL];
				CCTNode<NodeData>* rightNode = rightIndexer.preLToNode[rightPreL];

				unsigned long currentRenameCost = renameCost(*leftNode, *rightNode);
				unsigned long deleteCandidate = forestdist[i1 - 1][j1] + deleteCost(*leftNode);
				unsigned long insertCandidate = forestdist[i1][j1 - 1] + insertCost(*rightNode);
				unsigned long matchCandidate = 0;

				bool currentForestsAreSubtrees =
					leftIndexer.postRToRld[i1 + ioff] == leftIndexer.postRToRld[i] &&
					rightIndexer.postRToRld[j1 + joff] == rightIndexer.postRToRld[j];
				if(currentForestsAreSubtrees) {
					matchCandidate = forestdist[i1 - 1][j1 - 1] + currentRenameCost;
					delta.writeOriented(*leftNode, *rightNode, forestdist[i1 - 1][j1 - 1], treesSwapped);
				}
				else {
					matchCandidate =
						forestdist[leftIndexer.postRToRld[i1 + ioff] - 1 - ioff][rightIndexer.postRToRld[j1 + joff] - 1 - joff] +
						getBoundaryDeltaValue(leftIndexer, leftPreL, rightIndexer, rightPreL, delta, costModel, treesSwapped) +
						currentRenameCost;
				}

			ForestDecision decision = chooseForestDecision(deleteCandidate, insertCandidate, matchCandidate);
			switch(decision) {
				case ForestDecision::DELETE_LEFT_ROOT:
					forestdist[i1][j1] = deleteCandidate;
					break;
				case ForestDecision::INSERT_LEFT_ROOT:
					forestdist[i1][j1] = insertCandidate;
					break;
				case ForestDecision::MATCH_WHOLE_TREE:
					forestdist[i1][j1] = matchCandidate;
					break;
				case ForestDecision::TERMINAL:
					break;
			}
		}
	}
}

template <class NodeData, class Storage>
unsigned long spfL(
	TreeIndexer<NodeData>& leftIndexer,
	TreeIndexer<NodeData>& rightIndexer,
	DPTable<NodeData, Storage>& delta,
	const auto& costModel,
	SinglePathScratch& scratch,
	bool treesSwapped = false
) {
	int leftCurrent = leftIndexer.getCurrentNode();
	int rightCurrent = rightIndexer.getCurrentNode();

	scratch.prepareForestDist(
		static_cast<std::size_t>(leftIndexer.data.sizes[leftCurrent]),
		static_cast<std::size_t>(rightIndexer.data.sizes[rightCurrent])
	);
	std::vector<int>& keyRoots = scratch.keyRoots;
	int firstKeyRoot = computeKeyRoots(
		rightIndexer,
		rightCurrent,
		rightIndexer.preLToLld[rightCurrent],
		keyRoots,
		0
	);

	FlatWorkspaceMatrix& forestdist = scratch.forestdist;
	for(int keyRootIndex = firstKeyRoot - 1; keyRootIndex >= 0; --keyRootIndex) {
		treeEditDistLeft(
			leftIndexer,
			rightIndexer,
			leftCurrent,
			keyRoots[keyRootIndex],
			forestdist,
			delta,
			costModel,
			treesSwapped
		);
	}
	return forestdist[leftIndexer.data.sizes[leftCurrent]][rightIndexer.data.sizes[rightCurrent]];
}

template <class NodeData, class Storage>
unsigned long spfL(
	CCTNode<NodeData>& leftSubtreeRoot,
	CCTNode<NodeData>& rightSubtreeRoot,
	DPTable<NodeData, Storage>& delta,
	const auto& costModel,
	bool treesSwapped = false
) {
	TreeIndexer<NodeData> leftIndexer(leftSubtreeRoot, costModel);
	TreeIndexer<NodeData> rightIndexer(rightSubtreeRoot, costModel);
	SinglePathScratch scratch{};
	return spfL(leftIndexer, rightIndexer, delta, costModel, scratch, treesSwapped);
}

template <class NodeData, class Storage>
unsigned long spfR(
	TreeIndexer<NodeData>& leftIndexer,
	TreeIndexer<NodeData>& rightIndexer,
	DPTable<NodeData, Storage>& delta,
	const auto& costModel,
	SinglePathScratch& scratch,
	bool treesSwapped = false
) {
	int leftCurrent = leftIndexer.getCurrentNode();
	int rightCurrent = rightIndexer.getCurrentNode();

	scratch.prepareForestDist(
		static_cast<std::size_t>(leftIndexer.data.sizes[leftCurrent]),
		static_cast<std::size_t>(rightIndexer.data.sizes[rightCurrent])
	);
	std::vector<int>& revKeyRoots = scratch.keyRoots;
	int firstKeyRoot = computeRevKeyRoots(
		rightIndexer,
		rightCurrent,
		rightIndexer.preLToRld[rightCurrent],
		revKeyRoots,
		0
	);

	FlatWorkspaceMatrix& forestdist = scratch.forestdist;
	for(int keyRootIndex = firstKeyRoot - 1; keyRootIndex >= 0; --keyRootIndex) {
		treeEditDistRight(
			leftIndexer,
			rightIndexer,
			leftCurrent,
			revKeyRoots[keyRootIndex],
			forestdist,
			delta,
			costModel,
			treesSwapped
		);
	}
	return forestdist[leftIndexer.data.sizes[leftCurrent]][rightIndexer.data.sizes[rightCurrent]];
}

template <class NodeData, class Storage>
unsigned long spfR(
	CCTNode<NodeData>& leftSubtreeRoot,
	CCTNode<NodeData>& rightSubtreeRoot,
	DPTable<NodeData, Storage>& delta,
	const auto& costModel,
	bool treesSwapped = false
) {
	TreeIndexer<NodeData> leftIndexer(leftSubtreeRoot, costModel);
	TreeIndexer<NodeData> rightIndexer(rightSubtreeRoot, costModel);
	SinglePathScratch scratch{};
	return spfR(leftIndexer, rightIndexer, delta, costModel, scratch, treesSwapped);
}

inline void updateFnArray(int lnForNode, int node, int currentSubtreePreL, std::vector<int>& fn) {
	if(lnForNode >= currentSubtreePreL) {
		fn[node] = fn[lnForNode];
		fn[lnForNode] = node;
	}
	else {
		fn[node] = fn[fn.size() - 1];
		fn[fn.size() - 1] = node;
	}
}

inline void updateFtArray(int lnForNode, int node, const std::vector<int>& fn, std::vector<int>& ft) {
	ft[node] = lnForNode;
	if(fn[node] > -1) {
		ft[fn[node]] = node;
	}
}

template <class NodeData>
std::vector<CCTNode<NodeData>*> getRelevantSubtreesForEncodedPath(
	const TreeIndexer<NodeData>& indexer,
	int subtreeRootPreL,
	int pathLeafPreL
) {
	// Full APTED uses an explicit root-to-leaf path selected during strategy
	// computation. Relevant subtrees are the children of path nodes that are not
	// on that selected path.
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

template <class NodeData, class Storage>
unsigned long spfA(
	TreeIndexer<NodeData>& it1,
	TreeIndexer<NodeData>& it2,
	int pathID,
	PathType pathType,
	DPTable<NodeData, Storage>& delta,
	const auto& costModel,
	SinglePathScratch& scratch,
	bool treesSwapped = false
) {
	auto getDeltaValue = [&](int leftPreL, int rightPreL) -> unsigned long {
		return getBoundaryDeltaValue(it1, leftPreL, it2, rightPreL, delta, costModel, treesSwapped);
	};
	auto setDeltaValue = [&](int leftPreL, int rightPreL, unsigned long value) {
		CCTNode<NodeData>* leftNode = it1.preLToNode[leftPreL];
		CCTNode<NodeData>* rightNode = it2.preLToNode[rightPreL];
		delta.writeOriented(*leftNode, *rightNode, value, treesSwapped);
	};
	auto deleteCost = [&](const CCTNode<NodeData>& node) -> unsigned long {
		return orientedDeleteCost(costModel, node, treesSwapped);
	};
	auto insertCost = [&](const CCTNode<NodeData>& node) -> unsigned long {
		return orientedInsertCost(costModel, node, treesSwapped);
	};
	auto renameCost = [&](const CCTNode<NodeData>& leftNode, const CCTNode<NodeData>& rightNode) -> unsigned long {
		return orientedMatchCost(costModel, leftNode, rightNode, treesSwapped);
	};
	auto subtreeDeleteCost = [&](const TreeIndexer<NodeData>& indexer, int preL) -> unsigned long {
		return treesSwapped ? indexer.preLToSumInsCost[preL] : indexer.preLToSumDelCost[preL];
	};
	auto subtreeInsertCost = [&](const TreeIndexer<NodeData>& indexer, int preL) -> unsigned long {
		return treesSwapped ? indexer.preLToSumDelCost[preL] : indexer.preLToSumInsCost[preL];
	};

	CCTNode<NodeData>* lFNode = nullptr;
	int currentSubtreePreL1 = it1.getCurrentNode();
	int currentSubtreePreL2 = it2.getCurrentNode();
	int subtreeSize1 = it1.data.sizes[currentSubtreePreL1];
	int subtreeSize2 = it2.data.sizes[currentSubtreePreL2];
	scratch.prepareInnerPath(
		static_cast<std::size_t>(subtreeSize1),
		static_cast<std::size_t>(subtreeSize2),
		static_cast<std::size_t>(std::max(it1.getSize(), it2.getSize()))
	);
	FlatWorkspaceMatrix& t = scratch.t;
	FlatWorkspaceMatrix& s = scratch.s;
	std::vector<unsigned long>& q = scratch.q;
	std::vector<int>& fn = scratch.fn;
	std::vector<int>& ft = scratch.ft;

	unsigned long minCost = 0;
	unsigned long sp1 = 0;
	unsigned long sp2 = 0;
	unsigned long sp3 = 0;
	unsigned long currentForestCost1 = 0;
	unsigned long currentForestCost2 = 0;
	unsigned long tmpForestCost1 = 0;
	int currentForestSize1 = 0;
	int currentForestSize2 = 0;
	int tmpForestSize1 = 0;
	int startPathNode = -1;
	int endPathNode = pathID;
	int it1PreLoff = endPathNode;
	int it2PreLoff = currentSubtreePreL2;
	int it1PreRoff = it1.data.preLToPreR[endPathNode];
	int it2PreRoff = it2.data.preLToPreR[it2PreLoff];

	int rFlast, lFlast, endPathNode_in_preR, startPathNode_in_preR, parent_of_endPathNode, parent_of_endPathNode_in_preR;
	int lFfirst, rFfirst, rGlast, rGfirst, lGfirst, rG_in_preL, rGminus1_in_preL, parent_of_rG_in_preL, lGlast;
	int lF_in_preR, lFSubtreeSize, lGminus1_in_preR, parent_of_lG, parent_of_lG_in_preR, rF_in_preL, rFSubtreeSize, rGfirst_in_preL;
	bool leftPart, rightPart, fForestIsTree, lFIsConsecutiveNodeOfCurrentPathNode, lFIsLeftSiblingOfCurrentPathNode;
	bool rFIsConsecutiveNodeOfCurrentPathNode, rFIsRightSiblingOfCurrentPathNode;
	unsigned char sp1source, sp3source;
	unsigned long* sp1spointer = nullptr;
	unsigned long* sp2spointer = nullptr;
	unsigned long* sp3spointer = nullptr;
	unsigned long* swritepointer = nullptr;
	unsigned long* sp1tpointer = nullptr;
	unsigned long* sp3tpointer = nullptr;
	CCTNode<NodeData>* rightNode = nullptr;
	enum class SpfAChoice : unsigned char { DELETE_NODE, INSERT_NODE, MATCH_NODE };
	SpfAChoice choice = SpfAChoice::DELETE_NODE;

	while(endPathNode >= currentSubtreePreL1) {
		it1PreLoff = endPathNode;
		it1PreRoff = it1.data.preLToPreR[endPathNode];
		rFlast = -1;
		lFlast = -1;
		endPathNode_in_preR = it1.data.preLToPreR[endPathNode];
		startPathNode_in_preR = startPathNode == -1 ? std::numeric_limits<int>::max() : it1.data.preLToPreR[startPathNode];
		parent_of_endPathNode = it1.data.parents[endPathNode];
		parent_of_endPathNode_in_preR = parent_of_endPathNode == -1 ? std::numeric_limits<int>::max() : it1.data.preLToPreR[parent_of_endPathNode];
		leftPart = startPathNode - endPathNode > 1;
		rightPart = startPathNode >= 0 && startPathNode_in_preR - endPathNode_in_preR > 1;

		if(pathType == PathType::RIGHT || (pathType == PathType::INNER && leftPart)) {
			if(startPathNode == -1) {
				rFfirst = endPathNode_in_preR;
				lFfirst = endPathNode;
			}
			else {
				rFfirst = startPathNode_in_preR;
				lFfirst = startPathNode - 1;
			}
			if(!rightPart) {
				rFlast = endPathNode_in_preR;
			}
			rGlast = it2.data.preLToPreR[currentSubtreePreL2];
			rGfirst = (rGlast + subtreeSize2) - 1;
			lFlast = rightPart ? endPathNode + 1 : endPathNode;
			fn[fn.size() - 1] = -1;
			for(int i = currentSubtreePreL2; i < currentSubtreePreL2 + subtreeSize2; ++i) {
				fn[static_cast<std::size_t>(i)] = -1;
				ft[static_cast<std::size_t>(i)] = -1;
			}
			tmpForestSize1 = currentForestSize1;
			tmpForestCost1 = currentForestCost1;

			for(int rG = rGfirst; rG >= rGlast; --rG) {
				lGfirst = it2.data.preRToPreL[rG];
				rG_in_preL = it2.data.preRToPreL[rG];
				rGminus1_in_preL = rG <= it2.data.preLToPreR[currentSubtreePreL2] ? std::numeric_limits<int>::max() : it2.data.preRToPreL[rG - 1];
				parent_of_rG_in_preL = it2.data.parents[rG_in_preL];
				if(pathType == PathType::RIGHT) {
					if(lGfirst == currentSubtreePreL2 || rGminus1_in_preL != parent_of_rG_in_preL) {
						lGlast = lGfirst;
					}
					else {
						lGlast = it2.data.parents[lGfirst] + 1;
					}
				}
				else {
					lGlast = lGfirst == currentSubtreePreL2 ? lGfirst : currentSubtreePreL2 + 1;
				}
				updateFnArray(it2.preLToLn[lGfirst], lGfirst, currentSubtreePreL2, fn);
				updateFtArray(it2.preLToLn[lGfirst], lGfirst, fn, ft);
				int rF = rFfirst;
				currentForestSize1 = tmpForestSize1;
				currentForestCost1 = tmpForestCost1;

				for(int lF = lFfirst; lF >= lFlast; --lF) {
					if(lF == lFlast && !rightPart) {
						rF = rFlast;
					}
					lFNode = it1.preLToNode[lF];
					currentForestSize1++;
						currentForestCost1 += deleteCost(*lFNode);
						currentForestSize2 = it2.data.sizes[lGfirst];
						currentForestCost2 = subtreeInsertCost(it2, lGfirst);
					lF_in_preR = it1.data.preLToPreR[lF];
					fForestIsTree = lF_in_preR == rF;
					lFSubtreeSize = it1.data.sizes[lF];
					lFIsConsecutiveNodeOfCurrentPathNode = startPathNode - lF == 1;
					lFIsLeftSiblingOfCurrentPathNode = lF + lFSubtreeSize == startPathNode;
					sp1spointer = s[static_cast<std::size_t>((lF + 1) - it1PreLoff)];
					sp2spointer = s[static_cast<std::size_t>(lF - it1PreLoff)];
					sp3spointer = s[0];
					swritepointer = s[static_cast<std::size_t>(lF - it1PreLoff)];
					sp1source = 1;
					sp3source = 1;
					if(fForestIsTree) {
						if(lFSubtreeSize == 1) {
							sp1source = 3;
						}
						else if(lFIsConsecutiveNodeOfCurrentPathNode) {
							sp1source = 2;
						}
						sp3 = 0;
						sp3source = 2;
					}
					else {
						if(lFIsConsecutiveNodeOfCurrentPathNode) {
							sp1source = 2;
						}
							sp3 = currentForestCost1 - subtreeDeleteCost(it1, lF);
						if(lFIsLeftSiblingOfCurrentPathNode) {
							sp3source = 3;
						}
					}
					if(sp3source == 1) {
						sp3spointer = s[static_cast<std::size_t>((lF + lFSubtreeSize) - it1PreLoff)];
					}

						int lG = lGfirst;
						choice = SpfAChoice::DELETE_NODE;
						switch(sp1source) {
							case 1: sp1 = sp1spointer[static_cast<std::size_t>(lG - it2PreLoff)]; break;
							case 2: sp1 = t[static_cast<std::size_t>(lG - it2PreLoff)][static_cast<std::size_t>(rG - it2PreRoff)]; break;
							default: sp1 = currentForestCost2; break;
						}
						sp1 += deleteCost(*lFNode);
					minCost = sp1;
					if(currentForestSize2 == 1) {
						sp2 = currentForestCost1;
					}
					else {
						sp2 = q[static_cast<std::size_t>(lF)];
					}
							sp2 += insertCost(*it2.preLToNode[lG]);
						if(sp2 < minCost) {
							minCost = sp2;
							choice = SpfAChoice::INSERT_NODE;
						}
						if(sp3 < minCost) {
							sp3 += getDeltaValue(lF, lG);
							if(sp3 < minCost) {
									sp3 += renameCost(*lFNode, *it2.preLToNode[lG]);
								if(sp3 < minCost) {
									minCost = sp3;
									choice = SpfAChoice::MATCH_NODE;
								}
							}
						}
						swritepointer[static_cast<std::size_t>(lG - it2PreLoff)] = minCost;						lG = ft[static_cast<std::size_t>(lG)];

						while(lG >= lGlast) {
							currentForestSize2++;
								currentForestCost2 += insertCost(*it2.preLToNode[rG_in_preL]);
								choice = SpfAChoice::DELETE_NODE;
								switch(sp1source) {
									case 1: sp1 = sp1spointer[static_cast<std::size_t>(lG - it2PreLoff)] + deleteCost(*lFNode); break;
									case 2: sp1 = t[static_cast<std::size_t>(lG - it2PreLoff)][static_cast<std::size_t>(rG - it2PreRoff)] + deleteCost(*lFNode); break;
									default: sp1 = currentForestCost2 + deleteCost(*lFNode); break;
								}
								sp2 = sp2spointer[static_cast<std::size_t>(fn[static_cast<std::size_t>(lG)] - it2PreLoff)] + insertCost(*it2.preLToNode[lG]);
							minCost = sp1;
							if(sp2 < minCost) {
								minCost = sp2;
								choice = SpfAChoice::INSERT_NODE;
							}
							sp3 = getDeltaValue(lF, lG);
							if(sp3 < minCost) {
								switch(sp3source) {
								case 1:
									sp3 += sp3spointer[static_cast<std::size_t>(fn[static_cast<std::size_t>((lG + it2.data.sizes[lG]) - 1)] - it2PreLoff)];
									break;
								case 2:
										sp3 += currentForestCost2 - subtreeInsertCost(it2, lG);
									break;
								default:
									sp3 += t[static_cast<std::size_t>(fn[static_cast<std::size_t>((lG + it2.data.sizes[lG]) - 1)] - it2PreLoff)][static_cast<std::size_t>(rG - it2PreRoff)];
									break;
								}
								if(sp3 < minCost) {
									rightNode = it2.preLToNode[lG];
										sp3 += renameCost(*lFNode, *rightNode);
									if(sp3 < minCost) {
										minCost = sp3;
										choice = SpfAChoice::MATCH_NODE;
									}
								}
							}
							swritepointer[static_cast<std::size_t>(lG - it2PreLoff)] = minCost;							lG = ft[static_cast<std::size_t>(lG)];
						}
				}

					if(rGminus1_in_preL == parent_of_rG_in_preL) {
						if(!rightPart) {
							if(leftPart) {
								setDeltaValue(endPathNode, parent_of_rG_in_preL, s[static_cast<std::size_t>((lFlast + 1) - it1PreLoff)][static_cast<std::size_t>((rGminus1_in_preL + 1) - it2PreLoff)]);							}
							if(endPathNode > 0 && endPathNode == parent_of_endPathNode + 1 && endPathNode_in_preR == parent_of_endPathNode_in_preR + 1) {
								setDeltaValue(parent_of_endPathNode, parent_of_rG_in_preL, s[static_cast<std::size_t>(lFlast - it1PreLoff)][static_cast<std::size_t>((rGminus1_in_preL + 1) - it2PreLoff)]);							}
						}
						for(int lF = lFfirst; lF >= lFlast; --lF) {
							q[static_cast<std::size_t>(lF)] = s[static_cast<std::size_t>(lF - it1PreLoff)][static_cast<std::size_t>((parent_of_rG_in_preL + 1) - it2PreLoff)];						}
					}
					for(int lG = lGfirst; lG >= lGlast; lG = ft[static_cast<std::size_t>(lG)]) {
						t[static_cast<std::size_t>(lG - it2PreLoff)][static_cast<std::size_t>(rG - it2PreRoff)] = s[static_cast<std::size_t>(lFlast - it1PreLoff)][static_cast<std::size_t>(lG - it2PreLoff)];					}
				}
			}

		if(pathType == PathType::LEFT || (pathType == PathType::INNER && rightPart) || (pathType == PathType::INNER && !leftPart && !rightPart)) {
			if(startPathNode == -1) {
				lFfirst = endPathNode;
				rFfirst = it1.data.preLToPreR[endPathNode];
			}
			else {
				rFfirst = it1.data.preLToPreR[startPathNode] - 1;
				lFfirst = endPathNode + 1;
			}
			lFlast = endPathNode;
			lGlast = currentSubtreePreL2;
			lGfirst = (lGlast + subtreeSize2) - 1;
			rFlast = it1.data.preLToPreR[endPathNode];
			fn[fn.size() - 1] = -1;
			for(int i = currentSubtreePreL2; i < currentSubtreePreL2 + subtreeSize2; ++i) {
				fn[static_cast<std::size_t>(i)] = -1;
				ft[static_cast<std::size_t>(i)] = -1;
			}
			tmpForestSize1 = currentForestSize1;
			tmpForestCost1 = currentForestCost1;

			for(int lG = lGfirst; lG >= lGlast; --lG) {
				rGfirst = it2.data.preLToPreR[lG];
				updateFnArray(it2.preRToLn[rGfirst], rGfirst, it2.data.preLToPreR[currentSubtreePreL2], fn);
				updateFtArray(it2.preRToLn[rGfirst], rGfirst, fn, ft);
				int lF = lFfirst;
				lGminus1_in_preR = lG <= currentSubtreePreL2 ? std::numeric_limits<int>::max() : it2.data.preLToPreR[lG - 1];
				parent_of_lG = it2.data.parents[lG];
				parent_of_lG_in_preR = parent_of_lG == -1 ? -1 : it2.data.preLToPreR[parent_of_lG];
				currentForestSize1 = tmpForestSize1;
				currentForestCost1 = tmpForestCost1;
				if(pathType == PathType::LEFT) {
					if(lG == currentSubtreePreL2) {
						rGlast = rGfirst;
					}
					else if(it2.data.children[parent_of_lG][0] != lG) {
						rGlast = rGfirst;
					}
					else {
						rGlast = it2.data.preLToPreR[parent_of_lG] + 1;
					}
				}
				else {
					rGlast = rGfirst == it2.data.preLToPreR[currentSubtreePreL2] ? rGfirst : it2.data.preLToPreR[currentSubtreePreL2];
				}

				for(int rF = rFfirst; rF >= rFlast; --rF) {
					if(rF == rFlast) {
						lF = lFlast;
					}
					rF_in_preL = it1.data.preRToPreL[rF];
					CCTNode<NodeData>* rFNode = it1.preLToNode[rF_in_preL];
					currentForestSize1++;
						currentForestCost1 += deleteCost(*rFNode);
						currentForestSize2 = it2.data.sizes[lG];
						currentForestCost2 = subtreeInsertCost(it2, lG);
					rFSubtreeSize = it1.data.sizes[rF_in_preL];
					if(startPathNode > 0) {
						rFIsConsecutiveNodeOfCurrentPathNode = startPathNode_in_preR - rF == 1;
						rFIsRightSiblingOfCurrentPathNode = rF + rFSubtreeSize == startPathNode_in_preR;
					}
					else {
						rFIsConsecutiveNodeOfCurrentPathNode = false;
						rFIsRightSiblingOfCurrentPathNode = false;
					}
					fForestIsTree = rF_in_preL == lF;
					sp1spointer = s[static_cast<std::size_t>((rF + 1) - it1PreRoff)];
					sp2spointer = s[static_cast<std::size_t>(rF - it1PreRoff)];
					sp3spointer = s[0];
					swritepointer = s[static_cast<std::size_t>(rF - it1PreRoff)];
					sp1tpointer = t[static_cast<std::size_t>(lG - it2PreLoff)];
					sp3tpointer = t[static_cast<std::size_t>(lG - it2PreLoff)];
					sp1source = 1;
					sp3source = 1;
					if(fForestIsTree) {
						if(rFSubtreeSize == 1) {
							sp1source = 3;
						}
						else if(rFIsConsecutiveNodeOfCurrentPathNode) {
							sp1source = 2;
						}
						sp3 = 0;
						sp3source = 2;
					}
					else {
						if(rFIsConsecutiveNodeOfCurrentPathNode) {
							sp1source = 2;
						}
							sp3 = currentForestCost1 - subtreeDeleteCost(it1, rF_in_preL);
						if(rFIsRightSiblingOfCurrentPathNode) {
							sp3source = 3;
						}
					}
					if(sp3source == 1) {
						sp3spointer = s[static_cast<std::size_t>((rF + rFSubtreeSize) - it1PreRoff)];
					}
					if(currentForestSize2 == 1) {
						sp2 = currentForestCost1;
					}
					else {
						sp2 = q[static_cast<std::size_t>(rF)];
					}
						int rG = rGfirst;
						rGfirst_in_preL = it2.data.preRToPreL[rGfirst];
						currentForestSize2++;
						choice = SpfAChoice::DELETE_NODE;
						switch(sp1source) {
							case 1: sp1 = sp1spointer[static_cast<std::size_t>(rG - it2PreRoff)]; break;
							case 2: sp1 = sp1tpointer[static_cast<std::size_t>(rG - it2PreRoff)]; break;
							default: sp1 = currentForestCost2; break;
						}
							sp1 += deleteCost(*rFNode);
						minCost = sp1;
							sp2 += insertCost(*it2.preLToNode[rGfirst_in_preL]);
						if(sp2 < minCost) {
							minCost = sp2;
							choice = SpfAChoice::INSERT_NODE;
						}
						if(sp3 < minCost) {
							sp3 += getDeltaValue(rF_in_preL, rGfirst_in_preL);
							if(sp3 < minCost) {
									sp3 += renameCost(*rFNode, *it2.preLToNode[rGfirst_in_preL]);
								if(sp3 < minCost) {
									minCost = sp3;
									choice = SpfAChoice::MATCH_NODE;
								}
							}
						}
						swritepointer[static_cast<std::size_t>(rG - it2PreRoff)] = minCost;						rG = ft[static_cast<std::size_t>(rG)];

						while(rG >= rGlast) {
							rG_in_preL = it2.data.preRToPreL[rG];
							currentForestSize2++;
								currentForestCost2 += insertCost(*it2.preLToNode[rG_in_preL]);
								choice = SpfAChoice::DELETE_NODE;
								switch(sp1source) {
									case 1: sp1 = sp1spointer[static_cast<std::size_t>(rG - it2PreRoff)] + deleteCost(*rFNode); break;
									case 2: sp1 = sp1tpointer[static_cast<std::size_t>(rG - it2PreRoff)] + deleteCost(*rFNode); break;
									default: sp1 = currentForestCost2 + deleteCost(*rFNode); break;
								}
								sp2 = sp2spointer[static_cast<std::size_t>(fn[static_cast<std::size_t>(rG)] - it2PreRoff)] + insertCost(*it2.preLToNode[rG_in_preL]);
							minCost = sp1;
							if(sp2 < minCost) {
								minCost = sp2;
								choice = SpfAChoice::INSERT_NODE;
							}
							sp3 = getDeltaValue(rF_in_preL, rG_in_preL);
							if(sp3 < minCost) {
								switch(sp3source) {
								case 1:
									sp3 += sp3spointer[static_cast<std::size_t>(fn[static_cast<std::size_t>((rG + it2.data.sizes[rG_in_preL]) - 1)] - it2PreRoff)];
									break;
								case 2:
										sp3 += currentForestCost2 - subtreeInsertCost(it2, rG_in_preL);
									break;
								default:
									sp3 += sp3tpointer[static_cast<std::size_t>(fn[static_cast<std::size_t>((rG + it2.data.sizes[rG_in_preL]) - 1)] - it2PreRoff)];
									break;
								}
								if(sp3 < minCost) {
										sp3 += renameCost(*rFNode, *it2.preLToNode[rG_in_preL]);
									if(sp3 < minCost) {
										minCost = sp3;
										choice = SpfAChoice::MATCH_NODE;
									}
								}
							}
							swritepointer[static_cast<std::size_t>(rG - it2PreRoff)] = minCost;							rG = ft[static_cast<std::size_t>(rG)];
						}
				}

					if(lG > currentSubtreePreL2 && lG - 1 == parent_of_lG) {
						if(rightPart) {
							setDeltaValue(endPathNode, parent_of_lG, s[static_cast<std::size_t>((rFlast + 1) - it1PreRoff)][static_cast<std::size_t>((lGminus1_in_preR + 1) - it2PreRoff)]);						}
						if(endPathNode > 0 && endPathNode == parent_of_endPathNode + 1 && endPathNode_in_preR == parent_of_endPathNode_in_preR + 1) {
							setDeltaValue(parent_of_endPathNode, parent_of_lG, s[static_cast<std::size_t>(rFlast - it1PreRoff)][static_cast<std::size_t>((lGminus1_in_preR + 1) - it2PreRoff)]);						}
						for(int rF = rFfirst; rF >= rFlast; --rF) {
							q[static_cast<std::size_t>(rF)] = s[static_cast<std::size_t>(rF - it1PreRoff)][static_cast<std::size_t>((parent_of_lG_in_preR + 1) - it2PreRoff)];						}
					}
					for(int rG = rGfirst; rG >= rGlast; rG = ft[static_cast<std::size_t>(rG)]) {
						t[static_cast<std::size_t>(lG - it2PreLoff)][static_cast<std::size_t>(rG - it2PreRoff)] = s[static_cast<std::size_t>(rFlast - it1PreRoff)][static_cast<std::size_t>(rG - it2PreRoff)];					}
				}
			}

		startPathNode = endPathNode;
		endPathNode = it1.data.parents[endPathNode];
	}
	return minCost;
}

template <class NodeData, class Storage, class CostModel>
unsigned long runDeltaSinglePath(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	PathType gammaType,
	DPTable<NodeData, Storage>& dp,
	TreeIndexerCache<NodeData>& indexerCache,
	const CostModel& costModel,
	SinglePathScratch& scratch,
	int explicitPathLeafPreL = -1,
	bool treesSwapped = false
) {
	TreeIndexer<NodeData>& leftIndexer = indexerCache.forSubtree(F, costModel);
	TreeIndexer<NodeData>& rightIndexer = indexerCache.forSubtree(G, costModel);

	// Dispatch to the path-specific single-path function chosen by the optimal
	// strategy. When treesSwapped is true, SPF kernels must keep the global delta
	// table in the original orientation by flipping cost/delta access internally,
	// exactly like Java APTED. This avoids transposing O(|F|*|G|) tables in the
	// recursive hot path.
	if(gammaType == PathType::LEFT) {
		return spfL(leftIndexer, rightIndexer, dp, costModel, scratch, treesSwapped);
	}
	if(gammaType == PathType::RIGHT) {
		return spfR(leftIndexer, rightIndexer, dp, costModel, scratch, treesSwapped);
	}

	if(explicitPathLeafPreL < 0) {
		throw std::invalid_argument("APTED inner paths require an explicit encoded path leaf.");
	}
	return spfA(leftIndexer, rightIndexer, explicitPathLeafPreL, gammaType, dp, costModel, scratch, treesSwapped);
}

template <class NodeData, class Storage, class CostModel>
unsigned long runDeltaSinglePath(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	PathType gammaType,
	DPTable<NodeData, Storage>& dp,
	TreeIndexerCache<NodeData>& indexerCache,
	const CostModel& costModel,
	int explicitPathLeafPreL = -1,
	bool treesSwapped = false
) {
	SinglePathScratch scratch{};
	return runDeltaSinglePath(
		F,
		G,
		gammaType,
		dp,
		indexerCache,
		costModel,
		scratch,
		explicitPathLeafPreL,
		treesSwapped
	);
}

template <class NodeData, class Storage, class CostModel>
unsigned long runDeltaSinglePath(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	PathType gammaType,
	DPTable<NodeData, Storage>& dp,
	const CostModel& costModel,
	int explicitPathLeafPreL = -1,
	bool treesSwapped = false
) {
	TreeIndexerCache<NodeData> indexerCache{};
	SinglePathScratch scratch{};
	return runDeltaSinglePath(
		F,
		G,
		gammaType,
		dp,
		indexerCache,
		costModel,
		scratch,
		explicitPathLeafPreL,
		treesSwapped
	);
}



} // namespace aptedDetail::singlePath

#endif // TRACELIB_APTED_SINGLE_PATH_FUNCTIONS_HPP
