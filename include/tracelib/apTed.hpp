#include "callingContextTree.hpp"
#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>

#include <tracelib/apted/common.hpp>
#include <tracelib/apted/strategyTable.hpp>
#include <tracelib/apted/boundaryPathIndexer.hpp>
#include <tracelib/apted/strategyComputation.hpp>

namespace aptedDetail {

template <class NodeData>
struct DPTable {
	using Node = CCTNode<NodeData>;
	using value_type = unsigned long;
	static constexpr value_type UNINITIALIZED = std::numeric_limits<value_type>::max();

	std::vector<std::vector<value_type>> data{};
	std::vector<Node*> rowNodes{};
	std::vector<Node*> columnNodes{};
	std::unordered_map<Node*, std::size_t> rowIndexByNode{};
	std::unordered_map<Node*, std::size_t> columnIndexByNode{};

	DPTable() = default;

	DPTable(std::size_t rows, std::size_t cols, value_type initValue = 0) {
		reset(rows, cols, initValue);
	}

	void transpose() {
		std::vector<std::vector<value_type>> transposedData(cols(), std::vector<value_type>(rows()));
		for(std::size_t i = 0; i < rows(); ++i) {
			for(std::size_t j = 0; j < cols(); ++j) {
				transposedData[j][i] = data[i][j];
			}
		}
		data = std::move(transposedData);
		std::swap(rowNodes, columnNodes);
		std::swap(rowIndexByNode, columnIndexByNode);
	}

	void reset(std::size_t rows, std::size_t cols, value_type initValue = 0) {
		data = std::vector<std::vector<value_type>>(rows, std::vector<value_type>(cols, initValue));
		rowNodes = std::vector<Node*>(rows, nullptr);
		columnNodes = std::vector<Node*>(cols, nullptr);
		rowIndexByNode.clear();
		columnIndexByNode.clear();
	}

	bool empty() const {
		return data.empty() || data.front().empty();
	}

	std::size_t rows() const {
		return data.size();
	}

	std::size_t cols() const {
		return data.empty() ? 0 : data.front().size();
	}

	void fill(value_type value) {
		for(auto& row : data) {
			std::fill(row.begin(), row.end(), value);
		}
	}

	value_type& at(std::size_t row, std::size_t col) {
		return data.at(row).at(col);
	}

	const value_type& at(std::size_t row, std::size_t col) const {
		return data.at(row).at(col);
	}

	void bindRow(std::size_t row, Node& node) {
		rowNodes.at(row) = &node;
		rowIndexByNode[&node] = row;
	}

	void bindColumn(std::size_t col, Node& node) {
		columnNodes.at(col) = &node;
		columnIndexByNode[&node] = col;
	}

	void bindByPostOrder(CCTree<NodeData>& rowTree, CCTree<NodeData>& colTree) {
		rowTree.assignPostOrderIds();
		colTree.assignPostOrderIds();
		reset(rowTree.getNumberOfNodes(), colTree.getNumberOfNodes(), 0);
		for(auto it = rowTree.postOrderBegin(); it != rowTree.postOrderEnd(); ++it) {
			bindRow((*it)->postOrderId, **it);
		}
		for(auto it = colTree.postOrderBegin(); it != colTree.postOrderEnd(); ++it) {
			bindColumn((*it)->postOrderId, **it);
		}
	}

	std::size_t getRowIndex(Node& node) const {
		auto it = rowIndexByNode.find(&node);
		if(it == rowIndexByNode.end()) {
			throw std::out_of_range("DPTable row index not bound for node");
		}
		return it->second;
	}

	std::size_t getColumnIndex(Node& node) const {
		auto it = columnIndexByNode.find(&node);
		if(it == columnIndexByNode.end()) {
			throw std::out_of_range("DPTable column index not bound for node");
		}
		return it->second;
	}

	bool hasRow(Node& node) const {
		return rowIndexByNode.find(&node) != rowIndexByNode.end();
	}

	bool hasColumn(Node& node) const {
		return columnIndexByNode.find(&node) != columnIndexByNode.end();
	}

	value_type& at(Node& rowNode, Node& colNode) {
		return at(getRowIndex(rowNode), getColumnIndex(colNode));
	}

	const value_type& at(Node& rowNode, Node& colNode) const {
		return at(getRowIndex(rowNode), getColumnIndex(colNode));
	}
};

template <class NodeData>
unsigned long readOrientedDeltaValue(
	const DPTable<NodeData>& delta,
	CCTNode<NodeData>& leftNode,
	CCTNode<NodeData>& rightNode,
	bool treesSwapped
) {
	const CCTNode<NodeData>& rowNode = treesSwapped ? rightNode : leftNode;
	const CCTNode<NodeData>& colNode = treesSwapped ? leftNode : rightNode;
	return delta.at(
		static_cast<std::size_t>(rowNode.postOrderId),
		static_cast<std::size_t>(colNode.postOrderId)
	);
}

template <class NodeData>
void writeOrientedDeltaValue(
	DPTable<NodeData>& delta,
	CCTNode<NodeData>& leftNode,
	CCTNode<NodeData>& rightNode,
	unsigned long value,
	bool treesSwapped
) {
	const CCTNode<NodeData>& rowNode = treesSwapped ? rightNode : leftNode;
	const CCTNode<NodeData>& colNode = treesSwapped ? leftNode : rightNode;
	const std::size_t rowIndex = static_cast<std::size_t>(rowNode.postOrderId);
	const std::size_t colIndex = static_cast<std::size_t>(colNode.postOrderId);
	if(rowIndex < delta.rows() && colIndex < delta.cols()) {
		delta.at(rowIndex, colIndex) = value;
	}
}

} // namespace aptedDetail


namespace aptedDetail {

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

} // namespace aptedDetail


namespace aptedDetail {

template <class NodeData, class CostModel>
unsigned long getBoundaryDeltaValue(
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	int leftPreL,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	int rightPreL,
	const DPTable<NodeData>& delta,
	const CostModel& costModel,
	bool treesSwapped = false
) {
	// APTED boundary delta represents the cost of editing the forests below both roots.
	// For single-node subtrees this is not "size - 1" under custom costs; it is the
	// accumulated subtree insert/delete cost without the root operation.
	if(leftIndexer.sizes[leftPreL] == 1 && rightIndexer.sizes[rightPreL] == 1) {
		return 0UL;
	}
	if(leftIndexer.sizes[leftPreL] == 1) {
		const CCTNode<NodeData>& rightRoot = *rightIndexer.preLToNode[rightPreL];
		return treesSwapped
			? rightIndexer.preLToSumDelCost[rightPreL] - costDelete(costModel, rightRoot)
			: rightIndexer.preLToSumInsCost[rightPreL] - costInsert(costModel, rightRoot);
	}
	if(rightIndexer.sizes[rightPreL] == 1) {
		const CCTNode<NodeData>& leftRoot = *leftIndexer.preLToNode[leftPreL];
		return treesSwapped
			? leftIndexer.preLToSumInsCost[leftPreL] - costInsert(costModel, leftRoot)
			: leftIndexer.preLToSumDelCost[leftPreL] - costDelete(costModel, leftRoot);
	}

	CCTNode<NodeData>* leftNode = leftIndexer.preLToNode[leftPreL];
	CCTNode<NodeData>* rightNode = rightIndexer.preLToNode[rightPreL];
	const CCTNode<NodeData>& rowNode = treesSwapped ? *rightNode : *leftNode;
	const CCTNode<NodeData>& colNode = treesSwapped ? *leftNode : *rightNode;
	const bool hasEntry =
		static_cast<std::size_t>(rowNode.postOrderId) < delta.rows() &&
		static_cast<std::size_t>(colNode.postOrderId) < delta.cols();
	if(!hasEntry) {
		throw std::out_of_range("Boundary-path delta table is not bound for a subtree pair.");
	}
	return readOrientedDeltaValue(delta, *leftNode, *rightNode, treesSwapped);
}

template <class NodeData>
int computeKeyRoots(
	const BoundaryPathIndexer<NodeData>& indexer,
	int subtreeRootNode,
	int pathID,
	std::vector<int>& keyRoots,
	int index
) {
	keyRoots[index++] = subtreeRootNode;
	int pathNode = pathID;
	while(pathNode > subtreeRootNode) {
		int parent = indexer.parents[pathNode];
		for(int child : indexer.children[parent]) {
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
	const BoundaryPathIndexer<NodeData>& indexer,
	int subtreeRootNode,
	int pathID,
	std::vector<int>& revKeyRoots,
	int index
) {
	revKeyRoots[index++] = subtreeRootNode;
	int pathNode = pathID;
	while(pathNode > subtreeRootNode) {
		int parent = indexer.parents[pathNode];
		for(int child : indexer.children[parent]) {
			if(child != pathNode) {
				index = computeRevKeyRoots(indexer, child, indexer.preLToRld[child], revKeyRoots, index);
			}
		}
		pathNode = parent;
	}
	return index;
}

template <class NodeData, class CostModel>
void treeEditDistLeft(
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	int leftSubtree,
	int rightSubtree,
	std::vector<std::vector<unsigned long>>& forestdist,
	DPTable<NodeData>& delta,
	const CostModel& costModel,
	bool treesSwapped = false
) {
	int i = leftIndexer.preLToPostL[leftSubtree];
	int j = rightIndexer.preLToPostL[rightSubtree];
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
		forestdist[i1][0] = forestdist[i1 - 1][0] + deleteCost(*leftIndexer.preLToNode[leftIndexer.postLToPreL[i1 + ioff]]);
	}
	for(int j1 = 1; j1 <= j - joff; ++j1) {
		forestdist[0][j1] = forestdist[0][j1 - 1] + insertCost(*rightIndexer.preLToNode[rightIndexer.postLToPreL[j1 + joff]]);
	}

	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		for(int j1 = 1; j1 <= j - joff; ++j1) {
			int leftPreL = leftIndexer.postLToPreL[i1 + ioff];
				int rightPreL = rightIndexer.postLToPreL[j1 + joff];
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
					writeOrientedDeltaValue(delta, *leftNode, *rightNode, forestdist[i1 - 1][j1 - 1], treesSwapped);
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

template <class NodeData, class CostModel>
void treeEditDistRight(
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	int leftSubtree,
	int rightSubtree,
	std::vector<std::vector<unsigned long>>& forestdist,
	DPTable<NodeData>& delta,
	const CostModel& costModel,
	bool treesSwapped = false
) {
	int i = leftIndexer.preLToPostR[leftSubtree];
	int j = rightIndexer.preLToPostR[rightSubtree];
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
		forestdist[i1][0] = forestdist[i1 - 1][0] + deleteCost(*leftIndexer.preLToNode[leftIndexer.postRToPreL[i1 + ioff]]);
	}
	for(int j1 = 1; j1 <= j - joff; ++j1) {
		forestdist[0][j1] = forestdist[0][j1 - 1] + insertCost(*rightIndexer.preLToNode[rightIndexer.postRToPreL[j1 + joff]]);
	}

	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		for(int j1 = 1; j1 <= j - joff; ++j1) {
			int leftPreL = leftIndexer.postRToPreL[i1 + ioff];
				int rightPreL = rightIndexer.postRToPreL[j1 + joff];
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
					writeOrientedDeltaValue(delta, *leftNode, *rightNode, forestdist[i1 - 1][j1 - 1], treesSwapped);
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

template <class NodeData>
unsigned long spfL(
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	DPTable<NodeData>& delta,
	const auto& costModel,
	bool treesSwapped = false
) {
	int leftCurrent = leftIndexer.getCurrentNode();
	int rightCurrent = rightIndexer.getCurrentNode();

	std::vector<int> keyRoots(static_cast<std::size_t>(rightIndexer.sizes[rightCurrent]), -1);
	int firstKeyRoot = computeKeyRoots(
		rightIndexer,
		rightCurrent,
		rightIndexer.preLToLld[rightCurrent],
		keyRoots,
		0
	);

	std::vector<std::vector<unsigned long>> forestdist(
		static_cast<std::size_t>(leftIndexer.sizes[leftCurrent]) + 1,
		std::vector<unsigned long>(static_cast<std::size_t>(rightIndexer.sizes[rightCurrent]) + 1, 0)
	);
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
	return forestdist[leftIndexer.sizes[leftCurrent]][rightIndexer.sizes[rightCurrent]];
}

template <class NodeData>
unsigned long spfL(
	CCTNode<NodeData>& leftSubtreeRoot,
	CCTNode<NodeData>& rightSubtreeRoot,
	DPTable<NodeData>& delta,
	const auto& costModel,
	bool treesSwapped = false
) {
	BoundaryPathIndexer<NodeData> leftIndexer(leftSubtreeRoot, costModel);
	BoundaryPathIndexer<NodeData> rightIndexer(rightSubtreeRoot, costModel);
	return spfL(leftIndexer, rightIndexer, delta, costModel, treesSwapped);
}

template <class NodeData>
unsigned long spfR(
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	DPTable<NodeData>& delta,
	const auto& costModel,
	bool treesSwapped = false
) {
	int leftCurrent = leftIndexer.getCurrentNode();
	int rightCurrent = rightIndexer.getCurrentNode();

	std::vector<int> revKeyRoots(static_cast<std::size_t>(rightIndexer.sizes[rightCurrent]), -1);
	int firstKeyRoot = computeRevKeyRoots(
		rightIndexer,
		rightCurrent,
		rightIndexer.preLToRld[rightCurrent],
		revKeyRoots,
		0
	);

	std::vector<std::vector<unsigned long>> forestdist(
		static_cast<std::size_t>(leftIndexer.sizes[leftCurrent]) + 1,
		std::vector<unsigned long>(static_cast<std::size_t>(rightIndexer.sizes[rightCurrent]) + 1, 0)
	);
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
	return forestdist[leftIndexer.sizes[leftCurrent]][rightIndexer.sizes[rightCurrent]];
}

template <class NodeData>
unsigned long spfR(
	CCTNode<NodeData>& leftSubtreeRoot,
	CCTNode<NodeData>& rightSubtreeRoot,
	DPTable<NodeData>& delta,
	const auto& costModel,
	bool treesSwapped = false
) {
	BoundaryPathIndexer<NodeData> leftIndexer(leftSubtreeRoot, costModel);
	BoundaryPathIndexer<NodeData> rightIndexer(rightSubtreeRoot, costModel);
	return spfR(leftIndexer, rightIndexer, delta, costModel, treesSwapped);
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
	const BoundaryPathIndexer<NodeData>& indexer,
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
		current = indexer.parents[current];
		if(current < 0) {
			throw std::logic_error("Encoded strategy path leaf is outside current subtree.");
		}
	}
	std::reverse(pathNodes.begin(), pathNodes.end());

	std::vector<CCTNode<NodeData>*> relevantSubtrees{};
	for(std::size_t pathIndex = 0; pathIndex < pathNodes.size(); ++pathIndex) {
		const int pathNode = pathNodes[pathIndex];
		const int nextPathNode = pathIndex + 1 < pathNodes.size() ? pathNodes[pathIndex + 1] : -1;
		for(int childPreL : indexer.children[pathNode]) {
			if(childPreL != nextPathNode) {
				relevantSubtrees.push_back(indexer.preLToNode[childPreL]);
			}
		}
	}
	return relevantSubtrees;
}

template <class NodeData>
unsigned long spfA(
	BoundaryPathIndexer<NodeData>& it1,
	BoundaryPathIndexer<NodeData>& it2,
	int pathID,
	PathType pathType,
	DPTable<NodeData>& delta,
	const auto& costModel,
	bool treesSwapped = false
) {
	auto getDeltaValue = [&](int leftPreL, int rightPreL) -> unsigned long {
		return getBoundaryDeltaValue(it1, leftPreL, it2, rightPreL, delta, costModel, treesSwapped);
	};
	auto setDeltaValue = [&](int leftPreL, int rightPreL, unsigned long value) {
		CCTNode<NodeData>* leftNode = it1.preLToNode[leftPreL];
		CCTNode<NodeData>* rightNode = it2.preLToNode[rightPreL];
		writeOrientedDeltaValue(delta, *leftNode, *rightNode, value, treesSwapped);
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
	auto subtreeDeleteCost = [&](const BoundaryPathIndexer<NodeData>& indexer, int preL) -> unsigned long {
		return treesSwapped ? indexer.preLToSumInsCost[preL] : indexer.preLToSumDelCost[preL];
	};
	auto subtreeInsertCost = [&](const BoundaryPathIndexer<NodeData>& indexer, int preL) -> unsigned long {
		return treesSwapped ? indexer.preLToSumDelCost[preL] : indexer.preLToSumInsCost[preL];
	};

	CCTNode<NodeData>* lFNode = nullptr;
	int currentSubtreePreL1 = it1.getCurrentNode();
	int currentSubtreePreL2 = it2.getCurrentNode();
	int subtreeSize1 = it1.sizes[currentSubtreePreL1];
	int subtreeSize2 = it2.sizes[currentSubtreePreL2];
	std::vector<std::vector<unsigned long>> t(
		static_cast<std::size_t>(subtreeSize2) + 1,
		std::vector<unsigned long>(static_cast<std::size_t>(subtreeSize2) + 1, 0)
	);
	std::vector<std::vector<unsigned long>> s(
		static_cast<std::size_t>(subtreeSize1) + 1,
		std::vector<unsigned long>(static_cast<std::size_t>(subtreeSize2) + 1, 0)
	);
	std::vector<unsigned long> q(
		static_cast<std::size_t>(std::max(it1.getSize(), it2.getSize())) + 1,
		0
	);
	std::vector<int> fn(
		static_cast<std::size_t>(std::max(it1.getSize(), it2.getSize())) + 2,
		-1
	);
	std::vector<int> ft(
		static_cast<std::size_t>(std::max(it1.getSize(), it2.getSize())) + 2,
		-1
	);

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
	int it1PreRoff = it1.preLToPreR[endPathNode];
	int it2PreRoff = it2.preLToPreR[it2PreLoff];

	int rFlast, lFlast, endPathNode_in_preR, startPathNode_in_preR, parent_of_endPathNode, parent_of_endPathNode_in_preR;
	int lFfirst, rFfirst, rGlast, rGfirst, lGfirst, rG_in_preL, rGminus1_in_preL, parent_of_rG_in_preL, lGlast;
	int lF_in_preR, lFSubtreeSize, lGminus1_in_preR, parent_of_lG, parent_of_lG_in_preR, rF_in_preL, rFSubtreeSize, rGfirst_in_preL;
	bool leftPart, rightPart, fForestIsTree, lFIsConsecutiveNodeOfCurrentPathNode, lFIsLeftSiblingOfCurrentPathNode;
	bool rFIsConsecutiveNodeOfCurrentPathNode, rFIsRightSiblingOfCurrentPathNode;
	unsigned char sp1source, sp3source;
	std::vector<unsigned long>* sp1spointer = nullptr;
	std::vector<unsigned long>* sp2spointer = nullptr;
	std::vector<unsigned long>* sp3spointer = nullptr;
	std::vector<unsigned long>* swritepointer = nullptr;
	std::vector<unsigned long>* sp1tpointer = nullptr;
	std::vector<unsigned long>* sp3tpointer = nullptr;
	CCTNode<NodeData>* rightNode = nullptr;
	enum class SpfAChoice : unsigned char { DELETE_NODE, INSERT_NODE, MATCH_NODE };
	SpfAChoice choice = SpfAChoice::DELETE_NODE;

	while(endPathNode >= currentSubtreePreL1) {
		it1PreLoff = endPathNode;
		it1PreRoff = it1.preLToPreR[endPathNode];
		rFlast = -1;
		lFlast = -1;
		endPathNode_in_preR = it1.preLToPreR[endPathNode];
		startPathNode_in_preR = startPathNode == -1 ? std::numeric_limits<int>::max() : it1.preLToPreR[startPathNode];
		parent_of_endPathNode = it1.parents[endPathNode];
		parent_of_endPathNode_in_preR = parent_of_endPathNode == -1 ? std::numeric_limits<int>::max() : it1.preLToPreR[parent_of_endPathNode];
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
			rGlast = it2.preLToPreR[currentSubtreePreL2];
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
				lGfirst = it2.preRToPreL[rG];
				rG_in_preL = it2.preRToPreL[rG];
				rGminus1_in_preL = rG <= it2.preLToPreR[currentSubtreePreL2] ? std::numeric_limits<int>::max() : it2.preRToPreL[rG - 1];
				parent_of_rG_in_preL = it2.parents[rG_in_preL];
				if(pathType == PathType::RIGHT) {
					if(lGfirst == currentSubtreePreL2 || rGminus1_in_preL != parent_of_rG_in_preL) {
						lGlast = lGfirst;
					}
					else {
						lGlast = it2.parents[lGfirst] + 1;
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
						currentForestSize2 = it2.sizes[lGfirst];
						currentForestCost2 = subtreeInsertCost(it2, lGfirst);
					lF_in_preR = it1.preLToPreR[lF];
					fForestIsTree = lF_in_preR == rF;
					lFSubtreeSize = it1.sizes[lF];
					lFIsConsecutiveNodeOfCurrentPathNode = startPathNode - lF == 1;
					lFIsLeftSiblingOfCurrentPathNode = lF + lFSubtreeSize == startPathNode;
					sp1spointer = &s[static_cast<std::size_t>((lF + 1) - it1PreLoff)];
					sp2spointer = &s[static_cast<std::size_t>(lF - it1PreLoff)];
					sp3spointer = &s[0];
					swritepointer = &s[static_cast<std::size_t>(lF - it1PreLoff)];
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
						sp3spointer = &s[static_cast<std::size_t>((lF + lFSubtreeSize) - it1PreLoff)];
					}

						int lG = lGfirst;
						choice = SpfAChoice::DELETE_NODE;
						switch(sp1source) {
							case 1: sp1 = (*sp1spointer)[static_cast<std::size_t>(lG - it2PreLoff)]; break;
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
						(*swritepointer)[static_cast<std::size_t>(lG - it2PreLoff)] = minCost;						lG = ft[static_cast<std::size_t>(lG)];

						while(lG >= lGlast) {
							currentForestSize2++;
								currentForestCost2 += insertCost(*it2.preLToNode[rG_in_preL]);
								choice = SpfAChoice::DELETE_NODE;
								switch(sp1source) {
									case 1: sp1 = (*sp1spointer)[static_cast<std::size_t>(lG - it2PreLoff)] + deleteCost(*lFNode); break;
									case 2: sp1 = t[static_cast<std::size_t>(lG - it2PreLoff)][static_cast<std::size_t>(rG - it2PreRoff)] + deleteCost(*lFNode); break;
									default: sp1 = currentForestCost2 + deleteCost(*lFNode); break;
								}
								sp2 = (*sp2spointer)[static_cast<std::size_t>(fn[static_cast<std::size_t>(lG)] - it2PreLoff)] + insertCost(*it2.preLToNode[lG]);
							minCost = sp1;
							if(sp2 < minCost) {
								minCost = sp2;
								choice = SpfAChoice::INSERT_NODE;
							}
							sp3 = getDeltaValue(lF, lG);
							if(sp3 < minCost) {
								switch(sp3source) {
								case 1:
									sp3 += (*sp3spointer)[static_cast<std::size_t>(fn[static_cast<std::size_t>((lG + it2.sizes[lG]) - 1)] - it2PreLoff)];
									break;
								case 2:
										sp3 += currentForestCost2 - subtreeInsertCost(it2, lG);
									break;
								default:
									sp3 += t[static_cast<std::size_t>(fn[static_cast<std::size_t>((lG + it2.sizes[lG]) - 1)] - it2PreLoff)][static_cast<std::size_t>(rG - it2PreRoff)];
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
							(*swritepointer)[static_cast<std::size_t>(lG - it2PreLoff)] = minCost;							lG = ft[static_cast<std::size_t>(lG)];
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
				rFfirst = it1.preLToPreR[endPathNode];
			}
			else {
				rFfirst = it1.preLToPreR[startPathNode] - 1;
				lFfirst = endPathNode + 1;
			}
			lFlast = endPathNode;
			lGlast = currentSubtreePreL2;
			lGfirst = (lGlast + subtreeSize2) - 1;
			rFlast = it1.preLToPreR[endPathNode];
			fn[fn.size() - 1] = -1;
			for(int i = currentSubtreePreL2; i < currentSubtreePreL2 + subtreeSize2; ++i) {
				fn[static_cast<std::size_t>(i)] = -1;
				ft[static_cast<std::size_t>(i)] = -1;
			}
			tmpForestSize1 = currentForestSize1;
			tmpForestCost1 = currentForestCost1;

			for(int lG = lGfirst; lG >= lGlast; --lG) {
				rGfirst = it2.preLToPreR[lG];
				updateFnArray(it2.preRToLn[rGfirst], rGfirst, it2.preLToPreR[currentSubtreePreL2], fn);
				updateFtArray(it2.preRToLn[rGfirst], rGfirst, fn, ft);
				int lF = lFfirst;
				lGminus1_in_preR = lG <= currentSubtreePreL2 ? std::numeric_limits<int>::max() : it2.preLToPreR[lG - 1];
				parent_of_lG = it2.parents[lG];
				parent_of_lG_in_preR = parent_of_lG == -1 ? -1 : it2.preLToPreR[parent_of_lG];
				currentForestSize1 = tmpForestSize1;
				currentForestCost1 = tmpForestCost1;
				if(pathType == PathType::LEFT) {
					if(lG == currentSubtreePreL2) {
						rGlast = rGfirst;
					}
					else if(it2.children[parent_of_lG][0] != lG) {
						rGlast = rGfirst;
					}
					else {
						rGlast = it2.preLToPreR[parent_of_lG] + 1;
					}
				}
				else {
					rGlast = rGfirst == it2.preLToPreR[currentSubtreePreL2] ? rGfirst : it2.preLToPreR[currentSubtreePreL2];
				}

				for(int rF = rFfirst; rF >= rFlast; --rF) {
					if(rF == rFlast) {
						lF = lFlast;
					}
					rF_in_preL = it1.preRToPreL[rF];
					CCTNode<NodeData>* rFNode = it1.preLToNode[rF_in_preL];
					currentForestSize1++;
						currentForestCost1 += deleteCost(*rFNode);
						currentForestSize2 = it2.sizes[lG];
						currentForestCost2 = subtreeInsertCost(it2, lG);
					rFSubtreeSize = it1.sizes[rF_in_preL];
					if(startPathNode > 0) {
						rFIsConsecutiveNodeOfCurrentPathNode = startPathNode_in_preR - rF == 1;
						rFIsRightSiblingOfCurrentPathNode = rF + rFSubtreeSize == startPathNode_in_preR;
					}
					else {
						rFIsConsecutiveNodeOfCurrentPathNode = false;
						rFIsRightSiblingOfCurrentPathNode = false;
					}
					fForestIsTree = rF_in_preL == lF;
					sp1spointer = &s[static_cast<std::size_t>((rF + 1) - it1PreRoff)];
					sp2spointer = &s[static_cast<std::size_t>(rF - it1PreRoff)];
					sp3spointer = &s[0];
					swritepointer = &s[static_cast<std::size_t>(rF - it1PreRoff)];
					sp1tpointer = &t[static_cast<std::size_t>(lG - it2PreLoff)];
					sp3tpointer = &t[static_cast<std::size_t>(lG - it2PreLoff)];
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
						sp3spointer = &s[static_cast<std::size_t>((rF + rFSubtreeSize) - it1PreRoff)];
					}
					if(currentForestSize2 == 1) {
						sp2 = currentForestCost1;
					}
					else {
						sp2 = q[static_cast<std::size_t>(rF)];
					}
						int rG = rGfirst;
						rGfirst_in_preL = it2.preRToPreL[rGfirst];
						currentForestSize2++;
						choice = SpfAChoice::DELETE_NODE;
						switch(sp1source) {
							case 1: sp1 = (*sp1spointer)[static_cast<std::size_t>(rG - it2PreRoff)]; break;
							case 2: sp1 = (*sp1tpointer)[static_cast<std::size_t>(rG - it2PreRoff)]; break;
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
						(*swritepointer)[static_cast<std::size_t>(rG - it2PreRoff)] = minCost;						rG = ft[static_cast<std::size_t>(rG)];

						while(rG >= rGlast) {
							rG_in_preL = it2.preRToPreL[rG];
							currentForestSize2++;
								currentForestCost2 += insertCost(*it2.preLToNode[rG_in_preL]);
								choice = SpfAChoice::DELETE_NODE;
								switch(sp1source) {
									case 1: sp1 = (*sp1spointer)[static_cast<std::size_t>(rG - it2PreRoff)] + deleteCost(*rFNode); break;
									case 2: sp1 = (*sp1tpointer)[static_cast<std::size_t>(rG - it2PreRoff)] + deleteCost(*rFNode); break;
									default: sp1 = currentForestCost2 + deleteCost(*rFNode); break;
								}
								sp2 = (*sp2spointer)[static_cast<std::size_t>(fn[static_cast<std::size_t>(rG)] - it2PreRoff)] + insertCost(*it2.preLToNode[rG_in_preL]);
							minCost = sp1;
							if(sp2 < minCost) {
								minCost = sp2;
								choice = SpfAChoice::INSERT_NODE;
							}
							sp3 = getDeltaValue(rF_in_preL, rG_in_preL);
							if(sp3 < minCost) {
								switch(sp3source) {
								case 1:
									sp3 += (*sp3spointer)[static_cast<std::size_t>(fn[static_cast<std::size_t>((rG + it2.sizes[rG_in_preL]) - 1)] - it2PreRoff)];
									break;
								case 2:
										sp3 += currentForestCost2 - subtreeInsertCost(it2, rG_in_preL);
									break;
								default:
									sp3 += (*sp3tpointer)[static_cast<std::size_t>(fn[static_cast<std::size_t>((rG + it2.sizes[rG_in_preL]) - 1)] - it2PreRoff)];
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
							(*swritepointer)[static_cast<std::size_t>(rG - it2PreRoff)] = minCost;							rG = ft[static_cast<std::size_t>(rG)];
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
		endPathNode = it1.parents[endPathNode];
	}
	return minCost;
}

template <class NodeData, class CostModel>
unsigned long runDeltaSinglePath(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	PathType gammaType,
	DPTable<NodeData>& dp,
	BoundaryPathIndexerCache<NodeData>& indexerCache,
	const CostModel& costModel,
	int explicitPathLeafPreL = -1,
	bool treesSwapped = false
) {
	BoundaryPathIndexer<NodeData>& leftIndexer = indexerCache.forSubtree(F, 0, costModel);
	BoundaryPathIndexer<NodeData>& rightIndexer = indexerCache.forSubtree(G, 1, costModel);

	// Dispatch to the path-specific single-path function chosen by the optimal
	// strategy. When treesSwapped is true, SPF kernels must keep the global delta
	// table in the original orientation by flipping cost/delta access internally,
	// exactly like Java APTED. This avoids transposing O(|F|*|G|) tables in the
	// recursive hot path.
	if(gammaType == PathType::LEFT) {
		return spfL(leftIndexer, rightIndexer, dp, costModel, treesSwapped);
	}
	if(gammaType == PathType::RIGHT) {
		return spfR(leftIndexer, rightIndexer, dp, costModel, treesSwapped);
	}

	if(explicitPathLeafPreL < 0) {
		throw std::invalid_argument("APTED inner paths require an explicit encoded path leaf.");
	}
	return spfA(leftIndexer, rightIndexer, explicitPathLeafPreL, gammaType, dp, costModel, treesSwapped);
}

template <class NodeData, class CostModel>
unsigned long runDeltaSinglePath(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	PathType gammaType,
	DPTable<NodeData>& dp,
	const CostModel& costModel,
	int explicitPathLeafPreL = -1,
	bool treesSwapped = false
) {
	BoundaryPathIndexerCache<NodeData> indexerCache{};
	return runDeltaSinglePath(
		F,
		G,
		gammaType,
		dp,
		indexerCache,
		costModel,
		explicitPathLeafPreL,
		treesSwapped
	);
}

template <class NodeData, class CostModel>
void appendTreeEditScriptFromKnownDistances(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData>& delta,
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	const CostModel& costModel,
	std::vector<EditOperation<NodeData>>& operations
) ;

template <class NodeData>
class ForestDistanceMatrix {
public:
	ForestDistanceMatrix(std::size_t rows, std::size_t cols)
		: rowCount(rows), columnCount(cols), values(rows * cols, 0UL) {}

	unsigned long& at(std::size_t row, std::size_t col) {
		return values[row * columnCount + col];
	}

	const unsigned long& at(std::size_t row, std::size_t col) const {
		return values[row * columnCount + col];
	}

private:
	std::size_t rowCount = 0;
	std::size_t columnCount = 0;
	std::vector<unsigned long> values{};
};

template <class NodeData>
CCTNode<NodeData>& getNodeByPostOrder(const BoundaryPathIndexer<NodeData>& indexer, int postOrderId) {
	return *indexer.preLToNode.at(indexer.postLToPreL.at(postOrderId));
}

template <class NodeData>
unsigned long getSubtreeDeleteCost(const BoundaryPathIndexer<NodeData>& indexer, CCTNode<NodeData>& root) {
	return indexer.preLToSumDelCost.at(indexer.preLByNode.at(&root));
}

template <class NodeData>
unsigned long getSubtreeInsertCost(const BoundaryPathIndexer<NodeData>& indexer, CCTNode<NodeData>& root) {
	return indexer.preLToSumInsCost.at(indexer.preLByNode.at(&root));
}

template <class NodeData, class CostModel>
unsigned long getKnownMappedTreeDistanceFromDelta(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData>& delta,
	const CostModel& costModel
) {
	// During GTED, delta stores the forest distance below the two subtree roots.
	// Java APTED's mapping phase reconstructs subtree pairs by reading this cached
	// value and adding the root rename/match cost, instead of calling TED again.
	return readOrientedDeltaValue(
		delta,
		leftRoot,
		rightRoot,
		false
	) + costMatch(costModel, leftRoot, rightRoot);
}

template <class NodeData, class CostModel>
ForestDistanceMatrix<NodeData> computeKnownForestDistanceMatrix(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData>& delta,
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	const CostModel& costModel
) {
	const int leftBasePostL = leftIndexer.postLToLld[static_cast<int>(leftRoot.postOrderId)];
	const int rightBasePostL = rightIndexer.postLToLld[static_cast<int>(rightRoot.postOrderId)];
	const std::size_t rowLimit = static_cast<std::size_t>(leftRoot.postOrderId) + 1U - static_cast<std::size_t>(leftBasePostL);
	const std::size_t colLimit = static_cast<std::size_t>(rightRoot.postOrderId) + 1U - static_cast<std::size_t>(rightBasePostL);
	ForestDistanceMatrix<NodeData> forestdist(rowLimit + 1U, colLimit + 1U);

	forestdist.at(0, 0) = 0UL;
	for(std::size_t row = 1; row <= rowLimit; ++row) {
		CCTNode<NodeData>& leftNode = getNodeByPostOrder(leftIndexer, leftBasePostL + static_cast<int>(row) - 1);
		forestdist.at(row, 0) = forestdist.at(row - 1, 0) + costDelete(costModel, leftNode);
	}
	for(std::size_t col = 1; col <= colLimit; ++col) {
		CCTNode<NodeData>& rightNode = getNodeByPostOrder(rightIndexer, rightBasePostL + static_cast<int>(col) - 1);
		forestdist.at(0, col) = forestdist.at(0, col - 1) + costInsert(costModel, rightNode);
	}

	for(std::size_t row = 1; row <= rowLimit; ++row) {
		CCTNode<NodeData>& leftNode = getNodeByPostOrder(leftIndexer, leftBasePostL + static_cast<int>(row) - 1);
		for(std::size_t col = 1; col <= colLimit; ++col) {
			CCTNode<NodeData>& rightNode = getNodeByPostOrder(rightIndexer, rightBasePostL + static_cast<int>(col) - 1);
			const unsigned long deleteCandidate = forestdist.at(row - 1, col) + costDelete(costModel, leftNode);
			const unsigned long insertCandidate = forestdist.at(row, col - 1) + costInsert(costModel, rightNode);
				unsigned long pairCandidate = 0UL;

				const int leftPostOrderId = static_cast<int>(leftNode.postOrderId);
				const int rightPostOrderId = static_cast<int>(rightNode.postOrderId);
				const int leftLld = leftIndexer.postLToLld[leftPostOrderId];
				const int rightLld = rightIndexer.postLToLld[rightPostOrderId];
				if(leftLld == leftBasePostL && rightLld == rightBasePostL) {
					pairCandidate = forestdist.at(row - 1, col - 1) + costMatch(costModel, leftNode, rightNode);
				} else {
					const std::size_t leftLldRow = static_cast<std::size_t>(leftLld - leftBasePostL);
					const std::size_t rightLldCol = static_cast<std::size_t>(rightLld - rightBasePostL);
					pairCandidate = forestdist.at(leftLldRow, rightLldCol) + getKnownMappedTreeDistanceFromDelta(
						leftNode,
						rightNode,
						delta,
						costModel
					);
				}

			switch(chooseForestDecision(deleteCandidate, insertCandidate, pairCandidate)) {
				case ForestDecision::DELETE_LEFT_ROOT:
					forestdist.at(row, col) = deleteCandidate;
					break;
				case ForestDecision::INSERT_LEFT_ROOT:
					forestdist.at(row, col) = insertCandidate;
					break;
				case ForestDecision::MATCH_WHOLE_TREE:
					forestdist.at(row, col) = pairCandidate;
					break;
				case ForestDecision::TERMINAL:
					break;
			}
		}
	}

	return forestdist;
}

template <class NodeData, class CostModel>
void appendMappedTreeEditScriptFromKnownDistances(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData>& delta,
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	const CostModel& costModel,
	std::vector<EditOperation<NodeData>>& operations
) {
	const int leftBasePostL = leftIndexer.postLToLld[static_cast<int>(leftRoot.postOrderId)];
	const int rightBasePostL = rightIndexer.postLToLld[static_cast<int>(rightRoot.postOrderId)];
	const auto forestdist = computeKnownForestDistanceMatrix(
		leftRoot,
		rightRoot,
		delta,
		leftIndexer,
		rightIndexer,
		costModel
	);

	const auto backtrack = [&](auto&& self, std::size_t row, std::size_t col) -> void {
		if(row == 0 && col == 0) {
			return;
		}

		if(row > 0) {
			CCTNode<NodeData>& leftNode = getNodeByPostOrder(leftIndexer, leftBasePostL + static_cast<int>(row) - 1);
			const unsigned long deleteCandidate = forestdist.at(row - 1, col) + costDelete(costModel, leftNode);
			if(deleteCandidate == forestdist.at(row, col)) {
				self(self, row - 1, col);
				operations.emplace_back(EditOperation<NodeData>::REMOVE, &leftNode);
				return;
			}
		}

		if(col > 0) {
			CCTNode<NodeData>& rightNode = getNodeByPostOrder(rightIndexer, rightBasePostL + static_cast<int>(col) - 1);
			const unsigned long insertCandidate = forestdist.at(row, col - 1) + costInsert(costModel, rightNode);
			if(insertCandidate == forestdist.at(row, col)) {
				self(self, row, col - 1);
				operations.emplace_back(EditOperation<NodeData>::INSERT, nullptr, &rightNode);
				return;
			}
		}

		if(row == 0 || col == 0) {
			throw std::logic_error("Failed to backtrack forest distance matrix.");
		}

		CCTNode<NodeData>& leftNode = getNodeByPostOrder(leftIndexer, leftBasePostL + static_cast<int>(row) - 1);
		CCTNode<NodeData>& rightNode = getNodeByPostOrder(rightIndexer, rightBasePostL + static_cast<int>(col) - 1);
		const std::size_t leftLldRow =
			static_cast<std::size_t>(leftIndexer.postLToLld[static_cast<int>(leftNode.postOrderId)] - leftBasePostL);
		const std::size_t rightLldCol =
			static_cast<std::size_t>(rightIndexer.postLToLld[static_cast<int>(rightNode.postOrderId)] - rightBasePostL);

		if(leftLldRow == 0 && rightLldCol == 0) {
			self(self, row - 1, col - 1);
			const auto rootOpType =
				sameNodeLabel(leftNode, rightNode) ? EditOperation<NodeData>::MATCH : EditOperation<NodeData>::UPDATE;
			operations.emplace_back(rootOpType, &leftNode, &rightNode);
			return;
		}

		self(self, leftLldRow, rightLldCol);
		appendTreeEditScriptFromKnownDistances(
			leftNode,
			rightNode,
			delta,
			leftIndexer,
			rightIndexer,
			costModel,
			operations
		);
	};

	backtrack(
		backtrack,
		static_cast<std::size_t>(leftRoot.postOrderId) + 1U - static_cast<std::size_t>(leftBasePostL),
		static_cast<std::size_t>(rightRoot.postOrderId) + 1U - static_cast<std::size_t>(rightBasePostL)
	);
}

template <class NodeData, class CostModel>
void appendTreeEditScriptFromKnownDistances(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData>& delta,
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	const CostModel& costModel,
	std::vector<EditOperation<NodeData>>& operations
) {
	appendMappedTreeEditScriptFromKnownDistances(
		leftRoot,
		rightRoot,
		delta,
		leftIndexer,
		rightIndexer,
		costModel,
		operations
	);
}

template <class NodeData, class CostModel>
TreeEditDistance<NodeData> reconstructTreeEditDistanceFromKnownDistances(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData>& delta,
	const CostModel& costModel
) {
	TreeEditDistance<NodeData> result{};
	result.distance = delta.at(leftRoot, rightRoot);
	BoundaryPathIndexerCache<NodeData> indexerCache{};
	BoundaryPathIndexer<NodeData>& leftIndexer = indexerCache.forSubtree(leftRoot, 0, costModel);
	BoundaryPathIndexer<NodeData>& rightIndexer = indexerCache.forSubtree(rightRoot, 1, costModel);
	result.editOperations.reserve(
		static_cast<std::size_t>(leftIndexer.sizes[leftIndexer.preLByNode.at(&leftRoot)]) +
		static_cast<std::size_t>(rightIndexer.sizes[rightIndexer.preLByNode.at(&rightRoot)])
	);
	appendTreeEditScriptFromKnownDistances(
		leftRoot,
		rightRoot,
		delta,
		leftIndexer,
		rightIndexer,
		costModel,
		result.editOperations
	);
	return result;
}

template<class NodeData, class CostModel = UnitCostModel>
class APTED {
public:
	APTED(CCTree<NodeData>& left, CCTree<NodeData>& right, CostModel costModelValue)
		: leftTree(left),
		  rightTree(right),
		  costModel(costModelValue) {}

	APTED(const APTED&) = delete;
	APTED& operator=(const APTED&) = delete;
	APTED(APTED&&) = delete;
	APTED& operator=(APTED&&) = delete;

	unsigned long computeDistance() {
		return computeDistanceTable();
	}

	TreeEditDistance<NodeData> computeEditScript() {
		computeDistanceTable();
		return reconstructTreeEditDistanceFromKnownDistances(
			*leftTree.getActualRootNode(),
			*rightTree.getActualRootNode(),
			distanceTable,
			costModel
		);
	}

private:
	unsigned long computeDistanceTable() {
		leftTree.assignPostOrderIds();
		rightTree.assignPostOrderIds();
		assignFunctionNameIds(leftTree, rightTree);
		distanceTable.bindByPostOrder(leftTree, rightTree);
		indexerCache.clear();
		StrategyComputation<NodeData, CostModel> strategyComputation(leftTree, rightTree, costModel);
		strategyTable = strategyComputation.getOptimalStrategy();

		computeAllPaths(*leftTree.getActualRootNode(), *rightTree.getActualRootNode());
		return distanceTable.at(*leftTree.getActualRootNode(), *rightTree.getActualRootNode());
	}

	void computeAllPaths(CCTNode<NodeData>& leftRoot, CCTNode<NodeData>& rightRoot) {
		const unsigned long distance = computeDistanceAllPaths(leftRoot, rightRoot);
		if(distanceTable.hasRow(leftRoot) && distanceTable.hasColumn(rightRoot)) {
			distanceTable.at(leftRoot, rightRoot) = distance;
		}
	}

	unsigned long computeDistanceAllPaths(CCTNode<NodeData>& leftRoot, CCTNode<NodeData>& rightRoot) {
		BoundaryPathIndexer<NodeData>& leftIndexer = indexerCache.forSubtree(leftRoot, 0, costModel);
		BoundaryPathIndexer<NodeData>& rightIndexer = indexerCache.forSubtree(rightRoot, 1, costModel);

		const int leftRootPreL = leftIndexer.preLByNode.at(&leftRoot);
		const int rightRootPreL = rightIndexer.preLByNode.at(&rightRoot);
		const EncodedAptedStrategyTable& strategy = *strategyTable;
		const int encodedPathId = strategy.at(leftRootPreL, rightRootPreL);

		// The strategy table stores one encoded path id per subtree pair in the original
		// input orientation (F x G).
		const int pathIdOffset = strategy.leftSize;
		const Side owningSide = decodeAptedPathSide(encodedPathId, pathIdOffset);
		EncodedAptedPathDescriptor descriptor = owningSide == Side::IN_F
			? decodeAptedPathDescriptor(
				  encodedPathId,
				  pathIdOffset,
				  leftRootPreL,
				  leftIndexer.sizes[leftRootPreL]
			  )
			: decodeAptedPathDescriptor(
				  encodedPathId,
				  pathIdOffset,
				  rightRootPreL,
				  rightIndexer.sizes[rightRootPreL]
			  );

		if(descriptor.side == Side::IN_F) {
			for(CCTNode<NodeData>* subtree : getRelevantSubtreesForEncodedPath(leftIndexer, leftRootPreL, descriptor.leafPreL)) {
				if(subtree != nullptr) {
					computeDistanceAllPaths(*subtree, rightRoot);
				}
			}

			const unsigned long distance = runDeltaSinglePath(
				leftRoot,
				rightRoot,
				descriptor.type,
				distanceTable,
				indexerCache,
				costModel,
				descriptor.leafPreL
			);
			return distance;
		}

		for(CCTNode<NodeData>* subtree : getRelevantSubtreesForEncodedPath(rightIndexer, rightRootPreL, descriptor.leafPreL)) {
			if(subtree != nullptr) {
				computeDistanceAllPaths(leftRoot, *subtree);
			}
		}

		const unsigned long distance = runDeltaSinglePath(
			rightRoot,
			leftRoot,
			descriptor.type,
			distanceTable,
			indexerCache,
			costModel,
			descriptor.leafPreL,
			true
		);

		return distance;
	}

	CCTree<NodeData>& leftTree;
	CCTree<NodeData>& rightTree;
	CostModel costModel;
	DPTable<NodeData> distanceTable{};
	std::optional<EncodedAptedStrategyTable> strategyTable{};
	BoundaryPathIndexerCache<NodeData> indexerCache{};
};

} // namespace aptedDetail

template <class NodeData>
unsigned long GTEDDistance(CCTree<NodeData>& left, CCTree<NodeData>& right) {
	return GTEDDistance(left, right, unitCostModel);
}

template <class NodeData, class CostModel>
unsigned long GTEDDistance(CCTree<NodeData>& left, CCTree<NodeData>& right, CostModel costModel) {
	aptedDetail::APTED<NodeData, CostModel> apted(left, right, costModel);
	return apted.computeDistance();
}

template <class NodeData>
TreeEditDistance<NodeData> GTEDWithEditScript(CCTree<NodeData>& left, CCTree<NodeData>& right) {
	return GTEDWithEditScript(left, right, unitCostModel);
}

template <class NodeData, class CostModel>
TreeEditDistance<NodeData> GTEDWithEditScript(CCTree<NodeData>& left, CCTree<NodeData>& right, CostModel costModel) {
	aptedDetail::APTED<NodeData, CostModel> apted(left, right, costModel);
	return apted.computeEditScript();
}

template<class NodeData>
unsigned long CCTree<NodeData>::aptedDistance(CCTree<NodeData>& other) {
	return aptedDistance(other, unitCostModel);
}

template<class NodeData>
template<class CostModel>
unsigned long CCTree<NodeData>::aptedDistance(CCTree<NodeData>& other, CostModel costModel) {
	aptedDetail::APTED<NodeData, CostModel> apted(*this, other, costModel);
	return apted.computeDistance();
}

template<class NodeData>
TreeEditDistance<NodeData> CCTree<NodeData>::aptedEditScript(CCTree<NodeData>& other) {
	return aptedEditScript(other, unitCostModel);
}

template<class NodeData>
template<class CostModel>
TreeEditDistance<NodeData> CCTree<NodeData>::aptedEditScript(CCTree<NodeData>& other, CostModel costModel) {
	aptedDetail::APTED<NodeData, CostModel> apted(*this, other, costModel);
	return apted.computeEditScript();
}
