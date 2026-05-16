#include "callingContextTree.hpp"
#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <tracelib/apted/common.hpp>
#include <tracelib/apted/dpTable.hpp>
#include <tracelib/apted/strategyTable.hpp>
#include <tracelib/apted/boundaryPathIndexer.hpp>
#include <tracelib/apted/strategyComputation.hpp>
#include <tracelib/apted/singlePathFunctions.hpp>

namespace aptedDetail {

template <class NodeData, class Storage, class CostModel>
void appendTreeEditScriptFromKnownDistances(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData, Storage>& delta,
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	const CostModel& costModel,
	std::vector<EditOperation<NodeData>>& operations,
	const ForwardDecisionStore<NodeData>* decisionStore = nullptr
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
struct ForestDistanceResult {
	ForestDistanceMatrix<NodeData> distances;
	ForestDecisionMatrix decisions;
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

template <class NodeData, class Storage, class CostModel>
unsigned long getKnownMappedTreeDistanceFromDelta(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData, Storage>& delta,
	const CostModel& costModel
) {
	// During GTED, delta stores the forest distance below the two subtree roots.
	return delta.readOriented(leftRoot, rightRoot) + costMatch(costModel, leftRoot, rightRoot);
}

template <class NodeData, class Storage, class CostModel>
ForestDistanceResult<NodeData> computeKnownForestDistanceMatrix(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData, Storage>& delta,
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	const CostModel& costModel
) {
	const int leftBasePostL = leftIndexer.postLToLld[static_cast<int>(leftRoot.postOrderId)];
	const int rightBasePostL = rightIndexer.postLToLld[static_cast<int>(rightRoot.postOrderId)];
	const std::size_t rowLimit = static_cast<std::size_t>(leftRoot.postOrderId) + 1U - static_cast<std::size_t>(leftBasePostL);
	const std::size_t colLimit = static_cast<std::size_t>(rightRoot.postOrderId) + 1U - static_cast<std::size_t>(rightBasePostL);
	ForestDistanceResult<NodeData> result{
		ForestDistanceMatrix<NodeData>(rowLimit + 1U, colLimit + 1U),
		ForestDecisionMatrix(rowLimit + 1U, colLimit + 1U)
	};

	result.distances.at(0, 0) = 0UL;
	for(std::size_t row = 1; row <= rowLimit; ++row) {
		CCTNode<NodeData>& leftNode = getNodeByPostOrder(leftIndexer, leftBasePostL + static_cast<int>(row) - 1);
		result.distances.at(row, 0) = result.distances.at(row - 1, 0) + costDelete(costModel, leftNode);
	}
	for(std::size_t col = 1; col <= colLimit; ++col) {
		CCTNode<NodeData>& rightNode = getNodeByPostOrder(rightIndexer, rightBasePostL + static_cast<int>(col) - 1);
		result.distances.at(0, col) = result.distances.at(0, col - 1) + costInsert(costModel, rightNode);
	}

	for(std::size_t row = 1; row <= rowLimit; ++row) {
		CCTNode<NodeData>& leftNode = getNodeByPostOrder(leftIndexer, leftBasePostL + static_cast<int>(row) - 1);
		for(std::size_t col = 1; col <= colLimit; ++col) {
			CCTNode<NodeData>& rightNode = getNodeByPostOrder(rightIndexer, rightBasePostL + static_cast<int>(col) - 1);
			const unsigned long deleteCandidate = result.distances.at(row - 1, col) + costDelete(costModel, leftNode);
			const unsigned long insertCandidate = result.distances.at(row, col - 1) + costInsert(costModel, rightNode);
			unsigned long pairCandidate = 0UL;

			const int leftPostOrderId = static_cast<int>(leftNode.postOrderId);
			const int rightPostOrderId = static_cast<int>(rightNode.postOrderId);
			const int leftLld = leftIndexer.postLToLld[leftPostOrderId];
			const int rightLld = rightIndexer.postLToLld[rightPostOrderId];
			if(leftLld == leftBasePostL && rightLld == rightBasePostL) {
				pairCandidate = result.distances.at(row - 1, col - 1) + costMatch(costModel, leftNode, rightNode);
			} else {
				const std::size_t leftLldRow = static_cast<std::size_t>(leftLld - leftBasePostL);
				const std::size_t rightLldCol = static_cast<std::size_t>(rightLld - rightBasePostL);
				pairCandidate = result.distances.at(leftLldRow, rightLldCol) + getKnownMappedTreeDistanceFromDelta(
					leftNode,
					rightNode,
					delta,
					costModel
				);
			}

			const ForestDecision decision = chooseForestDecision(deleteCandidate, insertCandidate, pairCandidate);
			result.decisions.set(row, col, decision);
			switch(decision) {
				case ForestDecision::DELETE_LEFT_ROOT:
					result.distances.at(row, col) = deleteCandidate;
					break;
				case ForestDecision::INSERT_LEFT_ROOT:
					result.distances.at(row, col) = insertCandidate;
					break;
				case ForestDecision::MATCH_WHOLE_TREE:
					result.distances.at(row, col) = pairCandidate;
					break;
				case ForestDecision::TERMINAL:
					break;
			}
		}
	}

	return result;
}

template <class NodeData, class Storage, class CostModel>
void backtrackFromDecisions(
	const ForestDecisionMatrix& decisions,
	int leftBasePostL,
	int rightBasePostL,
	const DPTable<NodeData, Storage>& delta,
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	const CostModel& costModel,
	std::vector<EditOperation<NodeData>>& operations,
	std::size_t startRow,
	std::size_t startCol,
	const ForwardDecisionStore<NodeData>* decisionStore = nullptr
) {
	const auto walk = [&](auto&& self, std::size_t row, std::size_t col) -> void {
		if(row == 0 && col == 0) {
			return;
		}
		if(row == 0) {
			self(self, 0, col - 1);
			CCTNode<NodeData>& rightNode = getNodeByPostOrder(rightIndexer, rightBasePostL + static_cast<int>(col) - 1);
			operations.emplace_back(EditOperation<NodeData>::INSERT, nullptr, &rightNode);
			return;
		}
		if(col == 0) {
			self(self, row - 1, 0);
			CCTNode<NodeData>& leftNode = getNodeByPostOrder(leftIndexer, leftBasePostL + static_cast<int>(row) - 1);
			operations.emplace_back(EditOperation<NodeData>::REMOVE, &leftNode);
			return;
		}

		switch(decisions.at(row, col)) {
			case ForestDecision::DELETE_LEFT_ROOT: {
				self(self, row - 1, col);
				CCTNode<NodeData>& leftNode = getNodeByPostOrder(leftIndexer, leftBasePostL + static_cast<int>(row) - 1);
				operations.emplace_back(EditOperation<NodeData>::REMOVE, &leftNode);
				return;
			}
			case ForestDecision::INSERT_LEFT_ROOT: {
				self(self, row, col - 1);
				CCTNode<NodeData>& rightNode = getNodeByPostOrder(rightIndexer, rightBasePostL + static_cast<int>(col) - 1);
				operations.emplace_back(EditOperation<NodeData>::INSERT, nullptr, &rightNode);
				return;
			}
			case ForestDecision::MATCH_WHOLE_TREE: {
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
				} else {
					self(self, leftLldRow, rightLldCol);
					appendTreeEditScriptFromKnownDistances(
						leftNode,
						rightNode,
						delta,
						leftIndexer,
						rightIndexer,
						costModel,
						operations,
						decisionStore
					);
				}
				return;
			}
			case ForestDecision::TERMINAL:
				return;
		}
	};

	walk(walk, startRow, startCol);
}

template <class NodeData, class Storage, class CostModel>
void appendMappedTreeEditScriptFromKnownDistances(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData, Storage>& delta,
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	const CostModel& costModel,
	std::vector<EditOperation<NodeData>>& operations,
	const ForwardDecisionStore<NodeData>* decisionStore = nullptr
) {
	const int leftBasePostL = leftIndexer.postLToLld[static_cast<int>(leftRoot.postOrderId)];
	const int rightBasePostL = rightIndexer.postLToLld[static_cast<int>(rightRoot.postOrderId)];
	const auto startRow = static_cast<std::size_t>(leftRoot.postOrderId) + 1U - static_cast<std::size_t>(leftBasePostL);
	const auto startCol = static_cast<std::size_t>(rightRoot.postOrderId) + 1U - static_cast<std::size_t>(rightBasePostL);

	const ForestDecisionMatrix* storedDecisions = nullptr;
	if(decisionStore != nullptr) {
		storedDecisions = decisionStore->lookup(&leftRoot, &rightRoot);
	}

	if(storedDecisions != nullptr) {
		backtrackFromDecisions(
			*storedDecisions, leftBasePostL, rightBasePostL,
			delta, leftIndexer, rightIndexer, costModel, operations,
			startRow, startCol, decisionStore
		);
		return;
	}

	const auto result = computeKnownForestDistanceMatrix(
		leftRoot, rightRoot, delta, leftIndexer, rightIndexer, costModel
	);
	backtrackFromDecisions(
		result.decisions, leftBasePostL, rightBasePostL,
		delta, leftIndexer, rightIndexer, costModel, operations,
		startRow, startCol, decisionStore
	);
}

template <class NodeData, class Storage, class CostModel>
void appendTreeEditScriptFromKnownDistances(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData, Storage>& delta,
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	const CostModel& costModel,
	std::vector<EditOperation<NodeData>>& operations,
	const ForwardDecisionStore<NodeData>* decisionStore
) {
	appendMappedTreeEditScriptFromKnownDistances(
		leftRoot,
		rightRoot,
		delta,
		leftIndexer,
		rightIndexer,
		costModel,
		operations,
		decisionStore
	);
}

template <class NodeData, class Storage, class CostModel>
TreeEditDistance<NodeData> reconstructTreeEditDistanceFromKnownDistances(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData, Storage>& delta,
	const CostModel& costModel,
	const ForwardDecisionStore<NodeData>* decisionStore = nullptr
) {
	TreeEditDistance<NodeData> result{};
	result.distance = delta.readOriented(leftRoot, rightRoot);
	BoundaryPathIndexerCache<NodeData> indexerCache{};
	BoundaryPathIndexer<NodeData>& leftIndexer = indexerCache.forSubtree(leftRoot, costModel);
	BoundaryPathIndexer<NodeData>& rightIndexer = indexerCache.forSubtree(rightRoot, costModel);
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
		result.editOperations,
		decisionStore
	);
	return result;
}

template<class NodeData, class CostModel = UnitCostModel, class Storage = DenseTableStorage>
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
		if(&leftTree == &rightTree) {
			return 0UL;
		}
		return computeDistanceTable();
	}

	TreeEditDistance<NodeData> computeEditScript() {
		if(&leftTree == &rightTree) {
			return TreeEditDistance<NodeData>{};
		}
		recordDecisions_ = true;
		computeDistanceTable();
		recordDecisions_ = false;
		return reconstructTreeEditDistanceFromKnownDistances(
			*leftTree.getRootNode(),
			*rightTree.getRootNode(),
			distanceTable,
			costModel,
			&decisionStore_
		);
	}

private:
	unsigned long computeDistanceTable() {
		leftTree.assignPostOrderIds();
		rightTree.assignPostOrderIds();
		assignFunctionNameIds(leftTree, rightTree);
		distanceTable.reset(
			static_cast<std::size_t>(leftTree.getNumberOfNodes()),
			static_cast<std::size_t>(rightTree.getNumberOfNodes()),
			0
		);
		indexerCache.clear();
		StrategyComputation<NodeData, CostModel> strategyComputation(leftTree, rightTree, costModel);
		strategyTable = strategyComputation.getOptimalStrategy();

		computeAllPaths(*leftTree.getRootNode(), *rightTree.getRootNode());
		return distanceTable.readOriented(*leftTree.getRootNode(), *rightTree.getRootNode());
	}

	void computeAllPaths(CCTNode<NodeData>& leftRoot, CCTNode<NodeData>& rightRoot) {
		const unsigned long distance = computeDistanceAllPaths(leftRoot, rightRoot);
		distanceTable.writeOriented(leftRoot, rightRoot, distance);
	}

	unsigned long computeDistanceAllPaths(CCTNode<NodeData>& leftRoot, CCTNode<NodeData>& rightRoot) {
		BoundaryPathIndexer<NodeData>& leftIndexer = indexerCache.forSubtree(leftRoot, costModel);
		BoundaryPathIndexer<NodeData>& rightIndexer = indexerCache.forSubtree(rightRoot, costModel);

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
			for(CCTNode<NodeData>* subtree : singlePath::getRelevantSubtreesForEncodedPath(leftIndexer, leftRootPreL, descriptor.leafPreL)) {
				if(subtree != nullptr) {
					computeDistanceAllPaths(*subtree, rightRoot);
				}
			}

			ForwardDecisionStore<NodeData>* store = recordDecisions_ ? &decisionStore_ : nullptr;
			const unsigned long distance = singlePath::runDeltaSinglePath(
				leftRoot,
				rightRoot,
				descriptor.type,
				distanceTable,
				indexerCache,
				costModel,
				descriptor.leafPreL,
				false,
				store
			);
			return distance;
		}

		for(CCTNode<NodeData>* subtree : singlePath::getRelevantSubtreesForEncodedPath(rightIndexer, rightRootPreL, descriptor.leafPreL)) {
			if(subtree != nullptr) {
				computeDistanceAllPaths(leftRoot, *subtree);
			}
		}

		ForwardDecisionStore<NodeData>* store = recordDecisions_ ? &decisionStore_ : nullptr;
		const unsigned long distance = singlePath::runDeltaSinglePath(
			rightRoot,
			leftRoot,
			descriptor.type,
			distanceTable,
			indexerCache,
			costModel,
			descriptor.leafPreL,
			true,
			store
		);

		return distance;
	}

	CCTree<NodeData>& leftTree;
	CCTree<NodeData>& rightTree;
	CostModel costModel;
	DPTable<NodeData, Storage> distanceTable{};
	std::optional<EncodedAptedStrategyTable> strategyTable{};
	BoundaryPathIndexerCache<NodeData> indexerCache{};
	ForwardDecisionStore<NodeData> decisionStore_{};
	bool recordDecisions_ = false;
};

} // namespace aptedDetail

// --- Free functions: default (dense) ---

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

// --- Free functions: with explicit storage ---

template <class NodeData, aptedDetail::IsTableStorage Storage>
unsigned long GTEDDistance(CCTree<NodeData>& left, CCTree<NodeData>& right, Storage) {
	return GTEDDistance(left, right, unitCostModel, Storage{});
}

template <class NodeData, class CostModel, aptedDetail::IsTableStorage Storage>
unsigned long GTEDDistance(CCTree<NodeData>& left, CCTree<NodeData>& right, CostModel costModel, Storage) {
	aptedDetail::APTED<NodeData, CostModel, Storage> apted(left, right, costModel);
	return apted.computeDistance();
}

template <class NodeData, aptedDetail::IsTableStorage Storage>
TreeEditDistance<NodeData> GTEDWithEditScript(CCTree<NodeData>& left, CCTree<NodeData>& right, Storage) {
	return GTEDWithEditScript(left, right, unitCostModel, Storage{});
}

template <class NodeData, class CostModel, aptedDetail::IsTableStorage Storage>
TreeEditDistance<NodeData> GTEDWithEditScript(CCTree<NodeData>& left, CCTree<NodeData>& right, CostModel costModel, Storage) {
	aptedDetail::APTED<NodeData, CostModel, Storage> apted(left, right, costModel);
	return apted.computeEditScript();
}

// --- CCTree method implementations: default (dense) ---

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

// --- CCTree method implementations: with explicit storage ---

template<class NodeData>
template<aptedDetail::IsTableStorage Storage>
unsigned long CCTree<NodeData>::aptedDistance(CCTree<NodeData>& other, Storage) {
	return aptedDistance(other, unitCostModel, Storage{});
}

template<class NodeData>
template<class CostModel, aptedDetail::IsTableStorage Storage>
unsigned long CCTree<NodeData>::aptedDistance(CCTree<NodeData>& other, CostModel costModel, Storage) {
	aptedDetail::APTED<NodeData, CostModel, Storage> apted(*this, other, costModel);
	return apted.computeDistance();
}

template<class NodeData>
template<aptedDetail::IsTableStorage Storage>
TreeEditDistance<NodeData> CCTree<NodeData>::aptedEditScript(CCTree<NodeData>& other, Storage) {
	return aptedEditScript(other, unitCostModel, Storage{});
}

template<class NodeData>
template<class CostModel, aptedDetail::IsTableStorage Storage>
TreeEditDistance<NodeData> CCTree<NodeData>::aptedEditScript(CCTree<NodeData>& other, CostModel costModel, Storage) {
	aptedDetail::APTED<NodeData, CostModel, Storage> apted(*this, other, costModel);
	return apted.computeEditScript();
}
