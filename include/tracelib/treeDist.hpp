#include "callingContextTree.hpp"
#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <tracelib/treedist/common.hpp>
#include <tracelib/treedist/costModels/unitCostModel.hpp>
#include <tracelib/treedist/dpTable.hpp>
#include <tracelib/treedist/strategyTable.hpp>
#include <tracelib/treedist/boundaryPathIndexer.hpp>
#include <tracelib/treedist/strategyComputation.hpp>
#include <tracelib/treedist/flatMatrix.hpp>
#include <tracelib/treedist/singlePathFunctions.hpp>

namespace tedDetail {

template <class NodeData, class CostModel>
void appendTreeEditScriptFromKnownDistances(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData>& delta,
	TreeIndexer<NodeData>& leftIndexer,
	TreeIndexer<NodeData>& rightIndexer,
	const CostModel& costModel,
	std::vector<EditOperation<NodeData>>& operations
) ;

template <class NodeData>
CCTNode<NodeData>& getNodeByPostOrder(const TreeIndexer<NodeData>& indexer, int postOrderId) {
	return *indexer.preLToNode.at(indexer.data.postLToPreL.at(postOrderId));
}

template <class NodeData>
unsigned long getSubtreeDeleteCost(const TreeIndexer<NodeData>& indexer, CCTNode<NodeData>& root) {
	return indexer.preLToSumDelCost.at(indexer.preLByNode.at(&root));
}

template <class NodeData>
unsigned long getSubtreeInsertCost(const TreeIndexer<NodeData>& indexer, CCTNode<NodeData>& root) {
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
	return delta.readOriented(leftRoot, rightRoot) + costMatch(costModel, leftRoot, rightRoot);
}

template <class NodeData, class CostModel>
FlatMatrix<unsigned long> computeKnownForestDistanceMatrix(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData>& delta,
	const TreeIndexer<NodeData>& leftIndexer,
	const TreeIndexer<NodeData>& rightIndexer,
	const CostModel& costModel
) {
	const int leftBasePostL = leftIndexer.postLToLld[static_cast<int>(leftRoot.postOrderId)];
	const int rightBasePostL = rightIndexer.postLToLld[static_cast<int>(rightRoot.postOrderId)];
	const std::size_t rowLimit = static_cast<std::size_t>(leftRoot.postOrderId) + 1U - static_cast<std::size_t>(leftBasePostL);
	const std::size_t colLimit = static_cast<std::size_t>(rightRoot.postOrderId) + 1U - static_cast<std::size_t>(rightBasePostL);
	FlatMatrix<unsigned long> forestdist(rowLimit + 1U, colLimit + 1U);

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
	TreeIndexer<NodeData>& leftIndexer,
	TreeIndexer<NodeData>& rightIndexer,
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
	TreeIndexer<NodeData>& leftIndexer,
	TreeIndexer<NodeData>& rightIndexer,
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
	result.distance = delta.readOriented(leftRoot, rightRoot);
	TreeIndexerCache<NodeData> indexerCache{};
	TreeIndexer<NodeData>& leftIndexer = indexerCache.forSubtree(leftRoot, costModel);
	TreeIndexer<NodeData>& rightIndexer = indexerCache.forSubtree(rightRoot, costModel);
	result.editOperations.reserve(
		static_cast<std::size_t>(leftIndexer.data.sizes[leftIndexer.preLByNode.at(&leftRoot)]) +
		static_cast<std::size_t>(rightIndexer.data.sizes[rightIndexer.preLByNode.at(&rightRoot)])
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
	sortOperationsByPostOrder(result.editOperations);
	return result;
}

template<class NodeData, class CostModel = UnitCostModel>
class TED {
public:
	TED(CCTree<NodeData>& left, CCTree<NodeData>& right, CostModel costModelValue, StrategyType strategy = StrategyType::APTED)
		: leftTree(left),
		  rightTree(right),
		  costModel(costModelValue),
		  strategyType_(strategy) {}

	TED(const TED&) = delete;
	TED& operator=(const TED&) = delete;
	TED(TED&&) = delete;
	TED& operator=(TED&&) = delete;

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
		computeDistanceTable();
		return reconstructTreeEditDistanceFromKnownDistances(
			*leftTree.getRootNode(),
			*rightTree.getRootNode(),
			distanceTable,
			costModel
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
		{
			TreeIndexer<NodeData> leftRootIndexer(*leftTree.getActualRootNode(), costModel);
			TreeIndexer<NodeData> rightRootIndexer(*rightTree.getActualRootNode(), costModel);
			switch(strategyType_) {
				case StrategyType::RTED:
					strategyTable = computeRtedStrategy(leftRootIndexer.data, rightRootIndexer.data);
					break;
				case StrategyType::APTED:
				default:
					strategyTable = computeOptStrategyAllPaths(leftRootIndexer.data, rightRootIndexer.data);
					break;
			}
		}

		computeAllPaths(*leftTree.getRootNode(), *rightTree.getRootNode());
		return distanceTable.readOriented(*leftTree.getRootNode(), *rightTree.getRootNode());
	}

	void computeAllPaths(CCTNode<NodeData>& leftRoot, CCTNode<NodeData>& rightRoot) {
		const unsigned long distance = computeDistanceAllPaths(leftRoot, rightRoot);
		distanceTable.writeOriented(leftRoot, rightRoot, distance);
	}

	unsigned long computeDistanceAllPaths(CCTNode<NodeData>& leftRoot, CCTNode<NodeData>& rightRoot) {
		TreeIndexer<NodeData>& leftIndexer = indexerCache.forSubtree(leftRoot, costModel);
		TreeIndexer<NodeData>& rightIndexer = indexerCache.forSubtree(rightRoot, costModel);

		const int leftRootPreL = leftIndexer.preLByNode.at(&leftRoot);
		const int rightRootPreL = rightIndexer.preLByNode.at(&rightRoot);
		if(leftIndexer.data.sizes[leftRootPreL] == 1 || rightIndexer.data.sizes[rightRootPreL] == 1) {
			return singlePath::spf1(
				leftIndexer,
				leftRootPreL,
				rightIndexer,
				rightRootPreL,
				distanceTable,
				costModel
			);
		}

		const EncodedStrategyTable& strategy = *strategyTable;
		const int encodedPathId = strategy.at(leftRootPreL, rightRootPreL);

		// The strategy table stores one encoded path id per subtree pair in the original
		// input orientation (F x G).
		const int pathIdOffset = strategy.leftSize();
		const Side owningSide = decodePathSide(encodedPathId, pathIdOffset);
		EncodedPathDescriptor descriptor = owningSide == Side::IN_F
			? decodePathDescriptor(
				  encodedPathId,
				  pathIdOffset,
				  leftRootPreL,
				  leftIndexer.data.sizes[leftRootPreL]
			  )
			: decodePathDescriptor(
				  encodedPathId,
				  pathIdOffset,
				  rightRootPreL,
				  rightIndexer.data.sizes[rightRootPreL]
			  );

		if(descriptor.side == Side::IN_F) {
			for(CCTNode<NodeData>* subtree : singlePath::getRelevantSubtreesForEncodedPath(leftIndexer, leftRootPreL, descriptor.leafPreL)) {
				if(subtree != nullptr) {
					computeDistanceAllPaths(*subtree, rightRoot);
				}
			}

			const unsigned long distance = singlePath::runDeltaSinglePath(
				leftRoot,
				rightRoot,
				descriptor.type,
				distanceTable,
				indexerCache,
				costModel,
				spfScratch,
				descriptor.leafPreL
			);
			return distance;
		}

		for(CCTNode<NodeData>* subtree : singlePath::getRelevantSubtreesForEncodedPath(rightIndexer, rightRootPreL, descriptor.leafPreL)) {
			if(subtree != nullptr) {
				computeDistanceAllPaths(leftRoot, *subtree);
			}
		}

		const unsigned long distance = singlePath::runDeltaSinglePath(
			rightRoot,
			leftRoot,
			descriptor.type,
			distanceTable,
			indexerCache,
			costModel,
			spfScratch,
			descriptor.leafPreL,
			true
		);

		return distance;
	}

	CCTree<NodeData>& leftTree;
	CCTree<NodeData>& rightTree;
	CostModel costModel;
	StrategyType strategyType_;
	DPTable<NodeData> distanceTable{};
	std::optional<EncodedStrategyTable> strategyTable{};
	TreeIndexerCache<NodeData> indexerCache{};
	singlePath::SinglePathScratch spfScratch{};
};

} // namespace tedDetail

// --- CCTree method implementations: default ---

template<class NodeData>
unsigned long CCTree<NodeData>::treeEditDistance(CCTree<NodeData>& other) {
	return treeEditDistance(other, unitCostModel);
}

template<class NodeData>
template<class CostModel>
unsigned long CCTree<NodeData>::treeEditDistance(CCTree<NodeData>& other, CostModel costModel) {
	tedDetail::TED<NodeData, CostModel> ted(*this, other, costModel);
	return ted.computeDistance();
}

template<class NodeData>
TreeEditDistance<NodeData> CCTree<NodeData>::treeEditScript(CCTree<NodeData>& other) {
	return treeEditScript(other, unitCostModel);
}

template<class NodeData>
template<class CostModel>
TreeEditDistance<NodeData> CCTree<NodeData>::treeEditScript(CCTree<NodeData>& other, CostModel costModel) {
	tedDetail::TED<NodeData, CostModel> ted(*this, other, costModel);
	return ted.computeEditScript();
}

// --- CCTree method implementations: with strategy selection ---

template<class NodeData>
template<class CostModel>
unsigned long CCTree<NodeData>::treeEditDistance(CCTree<NodeData>& other, CostModel costModel, StrategyType strategy) {
	tedDetail::TED<NodeData, CostModel> ted(*this, other, costModel, strategy);
	return ted.computeDistance();
}

template<class NodeData>
template<class CostModel>
TreeEditDistance<NodeData> CCTree<NodeData>::treeEditScript(CCTree<NodeData>& other, CostModel costModel, StrategyType strategy) {
	tedDetail::TED<NodeData, CostModel> ted(*this, other, costModel, strategy);
	return ted.computeEditScript();
}
