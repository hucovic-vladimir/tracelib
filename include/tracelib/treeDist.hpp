// Contains the orchestrator for the TED computation
// TODO: needs some refactoring
// Author: Vladimir Hucovic
// FIT VUT 2026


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
#include <tracelib/treedist/treeIndexer.hpp>
#include <tracelib/treedist/strategyComputation.hpp>
#include <tracelib/treedist/flatMatrix.hpp>

namespace tedDetail {

template<class NodeData, class CostModel = UnitCostModel>

// TED class, that acts as the orchestrator for TED computation. Instantiated by
// the TED methods on CCTree. Calls strategy computation, then computes the distance table 
// then calls reconstruction and backtracking to produce edit script.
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

		TreeEditDistance<NodeData> result{};
		CCTNode<NodeData>& leftRoot = *leftTree.getRootNode();
		CCTNode<NodeData>& rightRoot = *rightTree.getRootNode();
		result.distance = distanceTable.readOriented(leftRoot, rightRoot);
		TreeIndexer<NodeData>& leftIndexer = indexerCache.forSubtree(leftRoot, costModel);
		TreeIndexer<NodeData>& rightIndexer = indexerCache.forSubtree(rightRoot, costModel);
		result.editOperations.reserve(
			static_cast<std::size_t>(leftIndexer.data.sizes[leftIndexer.preLByNode.at(&leftRoot)]) +
			static_cast<std::size_t>(rightIndexer.data.sizes[rightIndexer.preLByNode.at(&rightRoot)])
		);
		appendTreeEditScriptFromKnownDistances(
			leftRoot,
			rightRoot,
			leftIndexer,
			rightIndexer,
			result.editOperations
		);
		sortOperationsByPostOrder(result.editOperations);
		return result;
	}

private:
	// Context for spfInner decomposition
	struct SpfInnerContext {
		int currentSubtreePreL2;
		int subtreeSize2;
		int rightBasePreL;
		int rightBasePreR;

		int startPathNode;
		int endPathNode;
		int leftBasePreL;
		int leftBasePreR;
		int endPathNodePreR;
		int startPathNodePreR;
		int endPathNodeParent;
		int endPathNodeParentPreR;
		bool leftPart;
		bool rightPart;

		int currentForestSize1 = 0;
		unsigned long currentForestCost1 = 0;
		unsigned long minCost = 0;
	};

	// Stores SPF arrays in separate struct to avoid repeated allocations
	struct SinglePathStorage {
		std::vector<int> keyRoots{};
		FlatMatrix<unsigned long> forestdist{};
		FlatMatrix<unsigned long> pathDist{};
		FlatMatrix<unsigned long> subtreePathDist{};
		std::vector<unsigned long> parentForestCosts{};
		std::vector<int> nextInForwardOrder{};
		std::vector<int> nextInTraversal{};

		void prepareForestDist(std::size_t leftSize, std::size_t rightSize) {
			keyRoots.assign(rightSize, -1);
			forestdist.reset(leftSize + 1, rightSize + 1);
		}

		void prepareInnerPath(std::size_t subtreeSize1, std::size_t subtreeSize2, std::size_t maxTreeSize) {
			pathDist.reset(subtreeSize1 + 1, subtreeSize2 + 1);
			subtreePathDist.reset(subtreeSize2 + 1, subtreeSize2 + 1);
			parentForestCosts.assign(maxTreeSize + 1, 0);
			if(nextInForwardOrder.size() < maxTreeSize + 2) {
				nextInForwardOrder.resize(maxTreeSize + 2, -1);
			}
			if(nextInTraversal.size() < maxTreeSize + 2) {
				nextInTraversal.resize(maxTreeSize + 2, -1);
			}
		}
	};

	// Edit script reconstruction

	static CCTNode<NodeData>& getNodeByPostOrder(const TreeIndexer<NodeData>& indexer, int postOrderId) {
		return *indexer.preLToNode.at(indexer.data.postLToPreL.at(postOrderId));
	}

	static unsigned long getSubtreeDeleteCost(const TreeIndexer<NodeData>& indexer, CCTNode<NodeData>& root) {
		return indexer.preLToSumDelCost.at(indexer.preLByNode.at(&root));
	}

	static unsigned long getSubtreeInsertCost(const TreeIndexer<NodeData>& indexer, CCTNode<NodeData>& root) {
		return indexer.preLToSumInsCost.at(indexer.preLByNode.at(&root));
	}

	// Distance between the subtrees rooted at leftRoot and rightRoot when the two roots are mapped:
	// delta(leftRoot, rightRoot) (distance between their child forests) + cost of mapping the roots.
	//
	// The delta must be read through getBoundaryDeltaValue, not directly from distanceTable: the
	// single-path functions never store delta for pairs where one subtree is a single node (they
	// derive it from subtree cost sums on the fly), so those cells keep the table's initial value 0.
	// Reading them raw made the edit-script reconstruction treat mapping a leaf onto a larger
	// subtree as free, producing scripts that cost more than the computed distance.
	unsigned long getKnownMappedTreeDistanceFromDelta(
		CCTNode<NodeData>& leftRoot,
		CCTNode<NodeData>& rightRoot,
		const TreeIndexer<NodeData>& leftIndexer,
		const TreeIndexer<NodeData>& rightIndexer
	) {
		// Preorder indices come from the postorder ids (array lookup, no hashing): this runs once
		// per forest-distance cell during reconstruction.
		return getBoundaryDeltaValue(
			leftIndexer, leftIndexer.data.postLToPreL[static_cast<int>(leftRoot.postOrderId)],
			rightIndexer, rightIndexer.data.postLToPreL[static_cast<int>(rightRoot.postOrderId)]
		) + costMatch(costModel, leftRoot, rightRoot);
	}

	FlatMatrix<unsigned long> computeKnownForestDistanceMatrix(
		CCTNode<NodeData>& leftRoot,
		CCTNode<NodeData>& rightRoot,
		const TreeIndexer<NodeData>& leftIndexer,
		const TreeIndexer<NodeData>& rightIndexer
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
							leftIndexer,
							rightIndexer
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

	void appendMappedTreeEditScriptFromKnownDistances(
		CCTNode<NodeData>& leftRoot,
		CCTNode<NodeData>& rightRoot,
		TreeIndexer<NodeData>& leftIndexer,
		TreeIndexer<NodeData>& rightIndexer,
		std::vector<EditOperation<NodeData>>& operations
	) {
		const int leftBasePostL = leftIndexer.postLToLld[static_cast<int>(leftRoot.postOrderId)];
		const int rightBasePostL = rightIndexer.postLToLld[static_cast<int>(rightRoot.postOrderId)];
		const auto forestdist = computeKnownForestDistanceMatrix(
			leftRoot,
			rightRoot,
			leftIndexer,
			rightIndexer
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
				leftIndexer,
				rightIndexer,
				operations
			);
		};

		backtrack(
			backtrack,
			static_cast<std::size_t>(leftRoot.postOrderId) + 1U - static_cast<std::size_t>(leftBasePostL),
			static_cast<std::size_t>(rightRoot.postOrderId) + 1U - static_cast<std::size_t>(rightBasePostL)
		);
	}

	void appendTreeEditScriptFromKnownDistances(
		CCTNode<NodeData>& leftRoot,
		CCTNode<NodeData>& rightRoot,
		TreeIndexer<NodeData>& leftIndexer,
		TreeIndexer<NodeData>& rightIndexer,
		std::vector<EditOperation<NodeData>>& operations
	) {
		appendMappedTreeEditScriptFromKnownDistances(
			leftRoot,
			rightRoot,
			leftIndexer,
			rightIndexer,
			operations
		);
	}

	// Single-path function declarations (definitions in tedSinglePathImpl.hpp)

	unsigned long getBoundaryDeltaValue(
		const TreeIndexer<NodeData>& leftIndexer, int leftPreL,
		const TreeIndexer<NodeData>& rightIndexer, int rightPreL,
		bool treesSwapped = false
	);

	unsigned long spf1(
		const TreeIndexer<NodeData>& leftIndexer, int leftPreL,
		const TreeIndexer<NodeData>& rightIndexer, int rightPreL
	);

	static int computeKeyRoots(
		const TreeIndexer<NodeData>& indexer, int subtreeRootNode,
		int pathID, std::vector<int>& keyRoots, int index
	);

	static int computeRevKeyRoots(
		const TreeIndexer<NodeData>& indexer, int subtreeRootNode,
		int pathID, std::vector<int>& revKeyRoots, int index
	);

	void treeEditDistLeft(
		const TreeIndexer<NodeData>& leftIndexer,
		const TreeIndexer<NodeData>& rightIndexer,
		int leftSubtree, int rightSubtree,
		FlatMatrix<unsigned long>& forestdist,
		bool treesSwapped = false
	);

	void treeEditDistRight(
		const TreeIndexer<NodeData>& leftIndexer,
		const TreeIndexer<NodeData>& rightIndexer,
		int leftSubtree, int rightSubtree,
		FlatMatrix<unsigned long>& forestdist,
		bool treesSwapped = false
	);

	unsigned long spfLeft(
		TreeIndexer<NodeData>& leftIndexer,
		TreeIndexer<NodeData>& rightIndexer,
		bool treesSwapped = false
	);

	unsigned long spfRight(
		TreeIndexer<NodeData>& leftIndexer,
		TreeIndexer<NodeData>& rightIndexer,
		bool treesSwapped = false
	);

	static void updateForwardNextArray(int lnForNode, int node, int currentSubtreePreL, std::vector<int>& nextInForwardOrder);
	static void updateTraversalNextArray(int lnForNode, int node, const std::vector<int>& nextInForwardOrder, std::vector<int>& nextInTraversal);

	static std::vector<CCTNode<NodeData>*> getRelevantSubtreesForEncodedPath(
		const TreeIndexer<NodeData>& indexer,
		int subtreeRootPreL,
		int pathLeafPreL
	);

	unsigned long spfInner(
		TreeIndexer<NodeData>& leftIndexer,
		TreeIndexer<NodeData>& rightIndexer,
		int pathLeafPreL, PathType pathType,
		bool treesSwapped = false
	);

	void spfInnerRightDecomposition(
		TreeIndexer<NodeData>& leftIndexer,
		TreeIndexer<NodeData>& rightIndexer,
		PathType pathType,
		bool treesSwapped,
		SpfInnerContext& ctx
	);

	void spfInnerLeftDecomposition(
		TreeIndexer<NodeData>& leftIndexer,
		TreeIndexer<NodeData>& rightIndexer,
		PathType pathType,
		bool treesSwapped,
		SpfInnerContext& ctx
	);

	unsigned long runDeltaSinglePath(
		CCTNode<NodeData>& F, CCTNode<NodeData>& G,
		PathType gammaType,
		int explicitPathLeafPreL = -1,
		bool treesSwapped = false
	);

	// Distance computation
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
					strategyTable = StrategyComputation::computeRtedStrategy(leftRootIndexer.data, rightRootIndexer.data);
					break;
				case StrategyType::APTED:
				default:
					strategyTable = StrategyComputation::computeAptedStrategy(leftRootIndexer.data, rightRootIndexer.data);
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
			return spf1(
				leftIndexer,
				leftRootPreL,
				rightIndexer,
				rightRootPreL
			);
		}

		const EncodedStrategyTable& strategy = *strategyTable;
		const int encodedPathId = strategy.at(leftRootPreL, rightRootPreL);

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
			for(CCTNode<NodeData>* subtree : getRelevantSubtreesForEncodedPath(leftIndexer, leftRootPreL, descriptor.leafPreL)) {
				if(subtree != nullptr) {
					computeDistanceAllPaths(*subtree, rightRoot);
				}
			}

			return runDeltaSinglePath(
				leftRoot,
				rightRoot,
				descriptor.type,
				descriptor.leafPreL
			);
		}

		for(CCTNode<NodeData>* subtree : getRelevantSubtreesForEncodedPath(rightIndexer, rightRootPreL, descriptor.leafPreL)) {
			if(subtree != nullptr) {
				computeDistanceAllPaths(leftRoot, *subtree);
			}
		}

		return runDeltaSinglePath(
			rightRoot,
			leftRoot,
			descriptor.type,
			descriptor.leafPreL,
			true
		);
	}

	// Data members

	CCTree<NodeData>& leftTree;
	CCTree<NodeData>& rightTree;
	CostModel costModel;
	StrategyType strategyType_;
	DPTable<NodeData> distanceTable{};
	std::optional<EncodedStrategyTable> strategyTable{};
	TreeIndexerCache<NodeData> indexerCache{};
	SinglePathStorage spfStorage{};
};

} // namespace tedDetail

// TODO refactor this - put TED into separate header
#include <tracelib/treedist/tedSinglePathImpl.hpp>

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
