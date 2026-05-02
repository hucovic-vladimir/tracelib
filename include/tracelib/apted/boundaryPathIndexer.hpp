#ifndef TRACELIB_APTED_BOUNDARY_PATH_INDEXER_HPP
#define TRACELIB_APTED_BOUNDARY_PATH_INDEXER_HPP

#include <array>
#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <tracelib/apted/common.hpp>

namespace aptedDetail {

template <class NodeData>
CCTNode<NodeData>* getOwningTreeRoot(CCTNode<NodeData>& node) {
	CCTNode<NodeData>* root = &node;
	while(root->parent != nullptr) {
		root = root->parent;
	}
	return root;
}

template <class NodeData>
struct BoundaryPathIndexer {
	CCTNode<NodeData>* treeRoot = nullptr;
	int currentNode = -1;
	std::vector<CCTNode<NodeData>*> preLToNode{};
	std::unordered_map<CCTNode<NodeData>*, int> preLByNode{};
	std::vector<int> sizes{};
	std::vector<int> parents{};
	std::vector<std::vector<int>> children{};
	std::vector<int> preLToLld{};
	std::vector<int> preLToRld{};
	std::vector<int> preLToPreR{};
	std::vector<int> preRToPreL{};
	std::vector<int> preLToPostL{};
	std::vector<int> postLToPreL{};
	std::vector<int> postLToLld{};
	std::vector<int> preLToPostR{};
	std::vector<int> postRToPreL{};
	std::vector<int> postRToRld{};
	std::vector<int> preLToLn{};
	std::vector<int> preRToLn{};
	// APTED strategy precomputation (NodeIndexer-style):
	// - preLToKrSum: subproblem count proxy for left-path decomposition (spf_L)
	// - preLToRevKrSum: subproblem count proxy for right-path decomposition (spf_R)
	// - preLToDescSum: subproblem count proxy for inner-path decomposition (spf_A)
	//
	// These are structural metrics only. They do not change distance values by themselves;
	// later strategy patches will consume them when porting full all-path strategy selection.
	std::vector<unsigned long> preLToKrSum{};
	std::vector<unsigned long> preLToRevKrSum{};
	std::vector<unsigned long> preLToDescSum{};
	// Node type flags used by APTED strategy DP:
	// - nodeTypeL[x] is true when x is the leftmost child of its parent
	// - nodeTypeR[x] is true when x is the rightmost child of its parent
	std::vector<bool> nodeTypeL{};
	std::vector<bool> nodeTypeR{};
	// Tree-level shape counters from APTED (Information Systems 2016, Section 5.3).
	// They are used to choose postorder-left vs postorder-right strategy traversal.
	int lchl = 0;
	int rchl = 0;
	std::vector<unsigned long> preLToSumDelCost{};
	std::vector<unsigned long> preLToSumInsCost{};

	BoundaryPathIndexer() = default;

	template <class CostModel>
	explicit BoundaryPathIndexer(CCTNode<NodeData>& subtreeRoot, const CostModel& costModel) {
		reset(subtreeRoot, costModel);
	}

	template <class CostModel>
	void reset(CCTNode<NodeData>& subtreeRoot, const CostModel& costModel) {
		treeRoot = getOwningTreeRoot(subtreeRoot);
		preLToNode.clear();
		preLByNode.clear();
		sizes.clear();
		parents.clear();
		children.clear();
		preLToLld.clear();
		preLToRld.clear();
		preLToPreR.clear();
		preRToPreL.clear();
		preLToPostL.clear();
		postLToPreL.clear();
		postLToLld.clear();
		preLToPostR.clear();
		postRToPreL.clear();
		postRToRld.clear();
		preLToLn.clear();
		preRToLn.clear();
		preLToKrSum.clear();
		preLToRevKrSum.clear();
		preLToDescSum.clear();
		nodeTypeL.clear();
		nodeTypeR.clear();
		lchl = 0;
		rchl = 0;
		preLToSumDelCost.clear();
		preLToSumInsCost.clear();

		assignPreL(*treeRoot, -1);

		preLToPreR.assign(preLToNode.size(), -1);
		preRToPreL.assign(preLToNode.size(), -1);
		preLToPostL.assign(preLToNode.size(), -1);
		postLToPreL.assign(preLToNode.size(), -1);
		postLToLld.assign(preLToNode.size(), -1);
		preLToPostR.assign(preLToNode.size(), -1);
		postRToPreL.assign(preLToNode.size(), -1);
		postRToRld.assign(preLToNode.size(), -1);
		preLToLn.assign(preLToNode.size(), -1);
		preRToLn.assign(preLToNode.size(), -1);
		preLToSumDelCost.assign(preLToNode.size(), 0);
		preLToSumInsCost.assign(preLToNode.size(), 0);

		int nextPreR = 0;
		assignPreR(*treeRoot, nextPreR);
		int nextPostL = 0;
		assignPostL(*treeRoot, nextPostL);
		int nextPostR = 0;
		assignPostR(*treeRoot, nextPostR);
		postTraversalIndexing(costModel);

		currentNode = preLByNode.at(&subtreeRoot);
	}

	int getCurrentNode() const {
		return currentNode;
	}

	void setCurrentNode(CCTNode<NodeData>& subtreeRoot) {
		currentNode = preLByNode.at(&subtreeRoot);
	}

	bool isLeaf(int preL) const {
		return children.at(preL).empty();
	}

	int getSize() const {
		return static_cast<int>(preLToNode.size());
	}

private:
	struct IndexMetrics {
		int preL = -1;
		int subtreeSize = 0;
		// Sum of subtree sizes rooted at descendants including this subtree root.
		unsigned long descendantSizeSum = 0;
		// Sums propagated to the parent for keyroot-based strategy costs.
		unsigned long krSizesSum = 0;
		unsigned long revKrSizesSum = 0;
	};

	IndexMetrics assignPreL(CCTNode<NodeData>& node, int parentPreL) {
		int preL = static_cast<int>(preLToNode.size());
		preLToNode.push_back(&node);
		preLByNode[&node] = preL;
		sizes.push_back(1);
		parents.push_back(parentPreL);
		children.emplace_back();
		preLToLld.push_back(preL);
		preLToRld.push_back(preL);
		preLToKrSum.push_back(0);
		preLToRevKrSum.push_back(0);
		preLToDescSum.push_back(0);
		nodeTypeL.push_back(false);
		nodeTypeR.push_back(false);

		int subtreeSize = 1;
		unsigned long descSizes = 0;
		unsigned long krSizesSum = 0;
		unsigned long revKrSizesSum = 0;
		for(std::size_t childIndex = 0; childIndex < node.children.size(); ++childIndex) {
			auto* child = node.children[childIndex];
			IndexMetrics childMetrics = assignPreL(*child, preL);
			int childPreL = childMetrics.preL;
			children[preL].push_back(childPreL);
			subtreeSize += childMetrics.subtreeSize;
			descSizes += childMetrics.descendantSizeSum;

			if(childIndex == 0) {
				krSizesSum += childMetrics.krSizesSum;
				nodeTypeL[childPreL] = true;
			}
			else {
				krSizesSum += childMetrics.krSizesSum + static_cast<unsigned long>(childMetrics.subtreeSize);
			}

			if(childIndex + 1 == node.children.size()) {
				revKrSizesSum += childMetrics.revKrSizesSum;
				nodeTypeR[childPreL] = true;
			}
			else {
				revKrSizesSum += childMetrics.revKrSizesSum + static_cast<unsigned long>(childMetrics.subtreeSize);
			}
		}
		sizes[preL] = subtreeSize;

		if(!children[preL].empty()) {
			preLToLld[preL] = preLToLld[children[preL].front()];
			preLToRld[preL] = preLToRld[children[preL].back()];
		}

		const unsigned long subtreeSizeAsUlong = static_cast<unsigned long>(subtreeSize);
		const unsigned long currentDescSizes = descSizes + subtreeSizeAsUlong;
		preLToDescSum[preL] = ((subtreeSizeAsUlong * (subtreeSizeAsUlong + 3UL)) / 2UL) - currentDescSizes;
		preLToKrSum[preL] = krSizesSum + subtreeSizeAsUlong;
		preLToRevKrSum[preL] = revKrSizesSum + subtreeSizeAsUlong;

		return IndexMetrics{
			preL,
			subtreeSize,
			currentDescSizes,
			krSizesSum,
			revKrSizesSum
		};
	}

	void assignPostL(CCTNode<NodeData>& node, int& nextPostL) {
		for(auto* child : node.children) {
			assignPostL(*child, nextPostL);
		}

		int preL = preLByNode.at(&node);
		preLToPostL[preL] = nextPostL;
		postLToPreL[nextPostL] = preL;
		postLToLld[nextPostL] = preLToPostL[preLToLld[preL]];
		++nextPostL;
	}

	void assignPostR(CCTNode<NodeData>& node, int& nextPostR) {
		for(auto it = node.children.rbegin(); it != node.children.rend(); ++it) {
			assignPostR(**it, nextPostR);
		}

		int preL = preLByNode.at(&node);
		preLToPostR[preL] = nextPostR;
		postRToPreL[nextPostR] = preL;
		postRToRld[nextPostR] = preLToPostR[preLToRld[preL]];
		++nextPostR;
	}

	void assignPreR(CCTNode<NodeData>& node, int& nextPreR) {
		int preL = preLByNode.at(&node);
		preLToPreR[preL] = nextPreR;
		preRToPreL[nextPreR] = preL;
		++nextPreR;

		for(auto it = node.children.rbegin(); it != node.children.rend(); ++it) {
			assignPreR(**it, nextPreR);
		}
	}

	template <class CostModel>
	void postTraversalIndexing(const CostModel& costModel) {
		int currentLeaf = -1;
		for(int i = 0; i < getSize(); ++i) {
			preLToLn[i] = currentLeaf;
			const bool leaf = isLeaf(i);
			if(leaf) {
				currentLeaf = i;
			}
			if(leaf) {
				int parent = parents[i];
				if(parent > -1) {
					if(parent + 1 == i) {
						++lchl;
					}
					else if(preLToPreR[parent] + 1 == preLToPreR[i]) {
						++rchl;
					}
				}
			}

			int nodeForSum = getSize() - i - 1;
			int parentForSum = parents[nodeForSum];
			const CCTNode<NodeData>& currentNodeRef = *preLToNode[nodeForSum];
			preLToSumDelCost[nodeForSum] += costDelete(costModel, currentNodeRef);
			preLToSumInsCost[nodeForSum] += costInsert(costModel, currentNodeRef);
			if(parentForSum > -1) {
				preLToSumDelCost[parentForSum] += preLToSumDelCost[nodeForSum];
				preLToSumInsCost[parentForSum] += preLToSumInsCost[nodeForSum];
			}
		}

		currentLeaf = -1;
		for(int i = 0; i < getSize(); ++i) {
			preRToLn[i] = currentLeaf;
			if(isLeaf(preRToPreL[i])) {
				currentLeaf = i;
			}
		}
	}
};

template <class NodeData>
class BoundaryPathIndexerCache {
public:
	template <class CostModel>
	BoundaryPathIndexer<NodeData>& forSubtree(
		CCTNode<NodeData>& subtreeRoot,
		std::size_t slot,
		const CostModel& costModel
	) {
		if(slot >= 2) {
			throw std::out_of_range("BoundaryPathIndexerCache slot out of range");
		}
		CCTNode<NodeData>* treeRoot = getOwningTreeRoot(subtreeRoot);
		auto& cachedIndexers = indexers[treeRoot];
		BoundaryPathIndexer<NodeData>& indexer = cachedIndexers[slot];
		if(indexer.treeRoot != treeRoot) {
			indexer.reset(*treeRoot, costModel);
		}
		indexer.setCurrentNode(subtreeRoot);
		return indexer;
	}

	void clear() {
		indexers.clear();
	}

private:
	// Separate left/right slots keep current subtree state independent even when both
	// operands come from the same owning tree.
	std::unordered_map<CCTNode<NodeData>*, std::array<BoundaryPathIndexer<NodeData>, 2>> indexers{};
};

} // namespace aptedDetail

#endif // TRACELIB_APTED_BOUNDARY_PATH_INDEXER_HPP
