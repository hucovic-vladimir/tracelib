#ifndef TRACELIB_APTED_BOUNDARY_PATH_INDEXER_HPP
#define TRACELIB_APTED_BOUNDARY_PATH_INDEXER_HPP

#include <array>
#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <tracelib/apted/common.hpp>

namespace apted_detail {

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
	std::vector<CCTNode<NodeData>*> preL_to_node{};
	std::unordered_map<CCTNode<NodeData>*, int> preLByNode{};
	std::vector<int> sizes{};
	std::vector<int> parents{};
	std::vector<std::vector<int>> children{};
	std::vector<int> preL_to_lld{};
	std::vector<int> preL_to_rld{};
	std::vector<int> preL_to_preR{};
	std::vector<int> preR_to_preL{};
	std::vector<int> preL_to_postL{};
	std::vector<int> postL_to_preL{};
	std::vector<int> postL_to_lld{};
	std::vector<int> preL_to_postR{};
	std::vector<int> postR_to_preL{};
	std::vector<int> postR_to_rld{};
	std::vector<int> preL_to_ln{};
	std::vector<int> preR_to_ln{};
	// APTED strategy precomputation (NodeIndexer-style):
	// - preL_to_kr_sum: subproblem count proxy for left-path decomposition (spf_L)
	// - preL_to_rev_kr_sum: subproblem count proxy for right-path decomposition (spf_R)
	// - preL_to_desc_sum: subproblem count proxy for inner-path decomposition (spf_A)
	//
	// These are structural metrics only. They do not change distance values by themselves;
	// later strategy patches will consume them when porting full all-path strategy selection.
	std::vector<unsigned long> preL_to_kr_sum{};
	std::vector<unsigned long> preL_to_rev_kr_sum{};
	std::vector<unsigned long> preL_to_desc_sum{};
	// Node type flags used by APTED strategy DP:
	// - nodeType_L[x] is true when x is the leftmost child of its parent
	// - nodeType_R[x] is true when x is the rightmost child of its parent
	std::vector<bool> nodeType_L{};
	std::vector<bool> nodeType_R{};
	// Tree-level shape counters from APTED (Information Systems 2016, Section 5.3).
	// They are used to choose postorder-left vs postorder-right strategy traversal.
	int lchl = 0;
	int rchl = 0;
	std::vector<unsigned long> preL_to_sumDelCost{};
	std::vector<unsigned long> preL_to_sumInsCost{};

	BoundaryPathIndexer() = default;

	template <class CostModel>
	explicit BoundaryPathIndexer(CCTNode<NodeData>& subtreeRoot, const CostModel& costModel) {
		reset(subtreeRoot, costModel);
	}

	template <class CostModel>
	void reset(CCTNode<NodeData>& subtreeRoot, const CostModel& costModel) {
		treeRoot = getOwningTreeRoot(subtreeRoot);
		preL_to_node.clear();
		preLByNode.clear();
		sizes.clear();
		parents.clear();
		children.clear();
		preL_to_lld.clear();
		preL_to_rld.clear();
		preL_to_preR.clear();
		preR_to_preL.clear();
		preL_to_postL.clear();
		postL_to_preL.clear();
		postL_to_lld.clear();
		preL_to_postR.clear();
		postR_to_preL.clear();
		postR_to_rld.clear();
		preL_to_ln.clear();
		preR_to_ln.clear();
		preL_to_kr_sum.clear();
		preL_to_rev_kr_sum.clear();
		preL_to_desc_sum.clear();
		nodeType_L.clear();
		nodeType_R.clear();
		lchl = 0;
		rchl = 0;
		preL_to_sumDelCost.clear();
		preL_to_sumInsCost.clear();

		assignPreL(*treeRoot, -1);

		preL_to_preR.assign(preL_to_node.size(), -1);
		preR_to_preL.assign(preL_to_node.size(), -1);
		preL_to_postL.assign(preL_to_node.size(), -1);
		postL_to_preL.assign(preL_to_node.size(), -1);
		postL_to_lld.assign(preL_to_node.size(), -1);
		preL_to_postR.assign(preL_to_node.size(), -1);
		postR_to_preL.assign(preL_to_node.size(), -1);
		postR_to_rld.assign(preL_to_node.size(), -1);
		preL_to_ln.assign(preL_to_node.size(), -1);
		preR_to_ln.assign(preL_to_node.size(), -1);
		preL_to_sumDelCost.assign(preL_to_node.size(), 0);
		preL_to_sumInsCost.assign(preL_to_node.size(), 0);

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
		return static_cast<int>(preL_to_node.size());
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
		int preL = static_cast<int>(preL_to_node.size());
		preL_to_node.push_back(&node);
		preLByNode[&node] = preL;
		sizes.push_back(1);
		parents.push_back(parentPreL);
		children.emplace_back();
		preL_to_lld.push_back(preL);
		preL_to_rld.push_back(preL);
		preL_to_kr_sum.push_back(0);
		preL_to_rev_kr_sum.push_back(0);
		preL_to_desc_sum.push_back(0);
		nodeType_L.push_back(false);
		nodeType_R.push_back(false);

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
				nodeType_L[childPreL] = true;
			}
			else {
				krSizesSum += childMetrics.krSizesSum + static_cast<unsigned long>(childMetrics.subtreeSize);
			}

			if(childIndex + 1 == node.children.size()) {
				revKrSizesSum += childMetrics.revKrSizesSum;
				nodeType_R[childPreL] = true;
			}
			else {
				revKrSizesSum += childMetrics.revKrSizesSum + static_cast<unsigned long>(childMetrics.subtreeSize);
			}
		}
		sizes[preL] = subtreeSize;

		if(!children[preL].empty()) {
			preL_to_lld[preL] = preL_to_lld[children[preL].front()];
			preL_to_rld[preL] = preL_to_rld[children[preL].back()];
		}

		const unsigned long subtreeSizeAsUlong = static_cast<unsigned long>(subtreeSize);
		const unsigned long currentDescSizes = descSizes + subtreeSizeAsUlong;
		preL_to_desc_sum[preL] = ((subtreeSizeAsUlong * (subtreeSizeAsUlong + 3UL)) / 2UL) - currentDescSizes;
		preL_to_kr_sum[preL] = krSizesSum + subtreeSizeAsUlong;
		preL_to_rev_kr_sum[preL] = revKrSizesSum + subtreeSizeAsUlong;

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
		preL_to_postL[preL] = nextPostL;
		postL_to_preL[nextPostL] = preL;
		postL_to_lld[nextPostL] = preL_to_postL[preL_to_lld[preL]];
		++nextPostL;
	}

	void assignPostR(CCTNode<NodeData>& node, int& nextPostR) {
		for(auto it = node.children.rbegin(); it != node.children.rend(); ++it) {
			assignPostR(**it, nextPostR);
		}

		int preL = preLByNode.at(&node);
		preL_to_postR[preL] = nextPostR;
		postR_to_preL[nextPostR] = preL;
		postR_to_rld[nextPostR] = preL_to_postR[preL_to_rld[preL]];
		++nextPostR;
	}

	void assignPreR(CCTNode<NodeData>& node, int& nextPreR) {
		int preL = preLByNode.at(&node);
		preL_to_preR[preL] = nextPreR;
		preR_to_preL[nextPreR] = preL;
		++nextPreR;

		for(auto it = node.children.rbegin(); it != node.children.rend(); ++it) {
			assignPreR(**it, nextPreR);
		}
	}

	template <class CostModel>
	void postTraversalIndexing(const CostModel& costModel) {
		int currentLeaf = -1;
		for(int i = 0; i < getSize(); ++i) {
			preL_to_ln[i] = currentLeaf;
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
					else if(preL_to_preR[parent] + 1 == preL_to_preR[i]) {
						++rchl;
					}
				}
			}

			int nodeForSum = getSize() - i - 1;
			int parentForSum = parents[nodeForSum];
			const CCTNode<NodeData>& currentNodeRef = *preL_to_node[nodeForSum];
			preL_to_sumDelCost[nodeForSum] += costDelete(costModel, currentNodeRef);
			preL_to_sumInsCost[nodeForSum] += costInsert(costModel, currentNodeRef);
			if(parentForSum > -1) {
				preL_to_sumDelCost[parentForSum] += preL_to_sumDelCost[nodeForSum];
				preL_to_sumInsCost[parentForSum] += preL_to_sumInsCost[nodeForSum];
			}
		}

		currentLeaf = -1;
		for(int i = 0; i < getSize(); ++i) {
			preR_to_ln[i] = currentLeaf;
			if(isLeaf(preR_to_preL[i])) {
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

} // namespace apted_detail

#endif // TRACELIB_APTED_BOUNDARY_PATH_INDEXER_HPP
