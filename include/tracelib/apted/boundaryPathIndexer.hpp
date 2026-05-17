#ifndef TRACELIB_APTED_BOUNDARY_PATH_INDEXER_HPP
#define TRACELIB_APTED_BOUNDARY_PATH_INDEXER_HPP

#include <cstddef>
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
		struct TreeIndexer {
			// Stores the global root of the tree that this node belongs to
			CCTNode<NodeData>* treeRoot = nullptr;
			// preL id of the current subtree root
			int currentNode = -1;
			// maps preL id to the node object
			std::vector<CCTNode<NodeData>*> preLToNode{};
			// maps node object to preL id
			std::unordered_map<CCTNode<NodeData>*, int> preLByNode{};
			// subtree sizes
			std::vector<int> sizes{};
			// maps preL ids of each node to the preL id of its parent 
			std::vector<int> parents{};
			// preL ids of children in original order
			std::vector<std::vector<int>> children{};

			// maps of ids from one traversal to another traversal
			std::vector<int> preLToPreR{};
			std::vector<int> preRToPreL{};
			std::vector<int> preLToPostL{};
			std::vector<int> postLToPreL{};
			std::vector<int> preLToPostR{};
			std::vector<int> postRToPreL{};

			// maps preL to the leftmost/rightmost leaf descendant
			std::vector<int> preLToLld{};
			std::vector<int> preLToRld{};

			// maps postR/postL to the rightmost/leftmost leaf descendant
			std::vector<int> postRToRld{};
			std::vector<int> postLToLld{};

			// previous leaf in preL order
			std::vector<int> preLToLn{};
			// previous leaf in preR order
			std::vector<int> preRToLn{};

			// Estimates used to compare the cost of left-path vs. right-path vs inner-path decomposition
			// during strategy computation

			// Sum of subtree sizes of all left-path keyroots in the subtree rooted at preL
			std::vector<unsigned long> preLToKrSum{};
			// Sum of subtree sizes of all right-path keyroots in the subtree rooted at preL
			std::vector<unsigned long> preLToRevKrSum{};

			// Subproblem count for inner-path decomposition
			// For subtree x, this is n * (n + 3) / 2 minus the sum of sizes[y];
			// over all descendants y of x, including x itself.
			std::vector<unsigned long> preLToDescSum{}; 

			// nodeTypeL[x] is true when x is the leftmost child of its parent
			std::vector<bool> nodeTypeL{};
			// nodeTypeR[x] is true when x is the rightmost child of its parent
			std::vector<bool> nodeTypeR{};
			// nodeTypeH[x] is true when x is the heavy child of its parent (largest subtree)
			std::vector<bool> nodeTypeH{};
			// For each node, the leaf reached by following the heavy path downward
			std::vector<int> heavyPathLeaf{};
			// Used to choose postorder-left vs postorder-right strategy traversal.
			int leafLeftmostChildCount = 0;
			int leafRightmostChildCount = 0;

			// preL map to the cost of inserting/deleting whole subtree.
			// is just cost(Insert|Delete) * sizes[x] for constant delete and insert cost, but that does not apply
			// if we want to support arbitrary cost models
			std::vector<unsigned long> preLToSumDelCost{};
			std::vector<unsigned long> preLToSumInsCost{};

			TreeIndexer() = default;

			template <class CostModel>
				explicit TreeIndexer(CCTNode<NodeData>& subtreeRoot, const CostModel& costModel) {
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
					nodeTypeH.clear();
					heavyPathLeaf.clear();
					leafLeftmostChildCount = 0;
					leafRightmostChildCount = 0;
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
			// Return value of assignPreL that allows children to propagate computed values to their parent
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
				// Store initial values for the root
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
				nodeTypeH.push_back(false);
				heavyPathLeaf.push_back(preL);

				int subtreeSize = 1;
				unsigned long descSizes = 0;
				unsigned long krSizesSum = 0;
				unsigned long revKrSizesSum = 0;
				// Recursively call indexing for children
				for(std::size_t childIndex = 0; childIndex < node.children.size(); ++childIndex) {
					auto* child = node.children[childIndex];
					// Get the child metrics as the return value and propagate to parent 
					IndexMetrics childMetrics = assignPreL(*child, preL);
					int childPreL = childMetrics.preL;
					children[preL].push_back(childPreL);
					subtreeSize += childMetrics.subtreeSize;
					descSizes += childMetrics.descendantSizeSum;

					// Only count leftmost child's keyroot sum contribution for left-path decomposition
					if(childIndex == 0) {
						krSizesSum += childMetrics.krSizesSum;
						nodeTypeL[childPreL] = true;
					}
					// Also add subtree size only if the child is a side-branch keyroot
					else {
						krSizesSum += childMetrics.krSizesSum + static_cast<unsigned long>(childMetrics.subtreeSize);
					}

					// Same idea for reverse keyroot sum, rightmost child and right-path decomposition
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
					int heaviestChildPreL = children[preL][0];
					for(std::size_t ci = 1; ci < children[preL].size(); ++ci) {
						if(sizes[children[preL][ci]] > sizes[heaviestChildPreL]) {
							heaviestChildPreL = children[preL][ci];
						}
					}
					nodeTypeH[heaviestChildPreL] = true;
					heavyPathLeaf[preL] = heavyPathLeaf[heaviestChildPreL];
				}

				const unsigned long subtreeSizeAsUlong = static_cast<unsigned long>(subtreeSize);
				const unsigned long currentDescSizes = descSizes + subtreeSizeAsUlong;
				// RTED: Lemma 1 - Number of the subforests in the full path decomposition formula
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
				// For post-order, go depth-first
				for(auto* child : node.children) {
					assignPostL(*child, nextPostL);
				}

				int preL = preLByNode.at(&node);
				preLToPostL[preL] = nextPostL;
				postLToPreL[nextPostL] = preL;
				// translating the already-known leftmost-leaf descendant relation from preL coordinates into postL
				// coordinates, because left single-path function operates in postorder-left ranges
				postLToLld[nextPostL] = preLToPostL[preLToLld[preL]];
				++nextPostL;
			}

			void assignPostR(CCTNode<NodeData>& node, int& nextPostR) {
				// Mirrored assignPostL for right-to-left postorder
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
					// store the previous leaf seen in left-to-right preorder
					for(int i = 0; i < getSize(); ++i) {
						preLToLn[i] = currentLeaf;
						const bool leaf = isLeaf(i);
						if(leaf) {
							currentLeaf = i;
							int parent = parents[i];
							if(parent > -1) {
								// parent + 1 in left-preorder is the leftmost child of parent
								// if it is also a leaf, record it as a leftmost child leaf
								if(parent + 1 == i) {
									++leafLeftmostChildCount;
								}
								// similar for rightmost child
								else if(preLToPreR[parent] + 1 == preLToPreR[i]) {
									++leafRightmostChildCount;
								}
							}
						}

						// Accumulate whole subtree insert/delete costs
						int nodeForSum = getSize() - i - 1;
						int parentForSum = parents[nodeForSum];
						const CCTNode<NodeData>& currentNode = *preLToNode[nodeForSum];
						preLToSumDelCost[nodeForSum] += costDelete(costModel, currentNode);
						preLToSumInsCost[nodeForSum] += costInsert(costModel, currentNode);
						if(parentForSum > -1) {
							preLToSumDelCost[parentForSum] += preLToSumDelCost[nodeForSum];
							preLToSumInsCost[parentForSum] += preLToSumInsCost[nodeForSum];
						}
					}

					// store the previous seen leaf in right-to-left preorder
					currentLeaf = -1;
					for(int i = 0; i < getSize(); ++i) {
						preRToLn[i] = currentLeaf;
						if(isLeaf(preRToPreL[i])) {
							currentLeaf = i;
						}
					}
				}
		};

	// Caches one BoundaryPathIndexer per owning tree root
	template <class NodeData>
		class TreeIndexerCache {
			public:
				template <class CostModel>
					// Get the correct indexer for a subtree
					// Provides the precomputed indexer values cheaply to single-path functions
					TreeIndexer<NodeData>& forSubtree(
							CCTNode<NodeData>& subtreeRoot,
							const CostModel& costModel
							) {
						CCTNode<NodeData>* treeRoot = getOwningTreeRoot(subtreeRoot);
						TreeIndexer<NodeData>& indexer = indexers[treeRoot];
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
				std::unordered_map<CCTNode<NodeData>*, TreeIndexer<NodeData>> indexers{};
		};

} // namespace aptedDetail

#endif // TRACELIB_APTED_BOUNDARY_PATH_INDEXER_HPP
