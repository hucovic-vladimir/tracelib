// Tree indexing and boundary path computation for APTED tree edit distance
// Author: Vladimir Hucovic
// FIT VUT 2026

#ifndef TRACELIB_TREEDIST_TREE_INDEXER_HPP
#define TRACELIB_TREEDIST_TREE_INDEXER_HPP

#include <cstddef>
#include <unordered_map>
#include <vector>

#include <tracelib/treedist/common.hpp>
#include <tracelib/treedist/treeIndexData.hpp>

namespace tedDetail {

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
			TreeIndexData data{};

			CCTNode<NodeData>* treeRoot = nullptr;
			int currentNode = -1;
			std::vector<CCTNode<NodeData>*> preLToNode{};
			std::unordered_map<CCTNode<NodeData>*, int> preLByNode{};

			std::vector<int> preLToLld{};
			std::vector<int> preLToRld{};
			std::vector<int> postRToRld{};
			std::vector<int> postLToLld{};
			std::vector<int> preLToLn{};
			std::vector<int> preRToLn{};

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
					data.sizes.clear();
					data.parents.clear();
					data.children.clear();
					preLToLld.clear();
					preLToRld.clear();
					data.preLToPreR.clear();
					data.preRToPreL.clear();
					data.preLToPostL.clear();
					data.postLToPreL.clear();
					postLToLld.clear();
					data.preLToPostR.clear();
					data.postRToPreL.clear();
					postRToRld.clear();
					preLToLn.clear();
					preRToLn.clear();
					data.keyrootSums.clear();
					data.reverseKeyrootSums.clear();
					data.descendantSums.clear();
					data.nodeTypeL.clear();
					data.nodeTypeR.clear();
					data.nodeTypeH.clear();
					data.heavyPathLeaf.clear();
					data.leafLeftmostChildCount = 0;
					data.leafRightmostChildCount = 0;
					preLToSumDelCost.clear();
					preLToSumInsCost.clear();

					assignPreL(*treeRoot, -1);

					data.preLToPreR.assign(preLToNode.size(), -1);
					data.preRToPreL.assign(preLToNode.size(), -1);
					data.preLToPostL.assign(preLToNode.size(), -1);
					data.postLToPreL.assign(preLToNode.size(), -1);
					postLToLld.assign(preLToNode.size(), -1);
					data.preLToPostR.assign(preLToNode.size(), -1);
					data.postRToPreL.assign(preLToNode.size(), -1);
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
				return data.isLeaf(preL);
			}

			int getSize() const {
				return static_cast<int>(preLToNode.size());
			}

			private:
			struct IndexMetrics {
				int preL = -1;
				int subtreeSize = 0;
				unsigned long descendantSizeSum = 0;
				unsigned long krSizesSum = 0;
				unsigned long revKrSizesSum = 0;
			};

			IndexMetrics assignPreL(CCTNode<NodeData>& node, int parentPreL) {
				int preL = static_cast<int>(preLToNode.size());
				preLToNode.push_back(&node);
				preLByNode[&node] = preL;
				data.sizes.push_back(1);
				data.parents.push_back(parentPreL);
				data.children.emplace_back();
				preLToLld.push_back(preL);
				preLToRld.push_back(preL);
				data.keyrootSums.push_back(0);
				data.reverseKeyrootSums.push_back(0);
				data.descendantSums.push_back(0);
				data.nodeTypeL.push_back(false);
				data.nodeTypeR.push_back(false);
				data.nodeTypeH.push_back(false);
				data.heavyPathLeaf.push_back(preL);

				int subtreeSize = 1;
				unsigned long descSizes = 0;
				unsigned long krSizesSum = 0;
				unsigned long revKrSizesSum = 0;
				for(std::size_t childIndex = 0; childIndex < node.children.size(); ++childIndex) {
					auto* child = node.children[childIndex];
					IndexMetrics childMetrics = assignPreL(*child, preL);
					int childPreL = childMetrics.preL;
					data.children[preL].push_back(childPreL);
					subtreeSize += childMetrics.subtreeSize;
					descSizes += childMetrics.descendantSizeSum;

					if(childIndex == 0) {
						krSizesSum += childMetrics.krSizesSum;
						data.nodeTypeL[childPreL] = true;
					}
					else {
						krSizesSum += childMetrics.krSizesSum + static_cast<unsigned long>(childMetrics.subtreeSize);
					}

					if(childIndex + 1 == node.children.size()) {
						revKrSizesSum += childMetrics.revKrSizesSum;
						data.nodeTypeR[childPreL] = true;
					}
					else {
						revKrSizesSum += childMetrics.revKrSizesSum + static_cast<unsigned long>(childMetrics.subtreeSize);
					}
				}
				data.sizes[preL] = subtreeSize;

				if(!data.children[preL].empty()) {
					preLToLld[preL] = preLToLld[data.children[preL].front()];
					preLToRld[preL] = preLToRld[data.children[preL].back()];
					int heaviestChildPreL = data.children[preL][0];
					for(std::size_t ci = 1; ci < data.children[preL].size(); ++ci) {
						if(data.sizes[data.children[preL][ci]] > data.sizes[heaviestChildPreL]) {
							heaviestChildPreL = data.children[preL][ci];
						}
					}
					data.nodeTypeH[heaviestChildPreL] = true;
					data.heavyPathLeaf[preL] = data.heavyPathLeaf[heaviestChildPreL];
				}

				const unsigned long subtreeSizeAsUlong = static_cast<unsigned long>(subtreeSize);
				const unsigned long currentDescSizes = descSizes + subtreeSizeAsUlong;
				data.descendantSums[preL] = ((subtreeSizeAsUlong * (subtreeSizeAsUlong + 3UL)) / 2UL) - currentDescSizes;
				data.keyrootSums[preL] = krSizesSum + subtreeSizeAsUlong;
				data.reverseKeyrootSums[preL] = revKrSizesSum + subtreeSizeAsUlong;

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
				data.preLToPostL[preL] = nextPostL;
				data.postLToPreL[nextPostL] = preL;
				postLToLld[nextPostL] = data.preLToPostL[preLToLld[preL]];
				++nextPostL;
			}

			void assignPostR(CCTNode<NodeData>& node, int& nextPostR) {
				for(auto it = node.children.rbegin(); it != node.children.rend(); ++it) {
					assignPostR(**it, nextPostR);
				}

				int preL = preLByNode.at(&node);
				data.preLToPostR[preL] = nextPostR;
				data.postRToPreL[nextPostR] = preL;
				postRToRld[nextPostR] = data.preLToPostR[preLToRld[preL]];
				++nextPostR;
			}

			void assignPreR(CCTNode<NodeData>& node, int& nextPreR) {
				int preL = preLByNode.at(&node);
				data.preLToPreR[preL] = nextPreR;
				data.preRToPreL[nextPreR] = preL;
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
							int parent = data.parents[i];
							if(parent > -1) {
								if(parent + 1 == i) {
									++data.leafLeftmostChildCount;
								}
								else if(data.preLToPreR[parent] + 1 == data.preLToPreR[i]) {
									++data.leafRightmostChildCount;
								}
							}
						}

						int nodeForSum = getSize() - i - 1;
						int parentForSum = data.parents[nodeForSum];
						const CCTNode<NodeData>& currentNode = *preLToNode[nodeForSum];
						preLToSumDelCost[nodeForSum] += costDelete(costModel, currentNode);
						preLToSumInsCost[nodeForSum] += costInsert(costModel, currentNode);
						if(parentForSum > -1) {
							preLToSumDelCost[parentForSum] += preLToSumDelCost[nodeForSum];
							preLToSumInsCost[parentForSum] += preLToSumInsCost[nodeForSum];
						}
					}

					currentLeaf = -1;
					for(int i = 0; i < getSize(); ++i) {
						preRToLn[i] = currentLeaf;
						if(isLeaf(data.preRToPreL[i])) {
							currentLeaf = i;
						}
					}
				}
		};

	template <class NodeData>
		class TreeIndexerCache {
			public:
				template <class CostModel>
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

} // namespace tedDetail

#endif // TRACELIB_TREEDIST_TREE_INDEXER_HPP
