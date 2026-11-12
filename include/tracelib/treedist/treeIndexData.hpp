// Pre-computed tree traversal index data for tree edit distance algorithms
// Author: Vladimir Hucovic
// FIT VUT 2026

#ifndef TRACELIB_TREEDIST_TREE_INDEX_DATA_HPP
#define TRACELIB_TREEDIST_TREE_INDEX_DATA_HPP

#include <vector>

namespace tedDetail {

struct TreeIndexData {
	std::vector<int> sizes{};
	std::vector<int> parents{};
	std::vector<std::vector<int>> children{};

	std::vector<int> preLToPreR{};
	std::vector<int> preRToPreL{};
	std::vector<int> preLToPostL{};
	std::vector<int> postLToPreL{};
	std::vector<int> preLToPostR{};
	std::vector<int> postRToPreL{};

	std::vector<bool> nodeTypeL{};
	std::vector<bool> nodeTypeR{};
	std::vector<bool> nodeTypeH{};
	std::vector<int> heavyPathLeaf{};

	std::vector<unsigned long> keyrootSums{};
	std::vector<unsigned long> reverseKeyrootSums{};
	std::vector<unsigned long> descendantSums{};

	int leafLeftmostChildCount = 0;
	int leafRightmostChildCount = 0;

	int getSize() const { return static_cast<int>(sizes.size()); }
	bool isLeaf(int preL) const { return children[preL].empty(); }
};

} // namespace tedDetail

#endif // TRACELIB_TREEDIST_TREE_INDEX_DATA_HPP
