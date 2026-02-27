#include "callingContextTree.hpp"
#include <set>

template<class NodeData>
using EditOperation = Operation<CCTNode<NodeData>>;

template<class NodeData>
class TreeEditDistance {
	unsigned distance;
	std::vector<EditOperation<NodeData>> editOperations;
};

enum class Side { 
	IN_F,
	IN_G
};

enum class PathType {
	LEFT,
	RIGHT,
	INNER
};

struct Choice {
	Side side;
	PathType type;
	unsigned long cost;
};

struct StrategyArrays {
	// Arrays of size |F|
	std::vector<std::vector<int>> LF;
	std::vector<std::vector<int>> RF;
	std::vector<std::vector<int>> IF;

	// Array (of arrays) of size |F|x|G|
	std::vector<std::vector<Choice>> STR;

	// Arrays of size |G|
	std::vector<int> LG;
	std::vector<int> RG;
	std::vector<int> IG;
	std::vector<int> leafRow;

	StrategyArrays(int fSize, int gSize) {
		LF = std::vector<std::vector<int>>(fSize);
		RF = std::vector<std::vector<int>>(fSize);
		IF = std::vector<std::vector<int>>(fSize);
		
		STR = std::vector<std::vector<Choice>>(fSize, std::vector<Choice>(gSize));

		LG = std::vector<int>(gSize);
		RG = std::vector<int>(gSize);
		IG = std::vector<int>(gSize);
		leafRow = std::vector<int>(gSize);
	}
};

template <class NodeData>
long computeFullDecompositionSize(CCTree<NodeData>& F) {
	// RTED, Lemma 1: the number of subproblems in the full decomposition is
	// A(F) = [ |F| x (|F| + 3) ] / 2 - sum(|F_v| for v in F)
	unsigned n = F.getNumberOfNodes();
	unsigned long sumSubtreeSizes = 0;
	std::vector<unsigned> subtreeSizes(n, 0);
	for(auto it = F.postOrderBegin(); it != F.postOrderEnd(); ++it) {
		CCTNode<NodeData>* node = *it;
		unsigned long size = 1; 
		for(auto* child : node->children) {
			size += subtreeSizes[child->postOrderId];
		}
		subtreeSizes[node->postOrderId] = size;
		sumSubtreeSizes += size;
	}
	return (n * (n + 3)) / 2 - sumSubtreeSizes;
}

template <class NodeData>
int getSubtreeSize(CCTNode<NodeData>& root) {
	if(root.isLeaf()) {
		return 1;
	} else {
		int size = 1;
		for(auto* child : root.children) {
			size += getSubtreeSize(*child);
		}
		return size;
	}
}

template <class NodeData>
std::vector<CCTNode<NodeData>*> getLeftPathNodes(CCTNode<NodeData>& tree) {
	std::vector<CCTNode<NodeData>*> path{};
	CCTNode<NodeData>* current = &tree;
	while(current != nullptr) {
		path.push_back(current);
		if(current->isLeaf()) {
			break;
		}
		current = current->children.front();
	}
	return path;
}

template <class NodeData>
std::vector<CCTNode<NodeData>*> getRightPathNodes(CCTNode<NodeData>& tree) {
	std::vector<CCTNode<NodeData>*> path{};
	CCTNode<NodeData>* current = &tree;
	while(current != nullptr) {
		path.push_back(current);
		if(current->isLeaf()) {
			break;
		}
		current = current->children.back();
	}
	return path;
}

template <class NodeData>
std::vector<CCTNode<NodeData>*> getHeavyPathNodes(CCTNode<NodeData>& tree) {
	std::vector<CCTNode<NodeData>*> path{};
	CCTNode<NodeData>* current = &tree;
	while(current != nullptr) {
		path.push_back(current);
		if(current->isLeaf()) {
			break;
		}
		CCTNode<NodeData>* heavyChild = current->children.front();
		for(auto* child : current->children) {
			if(getSubtreeSize(*child) > getSubtreeSize(*heavyChild)) {
				heavyChild = child;
			}
		}
		current = heavyChild;
	}
	return path;
}

// Relevant subtrees with respect to path L or R: RTED, Lemma 3
template <class NodeData>
std::vector<CCTNode<NodeData>*> getRelevantSubtrees(PathType pathType, CCTNode<NodeData>& tree) {
	std::vector<CCTNode<NodeData>*> relevantSubtrees{};
	std::vector<CCTNode<NodeData>*> path{};
	std::map<CCTNode<NodeData>*, bool> isOnPath{};

	if(pathType == PathType::LEFT)  {
		path = getLeftPathNodes(tree);
	}
	else if(pathType == PathType::RIGHT) {
		path = getRightPathNodes(tree);
	}
	else {
		path = getHeavyPathNodes(tree);
	}

	for(auto* node : path) {
		isOnPath[node] = true;
	}

	for(auto* node : path) {
		for(auto* child : node->children) {
			if(!isOnPath[child]) {
				relevantSubtrees.push_back(child);
			}
		}
	}
	return relevantSubtrees;
}

template <class NodeData>
std::vector<CCTNode<NodeData>*> getRelevantSubtreesOfFullPartitioning(PathType pathType, CCTNode<NodeData>& tree) {
	std::vector<CCTNode<NodeData>*> relevantSubtrees{&tree};
	for(auto* subtree : getRelevantSubtrees(pathType, tree)) {
		relevantSubtrees.push_back(subtree);
		std::vector<CCTNode<NodeData>*> subSubtrees = getRelevantSubtreesOfFullPartitioning(pathType, *subtree);
		relevantSubtrees.insert(relevantSubtrees.end(), subSubtrees.begin(), subSubtrees.end());
		// eliminate duplicates
		std::set<CCTNode<NodeData>*> uniqueSubtrees(relevantSubtrees.begin(), relevantSubtrees.end());
		relevantSubtrees.assign(uniqueSubtrees.begin(), uniqueSubtrees.end());
	}
	return relevantSubtrees;
}

template <class NodeData>
unsigned getNumberOfRelevantSubforests(PathType pathType, CCTNode<NodeData>& tree) {
	std::vector<CCTNode<NodeData>*> relevantSubtrees = getRelevantSubtreesOfFullPartitioning(pathType, tree);

	unsigned count = 0;
	for(auto* subtree : relevantSubtrees) {
		count += getSubtreeSize(*subtree);
	}

	return count;
}

template <class NodeData>
std::vector<Choice> getChoicesAndCostCosts(CCTNode<NodeData>& rootF, CCTNode<NodeData>& rootG, StrategyArrays& strategy) {
	std::vector<Choice> choices{};

	// Side: F, Heavy path
	{
		unsigned subtreeSize = getSubtreeSize(rootF);
		unsigned fullDecompositionSize = computeFullDecompositionSize(rootG); 
		unsigned long cost = subtreeSize * fullDecompositionSize + strategy.IF.at(rootF.postOrderId).at(rootG.postOrderId);
		Choice choice = {Side::IN_F, PathType::INNER, cost};
		choices.push_back(choice);
	}

	// Side: G, Heavy path
	
	// Side: F, Left path
	
	// Side: G, Left path

	// Side: F, Right path
	
	// Side: G, Right path

	return choices;
}

Choice getBestChoice(std::vector<Choice> choiced) {
	auto bestChoiceIt = std::min_element(choiced.begin(), choiced.end(), [](const Choice& a, const Choice& b) {
		return a.cost < b.cost;
	});
	return *bestChoiceIt;
}

template <class NodeData>
StrategyArrays getOptimalStrategy(CCTree<NodeData> &F, CCTree<NodeData> &G) {
	StrategyArrays strategy(F.getNumberOfNodes(), G.getNumberOfNodes());
	F.assignPostOrderIds();
	G.assignPostOrderIds();

	for(auto itF = F.postOrderBegin(); itF != F.postOrderEnd(); ++itF) {
		CCTNode<NodeData>* nodeF = *itF;
		unsigned id = nodeF->postOrderId;
		if(nodeF->isLeaf()) {
			strategy.LF.at(id) = strategy.leafRow;
			strategy.RF.at(id) = strategy.leafRow;
			strategy.IF.at(id) = strategy.leafRow;
		}
		for(auto itG = G.postOrderBegin(); itG != G.postOrderEnd(); ++itG) {
			CCTNode<NodeData>* nodeG = *itG;
			unsigned idG = nodeG->postOrderId;
			if(nodeG->isLeaf()) {
				strategy.LG.at(idG) = 0;
				strategy.RG.at(idG) = 0;
				strategy.IG.at(idG) = 0;
			}
		}
	}
	
	return strategy;
}
