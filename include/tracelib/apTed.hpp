#include "callingContextTree.hpp"
#include <array>
#include <set>
#include <unordered_map>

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
		LF = std::vector<std::vector<int>>(fSize, std::vector<int>(gSize));
		RF = std::vector<std::vector<int>>(fSize, std::vector<int>(gSize));
		IF = std::vector<std::vector<int>>(fSize, std::vector<int>(gSize));
		
		STR = std::vector<std::vector<Choice>>(fSize, std::vector<Choice>(gSize));

		LG = std::vector<int>(gSize);
		RG = std::vector<int>(gSize);
		IG = std::vector<int>(gSize);
		leafRow = std::vector<int>(gSize);
	}

	std::string toString() {
		std::stringstream sstream;
		sstream << "LF:\n";
		for(const auto& row : LF) {
			for(int val : row) {
				sstream << val << " ";
			}
			sstream << "\n";
		}
		sstream << "RF:\n";
		for(const auto& row : RF) {
			for(int val : row) {
				sstream << val << " ";
			}
			sstream << "\n";
		}
		sstream << "IF:\n";
		for(const auto& row : IF) {
			for(int val : row) {
				sstream << val << " ";
			}
			sstream << "\n";
		}

		sstream << "LG:\n";
		for(int val : LG) {
			sstream << val << " ";
		}
		sstream << "\nRG:\n";
		for(int val : RG) {
			sstream << val << " ";
		}
		sstream << "\nIG:\n";
		for(int val : IG) {
			sstream << val << " ";
		}

		sstream << "STR:\n";
		for(const auto& row : STR) {
			for(const Choice& choice : row) {
				sstream << "(" << (choice.side == Side::IN_F ? "F" : "G") << ", " << (choice.type == PathType::INNER ? "Inner" : (choice.type == PathType::LEFT ? "Left" : "Right")) << ", " << choice.cost << ") ";
			}
			sstream << "\n";
		}

		return sstream.str();
	}
};

inline std::size_t pathTypeToIndex(PathType pathType) {
	return static_cast<std::size_t>(pathType);
}

template <class NodeData>
struct AptedNodeCache {
	unsigned long subtreeSize = 0;
	unsigned long totalDecompositionSize = 0;
	unsigned long sumSubtreeSizes = 0;
	std::array<unsigned long, 3> numberOfRelevantSubforestsByPathType = {0, 0, 0};
	bool hasSubtreeSize = false;
	bool hasTotalDecompositionSize = false;
	std::array<bool, 3> hasNumberOfRelevantSubforestsByPathType = {false, false, false};
};

template <class NodeData>
class AptedCacheContext {
public:
	std::unordered_map<CCTNode<NodeData>*, AptedNodeCache<NodeData>> nodeCaches;

	AptedCacheContext() = default;

	AptedNodeCache<NodeData>& node(CCTNode<NodeData>& n) {
		return nodeCaches[&n];
	}

	void invalidateUpwards(CCTNode<NodeData>& n) {
		for(CCTNode<NodeData>* node = &n; node != nullptr; node = node->parent) {
			nodeCaches.erase(node);
		}
	}

	void clear() {
		nodeCaches.clear();
	}
};

template <class NodeData>
void computeAptedNodeMetrics(CCTNode<NodeData>& root, AptedCacheContext<NodeData>& context) {
	AptedNodeCache<NodeData>& rootCache = context.node(root);
	if(rootCache.hasSubtreeSize && rootCache.hasTotalDecompositionSize) {
		return;
	}

	unsigned long size = 1;
	unsigned long sumSubtreeSizes = 0;
	for(auto* child : root.children) {
		computeAptedNodeMetrics(*child, context);
		AptedNodeCache<NodeData>& childCache = context.node(*child);
		size += childCache.subtreeSize;
		sumSubtreeSizes += childCache.sumSubtreeSizes;
	}
	sumSubtreeSizes += size;

	rootCache.subtreeSize = size;
	rootCache.sumSubtreeSizes = sumSubtreeSizes;
	rootCache.totalDecompositionSize = (size * (size + 3)) / 2 - sumSubtreeSizes;
	rootCache.hasSubtreeSize = true;
	rootCache.hasTotalDecompositionSize = true;

	unsigned long leftPathRelevantSubforests = getNumberOfRelevantSubforests(PathType::LEFT, root, context);
	unsigned long rightPathRelevantSubforests = getNumberOfRelevantSubforests(PathType::RIGHT, root, context);
	unsigned long heavyPathRelevantSubforests = getNumberOfRelevantSubforests(PathType::INNER, root, context);

	rootCache.numberOfRelevantSubforestsByPathType[pathTypeToIndex(PathType::LEFT)] = leftPathRelevantSubforests;
	rootCache.numberOfRelevantSubforestsByPathType[pathTypeToIndex(PathType::RIGHT)] = rightPathRelevantSubforests;
	rootCache.numberOfRelevantSubforestsByPathType[pathTypeToIndex(PathType::INNER)] = heavyPathRelevantSubforests;

	rootCache.hasNumberOfRelevantSubforestsByPathType = {true, true, true};

}

template <class NodeData>
void computeAptedNodeMetrics(CCTNode<NodeData>& root) {
	AptedCacheContext<NodeData> context;
	computeAptedNodeMetrics(root, context);
}

template <class NodeData>
long computeFullDecompositionSize(CCTree<NodeData>& F, AptedCacheContext<NodeData>& context) {
	CCTNode<NodeData>* root = F.getActualNode();
	computeAptedNodeMetrics(*root, context);
	return context.node(*root).totalDecompositionSize;
}

template <class NodeData>
long computeFullDecompositionSize(CCTNode<NodeData>& root, AptedCacheContext<NodeData>& context) {
	computeAptedNodeMetrics(root, context);
	return context.node(root).totalDecompositionSize;
}

template <class NodeData>
long computeFullDecompositionSize(CCTree<NodeData>& F) {
	AptedCacheContext<NodeData> context;
	return computeFullDecompositionSize(F, context);
}

template <class NodeData>
int getSubtreeSize(CCTNode<NodeData>& root, AptedCacheContext<NodeData>& context) {
	computeAptedNodeMetrics(root, context);
	return static_cast<int>(context.node(root).subtreeSize);
}

template <class NodeData>
int getSubtreeSize(CCTNode<NodeData>& root) {
	AptedCacheContext<NodeData> context;
	return getSubtreeSize(root, context);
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
std::vector<CCTNode<NodeData>*> getHeavyPathNodes(CCTNode<NodeData>& tree, AptedCacheContext<NodeData>& context) {
	std::vector<CCTNode<NodeData>*> path{};
	CCTNode<NodeData>* current = &tree;
	while(current != nullptr) {
		path.push_back(current);
		if(current->isLeaf()) {
			break;
		}
		CCTNode<NodeData>* heavyChild = current->children.front();
		for(auto* child : current->children) {
			if(getSubtreeSize(*child, context) > getSubtreeSize(*heavyChild, context)) {
				heavyChild = child;
			}
		}
		current = heavyChild;
	}
	return path;
}

// Relevant subtrees with respect to path L or R: RTED, Lemma 3
template <class NodeData>
std::vector<CCTNode<NodeData>*> getRelevantSubtrees(PathType pathType, CCTNode<NodeData>& tree, AptedCacheContext<NodeData>& context) {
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
		path = getHeavyPathNodes(tree, context);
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
std::vector<CCTNode<NodeData>*> getRelevantSubtreesOfFullPartitioning(PathType pathType, CCTNode<NodeData>& tree, AptedCacheContext<NodeData>& context) {
	std::vector<CCTNode<NodeData>*> relevantSubtrees{&tree};
	auto subtrees = getRelevantSubtrees(pathType, tree, context);
	for(auto* subtree : subtrees) {
		relevantSubtrees.push_back(subtree);
		std::vector<CCTNode<NodeData>*> subSubtrees = getRelevantSubtreesOfFullPartitioning(pathType, *subtree, context);
		relevantSubtrees.insert(relevantSubtrees.end(), subSubtrees.begin(), subSubtrees.end());
		// eliminate duplicates
		std::set<CCTNode<NodeData>*> uniqueSubtrees(relevantSubtrees.begin(), relevantSubtrees.end());
		relevantSubtrees.assign(uniqueSubtrees.begin(), uniqueSubtrees.end());
	}
	return relevantSubtrees;
}

template <class NodeData>
unsigned getNumberOfRelevantSubforests(PathType pathType, CCTNode<NodeData>& tree, AptedCacheContext<NodeData>& context) {
	std::size_t pathTypeIndex = pathTypeToIndex(pathType);
	AptedNodeCache<NodeData>& treeCache = context.node(tree);
	if(treeCache.hasNumberOfRelevantSubforestsByPathType[pathTypeIndex]) {
		return treeCache.numberOfRelevantSubforestsByPathType[pathTypeIndex];
	}

	std::vector<CCTNode<NodeData>*> relevantSubtrees = getRelevantSubtreesOfFullPartitioning(pathType, tree, context);

	unsigned count = 0;
	for(auto* subtree : relevantSubtrees) {
		count += getSubtreeSize(*subtree, context);
	}

	treeCache.numberOfRelevantSubforestsByPathType[pathTypeIndex] = count;
	treeCache.hasNumberOfRelevantSubforestsByPathType[pathTypeIndex] = true;

	return count;
}

template <class NodeData>
unsigned getNumberOfRelevantSubforests(PathType pathType, CCTNode<NodeData>& tree) {
	AptedCacheContext<NodeData> context;
	return getNumberOfRelevantSubforests(pathType, tree, context);
}

template <class NodeData>
std::vector<Choice> getChoicesAndCosts(CCTNode<NodeData>& rootF, CCTNode<NodeData>& rootG, StrategyArrays& strategy, AptedCacheContext<NodeData>& context) {
	std::vector<Choice> choices{};

	AptedNodeCache cacheF = context.node(rootF);
	AptedNodeCache cacheG = context.node(rootG);

	// Side: F, Heavy path
	{
		unsigned subtreeSize = cacheF.subtreeSize;
		unsigned totalDecompositionSize = cacheG.totalDecompositionSize;
		unsigned long cost = subtreeSize * totalDecompositionSize + strategy.IF.at(rootF.postOrderId).at(rootG.postOrderId);
		Choice choice = {Side::IN_F, PathType::INNER, cost};
		choices.push_back(choice);
	}

	// Side: G, Heavy path
	{
		unsigned subtreeSize = cacheG.subtreeSize;
		unsigned totalDecompositionSize = cacheF.totalDecompositionSize;
		unsigned long cost = subtreeSize * totalDecompositionSize + strategy.IG.at(rootG.postOrderId);
		Choice choice = {Side::IN_G, PathType::INNER, cost};
		choices.push_back(choice);
	}
	
	// Side: F, Left path
	{
		unsigned subtreeSize = cacheF.subtreeSize;
		unsigned totalDecompositionSize = cacheG.numberOfRelevantSubforestsByPathType[pathTypeToIndex(PathType::LEFT)];
		unsigned long cost = subtreeSize * totalDecompositionSize + strategy.LF.at(rootF.postOrderId).at(rootG.postOrderId);
		Choice choice = {Side::IN_F, PathType::LEFT, cost};
		choices.push_back(choice);
	}
	
	// Side: G, Left path
	{
		unsigned subtreeSize = cacheG.subtreeSize;
		unsigned totalDecompositionSize = cacheF.numberOfRelevantSubforestsByPathType[pathTypeToIndex(PathType::LEFT)];
		unsigned long cost = subtreeSize * totalDecompositionSize + strategy.LG.at(rootG.postOrderId);
		Choice choice = {Side::IN_G, PathType::LEFT, cost};
		choices.push_back(choice);
	}

	// Side: F, Right path
	{
		unsigned subtreeSize = cacheF.subtreeSize;
		unsigned totalDecompositionSize = cacheG.numberOfRelevantSubforestsByPathType[pathTypeToIndex(PathType::RIGHT)];
		unsigned long cost = subtreeSize * totalDecompositionSize + strategy.RF.at(rootF.postOrderId).at(rootG.postOrderId);
		Choice choice = {Side::IN_F, PathType::RIGHT, cost};
		choices.push_back(choice);
	}
	
	// Side: G, Right path
	{
		unsigned subtreeSize = cacheG.subtreeSize;
		unsigned totalDecompositionSize = cacheF.numberOfRelevantSubforestsByPathType[pathTypeToIndex(PathType::RIGHT)];
		unsigned long cost = subtreeSize * totalDecompositionSize + strategy.RG.at(rootG.postOrderId);
		Choice choice = {Side::IN_G, PathType::RIGHT, cost};
		choices.push_back(choice);
	}

	return choices;
}

template <class NodeData>
std::vector<Choice> getChoicesAndCosts(CCTNode<NodeData>& rootF, CCTNode<NodeData>& rootG, StrategyArrays& strategy) {
	AptedCacheContext<NodeData> context;
	return getChoicesAndCosts(rootF, rootG, strategy, context);
}

Choice getBestChoice(std::vector<Choice> choiced) {
	auto bestChoiceIt = std::min_element(choiced.begin(), choiced.end(), [](const Choice& a, const Choice& b) {
		return a.cost < b.cost;
	});
	return *bestChoiceIt;
}


template <class NodeData>
bool isLeftmostChild(CCTNode<NodeData>& node) {
	if(node.parent == nullptr) {
		return true;
	}
	return node.parent->children.front() == &node;
}

template <class NodeData>
bool isRightmostChild(CCTNode<NodeData>& node) {
	if(node.parent == nullptr) {
		return true;
	}
	return node.parent->children.back() == &node;
}

template <class NodeData>
bool isHeavyChild(CCTNode<NodeData>& node, AptedCacheContext<NodeData>& context) {
	if(node.parent == nullptr) {
		return true;
	}
	CCTNode<NodeData>* heavyChild = node.parent->children.front();
	for(auto* child : node.parent->children) {
		if(context.node(*child).subtreeSize > context.node(*heavyChild).subtreeSize) {
			heavyChild = child;
		}
	}
	return heavyChild == &node;
}

template <class NodeData>
StrategyArrays getOptimalStrategy(CCTree<NodeData> &F, CCTree<NodeData> &G, AptedCacheContext<NodeData>& context) {
	context.clear();
	computeAptedNodeMetrics(*F.getRootNode(), context);
	computeAptedNodeMetrics(*G.getRootNode(), context);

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
			std::vector<Choice> choices = getChoicesAndCosts(*nodeF, *nodeG, strategy, context);
			Choice bestChoice = getBestChoice(choices);
			strategy.STR.at(id).at(idG) = bestChoice;
			unsigned FParentId = nodeF->parent != nullptr ? nodeF->parent->postOrderId : 0;
			unsigned GParentId = nodeG->parent != nullptr ? nodeG->parent->postOrderId : 0;
				if(nodeF->parent != nullptr) {
					strategy.LF.at(FParentId).at(idG) += isLeftmostChild(*nodeF) ?  strategy.LF.at(id).at(idG) : bestChoice.cost;
					strategy.RF.at(FParentId).at(idG) += isRightmostChild(*nodeF) ? strategy.RF.at(id).at(idG) : bestChoice.cost;
					strategy.IF.at(FParentId).at(idG) += isHeavyChild(*nodeF, context) ? strategy.IF.at(id).at(idG) : bestChoice.cost;
				}
				if(nodeG->parent != nullptr) {
					strategy.LG.at(GParentId) += isLeftmostChild(*nodeG) ? strategy.LG.at(idG) : bestChoice.cost;
					strategy.RG.at(GParentId) += isRightmostChild(*nodeG) ? strategy.RG.at(idG) : bestChoice.cost;
					strategy.IG.at(GParentId) += isHeavyChild(*nodeG, context) ? strategy.IG.at(idG) : bestChoice.cost;
				}
		}
	}
	std::cerr << "Optimal strategy:\n" << strategy.toString() << std::endl;
	return strategy;
}

template <class NodeData>
StrategyArrays getOptimalStrategy(CCTree<NodeData> &F, CCTree<NodeData> &G) {
	AptedCacheContext<NodeData> context;
	return getOptimalStrategy(F, G, context);
}
