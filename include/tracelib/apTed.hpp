#include "callingContextTree.hpp"
#include <algorithm>
#include <array>
#include <deque>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_map>

template<class NodeData>
using EditOperation = Operation<CCTNode<NodeData>>;

template<class NodeData>
struct TreeEditDistance {
	unsigned long distance = 0;
	std::vector<EditOperation<NodeData>> editOperations{};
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


template <class NodeData>
struct DistanceTuple {
	CCTNode<NodeData>* nodeF;
	CCTNode<NodeData>* nodeG;
	unsigned distance;

	DistanceTuple(CCTNode<NodeData>* nodeF, CCTNode<NodeData>* nodeG, unsigned distance) : nodeF(nodeF), nodeG(nodeG), distance(distance) {}
	
	DistanceTuple getTransposed() const {
		return DistanceTuple(nodeG, nodeF, distance);
	}
};


template <class NodeData>
struct DPTable {
	using Node = CCTNode<NodeData>;
	using value_type = unsigned long;
	static constexpr value_type UNINITIALIZED = std::numeric_limits<value_type>::max();

	std::vector<std::vector<value_type>> data{};
	std::vector<Node*> rowNodes{};
	std::vector<Node*> columnNodes{};
	std::unordered_map<Node*, std::size_t> rowIndexByNode{};
	std::unordered_map<Node*, std::size_t> columnIndexByNode{};

	DPTable() = default;

	DPTable(std::size_t rows, std::size_t cols, value_type initValue = 0) {
		reset(rows, cols, initValue);
	}

	void transpose() {
		std::vector<std::vector<value_type>> transposedData(cols(), std::vector<value_type>(rows()));
		for(std::size_t i = 0; i < rows(); ++i) {
			for(std::size_t j = 0; j < cols(); ++j) {
				transposedData[j][i] = data[i][j];
			}
		}
		data = std::move(transposedData);
		std::swap(rowNodes, columnNodes);
		std::swap(rowIndexByNode, columnIndexByNode);
	}

	void reset(std::size_t rows, std::size_t cols, value_type initValue = 0) {
		data = std::vector<std::vector<value_type>>(rows, std::vector<value_type>(cols, initValue));
		rowNodes = std::vector<Node*>(rows, nullptr);
		columnNodes = std::vector<Node*>(cols, nullptr);
		rowIndexByNode.clear();
		columnIndexByNode.clear();
	}

	bool empty() const {
		return data.empty() || data.front().empty();
	}

	std::size_t rows() const {
		return data.size();
	}

	std::size_t cols() const {
		return data.empty() ? 0 : data.front().size();
	}

	void fill(value_type value) {
		for(auto& row : data) {
			std::fill(row.begin(), row.end(), value);
		}
	}

	value_type& at(std::size_t row, std::size_t col) {
		return data.at(row).at(col);
	}

	const value_type& at(std::size_t row, std::size_t col) const {
		return data.at(row).at(col);
	}

	void bindRow(std::size_t row, Node& node) {
		rowNodes.at(row) = &node;
		rowIndexByNode[&node] = row;
	}

	void bindColumn(std::size_t col, Node& node) {
		columnNodes.at(col) = &node;
		columnIndexByNode[&node] = col;
	}

	void bindByPostOrder(CCTree<NodeData>& rowTree, CCTree<NodeData>& colTree) {
		rowTree.assignPostOrderIds();
		colTree.assignPostOrderIds();
		reset(rowTree.getNumberOfNodes(), colTree.getNumberOfNodes(), 0);
		for(auto it = rowTree.postOrderBegin(); it != rowTree.postOrderEnd(); ++it) {
			bindRow((*it)->postOrderId, **it);
		}
		for(auto it = colTree.postOrderBegin(); it != colTree.postOrderEnd(); ++it) {
			bindColumn((*it)->postOrderId, **it);
		}
	}

	std::size_t getRowIndex(Node& node) const {
		auto it = rowIndexByNode.find(&node);
		if(it == rowIndexByNode.end()) {
			throw std::out_of_range("DPTable row index not bound for node");
		}
		return it->second;
	}

	std::size_t getColumnIndex(Node& node) const {
		auto it = columnIndexByNode.find(&node);
		if(it == columnIndexByNode.end()) {
			throw std::out_of_range("DPTable column index not bound for node");
		}
		return it->second;
	}

	bool hasRow(Node& node) const {
		return rowIndexByNode.find(&node) != rowIndexByNode.end();
	}

	bool hasColumn(Node& node) const {
		return columnIndexByNode.find(&node) != columnIndexByNode.end();
	}

	value_type& at(Node& rowNode, Node& colNode) {
		return at(getRowIndex(rowNode), getColumnIndex(colNode));
	}

	const value_type& at(Node& rowNode, Node& colNode) const {
		return at(getRowIndex(rowNode), getColumnIndex(colNode));
	}
};

template <class NodeData>
void collectSubtreePostOrderNodes(CCTNode<NodeData>& root, std::vector<CCTNode<NodeData>*>& out);

template <class NodeData>
void collectSubtreePreOrderNodes(CCTNode<NodeData>& root, std::deque<CCTNode<NodeData>*>& out);


unsigned costInsert() {
	return 1;
}

unsigned costDelete() {
	return 1;
}

unsigned costMatch() {
	return 0;
}

template <class NodeData>
TreeEditDistance<NodeData> appendOperation(
	const TreeEditDistance<NodeData>& base,
	const EditOperation<NodeData>& operation,
	unsigned long operationCost
) {
	TreeEditDistance<NodeData> result = base;
	result.distance += operationCost;
	result.editOperations.push_back(operation);
	return result;
}

template <class NodeData>
TreeEditDistance<NodeData> combineEditScripts(
	const TreeEditDistance<NodeData>& prefix,
	const TreeEditDistance<NodeData>& suffix
) {
	TreeEditDistance<NodeData> result{};
	result.distance = prefix.distance + suffix.distance;
	result.editOperations = prefix.editOperations;
	result.editOperations.insert(result.editOperations.end(), suffix.editOperations.begin(), suffix.editOperations.end());
	return result;
}

template <class NodeData>
const TreeEditDistance<NodeData>& minEditScript(
	const TreeEditDistance<NodeData>& left,
	const TreeEditDistance<NodeData>& right
) {
	return (left.distance <= right.distance) ? left : right;
}

template <class NodeData>
const TreeEditDistance<NodeData>& minEditScript(
	const TreeEditDistance<NodeData>& first,
	const TreeEditDistance<NodeData>& second,
	const TreeEditDistance<NodeData>& third
) {
	return minEditScript(minEditScript(first, second), third);
}

template <class NodeData>
TreeEditDistance<NodeData> deleteWholeTreeScript(CCTNode<NodeData>& root) {
	std::vector<CCTNode<NodeData>*> nodes{};
	collectSubtreePostOrderNodes(root, nodes);
	TreeEditDistance<NodeData> result{};
	for(auto* node : nodes) {
		result = appendOperation(result, EditOperation<NodeData>(EditOperation<NodeData>::REMOVE, node), costDelete());
	}
	return result;
}

template <class NodeData>
TreeEditDistance<NodeData> insertWholeTreeScript(CCTNode<NodeData>& root) {
	std::deque<CCTNode<NodeData>*> nodes{};
	collectSubtreePreOrderNodes(root, nodes);
	TreeEditDistance<NodeData> result{};
	for(auto* node : nodes) {
		result = appendOperation(result, EditOperation<NodeData>(EditOperation<NodeData>::INSERT, nullptr, node), costInsert());
	}
	return result;
}

// TopLight (F): Set of roots of the forest obtained by
// removing the heavy path of F.
template <class NodeData>
std::vector<CCTNode<NodeData>*> getTopLightNodes(CCTNode<NodeData>& tree, AptedCacheContext<NodeData>& context) {
	std::vector<CCTNode<NodeData>*> topLightNodes{};
	std::vector<CCTNode<NodeData>*> heavyPathNodes = getHeavyPathNodes(tree, context);
	std::set<CCTNode<NodeData>*> heavyPathNodeSet(heavyPathNodes.begin(), heavyPathNodes.end());

	for(auto* node : heavyPathNodes) {
		for(auto* child : node->children) {
			if(heavyPathNodeSet.find(child) == heavyPathNodeSet.end()) {
				topLightNodes.push_back(child);
			}
		}
	}
	return topLightNodes;
}

template <class NodeData>
struct EnumeratedSubforest {
	// Stable identifier for using this subforest state in T.
	std::size_t id = 0;
	// Ordered roots of the trees in this forest state.
	std::vector<CCTNode<NodeData>*> forestRoots{};
	// Leftmost tree root in this subforest state.
	CCTNode<NodeData>* leftTreeRoot = nullptr;
	// Index of the state that remains after removing L_{state}.
	std::size_t removeLeftTreeStateIndex = 0;
	// delta(state, empty)
	unsigned long deleteToEmptyCost = 0;
	// True if this state is a single tree.
	bool isTree = false;
	// Optional index of state^\circ (state without root), within the same sequence.
	std::optional<std::size_t> withoutRootStateIndex = std::nullopt;
};


template <class NodeData>
void collectSubtreePostOrderNodes(CCTNode<NodeData>& root, std::vector<CCTNode<NodeData>*>& out) {
	for(auto* child : root.children) {
		collectSubtreePostOrderNodes(*child, out);
	}
	out.push_back(&root);
}

template <class NodeData>
void collectSubtreePreOrderNodes(CCTNode<NodeData>& root, std::deque<CCTNode<NodeData>*>& out) {
	out.push_back(&root);
	for(auto* child : root.children) {
		collectSubtreePreOrderNodes(*child, out);
	}
}

template <class NodeData>
void collectSubtreeRightPreOrderNodes(CCTNode<NodeData>& root, std::deque<CCTNode<NodeData>*>& out) {
	out.push_back(&root);
	auto reversedChildren = root.children;
	std::reverse(reversedChildren.begin(), reversedChildren.end());
	for(auto* child : reversedChildren) {
		collectSubtreeRightPreOrderNodes(*child, out);
	}
}

template <class NodeData>
std::deque<CCTNode<NodeData>*> getAllNodesInLeftDeletionOrder(CCTNode<NodeData>& root) {
	std::deque<CCTNode<NodeData>*> nodes{};
	collectSubtreePreOrderNodes(root, nodes);
	return nodes;
}

template <class NodeData>
std::deque<CCTNode<NodeData>*> getAllNodesInRightDeletionOrder(CCTNode<NodeData>& root) {
	std::deque<CCTNode<NodeData>*> nodes{};
	collectSubtreeRightPreOrderNodes(root, nodes);
	return nodes;
}

template <class NodeData>
std::vector<CCTNode<NodeData>*> deleteLeftmostTree(
	const std::vector<CCTNode<NodeData>*>& forest
) {
	if(forest.empty()) {
		return {};
	}

	std::vector<CCTNode<NodeData>*> nextForest{};
	nextForest.reserve(forest.front()->children.size() + forest.size() - 1);
	nextForest.insert(nextForest.end(), forest.front()->children.begin(), forest.front()->children.end());
	nextForest.insert(nextForest.end(), forest.begin() + 1, forest.end());
	return nextForest;
}

template <class NodeData>
std::vector<CCTNode<NodeData>*> deleteRightmostTree(
	const std::vector<CCTNode<NodeData>*>& forest
) {
	if(forest.empty()) {
		return {};
	}

	std::vector<CCTNode<NodeData>*> nextForest{};
	nextForest.reserve(forest.back()->children.size() + forest.size() - 1);
	nextForest.insert(nextForest.end(), forest.begin(), forest.end() - 1);
	nextForest.insert(nextForest.end(), forest.back()->children.begin(), forest.back()->children.end());
	return nextForest;
}

template <class NodeData>
std::vector<std::deque<CCTNode<NodeData>*>> IntermediateLeftSubforestEnum(
	CCTNode<NodeData>& vp,
	CCTNode<NodeData>& vpMinus1,
	AptedCacheContext<NodeData>& context
) {
	(void)context;
	std::vector<std::deque<CCTNode<NodeData>*>> leftSubforestGroups{};

	std::vector<CCTNode<NodeData>*> forestRoots{};
	bool foundVpMinus1 = false;
	for(auto* child : vp.children) {
		if(child == &vpMinus1) {
			foundVpMinus1 = true;
			break;
		}
		forestRoots.push_back(child);
	}

	if(!foundVpMinus1) {
		throw std::invalid_argument("IntermediateLeftSubforestEnum expects vpMinus1 to be a child of vp");
	}

	while(true) {
		leftSubforestGroups.emplace_back(forestRoots.begin(), forestRoots.end());
		if(forestRoots.empty()) {
			break;
		}
		forestRoots = deleteLeftmostTree(forestRoots);
	}
	return leftSubforestGroups;
}

template <class NodeData>
std::vector<std::vector<CCTNode<NodeData>*>> LeftSubforestEnum(
	CCTNode<NodeData>& root,
	AptedCacheContext<NodeData>& context
) {
	(void)context;
	std::vector<std::vector<CCTNode<NodeData>*>> l_G_ij{};

	std::vector<CCTNode<NodeData>*> rightReducedForest{&root};
	while(true) {
		std::vector<CCTNode<NodeData>*> row{};
		std::vector<CCTNode<NodeData>*> leftReducedForest = rightReducedForest;

		while(true) {
			row.push_back(leftReducedForest.empty() ? nullptr : leftReducedForest.front());
			if(leftReducedForest.empty()) {
				break;
			}
			leftReducedForest = deleteLeftmostTree(leftReducedForest);
		}

		l_G_ij.push_back(std::move(row));
		if(rightReducedForest.empty()) {
			break;
		}
		rightReducedForest = deleteRightmostTree(rightReducedForest);
	}

	return l_G_ij;
}

template <class NodeData>
using DeltaVwMemo = std::unordered_map<CCTNode<NodeData>*, TreeEditDistance<NodeData>>;

template <class NodeData>
struct TreePairKey {
	CCTNode<NodeData>* left = nullptr;
	CCTNode<NodeData>* right = nullptr;

	bool operator==(const TreePairKey& other) const {
		return left == other.left && right == other.right;
	}
};

template <class NodeData>
struct TreePairKeyHash {
	std::size_t operator()(const TreePairKey<NodeData>& key) const {
		std::size_t leftHash = std::hash<CCTNode<NodeData>*>{}(key.left);
		std::size_t rightHash = std::hash<CCTNode<NodeData>*>{}(key.right);
		return leftHash ^ (rightHash << 1U);
	}
};

template <class NodeData>
using TreeDistanceMemo = std::unordered_map<TreePairKey<NodeData>, TreeEditDistance<NodeData>, TreePairKeyHash<NodeData>>;

template <class NodeData>
std::vector<CCTNode<NodeData>*> removeWholeLeftTree(
	const std::vector<CCTNode<NodeData>*>& forest
) {
	if(forest.empty()) {
		return {};
	}

	return std::vector<CCTNode<NodeData>*>{forest.begin() + 1, forest.end()};
}

template <class NodeData>
unsigned long getForestDeleteCost(
	const std::vector<CCTNode<NodeData>*>& forest,
	AptedCacheContext<NodeData>& context
) {
	unsigned long deleteCost = 0;
	for(auto* node : forest) {
		if(node != nullptr) {
			deleteCost += static_cast<unsigned long>(getSubtreeSize(*node, context));
		}
	}
	return deleteCost;
}

template <class NodeData>
std::vector<EnumeratedSubforest<NodeData>> enumerateForestStates(
	const std::vector<CCTNode<NodeData>*>& initialForest,
	AptedCacheContext<NodeData>& context,
	std::size_t groupTag
) {
	std::vector<EnumeratedSubforest<NodeData>> states{};
	std::vector<CCTNode<NodeData>*> currentForest = initialForest;
	std::size_t localIndex = 0;

	while(true) {
		EnumeratedSubforest<NodeData> state{};
		state.id = (groupTag << 32U) ^ localIndex;
		state.forestRoots = currentForest;
		state.leftTreeRoot = currentForest.empty() ? nullptr : currentForest.front();
		state.deleteToEmptyCost = getForestDeleteCost(currentForest, context);
		state.isTree = currentForest.size() == 1;
		state.removeLeftTreeStateIndex = localIndex + 1;
		states.push_back(std::move(state));

		if(currentForest.empty()) {
			states.back().removeLeftTreeStateIndex = states.size() - 1;
			break;
		}

		currentForest = removeWholeLeftTree(currentForest);
		++localIndex;
	}

	return states;
}

template <class NodeData>
TreeEditDistance<NodeData> computeTreeDistance(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo
);

template <class NodeData>
TreeEditDistance<NodeData> computeForestDistance(
	const std::vector<CCTNode<NodeData>*>& leftForest,
	const std::vector<CCTNode<NodeData>*>& rightForest,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	DPTable<NodeData>* outputTable = nullptr
) {
	auto leftStates = enumerateForestStates(leftForest, context, 1);
	auto rightStates = enumerateForestStates(rightForest, context, 2);
	DPTable<NodeData> localTable(leftStates.size(), rightStates.size(), 0);
	std::vector<std::vector<TreeEditDistance<NodeData>>> scriptTable(
		leftStates.size(),
		std::vector<TreeEditDistance<NodeData>>(rightStates.size())
	);

	localTable.at(leftStates.size() - 1, rightStates.size() - 1) = 0;
	scriptTable.back().back() = TreeEditDistance<NodeData>{};

	for(std::size_t row = leftStates.size() - 1; row-- > 0; ) {
		CCTNode<NodeData>* leftRoot = leftStates[row].leftTreeRoot;
		scriptTable[row][rightStates.size() - 1] = combineEditScripts(
			deleteWholeTreeScript(*leftRoot),
			scriptTable[leftStates[row].removeLeftTreeStateIndex][rightStates.size() - 1]
		);
		localTable.at(row, rightStates.size() - 1) = scriptTable[row][rightStates.size() - 1].distance;
	}
	for(std::size_t col = rightStates.size() - 1; col-- > 0; ) {
		CCTNode<NodeData>* rightRoot = rightStates[col].leftTreeRoot;
		scriptTable[leftStates.size() - 1][col] = combineEditScripts(
			insertWholeTreeScript(*rightRoot),
			scriptTable[leftStates.size() - 1][rightStates[col].removeLeftTreeStateIndex]
		);
		localTable.at(leftStates.size() - 1, col) = scriptTable[leftStates.size() - 1][col].distance;
	}

	for(std::size_t row = leftStates.size() - 1; row-- > 0; ) {
		for(std::size_t col = rightStates.size() - 1; col-- > 0; ) {
			CCTNode<NodeData>* leftRoot = leftStates[row].leftTreeRoot;
			CCTNode<NodeData>* rightRoot = rightStates[col].leftTreeRoot;

			TreeEditDistance<NodeData> deleteCandidate = combineEditScripts(
				deleteWholeTreeScript(*leftRoot),
				scriptTable[leftStates[row].removeLeftTreeStateIndex][col]
			);
			TreeEditDistance<NodeData> insertCandidate = combineEditScripts(
				insertWholeTreeScript(*rightRoot),
				scriptTable[row][rightStates[col].removeLeftTreeStateIndex]
			);
			TreeEditDistance<NodeData> matchCandidate = combineEditScripts(
				computeTreeDistance(*leftRoot, *rightRoot, context, treeDistanceMemo),
				scriptTable[leftStates[row].removeLeftTreeStateIndex][rightStates[col].removeLeftTreeStateIndex]
			);

			scriptTable[row][col] = minEditScript(deleteCandidate, insertCandidate, matchCandidate);
			localTable.at(row, col) = scriptTable[row][col].distance;
		}
	}

	if(outputTable != nullptr) {
		*outputTable = std::move(localTable);
		return scriptTable[0][0];
	}

	return scriptTable[0][0];
}

template <class NodeData>
TreeEditDistance<NodeData> computeTreeDistance(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo
) {
	TreePairKey<NodeData> key{&leftRoot, &rightRoot};
	auto cached = treeDistanceMemo.find(key);
	if(cached != treeDistanceMemo.end()) {
		return cached->second;
	}

	std::vector<CCTNode<NodeData>*> leftChildren(leftRoot.children.begin(), leftRoot.children.end());
	std::vector<CCTNode<NodeData>*> rightChildren(rightRoot.children.begin(), rightRoot.children.end());
	TreeEditDistance<NodeData> forestDistance = computeForestDistance(leftChildren, rightChildren, context, treeDistanceMemo);
	typename EditOperation<NodeData>::Type rootOpType =
		leftRoot.functionName == rightRoot.functionName ? EditOperation<NodeData>::MATCH : EditOperation<NodeData>::UPDATE;
	unsigned long rootOpCost = leftRoot.functionName == rightRoot.functionName ? costMatch() : 1UL;
	TreeEditDistance<NodeData> rootOperation = appendOperation(
		TreeEditDistance<NodeData>{},
		EditOperation<NodeData>(rootOpType, &leftRoot, &rightRoot),
		rootOpCost
	);
	TreeEditDistance<NodeData> distance = combineEditScripts(rootOperation, forestDistance);

	treeDistanceMemo[key] = distance;
	return distance;
}

template <class NodeData>
TreeEditDistance<NodeData> computePeriod(
	CCTNode<NodeData>& vp,
	CCTNode<NodeData>& G,
	AptedCacheContext<NodeData>& context,
	const DeltaVwMemo<NodeData>& computedDeltaVw,
	DPTable<NodeData>& T
) {
	(void)computedDeltaVw;
	TreeDistanceMemo<NodeData> treeDistanceMemo{};
	return computeForestDistance(std::vector<CCTNode<NodeData>*>{&vp}, std::vector<CCTNode<NodeData>*>{&G}, context, treeDistanceMemo, &T);
}

template <class NodeData>
TreeEditDistance<NodeData> computeDelta_vw(
	CCTNode<NodeData>& v,
	CCTNode<NodeData>& rootG,
	AptedCacheContext<NodeData>& context,
	DeltaVwMemo<NodeData>& deltaVwMemo,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	DPTable<NodeData>& T
) {
	auto cached = deltaVwMemo.find(&v);
	if(cached != deltaVwMemo.end()) {
		return cached->second;
	}

	for(auto* u : getTopLightNodes(v, context)) {
		if(u != nullptr) {
			computeDelta_vw(*u, rootG, context, deltaVwMemo, treeDistanceMemo, T);
		}
	}

	TreeEditDistance<NodeData> distance = computeForestDistance(std::vector<CCTNode<NodeData>*>{&v}, std::vector<CCTNode<NodeData>*>{&rootG}, context, treeDistanceMemo, &T);
	deltaVwMemo[&v] = distance;
	return distance;
}

template <class NodeData>
void computeDelta_vw(
	const std::vector<CCTNode<NodeData>*>& topLightNodes,
	CCTNode<NodeData>& rootG,
	AptedCacheContext<NodeData>& context,
	DeltaVwMemo<NodeData>& deltaVwMemo
) {
	TreeDistanceMemo<NodeData> treeDistanceMemo{};
	DPTable<NodeData> T{};
	for(auto* v : topLightNodes) {
		if(v != nullptr) {
			computeDelta_vw(*v, rootG, context, deltaVwMemo, treeDistanceMemo, T);
		}
	}
}

template <class NodeData>
void computePeriod(CCTNode<NodeData>& vp, CCTNode<NodeData>& G, AptedCacheContext<NodeData>& context) {
	DeltaVwMemo<NodeData> deltaVwMemo{};
	TreeDistanceMemo<NodeData> treeDistanceMemo{};
	DPTable<NodeData> T{};
	TreeEditDistance<NodeData> result = computeDelta_vw(vp, G, context, deltaVwMemo, treeDistanceMemo, T);

	std::cerr << "delta_vw memoized values:\n";
	for(const auto& [node, ted] : deltaVwMemo) {
		std::cerr << (node != nullptr ? node->toString() : "null") << ": " << ted.distance << "\n";
	}

	std::cerr << "Minimal edit script:\n";
	for(const auto& operation : result.editOperations) {
		std::cerr << operation << "\n";
	}
}

template <class NodeData>
void runDeltaSinglePath(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	PathType gammaType,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& dp
) {
	(void)gammaType;
	DeltaVwMemo<NodeData> deltaVwMemo{};
	DPTable<NodeData> periodTable{};
	TreeEditDistance<NodeData> distance = computePeriod(F, G, context, deltaVwMemo, periodTable);

	if(dp.hasRow(F) && dp.hasColumn(G)) {
		dp.at(F, G) = distance.distance;
	}
}

template <class NodeData>
void GTED(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	StrategyArrays& S,
	StrategyArrays& ST,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& D
) {
	Choice gamma = S.STR.at(F.postOrderId).at(G.postOrderId);
	if(gamma.side == Side::IN_F) {
		for(auto* subtree : getRelevantSubtrees(gamma.type, F, context)) {
			if(subtree != nullptr) {
				GTED(*subtree, G, S, ST, context, D);
			}
		}

		if(gamma.type == PathType::LEFT) {
			runDeltaSinglePath(F, G, PathType::LEFT, context, D);   // Delta^L
		}
		else if(gamma.type == PathType::RIGHT) {
			runDeltaSinglePath(F, G, PathType::RIGHT, context, D);  // Delta^R
		}
		else {
			runDeltaSinglePath(F, G, PathType::INNER, context, D);  // Delta^I
		}
	}
	else {
		// GTED(G,F,S^T,D^T)^T
		D.transpose();
		GTED(G, F, ST, S, context, D);
		D.transpose();
	}
}

template <class NodeData>
void GTED(
	CCTree<NodeData>& F,
	CCTree<NodeData>& G,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& D
) {
	F.assignPostOrderIds();
	G.assignPostOrderIds();
	D.bindByPostOrder(F, G);
	StrategyArrays S = getOptimalStrategy(F, G, context);
	StrategyArrays ST = getOptimalStrategy(G, F, context);
	GTED(*F.getActualRootNode(), *G.getActualRootNode(), S, ST, context, D);
}
