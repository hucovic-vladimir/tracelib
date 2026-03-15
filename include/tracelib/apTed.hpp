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

template<class NodeData>
struct SubtreeEditOperation {
	enum Type {
		REMOVE_NODE,
		INSERT_NODE,
		UPDATE_NODE,
		MATCH_NODE,
		REMOVE_SUBTREE,
		INSERT_SUBTREE
	};

	Type type;
	CCTNode<NodeData>* arg1 = nullptr;
	CCTNode<NodeData>* arg2 = nullptr;

	std::string toString() const {
		std::stringstream sstream;
		switch(type) {
			case REMOVE_NODE:
				sstream << "<Operation Remove: " << arg1->functionName << ">";
				break;
			case INSERT_NODE:
				sstream << "<Operation Insert: " << arg2->functionName << ">";
				break;
			case UPDATE_NODE:
				sstream << "<Operation Update: " << arg1->functionName << "(" << arg1->postOrderId << ")"  <<  " to " << arg2->functionName << ">" << "(" << arg2->postOrderId << ")" ;;
				break;
			case MATCH_NODE:
				sstream << "<Operation Match: " << arg1->functionName << "(" << arg1->postOrderId << ")"  <<  " to " << arg2->functionName << ">" << "(" << arg2->postOrderId << ")" ;
				break;
			case REMOVE_SUBTREE:
				sstream << "<Operation RemoveSubtree: " << arg1->functionName << ">";
				break;
			case INSERT_SUBTREE:
				sstream << "<Operation InsertSubtree: " << arg2->functionName << ">";
				break;
		}
		return sstream.str();
	}
};

template<class NodeData>
std::ostream& operator<<(std::ostream& os, const SubtreeEditOperation<NodeData>& op) {
	os << op.toString();
	return os;
}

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

template <class NodeData>
unsigned costMatch(CCTNode<NodeData>& left, CCTNode<NodeData>& right) {
	return left.functionName == right.functionName ? 0 : 1;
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
	// Index of the state that remains after deleting the leftmost root and promoting its children.
	std::size_t deleteLeftRootStateIndex = 0;
	// Index of the state that remains after consuming the whole leftmost tree.
	std::size_t removeWholeTreeStateIndex = 0;
	// delta(state, empty)
	unsigned long deleteToEmptyCost = 0;
	bool isTree = false;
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
std::vector<SubtreeEditOperation<NodeData>> compressEditScript(
	const std::vector<EditOperation<NodeData>>& operations
) {
	std::vector<SubtreeEditOperation<NodeData>> compressed{};

	for(std::size_t index = 0; index < operations.size(); ) {
		const auto& operation = operations[index];

		if(operation.type == EditOperation<NodeData>::REMOVE && operation.arg1 != nullptr) {
			std::vector<CCTNode<NodeData>*> subtreeNodes{};
			collectSubtreePostOrderNodes(*operation.arg1, subtreeNodes);

			bool matchesWholeSubtree = index + subtreeNodes.size() <= operations.size();
			for(std::size_t offset = 0; matchesWholeSubtree && offset < subtreeNodes.size(); ++offset) {
				matchesWholeSubtree =
					operations[index + offset].type == EditOperation<NodeData>::REMOVE &&
					operations[index + offset].arg1 == subtreeNodes[offset];
			}

			if(matchesWholeSubtree) {
				compressed.push_back({SubtreeEditOperation<NodeData>::REMOVE_SUBTREE, operation.arg1, nullptr});
				index += subtreeNodes.size();
				continue;
			}

			compressed.push_back({SubtreeEditOperation<NodeData>::REMOVE_NODE, operation.arg1, nullptr});
			++index;
			continue;
		}

		if(operation.type == EditOperation<NodeData>::INSERT && operation.arg2 != nullptr) {
			std::deque<CCTNode<NodeData>*> subtreeNodes{};
			collectSubtreePreOrderNodes(*operation.arg2, subtreeNodes);

			bool matchesWholeSubtree = index + subtreeNodes.size() <= operations.size();
			for(std::size_t offset = 0; matchesWholeSubtree && offset < subtreeNodes.size(); ++offset) {
				matchesWholeSubtree =
					operations[index + offset].type == EditOperation<NodeData>::INSERT &&
					operations[index + offset].arg2 == subtreeNodes[offset];
			}

			if(matchesWholeSubtree) {
				compressed.push_back({SubtreeEditOperation<NodeData>::INSERT_SUBTREE, nullptr, operation.arg2});
				index += subtreeNodes.size();
				continue;
			}

			compressed.push_back({SubtreeEditOperation<NodeData>::INSERT_NODE, nullptr, operation.arg2});
			++index;
			continue;
		}

		if(operation.type == EditOperation<NodeData>::UPDATE) {
			compressed.push_back({SubtreeEditOperation<NodeData>::UPDATE_NODE, operation.arg1, operation.arg2});
		}
		else {
			compressed.push_back({SubtreeEditOperation<NodeData>::MATCH_NODE, operation.arg1, operation.arg2});
		}
		++index;
	}

	return compressed;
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
CCTNode<NodeData>* getOwningTreeRoot(CCTNode<NodeData>& node) {
	CCTNode<NodeData>* root = &node;
	while(root->parent != nullptr) {
		root = root->parent;
	}
	return root;
}

template <class NodeData>
std::size_t getOwningTreeNodeCount(CCTNode<NodeData>& node) {
	return static_cast<std::size_t>(getOwningTreeRoot(node)->postOrderId) + 1;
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
	std::vector<int> preL_to_postL{};
	std::vector<int> postL_to_preL{};
	std::vector<int> postL_to_lld{};
	std::vector<int> preL_to_postR{};
	std::vector<int> postR_to_preL{};
	std::vector<int> postR_to_rld{};

	BoundaryPathIndexer() = default;

	explicit BoundaryPathIndexer(CCTNode<NodeData>& subtreeRoot) {
		reset(subtreeRoot);
	}

	void reset(CCTNode<NodeData>& subtreeRoot) {
		treeRoot = getOwningTreeRoot(subtreeRoot);
		preL_to_node.clear();
		preLByNode.clear();
		sizes.clear();
		parents.clear();
		children.clear();
		preL_to_lld.clear();
		preL_to_rld.clear();
		preL_to_postL.clear();
		postL_to_preL.clear();
		postL_to_lld.clear();
		preL_to_postR.clear();
		postR_to_preL.clear();
		postR_to_rld.clear();

		assignPreL(*treeRoot, -1);

		preL_to_postL.assign(preL_to_node.size(), -1);
		postL_to_preL.assign(preL_to_node.size(), -1);
		postL_to_lld.assign(preL_to_node.size(), -1);
		preL_to_postR.assign(preL_to_node.size(), -1);
		postR_to_preL.assign(preL_to_node.size(), -1);
		postR_to_rld.assign(preL_to_node.size(), -1);

		int nextPostL = 0;
		assignPostL(*treeRoot, nextPostL);
		int nextPostR = 0;
		assignPostR(*treeRoot, nextPostR);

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
	int assignPreL(CCTNode<NodeData>& node, int parentPreL) {
		int preL = static_cast<int>(preL_to_node.size());
		preL_to_node.push_back(&node);
		preLByNode[&node] = preL;
		sizes.push_back(1);
		parents.push_back(parentPreL);
		children.emplace_back();
		preL_to_lld.push_back(preL);
		preL_to_rld.push_back(preL);

		for(auto* child : node.children) {
			int childPreL = assignPreL(*child, preL);
			children[preL].push_back(childPreL);
			sizes[preL] += sizes[childPreL];
		}

		if(!children[preL].empty()) {
			preL_to_lld[preL] = preL_to_lld[children[preL].front()];
			preL_to_rld[preL] = preL_to_rld[children[preL].back()];
		}
		return preL;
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
};

template <class NodeData>
unsigned long getBoundaryDeltaValue(
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	int leftPreL,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	int rightPreL,
	const DPTable<NodeData>& delta
) {
	if(leftIndexer.sizes[leftPreL] == 1 && rightIndexer.sizes[rightPreL] == 1) {
		return 0;
	}
	if(leftIndexer.sizes[leftPreL] == 1) {
		return static_cast<unsigned long>(rightIndexer.sizes[rightPreL] - 1);
	}
	if(rightIndexer.sizes[rightPreL] == 1) {
		return static_cast<unsigned long>(leftIndexer.sizes[leftPreL] - 1);
	}

	CCTNode<NodeData>* leftNode = leftIndexer.preL_to_node[leftPreL];
	CCTNode<NodeData>* rightNode = rightIndexer.preL_to_node[rightPreL];
	if(!delta.hasRow(*leftNode) || !delta.hasColumn(*rightNode)) {
		throw std::out_of_range("Boundary-path delta table is not bound for a subtree pair.");
	}
	return delta.at(*leftNode, *rightNode);
}

template <class NodeData>
int computeKeyRoots(
	const BoundaryPathIndexer<NodeData>& indexer,
	int subtreeRootNode,
	int pathID,
	std::vector<int>& keyRoots,
	int index
) {
	keyRoots[index++] = subtreeRootNode;
	int pathNode = pathID;
	while(pathNode > subtreeRootNode) {
		int parent = indexer.parents[pathNode];
		for(int child : indexer.children[parent]) {
			if(child != pathNode) {
				index = computeKeyRoots(indexer, child, indexer.preL_to_lld[child], keyRoots, index);
			}
		}
		pathNode = parent;
	}
	return index;
}

template <class NodeData>
int computeRevKeyRoots(
	const BoundaryPathIndexer<NodeData>& indexer,
	int subtreeRootNode,
	int pathID,
	std::vector<int>& revKeyRoots,
	int index
) {
	revKeyRoots[index++] = subtreeRootNode;
	int pathNode = pathID;
	while(pathNode > subtreeRootNode) {
		int parent = indexer.parents[pathNode];
		for(int child : indexer.children[parent]) {
			if(child != pathNode) {
				index = computeRevKeyRoots(indexer, child, indexer.preL_to_rld[child], revKeyRoots, index);
			}
		}
		pathNode = parent;
	}
	return index;
}

template <class NodeData>
void treeEditDistLeft(
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	int leftSubtree,
	int rightSubtree,
	std::vector<std::vector<unsigned long>>& forestdist,
	DPTable<NodeData>& delta
) {
	int i = leftIndexer.preL_to_postL[leftSubtree];
	int j = rightIndexer.preL_to_postL[rightSubtree];
	int ioff = leftIndexer.postL_to_lld[i] - 1;
	int joff = rightIndexer.postL_to_lld[j] - 1;

	forestdist[0][0] = 0;
	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		forestdist[i1][0] = forestdist[i1 - 1][0] + costDelete();
	}
	for(int j1 = 1; j1 <= j - joff; ++j1) {
		forestdist[0][j1] = forestdist[0][j1 - 1] + costInsert();
	}

	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		for(int j1 = 1; j1 <= j - joff; ++j1) {
			int leftPreL = leftIndexer.postL_to_preL[i1 + ioff];
			int rightPreL = rightIndexer.postL_to_preL[j1 + joff];
			CCTNode<NodeData>* leftNode = leftIndexer.preL_to_node[leftPreL];
			CCTNode<NodeData>* rightNode = rightIndexer.preL_to_node[rightPreL];

			unsigned long renameCost = costMatch(*leftNode, *rightNode);
			unsigned long deleteCandidate = forestdist[i1 - 1][j1] + costDelete();
			unsigned long insertCandidate = forestdist[i1][j1 - 1] + costInsert();
			unsigned long matchCandidate = 0;

			bool currentForestsAreSubtrees =
				leftIndexer.postL_to_lld[i1 + ioff] == leftIndexer.postL_to_lld[i] &&
				rightIndexer.postL_to_lld[j1 + joff] == rightIndexer.postL_to_lld[j];
			if(currentForestsAreSubtrees) {
				matchCandidate = forestdist[i1 - 1][j1 - 1] + renameCost;
				if(delta.hasRow(*leftNode) && delta.hasColumn(*rightNode)) {
					delta.at(*leftNode, *rightNode) = forestdist[i1 - 1][j1 - 1];
				}
			}
			else {
				matchCandidate =
					forestdist[leftIndexer.postL_to_lld[i1 + ioff] - 1 - ioff][rightIndexer.postL_to_lld[j1 + joff] - 1 - joff] +
					getBoundaryDeltaValue(leftIndexer, leftPreL, rightIndexer, rightPreL, delta) +
					renameCost;
			}

			forestdist[i1][j1] = std::min({deleteCandidate, insertCandidate, matchCandidate});
		}
	}
}

template <class NodeData>
void treeEditDistRight(
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	int leftSubtree,
	int rightSubtree,
	std::vector<std::vector<unsigned long>>& forestdist,
	DPTable<NodeData>& delta
) {
	int i = leftIndexer.preL_to_postR[leftSubtree];
	int j = rightIndexer.preL_to_postR[rightSubtree];
	int ioff = leftIndexer.postR_to_rld[i] - 1;
	int joff = rightIndexer.postR_to_rld[j] - 1;

	forestdist[0][0] = 0;
	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		forestdist[i1][0] = forestdist[i1 - 1][0] + costDelete();
	}
	for(int j1 = 1; j1 <= j - joff; ++j1) {
		forestdist[0][j1] = forestdist[0][j1 - 1] + costInsert();
	}

	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		for(int j1 = 1; j1 <= j - joff; ++j1) {
			int leftPreL = leftIndexer.postR_to_preL[i1 + ioff];
			int rightPreL = rightIndexer.postR_to_preL[j1 + joff];
			CCTNode<NodeData>* leftNode = leftIndexer.preL_to_node[leftPreL];
			CCTNode<NodeData>* rightNode = rightIndexer.preL_to_node[rightPreL];

			unsigned long renameCost = costMatch(*leftNode, *rightNode);
			unsigned long deleteCandidate = forestdist[i1 - 1][j1] + costDelete();
			unsigned long insertCandidate = forestdist[i1][j1 - 1] + costInsert();
			unsigned long matchCandidate = 0;

			bool currentForestsAreSubtrees =
				leftIndexer.postR_to_rld[i1 + ioff] == leftIndexer.postR_to_rld[i] &&
				rightIndexer.postR_to_rld[j1 + joff] == rightIndexer.postR_to_rld[j];
			if(currentForestsAreSubtrees) {
				matchCandidate = forestdist[i1 - 1][j1 - 1] + renameCost;
				if(delta.hasRow(*leftNode) && delta.hasColumn(*rightNode)) {
					delta.at(*leftNode, *rightNode) = forestdist[i1 - 1][j1 - 1];
				}
			}
			else {
				matchCandidate =
					forestdist[leftIndexer.postR_to_rld[i1 + ioff] - 1 - ioff][rightIndexer.postR_to_rld[j1 + joff] - 1 - joff] +
					getBoundaryDeltaValue(leftIndexer, leftPreL, rightIndexer, rightPreL, delta) +
					renameCost;
			}

			forestdist[i1][j1] = std::min({deleteCandidate, insertCandidate, matchCandidate});
		}
	}
}

template <class NodeData>
unsigned long spfL(
	CCTNode<NodeData>& leftSubtreeRoot,
	CCTNode<NodeData>& rightSubtreeRoot,
	DPTable<NodeData>& delta
) {
	BoundaryPathIndexer<NodeData> leftIndexer(leftSubtreeRoot);
	BoundaryPathIndexer<NodeData> rightIndexer(rightSubtreeRoot);
	int leftCurrent = leftIndexer.getCurrentNode();
	int rightCurrent = rightIndexer.getCurrentNode();

	std::vector<int> keyRoots(static_cast<std::size_t>(rightIndexer.sizes[rightCurrent]), -1);
	int firstKeyRoot = computeKeyRoots(
		rightIndexer,
		rightCurrent,
		rightIndexer.preL_to_lld[rightCurrent],
		keyRoots,
		0
	);

	std::vector<std::vector<unsigned long>> forestdist(
		static_cast<std::size_t>(leftIndexer.sizes[leftCurrent]) + 1,
		std::vector<unsigned long>(static_cast<std::size_t>(rightIndexer.sizes[rightCurrent]) + 1, 0)
	);
	for(int keyRootIndex = firstKeyRoot - 1; keyRootIndex >= 0; --keyRootIndex) {
		treeEditDistLeft(leftIndexer, rightIndexer, leftCurrent, keyRoots[keyRootIndex], forestdist, delta);
	}
	return forestdist[leftIndexer.sizes[leftCurrent]][rightIndexer.sizes[rightCurrent]];
}

template <class NodeData>
unsigned long spfR(
	CCTNode<NodeData>& leftSubtreeRoot,
	CCTNode<NodeData>& rightSubtreeRoot,
	DPTable<NodeData>& delta
) {
	BoundaryPathIndexer<NodeData> leftIndexer(leftSubtreeRoot);
	BoundaryPathIndexer<NodeData> rightIndexer(rightSubtreeRoot);
	int leftCurrent = leftIndexer.getCurrentNode();
	int rightCurrent = rightIndexer.getCurrentNode();

	std::vector<int> revKeyRoots(static_cast<std::size_t>(rightIndexer.sizes[rightCurrent]), -1);
	int firstKeyRoot = computeRevKeyRoots(
		rightIndexer,
		rightCurrent,
		rightIndexer.preL_to_rld[rightCurrent],
		revKeyRoots,
		0
	);

	std::vector<std::vector<unsigned long>> forestdist(
		static_cast<std::size_t>(leftIndexer.sizes[leftCurrent]) + 1,
		std::vector<unsigned long>(static_cast<std::size_t>(rightIndexer.sizes[rightCurrent]) + 1, 0)
	);
	for(int keyRootIndex = firstKeyRoot - 1; keyRootIndex >= 0; --keyRootIndex) {
		treeEditDistRight(leftIndexer, rightIndexer, leftCurrent, revKeyRoots[keyRootIndex], forestdist, delta);
	}
	return forestdist[leftIndexer.sizes[leftCurrent]][rightIndexer.sizes[rightCurrent]];
}

template <class NodeData>
class DeltaVwMemo {
public:
	DeltaVwMemo() = default;

	explicit DeltaVwMemo(CCTNode<NodeData>& node) {
		reset(node);
	}

	void reset(CCTNode<NodeData>& node) {
		std::size_t nodeCount = getOwningTreeNodeCount(node);
		values = std::vector<unsigned long>(nodeCount, 0);
		initialized = std::vector<unsigned char>(nodeCount, 0);
		nodes = std::vector<CCTNode<NodeData>*>(nodeCount, nullptr);
	}

	bool contains(CCTNode<NodeData>& node) const {
		std::size_t index = static_cast<std::size_t>(node.postOrderId);
		return index < initialized.size() && initialized[index] != 0;
	}

	unsigned long at(CCTNode<NodeData>& node) const {
		std::size_t index = static_cast<std::size_t>(node.postOrderId);
		if(index >= values.size() || initialized[index] == 0) {
			throw std::out_of_range("DeltaVwMemo entry not initialized for node");
		}
		return values[index];
	}

	unsigned long set(CCTNode<NodeData>& node, unsigned long value) {
		ensureInitialized(node);
		std::size_t index = static_cast<std::size_t>(node.postOrderId);
		values[index] = value;
		initialized[index] = 1;
		nodes[index] = &node;
		return value;
	}

	template <class Fn>
	void forEach(Fn&& fn) const {
		for(std::size_t index = 0; index < initialized.size(); ++index) {
			if(initialized[index] != 0) {
				fn(nodes[index], values[index]);
			}
		}
	}

private:
	void ensureInitialized(CCTNode<NodeData>& node) {
		if(values.empty()) {
			reset(node);
			return;
		}

		std::size_t nodeCount = getOwningTreeNodeCount(node);
		if(nodeCount != values.size()) {
			throw std::logic_error("DeltaVwMemo cannot be reused across different trees.");
		}
	}

	std::vector<unsigned long> values{};
	std::vector<unsigned char> initialized{};
	std::vector<CCTNode<NodeData>*> nodes{};
};

template <class NodeData>
class TreeDistanceMemo {
public:
	TreeDistanceMemo() = default;

	TreeDistanceMemo(CCTNode<NodeData>& leftNode, CCTNode<NodeData>& rightNode) {
		reset(leftNode, rightNode);
	}

	void reset(CCTNode<NodeData>& leftNode, CCTNode<NodeData>& rightNode) {
		rowCount = getOwningTreeNodeCount(leftNode);
		columnCount = getOwningTreeNodeCount(rightNode);
		values = std::vector<unsigned long>(rowCount * columnCount, 0);
		initialized = std::vector<unsigned char>(rowCount * columnCount, 0);
	}

	bool empty() const {
		return values.empty();
	}

	bool contains(CCTNode<NodeData>& leftNode, CCTNode<NodeData>& rightNode) const {
		std::size_t row = static_cast<std::size_t>(leftNode.postOrderId);
		std::size_t column = static_cast<std::size_t>(rightNode.postOrderId);
		return row < rowCount && column < columnCount && initialized[index(row, column)] != 0;
	}

	unsigned long at(CCTNode<NodeData>& leftNode, CCTNode<NodeData>& rightNode) const {
		std::size_t row = static_cast<std::size_t>(leftNode.postOrderId);
		std::size_t column = static_cast<std::size_t>(rightNode.postOrderId);
		if(row >= rowCount || column >= columnCount || initialized[index(row, column)] == 0) {
			throw std::out_of_range("TreeDistanceMemo entry not initialized for node pair");
		}
		return values[index(row, column)];
	}

	unsigned long set(
		CCTNode<NodeData>& leftNode,
		CCTNode<NodeData>& rightNode,
		unsigned long value
	) {
		ensureInitialized(leftNode, rightNode);
		std::size_t row = static_cast<std::size_t>(leftNode.postOrderId);
		std::size_t column = static_cast<std::size_t>(rightNode.postOrderId);
		std::size_t valueIndex = index(row, column);
		values[valueIndex] = value;
		initialized[valueIndex] = 1;
		return value;
	}

private:
	std::size_t index(std::size_t row, std::size_t column) const {
		return row * columnCount + column;
	}

	void ensureInitialized(CCTNode<NodeData>& leftNode, CCTNode<NodeData>& rightNode) {
		if(values.empty()) {
			reset(leftNode, rightNode);
			return;
		}

		std::size_t expectedRows = getOwningTreeNodeCount(leftNode);
		std::size_t expectedColumns = getOwningTreeNodeCount(rightNode);
		if(expectedRows != rowCount || expectedColumns != columnCount) {
			throw std::logic_error("TreeDistanceMemo cannot be reused across different tree pairs.");
		}
	}

	std::size_t rowCount = 0;
	std::size_t columnCount = 0;
	std::vector<unsigned long> values{};
	std::vector<unsigned char> initialized{};
};

enum class ForestDecision : unsigned char {
	TERMINAL,
	DELETE_LEFT_ROOT,
	INSERT_LEFT_ROOT,
	MATCH_WHOLE_TREE
};

inline ForestDecision chooseForestDecision(
	unsigned long deleteCandidate,
	unsigned long insertCandidate,
	unsigned long matchCandidate
) {
	if(deleteCandidate <= insertCandidate && deleteCandidate <= matchCandidate) {
		return ForestDecision::DELETE_LEFT_ROOT;
	}
	if(insertCandidate <= matchCandidate) {
		return ForestDecision::INSERT_LEFT_ROOT;
	}
	return ForestDecision::MATCH_WHOLE_TREE;
}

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
		state.deleteLeftRootStateIndex = localIndex + 1;
		states.push_back(std::move(state));

		if(currentForest.empty()) {
			states.back().deleteLeftRootStateIndex = states.size() - 1;
			break;
		}

		currentForest = deleteLeftmostTree(currentForest);
		++localIndex;
	}

	for(auto& state : states) {
		if(state.forestRoots.empty()) {
			state.removeWholeTreeStateIndex = state.deleteLeftRootStateIndex;
			continue;
		}

		auto remainingForest = removeWholeLeftTree(state.forestRoots);
		auto remainingState = std::find_if(
			states.begin(),
			states.end(),
			[&remainingForest](const EnumeratedSubforest<NodeData>& candidate) {
				return candidate.forestRoots == remainingForest;
			}
		);
		if(remainingState == states.end()) {
			throw std::logic_error("Failed to enumerate forest state after consuming the whole leftmost tree.");
		}
		state.removeWholeTreeStateIndex = static_cast<std::size_t>(std::distance(states.begin(), remainingState));
	}

	return states;
}

template <class NodeData>
unsigned long computeTreeDistanceCost(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo
);

template <class NodeData>
void appendTreeEditScript(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	std::vector<EditOperation<NodeData>>& operations
);

template <class NodeData>
void appendForestEditScript(
	std::size_t row,
	std::size_t col,
	const std::vector<EnumeratedSubforest<NodeData>>& leftStates,
	const std::vector<EnumeratedSubforest<NodeData>>& rightStates,
	const std::vector<std::vector<ForestDecision>>& decisions,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	std::vector<EditOperation<NodeData>>& operations
) {
	const ForestDecision decision = decisions[row][col];
	if(decision == ForestDecision::TERMINAL) {
		return;
	}

	if(decision == ForestDecision::DELETE_LEFT_ROOT) {
		appendForestEditScript(
			leftStates[row].deleteLeftRootStateIndex,
			col,
			leftStates,
			rightStates,
			decisions,
			context,
			treeDistanceMemo,
			operations
		);
		operations.emplace_back(EditOperation<NodeData>::REMOVE, leftStates[row].leftTreeRoot);
		return;
	}

	if(decision == ForestDecision::INSERT_LEFT_ROOT) {
		appendForestEditScript(
			row,
			rightStates[col].deleteLeftRootStateIndex,
			leftStates,
			rightStates,
			decisions,
			context,
			treeDistanceMemo,
			operations
		);
		operations.emplace_back(EditOperation<NodeData>::INSERT, nullptr, rightStates[col].leftTreeRoot);
		return;
	}

	appendTreeEditScript(
		*leftStates[row].leftTreeRoot,
		*rightStates[col].leftTreeRoot,
		context,
		treeDistanceMemo,
		operations
	);
	appendForestEditScript(
		leftStates[row].removeWholeTreeStateIndex,
		rightStates[col].removeWholeTreeStateIndex,
		leftStates,
		rightStates,
		decisions,
		context,
		treeDistanceMemo,
		operations
	);
}

template <class NodeData>
unsigned long computeForestDistanceCost(
	const std::vector<CCTNode<NodeData>*>& leftForest,
	const std::vector<CCTNode<NodeData>*>& rightForest,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	DPTable<NodeData>* outputTable = nullptr
) {
	auto leftStates = enumerateForestStates(leftForest, context, 1);
	auto rightStates = enumerateForestStates(rightForest, context, 2);
	DPTable<NodeData> localTable(leftStates.size(), rightStates.size(), 0);

	localTable.at(leftStates.size() - 1, rightStates.size() - 1) = 0;

	for(std::size_t row = leftStates.size() - 1; row-- > 0; ) {
		localTable.at(row, rightStates.size() - 1) =
			localTable.at(leftStates[row].deleteLeftRootStateIndex, rightStates.size() - 1) + costDelete();
	}
	for(std::size_t col = rightStates.size() - 1; col-- > 0; ) {
		localTable.at(leftStates.size() - 1, col) =
			localTable.at(leftStates.size() - 1, rightStates[col].deleteLeftRootStateIndex) + costInsert();
	}

	for(std::size_t row = leftStates.size() - 1; row-- > 0; ) {
		for(std::size_t col = rightStates.size() - 1; col-- > 0; ) {
			CCTNode<NodeData>* leftRoot = leftStates[row].leftTreeRoot;
			CCTNode<NodeData>* rightRoot = rightStates[col].leftTreeRoot;

			const unsigned long deleteCandidate =
				localTable.at(leftStates[row].deleteLeftRootStateIndex, col) + costDelete();
			const unsigned long insertCandidate =
				localTable.at(row, rightStates[col].deleteLeftRootStateIndex) + costInsert();
			const unsigned long matchCandidate =
				computeTreeDistanceCost(*leftRoot, *rightRoot, context, treeDistanceMemo) +
				localTable.at(leftStates[row].removeWholeTreeStateIndex, rightStates[col].removeWholeTreeStateIndex);

			switch(chooseForestDecision(deleteCandidate, insertCandidate, matchCandidate)) {
				case ForestDecision::DELETE_LEFT_ROOT:
					localTable.at(row, col) = deleteCandidate;
					break;
				case ForestDecision::INSERT_LEFT_ROOT:
					localTable.at(row, col) = insertCandidate;
					break;
				case ForestDecision::MATCH_WHOLE_TREE:
					localTable.at(row, col) = matchCandidate;
					break;
				case ForestDecision::TERMINAL:
					break;
			}
		}
	}

	unsigned long distance = localTable.at(0, 0);
	if(outputTable != nullptr) {
		*outputTable = std::move(localTable);
	}
	return distance;
}

template <class NodeData>
void reconstructForestEditScript(
	const std::vector<CCTNode<NodeData>*>& leftForest,
	const std::vector<CCTNode<NodeData>*>& rightForest,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	std::vector<EditOperation<NodeData>>& operations
) {
	auto leftStates = enumerateForestStates(leftForest, context, 1);
	auto rightStates = enumerateForestStates(rightForest, context, 2);
	DPTable<NodeData> localTable(leftStates.size(), rightStates.size(), 0);
	std::vector<std::vector<ForestDecision>> decisions(
		leftStates.size(),
		std::vector<ForestDecision>(rightStates.size(), ForestDecision::TERMINAL)
	);

	localTable.at(leftStates.size() - 1, rightStates.size() - 1) = 0;
	decisions.back().back() = ForestDecision::TERMINAL;

	for(std::size_t row = leftStates.size() - 1; row-- > 0; ) {
		localTable.at(row, rightStates.size() - 1) =
			localTable.at(leftStates[row].deleteLeftRootStateIndex, rightStates.size() - 1) + costDelete();
		decisions[row][rightStates.size() - 1] = ForestDecision::DELETE_LEFT_ROOT;
	}
	for(std::size_t col = rightStates.size() - 1; col-- > 0; ) {
		localTable.at(leftStates.size() - 1, col) =
			localTable.at(leftStates.size() - 1, rightStates[col].deleteLeftRootStateIndex) + costInsert();
		decisions[leftStates.size() - 1][col] = ForestDecision::INSERT_LEFT_ROOT;
	}

	for(std::size_t row = leftStates.size() - 1; row-- > 0; ) {
		for(std::size_t col = rightStates.size() - 1; col-- > 0; ) {
			CCTNode<NodeData>* leftRoot = leftStates[row].leftTreeRoot;
			CCTNode<NodeData>* rightRoot = rightStates[col].leftTreeRoot;

			const unsigned long deleteCandidate =
				localTable.at(leftStates[row].deleteLeftRootStateIndex, col) + costDelete();
			const unsigned long insertCandidate =
				localTable.at(row, rightStates[col].deleteLeftRootStateIndex) + costInsert();
			const unsigned long matchCandidate =
				computeTreeDistanceCost(*leftRoot, *rightRoot, context, treeDistanceMemo) +
				localTable.at(leftStates[row].removeWholeTreeStateIndex, rightStates[col].removeWholeTreeStateIndex);

			ForestDecision decision = chooseForestDecision(deleteCandidate, insertCandidate, matchCandidate);
			decisions[row][col] = decision;
			switch(decision) {
				case ForestDecision::DELETE_LEFT_ROOT:
					localTable.at(row, col) = deleteCandidate;
					break;
				case ForestDecision::INSERT_LEFT_ROOT:
					localTable.at(row, col) = insertCandidate;
					break;
				case ForestDecision::MATCH_WHOLE_TREE:
					localTable.at(row, col) = matchCandidate;
					break;
				case ForestDecision::TERMINAL:
					break;
			}
		}
	}

	appendForestEditScript(
		0,
		0,
		leftStates,
		rightStates,
		decisions,
		context,
		treeDistanceMemo,
		operations
	);
}

template <class NodeData>
TreeEditDistance<NodeData> computeForestDistance(
	const std::vector<CCTNode<NodeData>*>& leftForest,
	const std::vector<CCTNode<NodeData>*>& rightForest,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	DPTable<NodeData>* outputTable = nullptr
) {
	TreeEditDistance<NodeData> result{};
	result.distance = computeForestDistanceCost(leftForest, rightForest, context, treeDistanceMemo, outputTable);
	result.editOperations.reserve(
		getForestDeleteCost(leftForest, context) + getForestDeleteCost(rightForest, context)
	);
	reconstructForestEditScript(leftForest, rightForest, context, treeDistanceMemo, result.editOperations);
	return result;
}

template <class NodeData>
unsigned long computeTreeDistanceCost(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo
) {
	if(treeDistanceMemo.contains(leftRoot, rightRoot)) {
		return treeDistanceMemo.at(leftRoot, rightRoot);
	}

	std::vector<CCTNode<NodeData>*> leftChildren(leftRoot.children.begin(), leftRoot.children.end());
	std::vector<CCTNode<NodeData>*> rightChildren(rightRoot.children.begin(), rightRoot.children.end());
	unsigned long distance =
		costMatch(leftRoot, rightRoot) +
		computeForestDistanceCost(leftChildren, rightChildren, context, treeDistanceMemo);

	return treeDistanceMemo.set(leftRoot, rightRoot, distance);
}

template <class NodeData>
void appendTreeEditScript(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	std::vector<EditOperation<NodeData>>& operations
) {
	typename EditOperation<NodeData>::Type rootOpType =
		leftRoot.functionName == rightRoot.functionName ? EditOperation<NodeData>::MATCH : EditOperation<NodeData>::UPDATE;
	operations.emplace_back(rootOpType, &leftRoot, &rightRoot);

	std::vector<CCTNode<NodeData>*> leftChildren(leftRoot.children.begin(), leftRoot.children.end());
	std::vector<CCTNode<NodeData>*> rightChildren(rightRoot.children.begin(), rightRoot.children.end());
	reconstructForestEditScript(leftChildren, rightChildren, context, treeDistanceMemo, operations);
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
	TreeDistanceMemo<NodeData> treeDistanceMemo{vp, G};
	return computeForestDistance(std::vector<CCTNode<NodeData>*>{&vp}, std::vector<CCTNode<NodeData>*>{&G}, context, treeDistanceMemo, &T);
}

template <class NodeData>
unsigned long computeDeltaVwCost(
	CCTNode<NodeData>& v,
	CCTNode<NodeData>& rootG,
	AptedCacheContext<NodeData>& context,
	DeltaVwMemo<NodeData>& deltaVwMemo,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	DPTable<NodeData>& T
) {
	if(deltaVwMemo.contains(v)) {
		return deltaVwMemo.at(v);
	}

	for(auto* u : getTopLightNodes(v, context)) {
		if(u != nullptr) {
			computeDeltaVwCost(*u, rootG, context, deltaVwMemo, treeDistanceMemo, T);
		}
	}

	unsigned long distance = computeForestDistanceCost(
		std::vector<CCTNode<NodeData>*>{&v},
		std::vector<CCTNode<NodeData>*>{&rootG},
		context,
		treeDistanceMemo,
		&T
	);
	return deltaVwMemo.set(v, distance);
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
	TreeEditDistance<NodeData> result{};
	result.distance = computeDeltaVwCost(v, rootG, context, deltaVwMemo, treeDistanceMemo, T);
	result.editOperations.reserve(
		getForestDeleteCost(std::vector<CCTNode<NodeData>*>{&v}, context) +
		getForestDeleteCost(std::vector<CCTNode<NodeData>*>{&rootG}, context)
	);
	reconstructForestEditScript(
		std::vector<CCTNode<NodeData>*>{&v},
		std::vector<CCTNode<NodeData>*>{&rootG},
		context,
		treeDistanceMemo,
		result.editOperations
	);
	return result;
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
			if(treeDistanceMemo.empty()) {
				treeDistanceMemo.reset(*v, rootG);
			}
			computeDeltaVwCost(*v, rootG, context, deltaVwMemo, treeDistanceMemo, T);
		}
	}
}

template <class NodeData>
void computePeriod(CCTNode<NodeData>& vp, CCTNode<NodeData>& G, AptedCacheContext<NodeData>& context) {
	DeltaVwMemo<NodeData> deltaVwMemo{vp};
	TreeDistanceMemo<NodeData> treeDistanceMemo{vp, G};
	DPTable<NodeData> T{};
	TreeEditDistance<NodeData> result = computeDelta_vw(vp, G, context, deltaVwMemo, treeDistanceMemo, T);

	std::cerr << "delta_vw memoized values:\n";
	deltaVwMemo.forEach([&](CCTNode<NodeData>* node, unsigned long distance) {
		std::cerr << (node != nullptr ? node->toString() : "null") << ": " << distance << "\n";
	});

	std::cerr << "Minimal edit script:\n";
	for(const auto& operation : result.editOperations) {
		std::cerr << operation << "\n";
	}
}

template <class NodeData>
unsigned long runDeltaSinglePath(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	PathType gammaType,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& dp
) {
	// Dispatch to the path-specific single-path function chosen by the optimal strategy.
	if(gammaType == PathType::LEFT) {
		return spfL(F, G, dp);
	}
	if(gammaType == PathType::RIGHT) {
		return spfR(F, G, dp);
	}

	DeltaVwMemo<NodeData> deltaVwMemo{};
	DPTable<NodeData> periodTable{};
	TreeEditDistance<NodeData> distance = computePeriod(F, G, context, deltaVwMemo, periodTable);
	return distance.distance;
}

template <class NodeData>
unsigned long GTEDDistance(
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
				GTEDDistance(*subtree, G, S, ST, context, D);
			}
		}
		return runDeltaSinglePath(F, G, gamma.type, context, D);
	}

	D.transpose();
	unsigned long distance = GTEDDistance(G, F, ST, S, context, D);
	D.transpose();
	return distance;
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
	unsigned long distance = GTEDDistance(F, G, S, ST, context, D);
	if(D.hasRow(F) && D.hasColumn(G)) {
		D.at(F, G) = distance;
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
