#include "callingContextTree.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

template<class NodeData>
using EditOperation = Operation<CCTNode<NodeData>>;

template<class InsertCostFn, class DeleteCostFn, class UpdateCostFn>
struct AptedCostModel {
	InsertCostFn insert_cost;
	DeleteCostFn delete_cost;
	UpdateCostFn update_cost;
};

template<class InsertCostFn, class DeleteCostFn, class UpdateCostFn>
AptedCostModel(InsertCostFn, DeleteCostFn, UpdateCostFn) -> AptedCostModel<InsertCostFn, DeleteCostFn, UpdateCostFn>;

template<class NodeData, class CostModel>
concept AptedCostModelFor = requires(
	const CostModel& costModel,
	const CCTNode<NodeData>& left,
	const CCTNode<NodeData>& right
) {
	{ std::invoke(costModel.insert_cost, right) } -> std::convertible_to<unsigned long>;
	{ std::invoke(costModel.delete_cost, left) } -> std::convertible_to<unsigned long>;
	{ std::invoke(costModel.update_cost, left, right) } -> std::convertible_to<unsigned long>;
};

template <class NodeData>
inline bool sameNodeLabel(const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) {
	if(left.functionNameId != 0U && right.functionNameId != 0U) {
		return left.functionNameId == right.functionNameId;
	}
	return left.functionName == right.functionName;
}

inline constexpr auto aptedUnitInsertCost = [](const auto&) -> unsigned long {
	return 1UL;
};

inline constexpr auto aptedUnitDeleteCost = [](const auto&) -> unsigned long {
	return 1UL;
};

inline constexpr auto aptedUnitUpdateCost = [](const auto& left, const auto& right) -> unsigned long {
	return sameNodeLabel(left, right) ? 0UL : 1UL;
};

using UnitCostModel = AptedCostModel<
	decltype(aptedUnitInsertCost),
	decltype(aptedUnitDeleteCost),
	decltype(aptedUnitUpdateCost)
>;

inline constexpr UnitCostModel unitCostModel{
	aptedUnitInsertCost,
	aptedUnitDeleteCost,
	aptedUnitUpdateCost
};

struct LevenshteinFunctionNameCostModelConfig {
	unsigned long insertDeleteCost = 100UL;
	unsigned long maxUpdateCost = std::numeric_limits<unsigned long>::max();
	long double replaceThreshold = 0.5L;
};

struct PrecomputedFunctionNameUpdateCosts {
	std::unordered_map<std::string_view, std::size_t> indexByName{};
	std::vector<unsigned long> values{};
	std::size_t dimension = 0;

	unsigned long lookupByIndex(std::size_t leftIndex, std::size_t rightIndex) const {
		return values.at(leftIndex * dimension + rightIndex);
	}
};

template <class NodeData>
void assignFunctionNameIds(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree
) {
	std::unordered_map<std::string_view, unsigned int> idsByName{};
	unsigned int nextId = 1U;
	auto assignTree = [&](CCTree<NodeData>& tree) {
		for(auto it = tree.preOrderBegin(); it != tree.preOrderEnd(); ++it) {
			CCTNode<NodeData>* node = *it;
			if(node == nullptr) {
				continue;
			}
			const std::string_view name{node->functionName};
			auto [found, inserted] = idsByName.emplace(name, nextId);
			if(inserted) {
				++nextId;
			}
			node->functionNameId = found->second;
		}
	};
	assignTree(leftTree);
	assignTree(rightTree);
}

inline unsigned long computeLevenshteinDistance(std::string_view left, std::string_view right) {
	if(left.size() > right.size()) {
		std::swap(left, right);
	}

	std::vector<unsigned long> previous(right.size() + 1);
	std::vector<unsigned long> current(right.size() + 1);
	std::iota(previous.begin(), previous.end(), 0UL);

	for(std::size_t leftIndex = 0; leftIndex < left.size(); ++leftIndex) {
		current[0] = static_cast<unsigned long>(leftIndex + 1);
		for(std::size_t rightIndex = 0; rightIndex < right.size(); ++rightIndex) {
			const unsigned long substitutionCost = left[leftIndex] == right[rightIndex] ? 0UL : 1UL;
			current[rightIndex + 1] = std::min(
				{
					previous[rightIndex + 1] + 1UL,
					current[rightIndex] + 1UL,
					previous[rightIndex] + substitutionCost
				}
			);
		}
		std::swap(previous, current);
	}

	return previous.back();
}

inline unsigned long scaleNormalizedNameDistanceCost(
	unsigned long distance,
	std::size_t maxLength,
	unsigned long maxCost
) {
	if(distance == 0 || maxLength == 0 || maxCost == 0) {
		return 0UL;
	}
	return (distance * maxCost + static_cast<unsigned long>(maxLength) - 1UL) /
		static_cast<unsigned long>(maxLength);
}

inline long double computeRelativeLengthGap(std::size_t leftLength, std::size_t rightLength) {
	const std::size_t maxLength = std::max(leftLength, rightLength);
	if(maxLength == 0) {
		return 0.0L;
	}
	const std::size_t minLength = std::min(leftLength, rightLength);
	return static_cast<long double>(maxLength - minLength) / static_cast<long double>(maxLength);
}

inline unsigned long computeLevenshteinFunctionNameUpdateCost(
	std::string_view leftName,
	std::string_view rightName,
	LevenshteinFunctionNameCostModelConfig config = {}
) {
	const unsigned long insertDeleteCost = config.insertDeleteCost;
	const unsigned long replacementCost = insertDeleteCost + insertDeleteCost;
	const unsigned long maxUpdateCost =
		replacementCost == 0UL ? 0UL : std::min(config.maxUpdateCost, replacementCost - 1UL);
	const long double replaceThreshold = std::clamp(config.replaceThreshold, 0.0L, 1.0L);

	if(leftName == rightName) {
		return 0UL;
	}

	const std::size_t leftLength = leftName.size();
	const std::size_t rightLength = rightName.size();
	const std::size_t maxLength = std::max(leftLength, rightLength);
	const long double lengthGapRatio = computeRelativeLengthGap(leftLength, rightLength);
	if(lengthGapRatio >= replaceThreshold) {
		return replacementCost;
	}

	const unsigned long distance = computeLevenshteinDistance(leftName, rightName);
	const long double normalizedDistance =
		maxLength == 0 ? 0.0L : static_cast<long double>(distance) / static_cast<long double>(maxLength);
	if(normalizedDistance >= replaceThreshold) {
		return replacementCost;
	}
	if(maxUpdateCost == 0UL || replaceThreshold <= 0.0L) {
		return replacementCost;
	}

	const long double scaledDistance =
		(normalizedDistance / replaceThreshold) * static_cast<long double>(maxUpdateCost);
	return std::min(
		maxUpdateCost,
		static_cast<unsigned long>(std::ceil(scaledDistance))
	);
}

inline auto makeLevenshteinFunctionNameCostModel(
	LevenshteinFunctionNameCostModelConfig config = {}
) {
	const unsigned long insertDeleteCost = config.insertDeleteCost;

	return AptedCostModel{
		[insertDeleteCost](const auto&) -> unsigned long {
			return insertDeleteCost;
		},
		[insertDeleteCost](const auto&) -> unsigned long {
			return insertDeleteCost;
		},
		[config](const auto& left, const auto& right) -> unsigned long {
			return computeLevenshteinFunctionNameUpdateCost(
				std::string_view{left.functionName},
				std::string_view{right.functionName},
				config
			);
		}
	};
}

template <class NodeData>
void collectUniqueFunctionNames(
	CCTree<NodeData>& tree,
	std::unordered_map<std::string_view, std::size_t>& indexByName,
	std::vector<std::string_view>& names
) {
	for(auto it = tree.preOrderBegin(); it != tree.preOrderEnd(); ++it) {
		CCTNode<NodeData>* node = *it;
		if(node == nullptr) {
			continue;
		}

		const std::string_view name{node->functionName};
		if(indexByName.contains(name)) {
			continue;
		}
		indexByName.emplace(name, names.size());
		names.push_back(name);
	}
}

template <class NodeData>
std::vector<std::size_t> buildFunctionNameIndexByPostOrder(
	CCTree<NodeData>& tree,
	const PrecomputedFunctionNameUpdateCosts& table
) {
	std::vector<std::size_t> nameIndexByPostOrder(tree.getNumberOfNodes(), 0U);
	for(auto it = tree.postOrderBegin(); it != tree.postOrderEnd(); ++it) {
		CCTNode<NodeData>* node = *it;
		if(node == nullptr) {
			continue;
		}
		const auto nameIt = table.indexByName.find(std::string_view{node->functionName});
		if(nameIt == table.indexByName.end()) {
			throw std::out_of_range("Missing precomputed Levenshtein cost for function name.");
		}
		nameIndexByPostOrder[node->postOrderId] = nameIt->second;
	}
	return nameIndexByPostOrder;
}

template <class NodeData>
PrecomputedFunctionNameUpdateCosts precomputeLevenshteinFunctionNameUpdateCosts(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree,
	LevenshteinFunctionNameCostModelConfig config = {}
) {
	PrecomputedFunctionNameUpdateCosts table{};
	std::vector<std::string_view> names{};
	collectUniqueFunctionNames(leftTree, table.indexByName, names);
	collectUniqueFunctionNames(rightTree, table.indexByName, names);

	table.dimension = names.size();
	table.values.assign(table.dimension * table.dimension, 0UL);
	for(std::size_t leftIndex = 0; leftIndex < table.dimension; ++leftIndex) {
		table.values[leftIndex * table.dimension + leftIndex] = 0UL;
		for(std::size_t rightIndex = leftIndex + 1; rightIndex < table.dimension; ++rightIndex) {
			const unsigned long cost = computeLevenshteinFunctionNameUpdateCost(
				names[leftIndex],
				names[rightIndex],
				config
			);
			table.values[leftIndex * table.dimension + rightIndex] = cost;
			table.values[rightIndex * table.dimension + leftIndex] = cost;
		}
	}

	return table;
}

template <class NodeData>
auto makeLevenshteinFunctionNameCostModel(
	CCTree<NodeData>& leftTree,
	CCTree<NodeData>& rightTree,
	LevenshteinFunctionNameCostModelConfig config = {}
) {
	const unsigned long insertDeleteCost = config.insertDeleteCost;
	leftTree.assignPostOrderIds();
	rightTree.assignPostOrderIds();
	auto precomputedCosts = std::make_shared<PrecomputedFunctionNameUpdateCosts>(
		precomputeLevenshteinFunctionNameUpdateCosts(leftTree, rightTree, config)
	);
	auto leftNameIndexByPostOrder = std::make_shared<std::vector<std::size_t>>(
		buildFunctionNameIndexByPostOrder(leftTree, *precomputedCosts)
	);
	auto rightNameIndexByPostOrder = std::make_shared<std::vector<std::size_t>>(
		buildFunctionNameIndexByPostOrder(rightTree, *precomputedCosts)
	);

	return AptedCostModel{
		[insertDeleteCost](const auto&) -> unsigned long {
			return insertDeleteCost;
		},
		[insertDeleteCost](const auto&) -> unsigned long {
			return insertDeleteCost;
		},
		[precomputedCosts, leftNameIndexByPostOrder, rightNameIndexByPostOrder](
			const auto& left,
			const auto& right
		) -> unsigned long {
			// The inner TED loops call update_cost extremely often. Looking up function
			// names in an unordered_map<string_view,...> here still hashes and compares
			// strings on every call, which dominated runtime. We precompute one stable
			// name id per node (indexed by postorder) so the hot path becomes a single
			// matrix lookup into the already precomputed rename-cost table.
			const std::size_t leftIndex = leftNameIndexByPostOrder->at(left.postOrderId);
			const std::size_t rightIndex = rightNameIndexByPostOrder->at(right.postOrderId);
			return precomputedCosts->lookupByIndex(leftIndex, rightIndex);
		}
	};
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

// Encoded strategy table for full APTED all-path strategy.
//
// Each cell stores a single integer path id using the Java APTED convention:
// - Sign encodes LEFT path (< 0 means LEFT, > 0 means RIGHT/INNER)
// - Magnitude encodes selected path leaf preL id + 1
// - Values in [1, pathIdOffset] belong to F (left tree)
// - Values in [pathIdOffset + 1, pathIdOffset + |G|] belong to G (right tree)
//
// RIGHT vs INNER is decoded later from subtree boundaries:
// a positive path id that equals rightmost leaf preL of current subtree is RIGHT,
// otherwise it is INNER.
struct EncodedAptedStrategyTable {
	int leftSize = 0;
	int rightSize = 0;
	std::vector<int> data{};

	EncodedAptedStrategyTable() = default;

	EncodedAptedStrategyTable(int leftSizeValue, int rightSizeValue) {
		reset(leftSizeValue, rightSizeValue);
	}

	void reset(int leftSizeValue, int rightSizeValue) {
		leftSize = leftSizeValue;
		rightSize = rightSizeValue;
		data.assign(static_cast<std::size_t>(leftSize) * static_cast<std::size_t>(rightSize), 0);
	}

	int& at(int leftPreL, int rightPreL) {
		return data.at(static_cast<std::size_t>(leftPreL) * static_cast<std::size_t>(rightSize) + static_cast<std::size_t>(rightPreL));
	}

	const int& at(int leftPreL, int rightPreL) const {
		return data.at(static_cast<std::size_t>(leftPreL) * static_cast<std::size_t>(rightSize) + static_cast<std::size_t>(rightPreL));
	}

	int* rowData(int leftPreL) {
		return data.data() + static_cast<std::size_t>(leftPreL) * static_cast<std::size_t>(rightSize);
	}

	const int* rowData(int leftPreL) const {
		return data.data() + static_cast<std::size_t>(leftPreL) * static_cast<std::size_t>(rightSize);
	}
};

struct EncodedAptedPathDescriptor {
	Side side = Side::IN_F;
	PathType type = PathType::INNER;
	int leafPreL = -1;
	int encodedPathId = 0;
};

inline int encodeAptedPathId(int leafPreL, PathType pathType, Side side, int pathIdOffset) {
	if(leafPreL < 0) {
		throw std::invalid_argument("Cannot encode APTED path id for negative preL.");
	}

	int ownerOffset = side == Side::IN_G ? pathIdOffset : 0;
	int encoded = leafPreL + ownerOffset + 1;
	if(pathType == PathType::LEFT) {
		return -encoded;
	}
	return encoded;
}

inline Side decodeAptedPathSide(int encodedPathId, int pathIdOffset) {
	if(encodedPathId == 0) {
		throw std::invalid_argument("Encoded APTED path id cannot be zero.");
	}
	const int rawPathNode = std::abs(encodedPathId) - 1;
	return rawPathNode < pathIdOffset ? Side::IN_F : Side::IN_G;
}

inline PathType decodeAptedPathType(
	int encodedPathId,
	int pathIdOffset,
	int currentRootPreL,
	int currentSubtreeSize
) {
	if(encodedPathId == 0) {
		throw std::invalid_argument("Encoded APTED path id cannot be zero.");
	}

	if(encodedPathId < 0) {
		return PathType::LEFT;
	}

	int rawPathNode = std::abs(encodedPathId) - 1;
	if(rawPathNode >= pathIdOffset) {
		rawPathNode -= pathIdOffset;
	}

	const int rightmostLeafPreL = currentRootPreL + currentSubtreeSize - 1;
	if(rawPathNode == rightmostLeafPreL) {
		return PathType::RIGHT;
	}
	return PathType::INNER;
}

inline EncodedAptedPathDescriptor decodeAptedPathDescriptor(
	int encodedPathId,
	int pathIdOffset,
	int currentRootPreL,
	int currentSubtreeSize
) {
	EncodedAptedPathDescriptor descriptor{};
	descriptor.encodedPathId = encodedPathId;
	descriptor.side = decodeAptedPathSide(encodedPathId, pathIdOffset);
	descriptor.type = decodeAptedPathType(encodedPathId, pathIdOffset, currentRootPreL, currentSubtreeSize);

	int rawPathNode = std::abs(encodedPathId) - 1;
	if(descriptor.side == Side::IN_G) {
		rawPathNode -= pathIdOffset;
	}
	descriptor.leafPreL = rawPathNode;
	return descriptor;
}

template <class StrategyCost>
struct AptedStrategyRowPool {
	std::vector<std::vector<StrategyCost>> rows{};

	std::vector<StrategyCost> acquire(std::size_t width) {
		if(rows.empty()) {
			return std::vector<StrategyCost>(width, static_cast<StrategyCost>(0));
		}

		std::vector<StrategyCost> row = std::move(rows.back());
		rows.pop_back();
		if(row.size() != width) {
			row.assign(width, static_cast<StrategyCost>(0));
		}
		else {
			std::fill(row.begin(), row.end(), static_cast<StrategyCost>(0));
		}
		return row;
	}

	void release(std::vector<StrategyCost>& row) {
		if(!row.empty()) {
			std::fill(row.begin(), row.end(), static_cast<StrategyCost>(0));
		}
		rows.push_back(std::move(row));
	}
};

// Legacy strategy container kept for compatibility/debugging APIs.
// Runtime GTED no longer consumes this structure.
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
	// Legacy decomposition metrics used by utility helpers (e.g. top-light/period
	// analysis). The primary all-path strategy and GTED execution paths use
	// BoundaryPathIndexer-based metrics instead.
	unsigned long subtreeSize = 0;
	unsigned long totalDecompositionSize = 0;
	unsigned long sumSubtreeSizes = 0;
	std::array<unsigned long, 3> numberOfRelevantSubforestsByPathType = {0, 0, 0};
	bool hasSubtreeSize = false;
	bool hasTotalDecompositionSize = false;
	std::array<bool, 3> hasNumberOfRelevantSubforestsByPathType = {false, false, false};
	bool isHeavyChild = false;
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

	unsigned long maxSubtreeSize = 0;
	CCTNode<NodeData>* heavyChild = nullptr;

	for(auto* child : root.children) {
		computeAptedNodeMetrics(*child, context);
		AptedNodeCache<NodeData>& childCache = context.node(*child);
		size += childCache.subtreeSize;
		sumSubtreeSizes += childCache.sumSubtreeSizes;
		if(childCache.subtreeSize >= maxSubtreeSize) {
			heavyChild = child;
			maxSubtreeSize = childCache.subtreeSize;
		}
	}

	if(heavyChild) {
		context.node(*heavyChild).isHeavyChild = true;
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

// Legacy RTED helper retained for decomposition utilities.
// The main all-path GTED recursion uses getRelevantSubtreesForEncodedPath(...).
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
bool hasInitializedDistance(
	const DPTable<NodeData>& table,
	CCTNode<NodeData>& rowNode,
	CCTNode<NodeData>& colNode
) {
	const std::size_t rowIndex = static_cast<std::size_t>(rowNode.postOrderId);
	const std::size_t colIndex = static_cast<std::size_t>(colNode.postOrderId);
	return rowIndex < table.rows() &&
		colIndex < table.cols() &&
		table.at(rowIndex, colIndex) != DPTable<NodeData>::UNINITIALIZED;
}

template <class NodeData>
void setInitializedDistance(
	DPTable<NodeData>* table,
	CCTNode<NodeData>& rowNode,
	CCTNode<NodeData>& colNode,
	unsigned long value
) {
	if(table == nullptr) {
		return;
	}
	const std::size_t rowIndex = static_cast<std::size_t>(rowNode.postOrderId);
	const std::size_t colIndex = static_cast<std::size_t>(colNode.postOrderId);
	if(rowIndex >= table->rows() || colIndex >= table->cols()) {
		return;
	}
	table->at(rowIndex, colIndex) = value;
}

template <class NodeData>
unsigned long getInitializedDistance(
	const DPTable<NodeData>& table,
	CCTNode<NodeData>& rowNode,
	CCTNode<NodeData>& colNode
) {
	if(!hasInitializedDistance(table, rowNode, colNode)) {
		throw std::out_of_range("Missing GTED tree distance for subtree pair during script reconstruction.");
	}
	return table.at(rowNode, colNode);
}

template <class NodeData>
void collectSubtreePostOrderNodes(CCTNode<NodeData>& root, std::vector<CCTNode<NodeData>*>& out);

template <class NodeData>
void collectSubtreePreOrderNodes(CCTNode<NodeData>& root, std::deque<CCTNode<NodeData>*>& out);

template <class NodeData, class CostModel>
unsigned long costInsert(const CostModel& costModel, const CCTNode<NodeData>& node) {
	if constexpr(std::same_as<std::remove_cvref_t<CostModel>, UnitCostModel>) {
		(void)costModel;
		(void)node;
		return 1UL;
	}
	return static_cast<unsigned long>(std::invoke(costModel.insert_cost, node));
}

inline unsigned long costInsert() {
	return 1UL;
}

template <class NodeData, class CostModel>
unsigned long costDelete(const CostModel& costModel, const CCTNode<NodeData>& node) {
	if constexpr(std::same_as<std::remove_cvref_t<CostModel>, UnitCostModel>) {
		(void)costModel;
		(void)node;
		return 1UL;
	}
	return static_cast<unsigned long>(std::invoke(costModel.delete_cost, node));
}

inline unsigned long costDelete() {
	return 1UL;
}

template <class NodeData, class CostModel>
unsigned long costMatch(const CostModel& costModel, const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) {
	if constexpr(std::same_as<std::remove_cvref_t<CostModel>, UnitCostModel>) {
		(void)costModel;
		return sameNodeLabel(left, right) ? 0UL : 1UL;
	}
	return static_cast<unsigned long>(std::invoke(costModel.update_cost, left, right));
}

// Java APTED keeps the global delta table in the original (F x G) orientation
// even when the recursive decomposition temporarily executes an SPF with the
// operand order swapped. 
template <class NodeData, class CostModel>
unsigned long orientedDeleteCost(const CostModel& costModel, const CCTNode<NodeData>& node, bool treesSwapped) {
	return treesSwapped ? costInsert(costModel, node) : costDelete(costModel, node);
}

template <class NodeData, class CostModel>
unsigned long orientedInsertCost(const CostModel& costModel, const CCTNode<NodeData>& node, bool treesSwapped) {
	return treesSwapped ? costDelete(costModel, node) : costInsert(costModel, node);
}

template <class NodeData, class CostModel>
unsigned long orientedMatchCost(
	const CostModel& costModel,
	const CCTNode<NodeData>& left,
	const CCTNode<NodeData>& right,
	bool treesSwapped
) {
	return treesSwapped ? costMatch(costModel, right, left) : costMatch(costModel, left, right);
}

template <class NodeData>
unsigned long readOrientedDeltaValue(
	const DPTable<NodeData>& delta,
	CCTNode<NodeData>& leftNode,
	CCTNode<NodeData>& rightNode,
	bool treesSwapped
) {
	const CCTNode<NodeData>& rowNode = treesSwapped ? rightNode : leftNode;
	const CCTNode<NodeData>& colNode = treesSwapped ? leftNode : rightNode;
	return delta.at(
		static_cast<std::size_t>(rowNode.postOrderId),
		static_cast<std::size_t>(colNode.postOrderId)
	);
}

template <class NodeData>
void writeOrientedDeltaValue(
	DPTable<NodeData>& delta,
	CCTNode<NodeData>& leftNode,
	CCTNode<NodeData>& rightNode,
	unsigned long value,
	bool treesSwapped
) {
	const CCTNode<NodeData>& rowNode = treesSwapped ? rightNode : leftNode;
	const CCTNode<NodeData>& colNode = treesSwapped ? leftNode : rightNode;
	const std::size_t rowIndex = static_cast<std::size_t>(rowNode.postOrderId);
	const std::size_t colIndex = static_cast<std::size_t>(colNode.postOrderId);
	if(rowIndex < delta.rows() && colIndex < delta.cols()) {
		delta.at(rowIndex, colIndex) = value;
	}
}

template <class NodeData>
void setInitializedDistanceForOrientation(
	DPTable<NodeData>* table,
	CCTNode<NodeData>& leftNode,
	CCTNode<NodeData>& rightNode,
	unsigned long value,
	bool treesSwapped
) {
	if(table == nullptr) {
		return;
	}
	const CCTNode<NodeData>& rowNode = treesSwapped ? rightNode : leftNode;
	const CCTNode<NodeData>& colNode = treesSwapped ? leftNode : rightNode;
	const std::size_t rowIndex = static_cast<std::size_t>(rowNode.postOrderId);
	const std::size_t colIndex = static_cast<std::size_t>(colNode.postOrderId);
	if(rowIndex < table->rows() && colIndex < table->cols()) {
		table->at(rowIndex, colIndex) = value;
	}
}

template <class NodeData>
unsigned long costInsert(const CCTNode<NodeData>& node) {
	return costInsert(unitCostModel, node);
}

template <class NodeData>
unsigned long costDelete(const CCTNode<NodeData>& node) {
	return costDelete(unitCostModel, node);
}

template <class NodeData>
unsigned long costMatch(const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) {
	return costMatch(unitCostModel, left, right);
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

template <class NodeData, class CostModel>
TreeEditDistance<NodeData> deleteWholeTreeScript(CCTNode<NodeData>& root, const CostModel& costModel) {
	std::vector<CCTNode<NodeData>*> nodes{};
	collectSubtreePostOrderNodes(root, nodes);
	TreeEditDistance<NodeData> result{};
	for(auto* node : nodes) {
		result = appendOperation(result, EditOperation<NodeData>(EditOperation<NodeData>::REMOVE, node), costDelete(costModel, *node));
	}
	return result;
}

template <class NodeData, class CostModel>
TreeEditDistance<NodeData> insertWholeTreeScript(CCTNode<NodeData>& root, const CostModel& costModel) {
	std::deque<CCTNode<NodeData>*> nodes{};
	collectSubtreePreOrderNodes(root, nodes);
	TreeEditDistance<NodeData> result{};
	for(auto* node : nodes) {
		result = appendOperation(result, EditOperation<NodeData>(EditOperation<NodeData>::INSERT, nullptr, node), costInsert(costModel, *node));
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
class TreeScriptMemo {
public:
	TreeScriptMemo() = default;

	TreeScriptMemo(CCTNode<NodeData>& leftNode, CCTNode<NodeData>& rightNode) {
		reset(leftNode, rightNode);
	}

	void reset(CCTNode<NodeData>& leftNode, CCTNode<NodeData>& rightNode) {
		rowCount = getOwningTreeNodeCount(leftNode);
		columnCount = getOwningTreeNodeCount(rightNode);
		values = std::vector<TreeEditDistance<NodeData>>(rowCount * columnCount);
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

	const TreeEditDistance<NodeData>& at(CCTNode<NodeData>& leftNode, CCTNode<NodeData>& rightNode) const {
		std::size_t row = static_cast<std::size_t>(leftNode.postOrderId);
		std::size_t column = static_cast<std::size_t>(rightNode.postOrderId);
		if(row >= rowCount || column >= columnCount || initialized[index(row, column)] == 0) {
			throw std::out_of_range(
				"TreeScriptMemo entry not initialized for node pair: " +
				leftNode.functionName + "(" + std::to_string(leftNode.postOrderId) + "), " +
				rightNode.functionName + "(" + std::to_string(rightNode.postOrderId) + ")"
			);
		}
		return values[index(row, column)];
	}

	void set(
		CCTNode<NodeData>& leftNode,
		CCTNode<NodeData>& rightNode,
		TreeEditDistance<NodeData> value
	) {
		ensureInitialized(leftNode, rightNode);
		std::size_t row = static_cast<std::size_t>(leftNode.postOrderId);
		std::size_t column = static_cast<std::size_t>(rightNode.postOrderId);
		std::size_t valueIndex = index(row, column);
		values[valueIndex] = std::move(value);
		initialized[valueIndex] = 1;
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
			throw std::logic_error("TreeScriptMemo cannot be reused across different tree pairs.");
		}
	}

	std::size_t rowCount = 0;
	std::size_t columnCount = 0;
	std::vector<TreeEditDistance<NodeData>> values{};
	std::vector<unsigned char> initialized{};
};

template <class NodeData>
TreeEditDistance<NodeData> invertTreeEditDistance(const TreeEditDistance<NodeData>& distance) {
	TreeEditDistance<NodeData> inverted{};
	inverted.distance = distance.distance;
	inverted.editOperations.reserve(distance.editOperations.size());
	for(auto it = distance.editOperations.rbegin(); it != distance.editOperations.rend(); ++it) {
		switch(it->type) {
			case EditOperation<NodeData>::REMOVE:
				inverted.editOperations.emplace_back(EditOperation<NodeData>::INSERT, nullptr, it->arg1);
				break;
			case EditOperation<NodeData>::INSERT:
				inverted.editOperations.emplace_back(EditOperation<NodeData>::REMOVE, it->arg2, nullptr);
				break;
			case EditOperation<NodeData>::UPDATE:
				inverted.editOperations.emplace_back(EditOperation<NodeData>::UPDATE, it->arg2, it->arg1);
				break;
			case EditOperation<NodeData>::MATCH:
				inverted.editOperations.emplace_back(EditOperation<NodeData>::MATCH, it->arg2, it->arg1);
				break;
		}
	}
	return inverted;
}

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
		// This mirrors Java NodeIndexer descSizesTmp/currentDescSizes.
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

			// Java NodeIndexer logic:
			// - First child continues the parent's left path, others contribute full keyroot cost.
			if(childIndex == 0) {
				krSizesSum += childMetrics.krSizesSum;
				nodeType_L[childPreL] = true;
			}
			else {
				krSizesSum += childMetrics.krSizesSum + static_cast<unsigned long>(childMetrics.subtreeSize);
			}

			// Symmetric logic for right paths in reverse order.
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
		// Equivalent to Java NodeIndexer:
		// preL_to_desc_sum = ((s * (s + 3)) / 2) - currentDescSizes, where s=subtree size.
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
			// Count leftmost-child leaves and rightmost-child leaves.
			// This mirrors Java NodeIndexer counters used by APTED to select
			// traversal direction in strategy computation.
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

// Full APTED all-path strategy computation (Information Systems 2016, Algorithm 1).
//
// This implementation follows Java APTED computeOptStrategy_postL/postR structure:
// - strategy table stores encoded path ids (not LRH-only choices)
// - temporary cost rows are released early and reused for unrelated subtrees
//   to reduce peak memory during strategy computation
// - row pooling mirrors rowsToReuse_* stacks in Java implementation
template <class NodeData>
EncodedAptedStrategyTable computeOptStrategy_postL(
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer
) {
	using StrategyCost = long long;
	const StrategyCost INF = std::numeric_limits<StrategyCost>::max() / 4;

	const int size1 = leftIndexer.getSize();
	const int size2 = rightIndexer.getSize();
	EncodedAptedStrategyTable strategy(size1, size2);

	std::vector<std::vector<StrategyCost>> cost1L(static_cast<std::size_t>(size1));
	std::vector<std::vector<StrategyCost>> cost1R(static_cast<std::size_t>(size1));
	std::vector<std::vector<StrategyCost>> cost1I(static_cast<std::size_t>(size1));

	std::vector<StrategyCost> cost2L(static_cast<std::size_t>(size2), 0);
	std::vector<StrategyCost> cost2R(static_cast<std::size_t>(size2), 0);
	std::vector<StrategyCost> cost2I(static_cast<std::size_t>(size2), 0);
	std::vector<int> cost2Path(static_cast<std::size_t>(size2), 0);
	const std::vector<StrategyCost> leafRow(static_cast<std::size_t>(size2), 0);

	AptedStrategyRowPool<StrategyCost> rowsToReuseL{};
	AptedStrategyRowPool<StrategyCost> rowsToReuseR{};
	AptedStrategyRowPool<StrategyCost> rowsToReuseI{};

	const int pathIdOffset = size1;

	for(int vPostL = 0; vPostL < size1; ++vPostL) {
		const int vPreL = leftIndexer.postL_to_preL[vPostL];
		const bool isLeafV = leftIndexer.isLeaf(vPreL);
		const int parentVPreL = leftIndexer.parents[vPreL];
		const int parentVPostL = parentVPreL >= 0 ? leftIndexer.preL_to_postL[parentVPreL] : -1;

		const int sizeV = leftIndexer.sizes[vPreL];
		const int leftPathVLeafPreL = leftIndexer.preR_to_preL[leftIndexer.preL_to_preR[vPreL] + sizeV - 1];
		const int rightPathVLeafPreL = vPreL + sizeV - 1;
		const StrategyCost krSumV = static_cast<StrategyCost>(leftIndexer.preL_to_kr_sum[vPreL]);
		const StrategyCost revKrSumV = static_cast<StrategyCost>(leftIndexer.preL_to_rev_kr_sum[vPreL]);
		const StrategyCost descSumV = static_cast<StrategyCost>(leftIndexer.preL_to_desc_sum[vPreL]);

		int* strategyRowV = strategy.rowData(vPreL);

		// Leaf rows start with raw preL pointers for INNER-path propagation.
		// This mirrors Java strategypointer_v initialisation. During the loop each
		// entry is overwritten with a final encoded path id for (v, w).
		if(isLeafV) {
			for(int i = 0; i < size2; ++i) {
				const int rightPreL = rightIndexer.postL_to_preL[i];
				strategyRowV[rightPreL] = vPreL;
			}
		}

		if(!isLeafV && cost1L[vPostL].empty()) {
			cost1L[vPostL] = rowsToReuseL.acquire(static_cast<std::size_t>(size2));
			cost1R[vPostL] = rowsToReuseR.acquire(static_cast<std::size_t>(size2));
			cost1I[vPostL] = rowsToReuseI.acquire(static_cast<std::size_t>(size2));
		}

		const std::vector<StrategyCost>* costLRowV = isLeafV ? &leafRow : &cost1L[vPostL];
		const std::vector<StrategyCost>* costRRowV = isLeafV ? &leafRow : &cost1R[vPostL];
		const std::vector<StrategyCost>* costIRowV = isLeafV ? &leafRow : &cost1I[vPostL];

		std::vector<StrategyCost>* costLRowParentV = nullptr;
		std::vector<StrategyCost>* costRRowParentV = nullptr;
		std::vector<StrategyCost>* costIRowParentV = nullptr;
		int* strategyRowParentV = nullptr;

		if(parentVPreL >= 0 && cost1L[parentVPostL].empty()) {
			cost1L[parentVPostL] = rowsToReuseL.acquire(static_cast<std::size_t>(size2));
			cost1R[parentVPostL] = rowsToReuseR.acquire(static_cast<std::size_t>(size2));
			cost1I[parentVPostL] = rowsToReuseI.acquire(static_cast<std::size_t>(size2));
		}
		if(parentVPreL >= 0) {
			costLRowParentV = &cost1L[parentVPostL];
			costRRowParentV = &cost1R[parentVPostL];
			costIRowParentV = &cost1I[parentVPostL];
			strategyRowParentV = strategy.rowData(parentVPreL);
		}

		std::fill(cost2L.begin(), cost2L.end(), 0);
		std::fill(cost2R.begin(), cost2R.end(), 0);
		std::fill(cost2I.begin(), cost2I.end(), 0);
		std::fill(cost2Path.begin(), cost2Path.end(), 0);

		for(int wPostL = 0; wPostL < size2; ++wPostL) {
			const int wPreL = rightIndexer.postL_to_preL[wPostL];
			const int parentWPreL = rightIndexer.parents[wPreL];
			const int parentWPostL = parentWPreL >= 0 ? rightIndexer.preL_to_postL[parentWPreL] : -1;
			const int sizeW = rightIndexer.sizes[wPreL];

			if(rightIndexer.isLeaf(wPreL)) {
				cost2L[wPostL] = 0;
				cost2R[wPostL] = 0;
				cost2I[wPostL] = 0;
				cost2Path[wPostL] = wPreL;
			}

			StrategyCost minCost = INF;
			int strategyPath = encodeAptedPathId(vPreL, PathType::INNER, Side::IN_F, pathIdOffset);

			if(sizeV <= 1 || sizeW <= 1) {
				minCost = static_cast<StrategyCost>(std::max(sizeV, sizeW));
			}
			else {
				StrategyCost tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.preL_to_kr_sum[wPreL]) + (*costLRowV)[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(leftPathVLeafPreL, PathType::LEFT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.preL_to_rev_kr_sum[wPreL]) + (*costRRowV)[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(rightPathVLeafPreL, PathType::RIGHT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.preL_to_desc_sum[wPreL]) + (*costIRowV)[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(strategyRowV[wPreL], PathType::INNER, Side::IN_F, pathIdOffset);
				}

				const int leftPathWLeafPreL = rightIndexer.preR_to_preL[rightIndexer.preL_to_preR[wPreL] + sizeW - 1];
				tmpCost = static_cast<StrategyCost>(sizeW) * krSumV + cost2L[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(leftPathWLeafPreL, PathType::LEFT, Side::IN_G, pathIdOffset);
				}

				const int rightPathWLeafPreL = wPreL + sizeW - 1;
				tmpCost = static_cast<StrategyCost>(sizeW) * revKrSumV + cost2R[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(rightPathWLeafPreL, PathType::RIGHT, Side::IN_G, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeW) * descSumV + cost2I[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(cost2Path[wPostL], PathType::INNER, Side::IN_G, pathIdOffset);
				}
			}

			if(parentVPreL >= 0) {
				(*costRRowParentV)[wPostL] += minCost;
				const StrategyCost tmpCost = (*costIRowV)[wPostL] - minCost;
				if(tmpCost < (*costIRowParentV)[wPostL]) {
					(*costIRowParentV)[wPostL] = tmpCost;
					strategyRowParentV[wPreL] = strategyRowV[wPreL];
				}
				if(leftIndexer.nodeType_R[vPreL]) {
					(*costIRowParentV)[wPostL] += (*costRRowParentV)[wPostL];
					(*costRRowParentV)[wPostL] += (*costRRowV)[wPostL] - minCost;
				}
				if(leftIndexer.nodeType_L[vPreL]) {
					(*costLRowParentV)[wPostL] += (*costLRowV)[wPostL];
				}
				else {
					(*costLRowParentV)[wPostL] += minCost;
				}
			}

			if(parentWPreL >= 0) {
				cost2R[parentWPostL] += minCost;
				const StrategyCost tmpCost = cost2I[wPostL] - minCost;
				if(tmpCost < cost2I[parentWPostL]) {
					cost2I[parentWPostL] = tmpCost;
					cost2Path[parentWPostL] = cost2Path[wPostL];
				}
				if(rightIndexer.nodeType_R[wPreL]) {
					cost2I[parentWPostL] += cost2R[parentWPostL];
					cost2R[parentWPostL] += cost2R[wPostL] - minCost;
				}
				if(rightIndexer.nodeType_L[wPreL]) {
					cost2L[parentWPostL] += cost2L[wPostL];
				}
				else {
					cost2L[parentWPostL] += minCost;
				}
			}

			strategyRowV[wPreL] = strategyPath;
		}

		// Early memory release: once row v is fully propagated to its parent it
		// is no longer needed. Releasing here mirrors Java rowsToReuse_* stacks.
		if(!isLeafV) {
			rowsToReuseL.release(cost1L[vPostL]);
			rowsToReuseR.release(cost1R[vPostL]);
			rowsToReuseI.release(cost1I[vPostL]);
		}
	}

	return strategy;
}

template <class NodeData>
EncodedAptedStrategyTable computeOptStrategy_postR(
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer
) {
	using StrategyCost = long long;
	const StrategyCost INF = std::numeric_limits<StrategyCost>::max() / 4;

	const int size1 = leftIndexer.getSize();
	const int size2 = rightIndexer.getSize();
	EncodedAptedStrategyTable strategy(size1, size2);

	std::vector<std::vector<StrategyCost>> cost1L(static_cast<std::size_t>(size1));
	std::vector<std::vector<StrategyCost>> cost1R(static_cast<std::size_t>(size1));
	std::vector<std::vector<StrategyCost>> cost1I(static_cast<std::size_t>(size1));

	std::vector<StrategyCost> cost2L(static_cast<std::size_t>(size2), 0);
	std::vector<StrategyCost> cost2R(static_cast<std::size_t>(size2), 0);
	std::vector<StrategyCost> cost2I(static_cast<std::size_t>(size2), 0);
	std::vector<int> cost2Path(static_cast<std::size_t>(size2), 0);
	const std::vector<StrategyCost> leafRow(static_cast<std::size_t>(size2), 0);

	AptedStrategyRowPool<StrategyCost> rowsToReuseL{};
	AptedStrategyRowPool<StrategyCost> rowsToReuseR{};
	AptedStrategyRowPool<StrategyCost> rowsToReuseI{};

	const int pathIdOffset = size1;

	for(int vPreL = size1 - 1; vPreL >= 0; --vPreL) {
		const bool isLeafV = leftIndexer.isLeaf(vPreL);
		const int parentVPreL = leftIndexer.parents[vPreL];
		const int sizeV = leftIndexer.sizes[vPreL];
		const int leftPathVLeafPreL = leftIndexer.preR_to_preL[leftIndexer.preL_to_preR[vPreL] + sizeV - 1];
		const int rightPathVLeafPreL = vPreL + sizeV - 1;
		const StrategyCost krSumV = static_cast<StrategyCost>(leftIndexer.preL_to_kr_sum[vPreL]);
		const StrategyCost revKrSumV = static_cast<StrategyCost>(leftIndexer.preL_to_rev_kr_sum[vPreL]);
		const StrategyCost descSumV = static_cast<StrategyCost>(leftIndexer.preL_to_desc_sum[vPreL]);

		int* strategyRowV = strategy.rowData(vPreL);

		if(isLeafV) {
			for(int i = 0; i < size2; ++i) {
				strategyRowV[i] = vPreL;
			}
		}

		if(!isLeafV && cost1L[vPreL].empty()) {
			cost1L[vPreL] = rowsToReuseL.acquire(static_cast<std::size_t>(size2));
			cost1R[vPreL] = rowsToReuseR.acquire(static_cast<std::size_t>(size2));
			cost1I[vPreL] = rowsToReuseI.acquire(static_cast<std::size_t>(size2));
		}

		const std::vector<StrategyCost>* costLRowV = isLeafV ? &leafRow : &cost1L[vPreL];
		const std::vector<StrategyCost>* costRRowV = isLeafV ? &leafRow : &cost1R[vPreL];
		const std::vector<StrategyCost>* costIRowV = isLeafV ? &leafRow : &cost1I[vPreL];

		std::vector<StrategyCost>* costLRowParentV = nullptr;
		std::vector<StrategyCost>* costRRowParentV = nullptr;
		std::vector<StrategyCost>* costIRowParentV = nullptr;
		int* strategyRowParentV = nullptr;
		if(parentVPreL >= 0 && cost1L[parentVPreL].empty()) {
			cost1L[parentVPreL] = rowsToReuseL.acquire(static_cast<std::size_t>(size2));
			cost1R[parentVPreL] = rowsToReuseR.acquire(static_cast<std::size_t>(size2));
			cost1I[parentVPreL] = rowsToReuseI.acquire(static_cast<std::size_t>(size2));
		}
		if(parentVPreL >= 0) {
			costLRowParentV = &cost1L[parentVPreL];
			costRRowParentV = &cost1R[parentVPreL];
			costIRowParentV = &cost1I[parentVPreL];
			strategyRowParentV = strategy.rowData(parentVPreL);
		}

		std::fill(cost2L.begin(), cost2L.end(), 0);
		std::fill(cost2R.begin(), cost2R.end(), 0);
		std::fill(cost2I.begin(), cost2I.end(), 0);
		std::fill(cost2Path.begin(), cost2Path.end(), 0);

		for(int wPreL = size2 - 1; wPreL >= 0; --wPreL) {
			const int sizeW = rightIndexer.sizes[wPreL];
			if(rightIndexer.isLeaf(wPreL)) {
				cost2L[wPreL] = 0;
				cost2R[wPreL] = 0;
				cost2I[wPreL] = 0;
				cost2Path[wPreL] = wPreL;
			}

			StrategyCost minCost = INF;
			int strategyPath = encodeAptedPathId(vPreL, PathType::INNER, Side::IN_F, pathIdOffset);

			if(sizeV <= 1 || sizeW <= 1) {
				minCost = static_cast<StrategyCost>(std::max(sizeV, sizeW));
			}
			else {
				StrategyCost tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.preL_to_kr_sum[wPreL]) + (*costLRowV)[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(leftPathVLeafPreL, PathType::LEFT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.preL_to_rev_kr_sum[wPreL]) + (*costRRowV)[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(rightPathVLeafPreL, PathType::RIGHT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.preL_to_desc_sum[wPreL]) + (*costIRowV)[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(strategyRowV[wPreL], PathType::INNER, Side::IN_F, pathIdOffset);
				}

				const int leftPathWLeafPreL = rightIndexer.preR_to_preL[rightIndexer.preL_to_preR[wPreL] + sizeW - 1];
				tmpCost = static_cast<StrategyCost>(sizeW) * krSumV + cost2L[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(leftPathWLeafPreL, PathType::LEFT, Side::IN_G, pathIdOffset);
				}

				const int rightPathWLeafPreL = wPreL + sizeW - 1;
				tmpCost = static_cast<StrategyCost>(sizeW) * revKrSumV + cost2R[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(rightPathWLeafPreL, PathType::RIGHT, Side::IN_G, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeW) * descSumV + cost2I[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(cost2Path[wPreL], PathType::INNER, Side::IN_G, pathIdOffset);
				}
			}

			if(parentVPreL >= 0) {
				(*costLRowParentV)[wPreL] += minCost;
				const StrategyCost tmpCost = (*costIRowV)[wPreL] - minCost;
				if(tmpCost < (*costIRowParentV)[wPreL]) {
					(*costIRowParentV)[wPreL] = tmpCost;
					strategyRowParentV[wPreL] = strategyRowV[wPreL];
				}
				if(leftIndexer.nodeType_L[vPreL]) {
					(*costIRowParentV)[wPreL] += (*costLRowParentV)[wPreL];
					(*costLRowParentV)[wPreL] += (*costLRowV)[wPreL] - minCost;
				}
				if(leftIndexer.nodeType_R[vPreL]) {
					(*costRRowParentV)[wPreL] += (*costRRowV)[wPreL];
				}
				else {
					(*costRRowParentV)[wPreL] += minCost;
				}
			}

			const int parentWPreL = rightIndexer.parents[wPreL];
			if(parentWPreL >= 0) {
				cost2L[parentWPreL] += minCost;
				const StrategyCost tmpCost = cost2I[wPreL] - minCost;
				if(tmpCost < cost2I[parentWPreL]) {
					cost2I[parentWPreL] = tmpCost;
					cost2Path[parentWPreL] = cost2Path[wPreL];
				}
				if(rightIndexer.nodeType_L[wPreL]) {
					cost2I[parentWPreL] += cost2L[parentWPreL];
					cost2L[parentWPreL] += cost2L[wPreL] - minCost;
				}
				if(rightIndexer.nodeType_R[wPreL]) {
					cost2R[parentWPreL] += cost2R[wPreL];
				}
				else {
					cost2R[parentWPreL] += minCost;
				}
			}

			strategyRowV[wPreL] = strategyPath;
		}

		if(!isLeafV) {
			rowsToReuseL.release(cost1L[vPreL]);
			rowsToReuseR.release(cost1R[vPreL]);
			rowsToReuseI.release(cost1I[vPreL]);
		}
	}

	return strategy;
}

template <class NodeData>
EncodedAptedStrategyTable computeOptStrategy_allPaths(
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer
) {
	// Heuristic from APTED (Section 5.3): use postL strategy when the tree has
	// fewer leftmost-child leaves than rightmost-child leaves, otherwise postR.
	if(leftIndexer.lchl < leftIndexer.rchl) {
		return computeOptStrategy_postL(leftIndexer, rightIndexer);
	}
	return computeOptStrategy_postR(leftIndexer, rightIndexer);
}

template <class NodeData, class CostModel>
EncodedAptedStrategyTable getOptimalStrategyAllPaths(
	CCTree<NodeData>& F,
	CCTree<NodeData>& G,
	const CostModel& costModel
) {
	BoundaryPathIndexer<NodeData> leftIndexer(*F.getActualRootNode(), costModel);
	BoundaryPathIndexer<NodeData> rightIndexer(*G.getActualRootNode(), costModel);
	return computeOptStrategy_allPaths(leftIndexer, rightIndexer);
}

template <class NodeData>
EncodedAptedStrategyTable getOptimalStrategyAllPaths(CCTree<NodeData>& F, CCTree<NodeData>& G) {
	return getOptimalStrategyAllPaths(F, G, unitCostModel);
}

template <class NodeData>
Choice decodeLegacyChoiceFromEncodedPath(
	int encodedPathId,
	const EncodedAptedStrategyTable& strategy,
	int leftRootPreL,
	int rightRootPreL,
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer
) {
	const Side side = decodeAptedPathSide(encodedPathId, strategy.leftSize);
	const PathType type = side == Side::IN_F
		? decodeAptedPathType(encodedPathId, strategy.leftSize, leftRootPreL, leftIndexer.sizes[leftRootPreL])
		: decodeAptedPathType(encodedPathId, strategy.leftSize, rightRootPreL, rightIndexer.sizes[rightRootPreL]);

	// Legacy StrategyArrays used to carry a synthetic strategy "cost" value from the
	// LRH recurrence. The all-path strategy table does not expose that metric, so
	// compatibility projection keeps side/path information and uses zero cost.
	return Choice{side, type, 0UL};
}

// Legacy compatibility shim:
// Older utilities (for example strategy debugging examples) expect StrategyArrays
// produced by getOptimalStrategy(F, G, ...). The distance algorithm no longer uses
// that structure and now consumes EncodedAptedStrategyTable directly.
//
// This shim projects the encoded all-path strategy back into STR[postOrderF][postOrderG]
// so existing readers continue to compile. LF/RF/IF/LG/RG/IG no longer drive GTED
// and remain zero-initialized here.
template <class NodeData>
StrategyArrays getOptimalStrategy(CCTree<NodeData> &F, CCTree<NodeData> &G, AptedCacheContext<NodeData>& context) {
	(void)context;
	F.assignPostOrderIds();
	G.assignPostOrderIds();

	const EncodedAptedStrategyTable encodedStrategy = getOptimalStrategyAllPaths(F, G, unitCostModel);
	BoundaryPathIndexer<NodeData> leftIndexer(*F.getActualRootNode(), unitCostModel);
	BoundaryPathIndexer<NodeData> rightIndexer(*G.getActualRootNode(), unitCostModel);
	StrategyArrays legacyStrategy(F.getNumberOfNodes(), G.getNumberOfNodes());

	for(int leftPreL = 0; leftPreL < leftIndexer.getSize(); ++leftPreL) {
		CCTNode<NodeData>* leftNode = leftIndexer.preL_to_node[leftPreL];
		for(int rightPreL = 0; rightPreL < rightIndexer.getSize(); ++rightPreL) {
			CCTNode<NodeData>* rightNode = rightIndexer.preL_to_node[rightPreL];
			const int encodedPathId = encodedStrategy.at(leftPreL, rightPreL);
			legacyStrategy.STR.at(leftNode->postOrderId).at(rightNode->postOrderId) =
				decodeLegacyChoiceFromEncodedPath(
					encodedPathId,
					encodedStrategy,
					leftPreL,
					rightPreL,
					leftIndexer,
					rightIndexer
				);
		}
	}

	return legacyStrategy;
}

template <class NodeData>
StrategyArrays getOptimalStrategy(CCTree<NodeData> &F, CCTree<NodeData> &G) {
	AptedCacheContext<NodeData> context;
	return getOptimalStrategy(F, G, context);
}

template <class NodeData, class CostModel>
unsigned long getBoundaryDeltaValue(
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	int leftPreL,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	int rightPreL,
	const DPTable<NodeData>& delta,
	const CostModel& costModel,
	bool treesSwapped = false
) {
	// APTED boundary delta represents the cost of editing the forests below both roots.
	// For single-node subtrees this is not "size - 1" under custom costs; it is the
	// accumulated subtree insert/delete cost without the root operation.
	if(leftIndexer.sizes[leftPreL] == 1 && rightIndexer.sizes[rightPreL] == 1) {
		return 0UL;
	}
	if(leftIndexer.sizes[leftPreL] == 1) {
		const CCTNode<NodeData>& rightRoot = *rightIndexer.preL_to_node[rightPreL];
		return treesSwapped
			? rightIndexer.preL_to_sumDelCost[rightPreL] - costDelete(costModel, rightRoot)
			: rightIndexer.preL_to_sumInsCost[rightPreL] - costInsert(costModel, rightRoot);
	}
	if(rightIndexer.sizes[rightPreL] == 1) {
		const CCTNode<NodeData>& leftRoot = *leftIndexer.preL_to_node[leftPreL];
		return treesSwapped
			? leftIndexer.preL_to_sumInsCost[leftPreL] - costInsert(costModel, leftRoot)
			: leftIndexer.preL_to_sumDelCost[leftPreL] - costDelete(costModel, leftRoot);
	}

	CCTNode<NodeData>* leftNode = leftIndexer.preL_to_node[leftPreL];
	CCTNode<NodeData>* rightNode = rightIndexer.preL_to_node[rightPreL];
	const CCTNode<NodeData>& rowNode = treesSwapped ? *rightNode : *leftNode;
	const CCTNode<NodeData>& colNode = treesSwapped ? *leftNode : *rightNode;
	const bool hasEntry =
		static_cast<std::size_t>(rowNode.postOrderId) < delta.rows() &&
		static_cast<std::size_t>(colNode.postOrderId) < delta.cols();
	if(!hasEntry) {
		throw std::out_of_range("Boundary-path delta table is not bound for a subtree pair.");
	}
	return readOrientedDeltaValue(delta, *leftNode, *rightNode, treesSwapped);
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

template <class NodeData, class CostModel>
TreeEditDistance<NodeData> buildFallbackBoundaryScript(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	const CostModel& costModel
);

template <class NodeData>
void appendStoredBoundaryTreeScript(
	TreeScriptMemo<NodeData>& scriptMemo,
	CCTNode<NodeData>& leftNode,
	CCTNode<NodeData>& rightNode,
	AptedCacheContext<NodeData>& context,
	const auto& costModel,
	std::vector<EditOperation<NodeData>>& operations
) {
	if(!scriptMemo.contains(leftNode, rightNode)) {
		scriptMemo.set(leftNode, rightNode, buildFallbackBoundaryScript(leftNode, rightNode, context, costModel));
	}
	const auto& storedScript = scriptMemo.at(leftNode, rightNode);
	operations.insert(
		operations.end(),
		storedScript.editOperations.begin(),
		storedScript.editOperations.end()
	);
}

template <class NodeData>
void appendBoundaryForestScriptLeft(
	std::size_t row,
	std::size_t col,
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	int ioff,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	int joff,
	const std::vector<std::vector<ForestDecision>>& decisions,
	TreeScriptMemo<NodeData>& scriptMemo,
	AptedCacheContext<NodeData>& context,
	const auto& costModel,
	std::vector<EditOperation<NodeData>>& operations
) {
	if(row == 0 && col == 0) {
		return;
	}

	const ForestDecision decision = decisions.at(row).at(col);
	if(decision == ForestDecision::TERMINAL) {
		return;
	}

	if(decision == ForestDecision::DELETE_LEFT_ROOT) {
		appendBoundaryForestScriptLeft(
			row - 1,
			col,
			leftIndexer,
			ioff,
			rightIndexer,
			joff,
			decisions,
			scriptMemo,
			context,
			costModel,
			operations
		);
		int leftPreL = leftIndexer.postL_to_preL[static_cast<int>(row) + ioff];
		operations.emplace_back(EditOperation<NodeData>::REMOVE, leftIndexer.preL_to_node[leftPreL]);
		return;
	}

	if(decision == ForestDecision::INSERT_LEFT_ROOT) {
		appendBoundaryForestScriptLeft(
			row,
			col - 1,
			leftIndexer,
			ioff,
			rightIndexer,
			joff,
			decisions,
			scriptMemo,
			context,
			costModel,
			operations
		);
		int rightPreL = rightIndexer.postL_to_preL[static_cast<int>(col) + joff];
		operations.emplace_back(EditOperation<NodeData>::INSERT, nullptr, rightIndexer.preL_to_node[rightPreL]);
		return;
	}

	int leftPostL = static_cast<int>(row) + ioff;
	int rightPostL = static_cast<int>(col) + joff;
	int leftPreL = leftIndexer.postL_to_preL[leftPostL];
	int rightPreL = rightIndexer.postL_to_preL[rightPostL];
	appendStoredBoundaryTreeScript(
		scriptMemo,
		*leftIndexer.preL_to_node[leftPreL],
		*rightIndexer.preL_to_node[rightPreL],
		context,
		costModel,
		operations
	);
	appendBoundaryForestScriptLeft(
		static_cast<std::size_t>(leftIndexer.postL_to_lld[leftPostL] - 1 - ioff),
		static_cast<std::size_t>(rightIndexer.postL_to_lld[rightPostL] - 1 - joff),
		leftIndexer,
		ioff,
		rightIndexer,
		joff,
		decisions,
		scriptMemo,
		context,
		costModel,
		operations
	);
}

template <class NodeData>
void appendBoundaryTreeScriptLeft(
	std::size_t row,
	std::size_t col,
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	int ioff,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	int joff,
	const std::vector<std::vector<ForestDecision>>& decisions,
	std::vector<EditOperation<NodeData>>& operations,
	TreeScriptMemo<NodeData>& scriptMemo,
	AptedCacheContext<NodeData>& context,
	const auto& costModel
) {
	const ForestDecision decision = decisions.at(row).at(col);
	int leftPreL = leftIndexer.postL_to_preL[static_cast<int>(row) + ioff];
	int rightPreL = rightIndexer.postL_to_preL[static_cast<int>(col) + joff];
	CCTNode<NodeData>* leftNode = leftIndexer.preL_to_node[leftPreL];
	CCTNode<NodeData>* rightNode = rightIndexer.preL_to_node[rightPreL];

	if(decision == ForestDecision::DELETE_LEFT_ROOT) {
		appendBoundaryForestScriptLeft(
			row - 1,
			col,
			leftIndexer,
			ioff,
			rightIndexer,
			joff,
			decisions,
			scriptMemo,
			context,
			costModel,
			operations
		);
		operations.emplace_back(EditOperation<NodeData>::REMOVE, leftNode);
		return;
	}

	if(decision == ForestDecision::INSERT_LEFT_ROOT) {
		appendBoundaryForestScriptLeft(
			row,
			col - 1,
			leftIndexer,
			ioff,
			rightIndexer,
			joff,
			decisions,
			scriptMemo,
			context,
			costModel,
			operations
		);
		operations.emplace_back(EditOperation<NodeData>::INSERT, nullptr, rightNode);
		return;
	}

	typename EditOperation<NodeData>::Type rootOpType =
		sameNodeLabel(*leftNode, *rightNode) ? EditOperation<NodeData>::MATCH : EditOperation<NodeData>::UPDATE;
	operations.emplace_back(rootOpType, leftNode, rightNode);
	appendBoundaryForestScriptLeft(
		row - 1,
		col - 1,
		leftIndexer,
		ioff,
		rightIndexer,
		joff,
		decisions,
		scriptMemo,
		context,
		costModel,
		operations
	);
}

template <class NodeData>
void appendBoundaryForestScriptRight(
	std::size_t row,
	std::size_t col,
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	int ioff,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	int joff,
	const std::vector<std::vector<ForestDecision>>& decisions,
	TreeScriptMemo<NodeData>& scriptMemo,
	AptedCacheContext<NodeData>& context,
	const auto& costModel,
	std::vector<EditOperation<NodeData>>& operations
) {
	if(row == 0 && col == 0) {
		return;
	}

	const ForestDecision decision = decisions.at(row).at(col);
	if(decision == ForestDecision::TERMINAL) {
		return;
	}

	if(decision == ForestDecision::DELETE_LEFT_ROOT) {
		appendBoundaryForestScriptRight(
			row - 1,
			col,
			leftIndexer,
			ioff,
			rightIndexer,
			joff,
			decisions,
			scriptMemo,
			context,
			costModel,
			operations
		);
		int leftPreL = leftIndexer.postR_to_preL[static_cast<int>(row) + ioff];
		operations.emplace_back(EditOperation<NodeData>::REMOVE, leftIndexer.preL_to_node[leftPreL]);
		return;
	}

	if(decision == ForestDecision::INSERT_LEFT_ROOT) {
		appendBoundaryForestScriptRight(
			row,
			col - 1,
			leftIndexer,
			ioff,
			rightIndexer,
			joff,
			decisions,
			scriptMemo,
			context,
			costModel,
			operations
		);
		int rightPreL = rightIndexer.postR_to_preL[static_cast<int>(col) + joff];
		operations.emplace_back(EditOperation<NodeData>::INSERT, nullptr, rightIndexer.preL_to_node[rightPreL]);
		return;
	}

	int leftPostR = static_cast<int>(row) + ioff;
	int rightPostR = static_cast<int>(col) + joff;
	int leftPreL = leftIndexer.postR_to_preL[leftPostR];
	int rightPreL = rightIndexer.postR_to_preL[rightPostR];
	appendStoredBoundaryTreeScript(
		scriptMemo,
		*leftIndexer.preL_to_node[leftPreL],
		*rightIndexer.preL_to_node[rightPreL],
		context,
		costModel,
		operations
	);
	appendBoundaryForestScriptRight(
		static_cast<std::size_t>(leftIndexer.postR_to_rld[leftPostR] - 1 - ioff),
		static_cast<std::size_t>(rightIndexer.postR_to_rld[rightPostR] - 1 - joff),
		leftIndexer,
		ioff,
		rightIndexer,
		joff,
		decisions,
		scriptMemo,
		context,
		costModel,
		operations
	);
}

template <class NodeData>
void appendBoundaryTreeScriptRight(
	std::size_t row,
	std::size_t col,
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	int ioff,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	int joff,
	const std::vector<std::vector<ForestDecision>>& decisions,
	std::vector<EditOperation<NodeData>>& operations,
	TreeScriptMemo<NodeData>& scriptMemo,
	AptedCacheContext<NodeData>& context,
	const auto& costModel
) {
	const ForestDecision decision = decisions.at(row).at(col);
	int leftPreL = leftIndexer.postR_to_preL[static_cast<int>(row) + ioff];
	int rightPreL = rightIndexer.postR_to_preL[static_cast<int>(col) + joff];
	CCTNode<NodeData>* leftNode = leftIndexer.preL_to_node[leftPreL];
	CCTNode<NodeData>* rightNode = rightIndexer.preL_to_node[rightPreL];

	if(decision == ForestDecision::DELETE_LEFT_ROOT) {
		appendBoundaryForestScriptRight(
			row - 1,
			col,
			leftIndexer,
			ioff,
			rightIndexer,
			joff,
			decisions,
			scriptMemo,
			context,
			costModel,
			operations
		);
		operations.emplace_back(EditOperation<NodeData>::REMOVE, leftNode);
		return;
	}

	if(decision == ForestDecision::INSERT_LEFT_ROOT) {
		appendBoundaryForestScriptRight(
			row,
			col - 1,
			leftIndexer,
			ioff,
			rightIndexer,
			joff,
			decisions,
			scriptMemo,
			context,
			costModel,
			operations
		);
		operations.emplace_back(EditOperation<NodeData>::INSERT, nullptr, rightNode);
		return;
	}

	typename EditOperation<NodeData>::Type rootOpType =
		sameNodeLabel(*leftNode, *rightNode) ? EditOperation<NodeData>::MATCH : EditOperation<NodeData>::UPDATE;
	operations.emplace_back(rootOpType, leftNode, rightNode);
	appendBoundaryForestScriptRight(
		row - 1,
		col - 1,
		leftIndexer,
		ioff,
		rightIndexer,
		joff,
		decisions,
		scriptMemo,
		context,
		costModel,
		operations
	);
}

template <class NodeData, class CostModel>
void treeEditDistLeft(
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	int leftSubtree,
	int rightSubtree,
	std::vector<std::vector<unsigned long>>& forestdist,
	DPTable<NodeData>& delta,
	const CostModel& costModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	AptedCacheContext<NodeData>* context = nullptr,
	bool treesSwapped = false
) {
	int i = leftIndexer.preL_to_postL[leftSubtree];
	int j = rightIndexer.preL_to_postL[rightSubtree];
	int ioff = leftIndexer.postL_to_lld[i] - 1;
	int joff = rightIndexer.postL_to_lld[j] - 1;
	auto deleteCost = [&](const CCTNode<NodeData>& node) {
		return orientedDeleteCost(costModel, node, treesSwapped);
	};
	auto insertCost = [&](const CCTNode<NodeData>& node) {
		return orientedInsertCost(costModel, node, treesSwapped);
	};
	auto renameCost = [&](const CCTNode<NodeData>& leftNode, const CCTNode<NodeData>& rightNode) {
		return orientedMatchCost(costModel, leftNode, rightNode, treesSwapped);
	};
	std::vector<std::vector<ForestDecision>> decisions{};
	if(scriptMemo != nullptr) {
		decisions.assign(
			static_cast<std::size_t>(i - ioff) + 1,
			std::vector<ForestDecision>(static_cast<std::size_t>(j - joff) + 1, ForestDecision::TERMINAL)
		);
	}

	forestdist[0][0] = 0;
	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		forestdist[i1][0] = forestdist[i1 - 1][0] + deleteCost(*leftIndexer.preL_to_node[leftIndexer.postL_to_preL[i1 + ioff]]);
		if(scriptMemo != nullptr) {
			decisions[static_cast<std::size_t>(i1)][0] = ForestDecision::DELETE_LEFT_ROOT;
		}
	}
	for(int j1 = 1; j1 <= j - joff; ++j1) {
		forestdist[0][j1] = forestdist[0][j1 - 1] + insertCost(*rightIndexer.preL_to_node[rightIndexer.postL_to_preL[j1 + joff]]);
		if(scriptMemo != nullptr) {
			decisions[0][static_cast<std::size_t>(j1)] = ForestDecision::INSERT_LEFT_ROOT;
		}
	}

	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		for(int j1 = 1; j1 <= j - joff; ++j1) {
			int leftPreL = leftIndexer.postL_to_preL[i1 + ioff];
				int rightPreL = rightIndexer.postL_to_preL[j1 + joff];
				CCTNode<NodeData>* leftNode = leftIndexer.preL_to_node[leftPreL];
				CCTNode<NodeData>* rightNode = rightIndexer.preL_to_node[rightPreL];

				unsigned long currentRenameCost = renameCost(*leftNode, *rightNode);
				unsigned long deleteCandidate = forestdist[i1 - 1][j1] + deleteCost(*leftNode);
				unsigned long insertCandidate = forestdist[i1][j1 - 1] + insertCost(*rightNode);
				unsigned long matchCandidate = 0;

				bool currentForestsAreSubtrees =
					leftIndexer.postL_to_lld[i1 + ioff] == leftIndexer.postL_to_lld[i] &&
					rightIndexer.postL_to_lld[j1 + joff] == rightIndexer.postL_to_lld[j];
				if(currentForestsAreSubtrees) {
					matchCandidate = forestdist[i1 - 1][j1 - 1] + currentRenameCost;
					writeOrientedDeltaValue(delta, *leftNode, *rightNode, forestdist[i1 - 1][j1 - 1], treesSwapped);
				}
				else {
					matchCandidate =
						forestdist[leftIndexer.postL_to_lld[i1 + ioff] - 1 - ioff][rightIndexer.postL_to_lld[j1 + joff] - 1 - joff] +
						getBoundaryDeltaValue(leftIndexer, leftPreL, rightIndexer, rightPreL, delta, costModel, treesSwapped) +
						currentRenameCost;
				}

			ForestDecision decision = chooseForestDecision(deleteCandidate, insertCandidate, matchCandidate);
			switch(decision) {
				case ForestDecision::DELETE_LEFT_ROOT:
					forestdist[i1][j1] = deleteCandidate;
					break;
				case ForestDecision::INSERT_LEFT_ROOT:
					forestdist[i1][j1] = insertCandidate;
					break;
				case ForestDecision::MATCH_WHOLE_TREE:
					forestdist[i1][j1] = matchCandidate;
					break;
				case ForestDecision::TERMINAL:
					break;
			}
				if(scriptMemo != nullptr) {
					decisions[static_cast<std::size_t>(i1)][static_cast<std::size_t>(j1)] = decision;
				}
				if(currentForestsAreSubtrees) {
					setInitializedDistanceForOrientation(treeDistances, *leftNode, *rightNode, forestdist[i1][j1], treesSwapped);
					if(scriptMemo != nullptr) {
						TreeEditDistance<NodeData> script{};
					script.distance = forestdist[i1][j1];
					script.editOperations.reserve(
						static_cast<std::size_t>(leftIndexer.sizes[leftPreL]) +
						static_cast<std::size_t>(rightIndexer.sizes[rightPreL])
					);
					appendBoundaryTreeScriptLeft(
						static_cast<std::size_t>(i1),
						static_cast<std::size_t>(j1),
						leftIndexer,
						ioff,
						rightIndexer,
						joff,
						decisions,
						script.editOperations,
						*scriptMemo,
						*context,
						costModel
					);
					scriptMemo->set(*leftNode, *rightNode, std::move(script));
				}
			}
		}
	}
}

template <class NodeData, class CostModel>
void treeEditDistRight(
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	int leftSubtree,
	int rightSubtree,
	std::vector<std::vector<unsigned long>>& forestdist,
	DPTable<NodeData>& delta,
	const CostModel& costModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	AptedCacheContext<NodeData>* context = nullptr,
	bool treesSwapped = false
) {
	int i = leftIndexer.preL_to_postR[leftSubtree];
	int j = rightIndexer.preL_to_postR[rightSubtree];
	int ioff = leftIndexer.postR_to_rld[i] - 1;
	int joff = rightIndexer.postR_to_rld[j] - 1;
	auto deleteCost = [&](const CCTNode<NodeData>& node) {
		return orientedDeleteCost(costModel, node, treesSwapped);
	};
	auto insertCost = [&](const CCTNode<NodeData>& node) {
		return orientedInsertCost(costModel, node, treesSwapped);
	};
	auto renameCost = [&](const CCTNode<NodeData>& leftNode, const CCTNode<NodeData>& rightNode) {
		return orientedMatchCost(costModel, leftNode, rightNode, treesSwapped);
	};
	std::vector<std::vector<ForestDecision>> decisions{};
	if(scriptMemo != nullptr) {
		decisions.assign(
			static_cast<std::size_t>(i - ioff) + 1,
			std::vector<ForestDecision>(static_cast<std::size_t>(j - joff) + 1, ForestDecision::TERMINAL)
		);
	}

	forestdist[0][0] = 0;
	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		forestdist[i1][0] = forestdist[i1 - 1][0] + deleteCost(*leftIndexer.preL_to_node[leftIndexer.postR_to_preL[i1 + ioff]]);
		if(scriptMemo != nullptr) {
			decisions[static_cast<std::size_t>(i1)][0] = ForestDecision::DELETE_LEFT_ROOT;
		}
	}
	for(int j1 = 1; j1 <= j - joff; ++j1) {
		forestdist[0][j1] = forestdist[0][j1 - 1] + insertCost(*rightIndexer.preL_to_node[rightIndexer.postR_to_preL[j1 + joff]]);
		if(scriptMemo != nullptr) {
			decisions[0][static_cast<std::size_t>(j1)] = ForestDecision::INSERT_LEFT_ROOT;
		}
	}

	for(int i1 = 1; i1 <= i - ioff; ++i1) {
		for(int j1 = 1; j1 <= j - joff; ++j1) {
			int leftPreL = leftIndexer.postR_to_preL[i1 + ioff];
				int rightPreL = rightIndexer.postR_to_preL[j1 + joff];
				CCTNode<NodeData>* leftNode = leftIndexer.preL_to_node[leftPreL];
				CCTNode<NodeData>* rightNode = rightIndexer.preL_to_node[rightPreL];

				unsigned long currentRenameCost = renameCost(*leftNode, *rightNode);
				unsigned long deleteCandidate = forestdist[i1 - 1][j1] + deleteCost(*leftNode);
				unsigned long insertCandidate = forestdist[i1][j1 - 1] + insertCost(*rightNode);
				unsigned long matchCandidate = 0;

				bool currentForestsAreSubtrees =
					leftIndexer.postR_to_rld[i1 + ioff] == leftIndexer.postR_to_rld[i] &&
					rightIndexer.postR_to_rld[j1 + joff] == rightIndexer.postR_to_rld[j];
				if(currentForestsAreSubtrees) {
					matchCandidate = forestdist[i1 - 1][j1 - 1] + currentRenameCost;
					writeOrientedDeltaValue(delta, *leftNode, *rightNode, forestdist[i1 - 1][j1 - 1], treesSwapped);
				}
				else {
					matchCandidate =
						forestdist[leftIndexer.postR_to_rld[i1 + ioff] - 1 - ioff][rightIndexer.postR_to_rld[j1 + joff] - 1 - joff] +
						getBoundaryDeltaValue(leftIndexer, leftPreL, rightIndexer, rightPreL, delta, costModel, treesSwapped) +
						currentRenameCost;
				}

			ForestDecision decision = chooseForestDecision(deleteCandidate, insertCandidate, matchCandidate);
			switch(decision) {
				case ForestDecision::DELETE_LEFT_ROOT:
					forestdist[i1][j1] = deleteCandidate;
					break;
				case ForestDecision::INSERT_LEFT_ROOT:
					forestdist[i1][j1] = insertCandidate;
					break;
				case ForestDecision::MATCH_WHOLE_TREE:
					forestdist[i1][j1] = matchCandidate;
					break;
				case ForestDecision::TERMINAL:
					break;
			}
				if(scriptMemo != nullptr) {
					decisions[static_cast<std::size_t>(i1)][static_cast<std::size_t>(j1)] = decision;
				}
				if(currentForestsAreSubtrees) {
					setInitializedDistanceForOrientation(treeDistances, *leftNode, *rightNode, forestdist[i1][j1], treesSwapped);
					if(scriptMemo != nullptr) {
						TreeEditDistance<NodeData> script{};
					script.distance = forestdist[i1][j1];
					script.editOperations.reserve(
						static_cast<std::size_t>(leftIndexer.sizes[leftPreL]) +
						static_cast<std::size_t>(rightIndexer.sizes[rightPreL])
					);
					appendBoundaryTreeScriptRight(
						static_cast<std::size_t>(i1),
						static_cast<std::size_t>(j1),
						leftIndexer,
						ioff,
						rightIndexer,
						joff,
						decisions,
						script.editOperations,
						*scriptMemo,
						*context,
						costModel
					);
					scriptMemo->set(*leftNode, *rightNode, std::move(script));
				}
			}
		}
	}
}

template <class NodeData>
unsigned long spfL(
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& delta,
	const auto& costModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	bool treesSwapped = false
) {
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
		treeEditDistLeft(
			leftIndexer,
			rightIndexer,
			leftCurrent,
			keyRoots[keyRootIndex],
			forestdist,
			delta,
			costModel,
			treeDistances,
			scriptMemo,
			&context,
			treesSwapped
		);
	}
	return forestdist[leftIndexer.sizes[leftCurrent]][rightIndexer.sizes[rightCurrent]];
}

template <class NodeData>
unsigned long spfL(
	CCTNode<NodeData>& leftSubtreeRoot,
	CCTNode<NodeData>& rightSubtreeRoot,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& delta,
	const auto& costModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	bool treesSwapped = false
) {
	BoundaryPathIndexer<NodeData> leftIndexer(leftSubtreeRoot, costModel);
	BoundaryPathIndexer<NodeData> rightIndexer(rightSubtreeRoot, costModel);
	return spfL(leftIndexer, rightIndexer, context, delta, costModel, treeDistances, scriptMemo, treesSwapped);
}

template <class NodeData>
unsigned long spfR(
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& delta,
	const auto& costModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	bool treesSwapped = false
) {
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
		treeEditDistRight(
			leftIndexer,
			rightIndexer,
			leftCurrent,
			revKeyRoots[keyRootIndex],
			forestdist,
			delta,
			costModel,
			treeDistances,
			scriptMemo,
			&context,
			treesSwapped
		);
	}
	return forestdist[leftIndexer.sizes[leftCurrent]][rightIndexer.sizes[rightCurrent]];
}

template <class NodeData>
unsigned long spfR(
	CCTNode<NodeData>& leftSubtreeRoot,
	CCTNode<NodeData>& rightSubtreeRoot,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& delta,
	const auto& costModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	bool treesSwapped = false
) {
	BoundaryPathIndexer<NodeData> leftIndexer(leftSubtreeRoot, costModel);
	BoundaryPathIndexer<NodeData> rightIndexer(rightSubtreeRoot, costModel);
	return spfR(leftIndexer, rightIndexer, context, delta, costModel, treeDistances, scriptMemo, treesSwapped);
}

inline void updateFnArray(int lnForNode, int node, int currentSubtreePreL, std::vector<int>& fn) {
	if(lnForNode >= currentSubtreePreL) {
		fn[node] = fn[lnForNode];
		fn[lnForNode] = node;
	}
	else {
		fn[node] = fn[fn.size() - 1];
		fn[fn.size() - 1] = node;
	}
}

inline void updateFtArray(int lnForNode, int node, const std::vector<int>& fn, std::vector<int>& ft) {
	ft[node] = lnForNode;
	if(fn[node] > -1) {
		ft[fn[node]] = node;
	}
}

enum class SpfATraceOperation : unsigned char {
	DELETE_NODE,
	INSERT_NODE,
	MATCH_OR_UPDATE
};

template <class NodeData>
struct SpfATraceState {
	SpfATraceOperation operation = SpfATraceOperation::DELETE_NODE;
	CCTNode<NodeData>* leftNode = nullptr;
	CCTNode<NodeData>* rightNode = nullptr;
	std::optional<std::size_t> predecessor{};
	std::optional<std::size_t> deltaSubproblem{};
	unsigned long cost = 0;
};

template <class NodeData>
class SpfATraceRecorder {
public:
	using Node = CCTNode<NodeData>;

	SpfATraceRecorder() = default;

	void reset(
		std::size_t sRows,
		std::size_t sCols,
		std::size_t tRows,
		std::size_t tCols,
		std::size_t qSize,
		int rootLeftPreL,
		int rootRightPreL
	) {
		states.clear();
		sTrace.assign(sRows, std::vector<std::optional<std::size_t>>(sCols, std::nullopt));
		tTrace.assign(tRows, std::vector<std::optional<std::size_t>>(tCols, std::nullopt));
		qTrace.assign(qSize, std::nullopt);
		deltaOrigins.clear();
		rootStateId.reset();
		rootLeft = rootLeftPreL;
		rootRight = rootRightPreL;
	}

	std::size_t addState(const SpfATraceState<NodeData>& state) {
		states.push_back(state);
		return states.size() - 1;
	}

	void setS(std::size_t row, std::size_t col, std::optional<std::size_t> stateId) {
		if(row < sTrace.size() && col < sTrace[row].size()) {
			sTrace[row][col] = stateId;
		}
	}

	std::optional<std::size_t> getS(std::size_t row, std::size_t col) const {
		if(row >= sTrace.size() || col >= sTrace[row].size()) {
			return std::nullopt;
		}
		return sTrace[row][col];
	}

	void setT(std::size_t row, std::size_t col, std::optional<std::size_t> stateId) {
		if(row < tTrace.size() && col < tTrace[row].size()) {
			tTrace[row][col] = stateId;
		}
	}

	std::optional<std::size_t> getT(std::size_t row, std::size_t col) const {
		if(row >= tTrace.size() || col >= tTrace[row].size()) {
			return std::nullopt;
		}
		return tTrace[row][col];
	}

	void setQ(std::size_t index, std::optional<std::size_t> stateId) {
		if(index < qTrace.size()) {
			qTrace[index] = stateId;
		}
	}

	std::optional<std::size_t> getQ(std::size_t index) const {
		if(index >= qTrace.size()) {
			return std::nullopt;
		}
		return qTrace[index];
	}

	void setDeltaOrigin(int leftPreL, int rightPreL, std::optional<std::size_t> stateId) {
		if(!stateId.has_value()) {
			return;
		}
		deltaOrigins[makeDeltaKey(leftPreL, rightPreL)] = *stateId;
	}

	std::optional<std::size_t> getDeltaOrigin(int leftPreL, int rightPreL) const {
		auto it = deltaOrigins.find(makeDeltaKey(leftPreL, rightPreL));
		if(it == deltaOrigins.end()) {
			return std::nullopt;
		}
		return it->second;
	}

	void markRootStateIfTree(int leftPreL, int rightPreL, bool isTreeState, std::size_t stateId) {
		if(isTreeState && leftPreL == rootLeft && rightPreL == rootRight) {
			rootStateId = stateId;
		}
	}

	const SpfATraceState<NodeData>& getState(std::size_t stateId) const {
		return states.at(stateId);
	}

	std::optional<std::size_t> getRootStateId() const {
		return rootStateId;
	}

private:
	static std::uint64_t makeDeltaKey(int leftPreL, int rightPreL) {
		return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(leftPreL)) << 32U) |
			static_cast<std::uint32_t>(rightPreL);
	}

	std::vector<SpfATraceState<NodeData>> states{};
	std::vector<std::vector<std::optional<std::size_t>>> sTrace{};
	std::vector<std::vector<std::optional<std::size_t>>> tTrace{};
	std::vector<std::optional<std::size_t>> qTrace{};
	std::unordered_map<std::uint64_t, std::size_t> deltaOrigins{};
	std::optional<std::size_t> rootStateId{};
	int rootLeft = -1;
	int rootRight = -1;
};

template <class NodeData>
int getStrategyPathLeafPreL(
	CCTNode<NodeData>& subtreeRoot,
	PathType pathType,
	const BoundaryPathIndexer<NodeData>& indexer,
	AptedCacheContext<NodeData>& context
) {
	CCTNode<NodeData>* current = &subtreeRoot;
	while(!current->isLeaf()) {
		if(pathType == PathType::LEFT) {
			current = current->children.front();
		}
		else if(pathType == PathType::RIGHT) {
			current = current->children.back();
		}
		else {
			CCTNode<NodeData>* heavyChild = current->children.front();
			for(auto* child : current->children) {
				if(getSubtreeSize(*child, context) > getSubtreeSize(*heavyChild, context)) {
					heavyChild = child;
				}
			}
			current = heavyChild;
		}
	}
	return indexer.preLByNode.at(current);
}

template <class NodeData>
std::vector<CCTNode<NodeData>*> getRelevantSubtreesForEncodedPath(
	const BoundaryPathIndexer<NodeData>& indexer,
	int subtreeRootPreL,
	int pathLeafPreL
) {
	// Full APTED uses an explicit root-to-leaf path selected during strategy
	// computation. Relevant subtrees are the children of path nodes that are not
	// on that selected path.
	std::vector<int> pathNodes{};
	int current = pathLeafPreL;
	while(true) {
		pathNodes.push_back(current);
		if(current == subtreeRootPreL) {
			break;
		}
		current = indexer.parents[current];
		if(current < 0) {
			throw std::logic_error("Encoded strategy path leaf is outside current subtree.");
		}
	}
	std::reverse(pathNodes.begin(), pathNodes.end());

	std::vector<CCTNode<NodeData>*> relevantSubtrees{};
	for(std::size_t pathIndex = 0; pathIndex < pathNodes.size(); ++pathIndex) {
		const int pathNode = pathNodes[pathIndex];
		const int nextPathNode = pathIndex + 1 < pathNodes.size() ? pathNodes[pathIndex + 1] : -1;
		for(int childPreL : indexer.children[pathNode]) {
			if(childPreL != nextPathNode) {
				relevantSubtrees.push_back(indexer.preL_to_node[childPreL]);
			}
		}
	}
	return relevantSubtrees;
}

template <class NodeData>
unsigned long spfA(
	BoundaryPathIndexer<NodeData>& it1,
	BoundaryPathIndexer<NodeData>& it2,
	int pathID,
	PathType pathType,
	DPTable<NodeData>& delta,
	const auto& costModel,
	SpfATraceRecorder<NodeData>* traceRecorder = nullptr,
	bool treesSwapped = false
) {
	auto getDeltaValue = [&](int leftPreL, int rightPreL) -> unsigned long {
		return getBoundaryDeltaValue(it1, leftPreL, it2, rightPreL, delta, costModel, treesSwapped);
	};
	auto setDeltaValue = [&](int leftPreL, int rightPreL, unsigned long value) {
		CCTNode<NodeData>* leftNode = it1.preL_to_node[leftPreL];
		CCTNode<NodeData>* rightNode = it2.preL_to_node[rightPreL];
		writeOrientedDeltaValue(delta, *leftNode, *rightNode, value, treesSwapped);
	};
	auto deleteCost = [&](const CCTNode<NodeData>& node) -> unsigned long {
		return orientedDeleteCost(costModel, node, treesSwapped);
	};
	auto insertCost = [&](const CCTNode<NodeData>& node) -> unsigned long {
		return orientedInsertCost(costModel, node, treesSwapped);
	};
	auto renameCost = [&](const CCTNode<NodeData>& leftNode, const CCTNode<NodeData>& rightNode) -> unsigned long {
		return orientedMatchCost(costModel, leftNode, rightNode, treesSwapped);
	};
	auto subtreeDeleteCost = [&](const BoundaryPathIndexer<NodeData>& indexer, int preL) -> unsigned long {
		return treesSwapped ? indexer.preL_to_sumInsCost[preL] : indexer.preL_to_sumDelCost[preL];
	};
	auto subtreeInsertCost = [&](const BoundaryPathIndexer<NodeData>& indexer, int preL) -> unsigned long {
		return treesSwapped ? indexer.preL_to_sumDelCost[preL] : indexer.preL_to_sumInsCost[preL];
	};

	CCTNode<NodeData>* lFNode = nullptr;
	int currentSubtreePreL1 = it1.getCurrentNode();
	int currentSubtreePreL2 = it2.getCurrentNode();
	int subtreeSize1 = it1.sizes[currentSubtreePreL1];
	int subtreeSize2 = it2.sizes[currentSubtreePreL2];
	std::vector<std::vector<unsigned long>> t(
		static_cast<std::size_t>(subtreeSize2) + 1,
		std::vector<unsigned long>(static_cast<std::size_t>(subtreeSize2) + 1, 0)
	);
	std::vector<std::vector<unsigned long>> s(
		static_cast<std::size_t>(subtreeSize1) + 1,
		std::vector<unsigned long>(static_cast<std::size_t>(subtreeSize2) + 1, 0)
	);
	std::vector<unsigned long> q(
		static_cast<std::size_t>(std::max(it1.getSize(), it2.getSize())) + 1,
		0
	);
	std::vector<int> fn(
		static_cast<std::size_t>(std::max(it1.getSize(), it2.getSize())) + 2,
		-1
	);
	std::vector<int> ft(
		static_cast<std::size_t>(std::max(it1.getSize(), it2.getSize())) + 2,
		-1
	);

	if(traceRecorder != nullptr) {
		traceRecorder->reset(
			static_cast<std::size_t>(subtreeSize1) + 1,
			static_cast<std::size_t>(subtreeSize2) + 1,
			static_cast<std::size_t>(subtreeSize2) + 1,
			static_cast<std::size_t>(subtreeSize2) + 1,
			static_cast<std::size_t>(std::max(it1.getSize(), it2.getSize())) + 1,
			currentSubtreePreL1,
			currentSubtreePreL2
		);
	}

	unsigned long minCost = 0;
	unsigned long sp1 = 0;
	unsigned long sp2 = 0;
	unsigned long sp3 = 0;
	unsigned long currentForestCost1 = 0;
	unsigned long currentForestCost2 = 0;
	unsigned long tmpForestCost1 = 0;
	int currentForestSize1 = 0;
	int currentForestSize2 = 0;
	int tmpForestSize1 = 0;
	int startPathNode = -1;
	int endPathNode = pathID;
	int it1PreLoff = endPathNode;
	int it2PreLoff = currentSubtreePreL2;
	int it1PreRoff = it1.preL_to_preR[endPathNode];
	int it2PreRoff = it2.preL_to_preR[it2PreLoff];

	int rFlast, lFlast, endPathNode_in_preR, startPathNode_in_preR, parent_of_endPathNode, parent_of_endPathNode_in_preR;
	int lFfirst, rFfirst, rGlast, rGfirst, lGfirst, rG_in_preL, rGminus1_in_preL, parent_of_rG_in_preL, lGlast;
	int lF_in_preR, lFSubtreeSize, lGminus1_in_preR, parent_of_lG, parent_of_lG_in_preR, rF_in_preL, rFSubtreeSize, rGfirst_in_preL;
	bool leftPart, rightPart, fForestIsTree, lFIsConsecutiveNodeOfCurrentPathNode, lFIsLeftSiblingOfCurrentPathNode;
	bool rFIsConsecutiveNodeOfCurrentPathNode, rFIsRightSiblingOfCurrentPathNode;
	unsigned char sp1source, sp3source;
	std::vector<unsigned long>* sp1spointer = nullptr;
	std::vector<unsigned long>* sp2spointer = nullptr;
	std::vector<unsigned long>* sp3spointer = nullptr;
	std::vector<unsigned long>* swritepointer = nullptr;
	std::vector<unsigned long>* sp1tpointer = nullptr;
	std::vector<unsigned long>* sp3tpointer = nullptr;
	CCTNode<NodeData>* rightNode = nullptr;
	enum class SpfAChoice : unsigned char { DELETE_NODE, INSERT_NODE, MATCH_NODE };
	SpfAChoice choice = SpfAChoice::DELETE_NODE;

	while(endPathNode >= currentSubtreePreL1) {
		it1PreLoff = endPathNode;
		it1PreRoff = it1.preL_to_preR[endPathNode];
		rFlast = -1;
		lFlast = -1;
		endPathNode_in_preR = it1.preL_to_preR[endPathNode];
		startPathNode_in_preR = startPathNode == -1 ? std::numeric_limits<int>::max() : it1.preL_to_preR[startPathNode];
		parent_of_endPathNode = it1.parents[endPathNode];
		parent_of_endPathNode_in_preR = parent_of_endPathNode == -1 ? std::numeric_limits<int>::max() : it1.preL_to_preR[parent_of_endPathNode];
		leftPart = startPathNode - endPathNode > 1;
		rightPart = startPathNode >= 0 && startPathNode_in_preR - endPathNode_in_preR > 1;

		if(pathType == PathType::RIGHT || (pathType == PathType::INNER && leftPart)) {
			if(startPathNode == -1) {
				rFfirst = endPathNode_in_preR;
				lFfirst = endPathNode;
			}
			else {
				rFfirst = startPathNode_in_preR;
				lFfirst = startPathNode - 1;
			}
			if(!rightPart) {
				rFlast = endPathNode_in_preR;
			}
			rGlast = it2.preL_to_preR[currentSubtreePreL2];
			rGfirst = (rGlast + subtreeSize2) - 1;
			lFlast = rightPart ? endPathNode + 1 : endPathNode;
			fn[fn.size() - 1] = -1;
			for(int i = currentSubtreePreL2; i < currentSubtreePreL2 + subtreeSize2; ++i) {
				fn[static_cast<std::size_t>(i)] = -1;
				ft[static_cast<std::size_t>(i)] = -1;
			}
			tmpForestSize1 = currentForestSize1;
			tmpForestCost1 = currentForestCost1;

			for(int rG = rGfirst; rG >= rGlast; --rG) {
				lGfirst = it2.preR_to_preL[rG];
				rG_in_preL = it2.preR_to_preL[rG];
				rGminus1_in_preL = rG <= it2.preL_to_preR[currentSubtreePreL2] ? std::numeric_limits<int>::max() : it2.preR_to_preL[rG - 1];
				parent_of_rG_in_preL = it2.parents[rG_in_preL];
				if(pathType == PathType::RIGHT) {
					if(lGfirst == currentSubtreePreL2 || rGminus1_in_preL != parent_of_rG_in_preL) {
						lGlast = lGfirst;
					}
					else {
						lGlast = it2.parents[lGfirst] + 1;
					}
				}
				else {
					lGlast = lGfirst == currentSubtreePreL2 ? lGfirst : currentSubtreePreL2 + 1;
				}
				updateFnArray(it2.preL_to_ln[lGfirst], lGfirst, currentSubtreePreL2, fn);
				updateFtArray(it2.preL_to_ln[lGfirst], lGfirst, fn, ft);
				int rF = rFfirst;
				currentForestSize1 = tmpForestSize1;
				currentForestCost1 = tmpForestCost1;

				for(int lF = lFfirst; lF >= lFlast; --lF) {
					if(lF == lFlast && !rightPart) {
						rF = rFlast;
					}
					lFNode = it1.preL_to_node[lF];
					currentForestSize1++;
						currentForestCost1 += deleteCost(*lFNode);
						currentForestSize2 = it2.sizes[lGfirst];
						currentForestCost2 = subtreeInsertCost(it2, lGfirst);
					lF_in_preR = it1.preL_to_preR[lF];
					fForestIsTree = lF_in_preR == rF;
					lFSubtreeSize = it1.sizes[lF];
					lFIsConsecutiveNodeOfCurrentPathNode = startPathNode - lF == 1;
					lFIsLeftSiblingOfCurrentPathNode = lF + lFSubtreeSize == startPathNode;
					sp1spointer = &s[static_cast<std::size_t>((lF + 1) - it1PreLoff)];
					sp2spointer = &s[static_cast<std::size_t>(lF - it1PreLoff)];
					sp3spointer = &s[0];
					swritepointer = &s[static_cast<std::size_t>(lF - it1PreLoff)];
					sp1source = 1;
					sp3source = 1;
					if(fForestIsTree) {
						if(lFSubtreeSize == 1) {
							sp1source = 3;
						}
						else if(lFIsConsecutiveNodeOfCurrentPathNode) {
							sp1source = 2;
						}
						sp3 = 0;
						sp3source = 2;
					}
					else {
						if(lFIsConsecutiveNodeOfCurrentPathNode) {
							sp1source = 2;
						}
							sp3 = currentForestCost1 - subtreeDeleteCost(it1, lF);
						if(lFIsLeftSiblingOfCurrentPathNode) {
							sp3source = 3;
						}
					}
					if(sp3source == 1) {
						sp3spointer = &s[static_cast<std::size_t>((lF + lFSubtreeSize) - it1PreLoff)];
					}

						int lG = lGfirst;
						choice = SpfAChoice::DELETE_NODE;
						switch(sp1source) {
							case 1: sp1 = (*sp1spointer)[static_cast<std::size_t>(lG - it2PreLoff)]; break;
							case 2: sp1 = t[static_cast<std::size_t>(lG - it2PreLoff)][static_cast<std::size_t>(rG - it2PreRoff)]; break;
							default: sp1 = currentForestCost2; break;
						}
						sp1 += deleteCost(*lFNode);
					minCost = sp1;
					if(currentForestSize2 == 1) {
						sp2 = currentForestCost1;
					}
					else {
						sp2 = q[static_cast<std::size_t>(lF)];
					}
							sp2 += insertCost(*it2.preL_to_node[lG]);
						if(sp2 < minCost) {
							minCost = sp2;
							choice = SpfAChoice::INSERT_NODE;
						}
						if(sp3 < minCost) {
							sp3 += getDeltaValue(lF, lG);
							if(sp3 < minCost) {
									sp3 += renameCost(*lFNode, *it2.preL_to_node[lG]);
								if(sp3 < minCost) {
									minCost = sp3;
									choice = SpfAChoice::MATCH_NODE;
								}
							}
						}
						(*swritepointer)[static_cast<std::size_t>(lG - it2PreLoff)] = minCost;
						if(traceRecorder != nullptr) {
							std::optional<std::size_t> predecessor{};
							if(choice == SpfAChoice::DELETE_NODE) {
								if(sp1source == 1) {
									predecessor = traceRecorder->getS(
										static_cast<std::size_t>((lF + 1) - it1PreLoff),
										static_cast<std::size_t>(lG - it2PreLoff)
									);
								}
								else if(sp1source == 2) {
									predecessor = traceRecorder->getT(
										static_cast<std::size_t>(lG - it2PreLoff),
										static_cast<std::size_t>(rG - it2PreRoff)
									);
								}
							}
							else if(choice == SpfAChoice::INSERT_NODE) {
								if(currentForestSize2 != 1) {
									predecessor = traceRecorder->getQ(static_cast<std::size_t>(lF));
								}
							}
							else {
								if(sp3source == 1) {
									predecessor = traceRecorder->getS(
										static_cast<std::size_t>((lF + lFSubtreeSize) - it1PreLoff),
										static_cast<std::size_t>(fn[static_cast<std::size_t>((lG + it2.sizes[lG]) - 1)] - it2PreLoff)
									);
								}
								else if(sp3source == 3) {
									predecessor = traceRecorder->getT(
										static_cast<std::size_t>(fn[static_cast<std::size_t>((lG + it2.sizes[lG]) - 1)] - it2PreLoff),
										static_cast<std::size_t>(rG - it2PreRoff)
									);
								}
							}
							SpfATraceState<NodeData> state{};
							state.leftNode = it1.preL_to_node[lF];
							state.rightNode = it2.preL_to_node[lG];
							state.predecessor = predecessor;
							state.cost = minCost;
							if(choice == SpfAChoice::DELETE_NODE) {
								state.operation = SpfATraceOperation::DELETE_NODE;
							}
							else if(choice == SpfAChoice::INSERT_NODE) {
								state.operation = SpfATraceOperation::INSERT_NODE;
							}
							else {
								state.operation = SpfATraceOperation::MATCH_OR_UPDATE;
								state.deltaSubproblem = traceRecorder->getDeltaOrigin(lF, lG);
							}
							std::size_t stateId = traceRecorder->addState(state);
							traceRecorder->setS(
								static_cast<std::size_t>(lF - it1PreLoff),
								static_cast<std::size_t>(lG - it2PreLoff),
								stateId
							);
							bool isTreeState = fForestIsTree && currentForestSize2 == it2.sizes[lG];
							traceRecorder->markRootStateIfTree(lF, lG, isTreeState, stateId);
						}
						lG = ft[static_cast<std::size_t>(lG)];

						while(lG >= lGlast) {
							currentForestSize2++;
								currentForestCost2 += insertCost(*it2.preL_to_node[rG_in_preL]);
								choice = SpfAChoice::DELETE_NODE;
								switch(sp1source) {
									case 1: sp1 = (*sp1spointer)[static_cast<std::size_t>(lG - it2PreLoff)] + deleteCost(*lFNode); break;
									case 2: sp1 = t[static_cast<std::size_t>(lG - it2PreLoff)][static_cast<std::size_t>(rG - it2PreRoff)] + deleteCost(*lFNode); break;
									default: sp1 = currentForestCost2 + deleteCost(*lFNode); break;
								}
								sp2 = (*sp2spointer)[static_cast<std::size_t>(fn[static_cast<std::size_t>(lG)] - it2PreLoff)] + insertCost(*it2.preL_to_node[lG]);
							minCost = sp1;
							if(sp2 < minCost) {
								minCost = sp2;
								choice = SpfAChoice::INSERT_NODE;
							}
							sp3 = getDeltaValue(lF, lG);
							if(sp3 < minCost) {
								switch(sp3source) {
								case 1:
									sp3 += (*sp3spointer)[static_cast<std::size_t>(fn[static_cast<std::size_t>((lG + it2.sizes[lG]) - 1)] - it2PreLoff)];
									break;
								case 2:
										sp3 += currentForestCost2 - subtreeInsertCost(it2, lG);
									break;
								default:
									sp3 += t[static_cast<std::size_t>(fn[static_cast<std::size_t>((lG + it2.sizes[lG]) - 1)] - it2PreLoff)][static_cast<std::size_t>(rG - it2PreRoff)];
									break;
								}
								if(sp3 < minCost) {
									rightNode = it2.preL_to_node[lG];
										sp3 += renameCost(*lFNode, *rightNode);
									if(sp3 < minCost) {
										minCost = sp3;
										choice = SpfAChoice::MATCH_NODE;
									}
								}
							}
							(*swritepointer)[static_cast<std::size_t>(lG - it2PreLoff)] = minCost;
							if(traceRecorder != nullptr) {
								std::optional<std::size_t> predecessor{};
								if(choice == SpfAChoice::DELETE_NODE) {
									if(sp1source == 1) {
										predecessor = traceRecorder->getS(
											static_cast<std::size_t>((lF + 1) - it1PreLoff),
											static_cast<std::size_t>(lG - it2PreLoff)
										);
									}
									else if(sp1source == 2) {
										predecessor = traceRecorder->getT(
											static_cast<std::size_t>(lG - it2PreLoff),
											static_cast<std::size_t>(rG - it2PreRoff)
										);
									}
								}
								else if(choice == SpfAChoice::INSERT_NODE) {
									predecessor = traceRecorder->getS(
										static_cast<std::size_t>(lF - it1PreLoff),
										static_cast<std::size_t>(fn[static_cast<std::size_t>(lG)] - it2PreLoff)
									);
								}
								else {
									if(sp3source == 1) {
										predecessor = traceRecorder->getS(
											static_cast<std::size_t>((lF + lFSubtreeSize) - it1PreLoff),
											static_cast<std::size_t>(fn[static_cast<std::size_t>((lG + it2.sizes[lG]) - 1)] - it2PreLoff)
										);
									}
									else if(sp3source == 3) {
										predecessor = traceRecorder->getT(
											static_cast<std::size_t>(fn[static_cast<std::size_t>((lG + it2.sizes[lG]) - 1)] - it2PreLoff),
											static_cast<std::size_t>(rG - it2PreRoff)
										);
									}
								}
								SpfATraceState<NodeData> state{};
								state.leftNode = it1.preL_to_node[lF];
								state.rightNode = it2.preL_to_node[lG];
								state.predecessor = predecessor;
								state.cost = minCost;
								if(choice == SpfAChoice::DELETE_NODE) {
									state.operation = SpfATraceOperation::DELETE_NODE;
								}
								else if(choice == SpfAChoice::INSERT_NODE) {
									state.operation = SpfATraceOperation::INSERT_NODE;
								}
								else {
									state.operation = SpfATraceOperation::MATCH_OR_UPDATE;
									state.deltaSubproblem = traceRecorder->getDeltaOrigin(lF, lG);
								}
								std::size_t stateId = traceRecorder->addState(state);
								traceRecorder->setS(
									static_cast<std::size_t>(lF - it1PreLoff),
									static_cast<std::size_t>(lG - it2PreLoff),
									stateId
								);
								bool isTreeState = fForestIsTree && currentForestSize2 == it2.sizes[lG];
								traceRecorder->markRootStateIfTree(lF, lG, isTreeState, stateId);
							}
							lG = ft[static_cast<std::size_t>(lG)];
						}
				}

					if(rGminus1_in_preL == parent_of_rG_in_preL) {
						if(!rightPart) {
							if(leftPart) {
								setDeltaValue(endPathNode, parent_of_rG_in_preL, s[static_cast<std::size_t>((lFlast + 1) - it1PreLoff)][static_cast<std::size_t>((rGminus1_in_preL + 1) - it2PreLoff)]);
								if(traceRecorder != nullptr) {
									traceRecorder->setDeltaOrigin(
										endPathNode,
										parent_of_rG_in_preL,
										traceRecorder->getS(
											static_cast<std::size_t>((lFlast + 1) - it1PreLoff),
											static_cast<std::size_t>((rGminus1_in_preL + 1) - it2PreLoff)
										)
									);
								}
							}
							if(endPathNode > 0 && endPathNode == parent_of_endPathNode + 1 && endPathNode_in_preR == parent_of_endPathNode_in_preR + 1) {
								setDeltaValue(parent_of_endPathNode, parent_of_rG_in_preL, s[static_cast<std::size_t>(lFlast - it1PreLoff)][static_cast<std::size_t>((rGminus1_in_preL + 1) - it2PreLoff)]);
								if(traceRecorder != nullptr) {
									traceRecorder->setDeltaOrigin(
										parent_of_endPathNode,
										parent_of_rG_in_preL,
										traceRecorder->getS(
											static_cast<std::size_t>(lFlast - it1PreLoff),
											static_cast<std::size_t>((rGminus1_in_preL + 1) - it2PreLoff)
										)
									);
								}
							}
						}
						for(int lF = lFfirst; lF >= lFlast; --lF) {
							q[static_cast<std::size_t>(lF)] = s[static_cast<std::size_t>(lF - it1PreLoff)][static_cast<std::size_t>((parent_of_rG_in_preL + 1) - it2PreLoff)];
							if(traceRecorder != nullptr) {
								traceRecorder->setQ(
									static_cast<std::size_t>(lF),
									traceRecorder->getS(
										static_cast<std::size_t>(lF - it1PreLoff),
										static_cast<std::size_t>((parent_of_rG_in_preL + 1) - it2PreLoff)
									)
								);
							}
						}
					}
					for(int lG = lGfirst; lG >= lGlast; lG = ft[static_cast<std::size_t>(lG)]) {
						t[static_cast<std::size_t>(lG - it2PreLoff)][static_cast<std::size_t>(rG - it2PreRoff)] = s[static_cast<std::size_t>(lFlast - it1PreLoff)][static_cast<std::size_t>(lG - it2PreLoff)];
						if(traceRecorder != nullptr) {
							traceRecorder->setT(
								static_cast<std::size_t>(lG - it2PreLoff),
								static_cast<std::size_t>(rG - it2PreRoff),
								traceRecorder->getS(
									static_cast<std::size_t>(lFlast - it1PreLoff),
									static_cast<std::size_t>(lG - it2PreLoff)
								)
							);
						}
					}
				}
			}

		if(pathType == PathType::LEFT || (pathType == PathType::INNER && rightPart) || (pathType == PathType::INNER && !leftPart && !rightPart)) {
			if(startPathNode == -1) {
				lFfirst = endPathNode;
				rFfirst = it1.preL_to_preR[endPathNode];
			}
			else {
				rFfirst = it1.preL_to_preR[startPathNode] - 1;
				lFfirst = endPathNode + 1;
			}
			lFlast = endPathNode;
			lGlast = currentSubtreePreL2;
			lGfirst = (lGlast + subtreeSize2) - 1;
			rFlast = it1.preL_to_preR[endPathNode];
			fn[fn.size() - 1] = -1;
			for(int i = currentSubtreePreL2; i < currentSubtreePreL2 + subtreeSize2; ++i) {
				fn[static_cast<std::size_t>(i)] = -1;
				ft[static_cast<std::size_t>(i)] = -1;
			}
			tmpForestSize1 = currentForestSize1;
			tmpForestCost1 = currentForestCost1;

			for(int lG = lGfirst; lG >= lGlast; --lG) {
				rGfirst = it2.preL_to_preR[lG];
				updateFnArray(it2.preR_to_ln[rGfirst], rGfirst, it2.preL_to_preR[currentSubtreePreL2], fn);
				updateFtArray(it2.preR_to_ln[rGfirst], rGfirst, fn, ft);
				int lF = lFfirst;
				lGminus1_in_preR = lG <= currentSubtreePreL2 ? std::numeric_limits<int>::max() : it2.preL_to_preR[lG - 1];
				parent_of_lG = it2.parents[lG];
				parent_of_lG_in_preR = parent_of_lG == -1 ? -1 : it2.preL_to_preR[parent_of_lG];
				currentForestSize1 = tmpForestSize1;
				currentForestCost1 = tmpForestCost1;
				if(pathType == PathType::LEFT) {
					if(lG == currentSubtreePreL2) {
						rGlast = rGfirst;
					}
					else if(it2.children[parent_of_lG][0] != lG) {
						rGlast = rGfirst;
					}
					else {
						rGlast = it2.preL_to_preR[parent_of_lG] + 1;
					}
				}
				else {
					rGlast = rGfirst == it2.preL_to_preR[currentSubtreePreL2] ? rGfirst : it2.preL_to_preR[currentSubtreePreL2];
				}

				for(int rF = rFfirst; rF >= rFlast; --rF) {
					if(rF == rFlast) {
						lF = lFlast;
					}
					rF_in_preL = it1.preR_to_preL[rF];
					CCTNode<NodeData>* rFNode = it1.preL_to_node[rF_in_preL];
					currentForestSize1++;
						currentForestCost1 += deleteCost(*rFNode);
						currentForestSize2 = it2.sizes[lG];
						currentForestCost2 = subtreeInsertCost(it2, lG);
					rFSubtreeSize = it1.sizes[rF_in_preL];
					if(startPathNode > 0) {
						rFIsConsecutiveNodeOfCurrentPathNode = startPathNode_in_preR - rF == 1;
						rFIsRightSiblingOfCurrentPathNode = rF + rFSubtreeSize == startPathNode_in_preR;
					}
					else {
						rFIsConsecutiveNodeOfCurrentPathNode = false;
						rFIsRightSiblingOfCurrentPathNode = false;
					}
					fForestIsTree = rF_in_preL == lF;
					sp1spointer = &s[static_cast<std::size_t>((rF + 1) - it1PreRoff)];
					sp2spointer = &s[static_cast<std::size_t>(rF - it1PreRoff)];
					sp3spointer = &s[0];
					swritepointer = &s[static_cast<std::size_t>(rF - it1PreRoff)];
					sp1tpointer = &t[static_cast<std::size_t>(lG - it2PreLoff)];
					sp3tpointer = &t[static_cast<std::size_t>(lG - it2PreLoff)];
					sp1source = 1;
					sp3source = 1;
					if(fForestIsTree) {
						if(rFSubtreeSize == 1) {
							sp1source = 3;
						}
						else if(rFIsConsecutiveNodeOfCurrentPathNode) {
							sp1source = 2;
						}
						sp3 = 0;
						sp3source = 2;
					}
					else {
						if(rFIsConsecutiveNodeOfCurrentPathNode) {
							sp1source = 2;
						}
							sp3 = currentForestCost1 - subtreeDeleteCost(it1, rF_in_preL);
						if(rFIsRightSiblingOfCurrentPathNode) {
							sp3source = 3;
						}
					}
					if(sp3source == 1) {
						sp3spointer = &s[static_cast<std::size_t>((rF + rFSubtreeSize) - it1PreRoff)];
					}
					if(currentForestSize2 == 1) {
						sp2 = currentForestCost1;
					}
					else {
						sp2 = q[static_cast<std::size_t>(rF)];
					}
						int rG = rGfirst;
						rGfirst_in_preL = it2.preR_to_preL[rGfirst];
						currentForestSize2++;
						choice = SpfAChoice::DELETE_NODE;
						switch(sp1source) {
							case 1: sp1 = (*sp1spointer)[static_cast<std::size_t>(rG - it2PreRoff)]; break;
							case 2: sp1 = (*sp1tpointer)[static_cast<std::size_t>(rG - it2PreRoff)]; break;
							default: sp1 = currentForestCost2; break;
						}
							sp1 += deleteCost(*rFNode);
						minCost = sp1;
							sp2 += insertCost(*it2.preL_to_node[rGfirst_in_preL]);
						if(sp2 < minCost) {
							minCost = sp2;
							choice = SpfAChoice::INSERT_NODE;
						}
						if(sp3 < minCost) {
							sp3 += getDeltaValue(rF_in_preL, rGfirst_in_preL);
							if(sp3 < minCost) {
									sp3 += renameCost(*rFNode, *it2.preL_to_node[rGfirst_in_preL]);
								if(sp3 < minCost) {
									minCost = sp3;
									choice = SpfAChoice::MATCH_NODE;
								}
							}
						}
						(*swritepointer)[static_cast<std::size_t>(rG - it2PreRoff)] = minCost;
						if(traceRecorder != nullptr) {
							std::optional<std::size_t> predecessor{};
							if(choice == SpfAChoice::DELETE_NODE) {
								if(sp1source == 1) {
									predecessor = traceRecorder->getS(
										static_cast<std::size_t>((rF + 1) - it1PreRoff),
										static_cast<std::size_t>(rG - it2PreRoff)
									);
								}
								else if(sp1source == 2) {
									predecessor = traceRecorder->getT(
										static_cast<std::size_t>(lG - it2PreLoff),
										static_cast<std::size_t>(rG - it2PreRoff)
									);
								}
							}
							else if(choice == SpfAChoice::INSERT_NODE) {
								if(currentForestSize2 != 1) {
									predecessor = traceRecorder->getQ(static_cast<std::size_t>(rF));
								}
							}
							else {
								if(sp3source == 1) {
									predecessor = traceRecorder->getS(
										static_cast<std::size_t>((rF + rFSubtreeSize) - it1PreRoff),
										static_cast<std::size_t>(fn[static_cast<std::size_t>((rG + it2.sizes[rGfirst_in_preL]) - 1)] - it2PreRoff)
									);
								}
								else if(sp3source == 3) {
									predecessor = traceRecorder->getT(
										static_cast<std::size_t>(lG - it2PreLoff),
										static_cast<std::size_t>(fn[static_cast<std::size_t>((rG + it2.sizes[rGfirst_in_preL]) - 1)] - it2PreRoff)
									);
								}
							}
							SpfATraceState<NodeData> state{};
							state.leftNode = it1.preL_to_node[rF_in_preL];
							state.rightNode = it2.preL_to_node[rGfirst_in_preL];
							state.predecessor = predecessor;
							state.cost = minCost;
							if(choice == SpfAChoice::DELETE_NODE) {
								state.operation = SpfATraceOperation::DELETE_NODE;
							}
							else if(choice == SpfAChoice::INSERT_NODE) {
								state.operation = SpfATraceOperation::INSERT_NODE;
							}
							else {
								state.operation = SpfATraceOperation::MATCH_OR_UPDATE;
								state.deltaSubproblem = traceRecorder->getDeltaOrigin(rF_in_preL, rGfirst_in_preL);
							}
							std::size_t stateId = traceRecorder->addState(state);
							traceRecorder->setS(
								static_cast<std::size_t>(rF - it1PreRoff),
								static_cast<std::size_t>(rG - it2PreRoff),
								stateId
							);
							bool isTreeState = fForestIsTree && currentForestSize2 == it2.sizes[rGfirst_in_preL];
							traceRecorder->markRootStateIfTree(rF_in_preL, rGfirst_in_preL, isTreeState, stateId);
						}
						rG = ft[static_cast<std::size_t>(rG)];

						while(rG >= rGlast) {
							rG_in_preL = it2.preR_to_preL[rG];
							currentForestSize2++;
								currentForestCost2 += insertCost(*it2.preL_to_node[rG_in_preL]);
								choice = SpfAChoice::DELETE_NODE;
								switch(sp1source) {
									case 1: sp1 = (*sp1spointer)[static_cast<std::size_t>(rG - it2PreRoff)] + deleteCost(*rFNode); break;
									case 2: sp1 = (*sp1tpointer)[static_cast<std::size_t>(rG - it2PreRoff)] + deleteCost(*rFNode); break;
									default: sp1 = currentForestCost2 + deleteCost(*rFNode); break;
								}
								sp2 = (*sp2spointer)[static_cast<std::size_t>(fn[static_cast<std::size_t>(rG)] - it2PreRoff)] + insertCost(*it2.preL_to_node[rG_in_preL]);
							minCost = sp1;
							if(sp2 < minCost) {
								minCost = sp2;
								choice = SpfAChoice::INSERT_NODE;
							}
							sp3 = getDeltaValue(rF_in_preL, rG_in_preL);
							if(sp3 < minCost) {
								switch(sp3source) {
								case 1:
									sp3 += (*sp3spointer)[static_cast<std::size_t>(fn[static_cast<std::size_t>((rG + it2.sizes[rG_in_preL]) - 1)] - it2PreRoff)];
									break;
								case 2:
										sp3 += currentForestCost2 - subtreeInsertCost(it2, rG_in_preL);
									break;
								default:
									sp3 += (*sp3tpointer)[static_cast<std::size_t>(fn[static_cast<std::size_t>((rG + it2.sizes[rG_in_preL]) - 1)] - it2PreRoff)];
									break;
								}
								if(sp3 < minCost) {
										sp3 += renameCost(*rFNode, *it2.preL_to_node[rG_in_preL]);
									if(sp3 < minCost) {
										minCost = sp3;
										choice = SpfAChoice::MATCH_NODE;
									}
								}
							}
							(*swritepointer)[static_cast<std::size_t>(rG - it2PreRoff)] = minCost;
							if(traceRecorder != nullptr) {
								std::optional<std::size_t> predecessor{};
								if(choice == SpfAChoice::DELETE_NODE) {
									if(sp1source == 1) {
										predecessor = traceRecorder->getS(
											static_cast<std::size_t>((rF + 1) - it1PreRoff),
											static_cast<std::size_t>(rG - it2PreRoff)
										);
									}
									else if(sp1source == 2) {
										predecessor = traceRecorder->getT(
											static_cast<std::size_t>(lG - it2PreLoff),
											static_cast<std::size_t>(rG - it2PreRoff)
										);
									}
								}
								else if(choice == SpfAChoice::INSERT_NODE) {
									predecessor = traceRecorder->getS(
										static_cast<std::size_t>(rF - it1PreRoff),
										static_cast<std::size_t>(fn[static_cast<std::size_t>(rG)] - it2PreRoff)
									);
								}
								else {
									if(sp3source == 1) {
										predecessor = traceRecorder->getS(
											static_cast<std::size_t>((rF + rFSubtreeSize) - it1PreRoff),
											static_cast<std::size_t>(fn[static_cast<std::size_t>((rG + it2.sizes[rG_in_preL]) - 1)] - it2PreRoff)
										);
									}
									else if(sp3source == 3) {
										predecessor = traceRecorder->getT(
											static_cast<std::size_t>(lG - it2PreLoff),
											static_cast<std::size_t>(fn[static_cast<std::size_t>((rG + it2.sizes[rG_in_preL]) - 1)] - it2PreRoff)
										);
									}
								}
								SpfATraceState<NodeData> state{};
								state.leftNode = it1.preL_to_node[rF_in_preL];
								state.rightNode = it2.preL_to_node[rG_in_preL];
								state.predecessor = predecessor;
								state.cost = minCost;
								if(choice == SpfAChoice::DELETE_NODE) {
									state.operation = SpfATraceOperation::DELETE_NODE;
								}
								else if(choice == SpfAChoice::INSERT_NODE) {
									state.operation = SpfATraceOperation::INSERT_NODE;
								}
								else {
									state.operation = SpfATraceOperation::MATCH_OR_UPDATE;
									state.deltaSubproblem = traceRecorder->getDeltaOrigin(rF_in_preL, rG_in_preL);
								}
								std::size_t stateId = traceRecorder->addState(state);
								traceRecorder->setS(
									static_cast<std::size_t>(rF - it1PreRoff),
									static_cast<std::size_t>(rG - it2PreRoff),
									stateId
								);
								bool isTreeState = fForestIsTree && currentForestSize2 == it2.sizes[rG_in_preL];
								traceRecorder->markRootStateIfTree(rF_in_preL, rG_in_preL, isTreeState, stateId);
							}
							rG = ft[static_cast<std::size_t>(rG)];
						}
				}

					if(lG > currentSubtreePreL2 && lG - 1 == parent_of_lG) {
						if(rightPart) {
							setDeltaValue(endPathNode, parent_of_lG, s[static_cast<std::size_t>((rFlast + 1) - it1PreRoff)][static_cast<std::size_t>((lGminus1_in_preR + 1) - it2PreRoff)]);
							if(traceRecorder != nullptr) {
								traceRecorder->setDeltaOrigin(
									endPathNode,
									parent_of_lG,
									traceRecorder->getS(
										static_cast<std::size_t>((rFlast + 1) - it1PreRoff),
										static_cast<std::size_t>((lGminus1_in_preR + 1) - it2PreRoff)
									)
								);
							}
						}
						if(endPathNode > 0 && endPathNode == parent_of_endPathNode + 1 && endPathNode_in_preR == parent_of_endPathNode_in_preR + 1) {
							setDeltaValue(parent_of_endPathNode, parent_of_lG, s[static_cast<std::size_t>(rFlast - it1PreRoff)][static_cast<std::size_t>((lGminus1_in_preR + 1) - it2PreRoff)]);
							if(traceRecorder != nullptr) {
								traceRecorder->setDeltaOrigin(
									parent_of_endPathNode,
									parent_of_lG,
									traceRecorder->getS(
										static_cast<std::size_t>(rFlast - it1PreRoff),
										static_cast<std::size_t>((lGminus1_in_preR + 1) - it2PreRoff)
									)
								);
							}
						}
						for(int rF = rFfirst; rF >= rFlast; --rF) {
							q[static_cast<std::size_t>(rF)] = s[static_cast<std::size_t>(rF - it1PreRoff)][static_cast<std::size_t>((parent_of_lG_in_preR + 1) - it2PreRoff)];
							if(traceRecorder != nullptr) {
								traceRecorder->setQ(
									static_cast<std::size_t>(rF),
									traceRecorder->getS(
										static_cast<std::size_t>(rF - it1PreRoff),
										static_cast<std::size_t>((parent_of_lG_in_preR + 1) - it2PreRoff)
									)
								);
							}
						}
					}
					for(int rG = rGfirst; rG >= rGlast; rG = ft[static_cast<std::size_t>(rG)]) {
						t[static_cast<std::size_t>(lG - it2PreLoff)][static_cast<std::size_t>(rG - it2PreRoff)] = s[static_cast<std::size_t>(rFlast - it1PreRoff)][static_cast<std::size_t>(rG - it2PreRoff)];
						if(traceRecorder != nullptr) {
							traceRecorder->setT(
								static_cast<std::size_t>(lG - it2PreLoff),
								static_cast<std::size_t>(rG - it2PreRoff),
								traceRecorder->getS(
									static_cast<std::size_t>(rFlast - it1PreRoff),
									static_cast<std::size_t>(rG - it2PreRoff)
								)
							);
						}
					}
				}
			}

		startPathNode = endPathNode;
		endPathNode = it1.parents[endPathNode];
	}
	return minCost;
}

template <class NodeData, class CostModel>
unsigned long computeEditScriptCostFromOperations(
	const std::vector<EditOperation<NodeData>>& operations,
	const CostModel& costModel
) {
	unsigned long totalCost = 0;
	for(const auto& operation : operations) {
		switch(operation.type) {
			case EditOperation<NodeData>::REMOVE:
				if(operation.arg1 != nullptr) {
					totalCost += costDelete(costModel, *operation.arg1);
				}
				break;
			case EditOperation<NodeData>::INSERT:
				if(operation.arg2 != nullptr) {
					totalCost += costInsert(costModel, *operation.arg2);
				}
				break;
			case EditOperation<NodeData>::UPDATE:
			case EditOperation<NodeData>::MATCH:
				if(operation.arg1 != nullptr && operation.arg2 != nullptr) {
					totalCost += costMatch(costModel, *operation.arg1, *operation.arg2);
				}
				break;
		}
	}
	return totalCost;
}

template <class NodeData>
void appendSpfATraceScript(
	const SpfATraceRecorder<NodeData>& traceRecorder,
	std::size_t stateId,
	std::vector<EditOperation<NodeData>>& operations,
	std::unordered_set<std::size_t>& activeStates
) {
	if(!activeStates.insert(stateId).second) {
		throw std::logic_error("Cycle detected while reconstructing spfA edit script.");
	}

	const SpfATraceState<NodeData>& state = traceRecorder.getState(stateId);
	if(state.predecessor.has_value()) {
		appendSpfATraceScript(traceRecorder, *state.predecessor, operations, activeStates);
	}
	if(state.deltaSubproblem.has_value()) {
		appendSpfATraceScript(traceRecorder, *state.deltaSubproblem, operations, activeStates);
	}

	switch(state.operation) {
		case SpfATraceOperation::DELETE_NODE:
			if(state.leftNode != nullptr) {
				operations.emplace_back(EditOperation<NodeData>::REMOVE, state.leftNode);
			}
			break;
		case SpfATraceOperation::INSERT_NODE:
			if(state.rightNode != nullptr) {
				operations.emplace_back(EditOperation<NodeData>::INSERT, nullptr, state.rightNode);
			}
			break;
		case SpfATraceOperation::MATCH_OR_UPDATE:
			if(state.leftNode != nullptr && state.rightNode != nullptr) {
				typename EditOperation<NodeData>::Type opType =
					sameNodeLabel(*state.leftNode, *state.rightNode)
						? EditOperation<NodeData>::MATCH
						: EditOperation<NodeData>::UPDATE;
				operations.emplace_back(opType, state.leftNode, state.rightNode);
			}
			break;
	}

	activeStates.erase(stateId);
}

template <class NodeData>
TreeEditDistance<NodeData> reconstructSpfAEditScript(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const SpfATraceRecorder<NodeData>& traceRecorder,
	unsigned long expectedDistance,
	AptedCacheContext<NodeData>& context,
	const auto& costModel
) {
	std::optional<std::size_t> rootStateId = traceRecorder.getRootStateId();
	if(!rootStateId.has_value()) {
		TreeEditDistance<NodeData> fallback = buildFallbackBoundaryScript(leftRoot, rightRoot, context, costModel);
		fallback.distance = expectedDistance;
		return fallback;
	}

	TreeEditDistance<NodeData> result{};
	std::unordered_set<std::size_t> activeStates{};
	appendSpfATraceScript(traceRecorder, *rootStateId, result.editOperations, activeStates);
	result.distance = computeEditScriptCostFromOperations(result.editOperations, costModel);
	if(result.distance != expectedDistance) {
		TreeEditDistance<NodeData> fallback = buildFallbackBoundaryScript(leftRoot, rightRoot, context, costModel);
		fallback.distance = expectedDistance;
		return fallback;
	}
	return result;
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

template <class NodeData>
std::vector<CCTNode<NodeData>*> removeWholeLeftTree(
	const std::vector<CCTNode<NodeData>*>& forest
) {
	if(forest.empty()) {
		return {};
	}

	return std::vector<CCTNode<NodeData>*>{forest.begin() + 1, forest.end()};
}

template <class NodeData, class CostModel>
unsigned long getForestDeleteCost(
	const std::vector<CCTNode<NodeData>*>& forest,
	AptedCacheContext<NodeData>& context,
	const CostModel& costModel
) {
	unsigned long deleteCost = 0;
	for(auto* node : forest) {
		if(node != nullptr) {
			std::vector<CCTNode<NodeData>*> subtreeNodes{};
			collectSubtreePostOrderNodes(*node, subtreeNodes);
			for(auto* subtreeNode : subtreeNodes) {
				deleteCost += costDelete(costModel, *subtreeNode);
			}
		}
	}
	return deleteCost;
}

template <class NodeData, class CostModel>
unsigned long getForestInsertCost(
	const std::vector<CCTNode<NodeData>*>& forest,
	AptedCacheContext<NodeData>& context,
	const CostModel& costModel
) {
	(void)context;
	unsigned long insertCost = 0;
	for(auto* node : forest) {
		if(node != nullptr) {
			std::deque<CCTNode<NodeData>*> subtreeNodes{};
			collectSubtreePreOrderNodes(*node, subtreeNodes);
			for(auto* subtreeNode : subtreeNodes) {
				insertCost += costInsert(costModel, *subtreeNode);
			}
		}
	}
	return insertCost;
}

enum class TreePairDecision : unsigned char {
	MAP_ROOTS,
	REPLACE_WHOLE_TREE
};

inline TreePairDecision chooseTreePairDecision(unsigned long mappedCost, unsigned long replacementCost) {
	if(replacementCost <= mappedCost) {
		return TreePairDecision::REPLACE_WHOLE_TREE;
	}
	return TreePairDecision::MAP_ROOTS;
}

template <class NodeData, class CostModel>
std::vector<EnumeratedSubforest<NodeData>> enumerateForestStates(
	const std::vector<CCTNode<NodeData>*>& initialForest,
	AptedCacheContext<NodeData>& context,
	const CostModel& costModel,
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
		state.deleteToEmptyCost = getForestDeleteCost(currentForest, context, costModel);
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
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	DPTable<NodeData>* treeDistances = nullptr
);

template <class NodeData, class CostModel>
unsigned long computeTreeDistanceCost(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	const CostModel& costModel,
	DPTable<NodeData>* treeDistances
);

template <class NodeData, class CostModel>
unsigned long computeMappedTreeDistanceCost(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	const CostModel& costModel,
	DPTable<NodeData>* treeDistances
);

template <class NodeData, class CostModel>
unsigned long computeWholeTreeReplacementCost(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	const CostModel& costModel
);

template <class NodeData>
void appendTreeEditScript(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	const auto& costModel,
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
	const auto& costModel,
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
			costModel,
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
			costModel,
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
		costModel,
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
		costModel,
		operations
	);
}

template <class NodeData, class CostModel>
unsigned long computeForestDistanceCost(
	const std::vector<CCTNode<NodeData>*>& leftForest,
	const std::vector<CCTNode<NodeData>*>& rightForest,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	const CostModel& costModel,
	DPTable<NodeData>* outputTable = nullptr,
	DPTable<NodeData>* treeDistances = nullptr
) {
	auto leftStates = enumerateForestStates(leftForest, context, costModel, 1);
	auto rightStates = enumerateForestStates(rightForest, context, costModel, 2);
	DPTable<NodeData> localTable(leftStates.size(), rightStates.size(), 0);

	localTable.at(leftStates.size() - 1, rightStates.size() - 1) = 0;

	for(std::size_t row = leftStates.size() - 1; row-- > 0; ) {
		localTable.at(row, rightStates.size() - 1) =
			localTable.at(leftStates[row].deleteLeftRootStateIndex, rightStates.size() - 1) + leftStates[row].deleteToEmptyCost;
	}
	for(std::size_t col = rightStates.size() - 1; col-- > 0; ) {
		localTable.at(leftStates.size() - 1, col) =
			localTable.at(leftStates.size() - 1, rightStates[col].deleteLeftRootStateIndex) + rightStates[col].deleteToEmptyCost;
	}

	for(std::size_t row = leftStates.size() - 1; row-- > 0; ) {
		for(std::size_t col = rightStates.size() - 1; col-- > 0; ) {
			CCTNode<NodeData>* leftRoot = leftStates[row].leftTreeRoot;
			CCTNode<NodeData>* rightRoot = rightStates[col].leftTreeRoot;

			const unsigned long deleteCandidate =
				localTable.at(leftStates[row].deleteLeftRootStateIndex, col) + costDelete(costModel, *leftRoot);
			const unsigned long insertCandidate =
				localTable.at(row, rightStates[col].deleteLeftRootStateIndex) + costInsert(costModel, *rightRoot);
			const unsigned long matchCandidate =
				computeTreeDistanceCost(*leftRoot, *rightRoot, context, treeDistanceMemo, costModel, treeDistances) +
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

template <class NodeData, class CostModel>
void reconstructForestEditScript(
	const std::vector<CCTNode<NodeData>*>& leftForest,
	const std::vector<CCTNode<NodeData>*>& rightForest,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	const CostModel& costModel,
	std::vector<EditOperation<NodeData>>& operations
) {
	auto leftStates = enumerateForestStates(leftForest, context, costModel, 1);
	auto rightStates = enumerateForestStates(rightForest, context, costModel, 2);
	DPTable<NodeData> localTable(leftStates.size(), rightStates.size(), 0);
	std::vector<std::vector<ForestDecision>> decisions(
		leftStates.size(),
		std::vector<ForestDecision>(rightStates.size(), ForestDecision::TERMINAL)
	);

	localTable.at(leftStates.size() - 1, rightStates.size() - 1) = 0;
	decisions.back().back() = ForestDecision::TERMINAL;

	for(std::size_t row = leftStates.size() - 1; row-- > 0; ) {
		localTable.at(row, rightStates.size() - 1) =
			localTable.at(leftStates[row].deleteLeftRootStateIndex, rightStates.size() - 1) +
			costDelete(costModel, *leftStates[row].leftTreeRoot);
		decisions[row][rightStates.size() - 1] = ForestDecision::DELETE_LEFT_ROOT;
	}
	for(std::size_t col = rightStates.size() - 1; col-- > 0; ) {
		localTable.at(leftStates.size() - 1, col) =
			localTable.at(leftStates.size() - 1, rightStates[col].deleteLeftRootStateIndex) +
			costInsert(costModel, *rightStates[col].leftTreeRoot);
		decisions[leftStates.size() - 1][col] = ForestDecision::INSERT_LEFT_ROOT;
	}

	for(std::size_t row = leftStates.size() - 1; row-- > 0; ) {
		for(std::size_t col = rightStates.size() - 1; col-- > 0; ) {
			CCTNode<NodeData>* leftRoot = leftStates[row].leftTreeRoot;
			CCTNode<NodeData>* rightRoot = rightStates[col].leftTreeRoot;

			const unsigned long deleteCandidate =
				localTable.at(leftStates[row].deleteLeftRootStateIndex, col) + costDelete(costModel, *leftRoot);
			const unsigned long insertCandidate =
				localTable.at(row, rightStates[col].deleteLeftRootStateIndex) + costInsert(costModel, *rightRoot);
			const unsigned long matchCandidate =
				computeTreeDistanceCost(*leftRoot, *rightRoot, context, treeDistanceMemo, costModel, static_cast<DPTable<NodeData>*>(nullptr)) +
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
		costModel,
		operations
	);
}

template <class NodeData, class CostModel>
TreeEditDistance<NodeData> computeForestDistance(
	const std::vector<CCTNode<NodeData>*>& leftForest,
	const std::vector<CCTNode<NodeData>*>& rightForest,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	const CostModel& costModel,
	DPTable<NodeData>* outputTable = nullptr,
	DPTable<NodeData>* treeDistances = nullptr
) {
	TreeEditDistance<NodeData> result{};
	result.distance = computeForestDistanceCost(leftForest, rightForest, context, treeDistanceMemo, costModel, outputTable, treeDistances);
	result.editOperations.reserve(
		getForestDeleteCost(leftForest, context, costModel) + getForestDeleteCost(rightForest, context, costModel)
	);
	reconstructForestEditScript(leftForest, rightForest, context, treeDistanceMemo, costModel, result.editOperations);
	return result;
}

template <class NodeData, class CostModel>
TreeEditDistance<NodeData> buildFallbackBoundaryScript(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	const CostModel& costModel
) {
	TreeDistanceMemo<NodeData> treeDistanceMemo{leftRoot, rightRoot};
	return computeForestDistance(
		std::vector<CCTNode<NodeData>*>{&leftRoot},
		std::vector<CCTNode<NodeData>*>{&rightRoot},
		context,
		treeDistanceMemo,
		costModel
	);
}

template <class NodeData, class CostModel>
unsigned long computeTreeDistanceCost(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	const CostModel& costModel,
	DPTable<NodeData>* treeDistances
) {
	if(treeDistanceMemo.contains(leftRoot, rightRoot)) {
		unsigned long cachedDistance = treeDistanceMemo.at(leftRoot, rightRoot);
		setInitializedDistance(treeDistances, leftRoot, rightRoot, cachedDistance);
		return cachedDistance;
	}

	const unsigned long mappedCost = computeMappedTreeDistanceCost(
		leftRoot,
		rightRoot,
		context,
		treeDistanceMemo,
		costModel,
		treeDistances
	);
	const unsigned long replacementCost = computeWholeTreeReplacementCost(leftRoot, rightRoot, context, costModel);
	unsigned long distance =
		chooseTreePairDecision(mappedCost, replacementCost) == TreePairDecision::REPLACE_WHOLE_TREE
			? replacementCost
			: mappedCost;

	treeDistanceMemo.set(leftRoot, rightRoot, distance);
	setInitializedDistance(treeDistances, leftRoot, rightRoot, distance);
	return distance;
}

template <class NodeData, class CostModel>
unsigned long computeMappedTreeDistanceCost(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	const CostModel& costModel,
	DPTable<NodeData>* treeDistances
) {
	std::vector<CCTNode<NodeData>*> leftChildren(leftRoot.children.begin(), leftRoot.children.end());
	std::vector<CCTNode<NodeData>*> rightChildren(rightRoot.children.begin(), rightRoot.children.end());
	return
		costMatch(costModel, leftRoot, rightRoot) +
		computeForestDistanceCost(
			leftChildren,
			rightChildren,
			context,
			treeDistanceMemo,
			costModel,
			static_cast<DPTable<NodeData>*>(nullptr),
			treeDistances
		);
}

template <class NodeData, class CostModel>
unsigned long computeWholeTreeReplacementCost(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	const CostModel& costModel
) {
	return
		getForestDeleteCost(std::vector<CCTNode<NodeData>*>{&leftRoot}, context, costModel) +
		getForestInsertCost(std::vector<CCTNode<NodeData>*>{&rightRoot}, context, costModel);
}

template <class NodeData>
void appendTreeEditScript(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	const auto& costModel,
	std::vector<EditOperation<NodeData>>& operations
) {
	const unsigned long mappedCost = computeMappedTreeDistanceCost(
		leftRoot,
		rightRoot,
		context,
		treeDistanceMemo,
		costModel,
		static_cast<DPTable<NodeData>*>(nullptr)
	);
	const unsigned long replacementCost = computeWholeTreeReplacementCost(leftRoot, rightRoot, context, costModel);
	if(chooseTreePairDecision(mappedCost, replacementCost) == TreePairDecision::REPLACE_WHOLE_TREE) {
		TreeEditDistance<NodeData> deletionScript = deleteWholeTreeScript(leftRoot, costModel);
		TreeEditDistance<NodeData> insertionScript = insertWholeTreeScript(rightRoot, costModel);
		operations.insert(operations.end(), deletionScript.editOperations.begin(), deletionScript.editOperations.end());
		operations.insert(operations.end(), insertionScript.editOperations.begin(), insertionScript.editOperations.end());
		return;
	}

	typename EditOperation<NodeData>::Type rootOpType =
		sameNodeLabel(leftRoot, rightRoot) ? EditOperation<NodeData>::MATCH : EditOperation<NodeData>::UPDATE;
	operations.emplace_back(rootOpType, &leftRoot, &rightRoot);

	std::vector<CCTNode<NodeData>*> leftChildren(leftRoot.children.begin(), leftRoot.children.end());
	std::vector<CCTNode<NodeData>*> rightChildren(rightRoot.children.begin(), rightRoot.children.end());
	reconstructForestEditScript(leftChildren, rightChildren, context, treeDistanceMemo, costModel, operations);
}

template <class NodeData, class CostModel>
TreeEditDistance<NodeData> computePeriod(
	CCTNode<NodeData>& vp,
	CCTNode<NodeData>& G,
	AptedCacheContext<NodeData>& context,
	const DeltaVwMemo<NodeData>& computedDeltaVw,
	DPTable<NodeData>& T,
	const CostModel& costModel,
	DPTable<NodeData>* treeDistances = nullptr
) {
	(void)computedDeltaVw;
	TreeDistanceMemo<NodeData> treeDistanceMemo{vp, G};
	return computeForestDistance(
		std::vector<CCTNode<NodeData>*>{&vp},
		std::vector<CCTNode<NodeData>*>{&G},
		context,
		treeDistanceMemo,
		costModel,
		&T,
		treeDistances
	);
}

template <class NodeData, class CostModel>
unsigned long computeDeltaVwCost(
	CCTNode<NodeData>& v,
	CCTNode<NodeData>& rootG,
	AptedCacheContext<NodeData>& context,
	DeltaVwMemo<NodeData>& deltaVwMemo,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	const CostModel& costModel,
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
		costModel,
		&T
	);
	return deltaVwMemo.set(v, distance);
}

template <class NodeData, class CostModel>
TreeEditDistance<NodeData> computeDelta_vw(
	CCTNode<NodeData>& v,
	CCTNode<NodeData>& rootG,
	AptedCacheContext<NodeData>& context,
	DeltaVwMemo<NodeData>& deltaVwMemo,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	const CostModel& costModel,
	DPTable<NodeData>& T
) {
	TreeEditDistance<NodeData> result{};
	result.distance = computeDeltaVwCost(v, rootG, context, deltaVwMemo, treeDistanceMemo, costModel, T);
	result.editOperations.reserve(
		getForestDeleteCost(std::vector<CCTNode<NodeData>*>{&v}, context, costModel) +
		getForestDeleteCost(std::vector<CCTNode<NodeData>*>{&rootG}, context, costModel)
	);
	reconstructForestEditScript(
		std::vector<CCTNode<NodeData>*>{&v},
		std::vector<CCTNode<NodeData>*>{&rootG},
		context,
		treeDistanceMemo,
		costModel,
		result.editOperations
	);
	return result;
}

template <class NodeData, class CostModel>
void computeDelta_vw(
	const std::vector<CCTNode<NodeData>*>& topLightNodes,
	CCTNode<NodeData>& rootG,
	AptedCacheContext<NodeData>& context,
	DeltaVwMemo<NodeData>& deltaVwMemo,
	const CostModel& costModel
) {
	TreeDistanceMemo<NodeData> treeDistanceMemo{};
	DPTable<NodeData> T{};
	for(auto* v : topLightNodes) {
		if(v != nullptr) {
			if(treeDistanceMemo.empty()) {
				treeDistanceMemo.reset(*v, rootG);
			}
			computeDeltaVwCost(*v, rootG, context, deltaVwMemo, treeDistanceMemo, costModel, T);
		}
	}
}

template <class NodeData, class CostModel>
void computePeriod(CCTNode<NodeData>& vp, CCTNode<NodeData>& G, AptedCacheContext<NodeData>& context, const CostModel& costModel) {
	DeltaVwMemo<NodeData> deltaVwMemo{vp};
	TreeDistanceMemo<NodeData> treeDistanceMemo{vp, G};
	DPTable<NodeData> T{};
	(void)computeDelta_vw(vp, G, context, deltaVwMemo, treeDistanceMemo, costModel, T);
}

template <class NodeData, class CostModel>
unsigned long runDeltaSinglePath(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	PathType gammaType,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& dp,
	BoundaryPathIndexerCache<NodeData>& indexerCache,
	const CostModel& costModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	int explicitPathLeafPreL = -1,
	bool treesSwapped = false
) {
	BoundaryPathIndexer<NodeData>& leftIndexer = indexerCache.forSubtree(F, 0, costModel);
	BoundaryPathIndexer<NodeData>& rightIndexer = indexerCache.forSubtree(G, 1, costModel);

	// Dispatch to the path-specific single-path function chosen by the optimal
	// strategy. When treesSwapped is true, SPF kernels must keep the global delta
	// table in the original orientation by flipping cost/delta access internally,
	// exactly like Java APTED. This avoids transposing O(|F|*|G|) tables in the
	// recursive hot path.
	if(gammaType == PathType::LEFT) {
		return spfL(leftIndexer, rightIndexer, context, dp, costModel, treeDistances, scriptMemo, treesSwapped);
	}
	if(gammaType == PathType::RIGHT) {
		return spfR(leftIndexer, rightIndexer, context, dp, costModel, treeDistances, scriptMemo, treesSwapped);
	}

	// Legacy callers may still provide only path type. Full APTED execution passes
	// an explicit leaf preL chosen by the all-path strategy table.
	const int pathLeafPreL = explicitPathLeafPreL >= 0
		? explicitPathLeafPreL
		: getStrategyPathLeafPreL(F, gammaType, leftIndexer, context);
	SpfATraceRecorder<NodeData> traceRecorder{};
	SpfATraceRecorder<NodeData>* traceRecorderPtr = scriptMemo != nullptr ? &traceRecorder : nullptr;
	unsigned long distance = spfA(leftIndexer, rightIndexer, pathLeafPreL, gammaType, dp, costModel, traceRecorderPtr, treesSwapped);
	if(scriptMemo != nullptr) {
		TreeEditDistance<NodeData> scriptedDistance = reconstructSpfAEditScript(
			F,
			G,
			traceRecorder,
			distance,
			context,
			costModel
		);
		scriptMemo->set(F, G, std::move(scriptedDistance));
	}
	return distance;
}

template <class NodeData, class CostModel>
unsigned long runDeltaSinglePath(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	PathType gammaType,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& dp,
	const CostModel& costModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	int explicitPathLeafPreL = -1,
	bool treesSwapped = false
) {
	BoundaryPathIndexerCache<NodeData> indexerCache{};
	return runDeltaSinglePath(
		F,
		G,
		gammaType,
		context,
		dp,
		indexerCache,
		costModel,
		treeDistances,
		scriptMemo,
		explicitPathLeafPreL,
		treesSwapped
	);
}

template <class NodeData, class CostModel>
unsigned long getOrComputeKnownTreeDistance(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& treeDistances,
	TreeDistanceMemo<NodeData>& treeDistanceMemo,
	const CostModel& costModel
) {
	if(hasInitializedDistance(treeDistances, leftRoot, rightRoot)) {
		return getInitializedDistance(treeDistances, leftRoot, rightRoot);
	}
	return computeTreeDistanceCost(leftRoot, rightRoot, context, treeDistanceMemo, costModel, &treeDistances);
}

template <class NodeData, class CostModel>
void appendTreeEditScriptFromKnownDistances(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData>& delta,
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	const CostModel& costModel,
	std::vector<EditOperation<NodeData>>& operations
) ;

template <class NodeData>
class ForestDistanceMatrix {
public:
	ForestDistanceMatrix(std::size_t rows, std::size_t cols)
		: rowCount(rows), columnCount(cols), values(rows * cols, 0UL) {}

	unsigned long& at(std::size_t row, std::size_t col) {
		return values[row * columnCount + col];
	}

	const unsigned long& at(std::size_t row, std::size_t col) const {
		return values[row * columnCount + col];
	}

private:
	std::size_t rowCount = 0;
	std::size_t columnCount = 0;
	std::vector<unsigned long> values{};
};

template <class NodeData>
CCTNode<NodeData>& getNodeByPostOrder(const BoundaryPathIndexer<NodeData>& indexer, int postOrderId) {
	return *indexer.preL_to_node.at(indexer.postL_to_preL.at(postOrderId));
}

template <class NodeData>
unsigned long getSubtreeDeleteCost(const BoundaryPathIndexer<NodeData>& indexer, CCTNode<NodeData>& root) {
	return indexer.preL_to_sumDelCost.at(indexer.preLByNode.at(&root));
}

template <class NodeData>
unsigned long getSubtreeInsertCost(const BoundaryPathIndexer<NodeData>& indexer, CCTNode<NodeData>& root) {
	return indexer.preL_to_sumInsCost.at(indexer.preLByNode.at(&root));
}

template <class NodeData, class CostModel>
unsigned long getKnownMappedTreeDistanceFromDelta(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData>& delta,
	const CostModel& costModel
) {
	// During GTED, delta stores the forest distance below the two subtree roots.
	// Java APTED's mapping phase reconstructs subtree pairs by reading this cached
	// value and adding the root rename/match cost, instead of calling TED again.
	return readOrientedDeltaValue(
		delta,
		leftRoot,
		rightRoot,
		false
	) + costMatch(costModel, leftRoot, rightRoot);
}

template <class NodeData, class CostModel>
ForestDistanceMatrix<NodeData> computeKnownForestDistanceMatrix(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData>& delta,
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer,
	const CostModel& costModel
) {
	const int leftBasePostL = leftIndexer.postL_to_lld[static_cast<int>(leftRoot.postOrderId)];
	const int rightBasePostL = rightIndexer.postL_to_lld[static_cast<int>(rightRoot.postOrderId)];
	const std::size_t rowLimit = static_cast<std::size_t>(leftRoot.postOrderId) + 1U - static_cast<std::size_t>(leftBasePostL);
	const std::size_t colLimit = static_cast<std::size_t>(rightRoot.postOrderId) + 1U - static_cast<std::size_t>(rightBasePostL);
	ForestDistanceMatrix<NodeData> forestdist(rowLimit + 1U, colLimit + 1U);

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
				const int leftLld = leftIndexer.postL_to_lld[leftPostOrderId];
				const int rightLld = rightIndexer.postL_to_lld[rightPostOrderId];
				if(leftLld == leftBasePostL && rightLld == rightBasePostL) {
					pairCandidate = forestdist.at(row - 1, col - 1) + costMatch(costModel, leftNode, rightNode);
				} else {
					const std::size_t leftLldRow = static_cast<std::size_t>(leftLld - leftBasePostL);
					const std::size_t rightLldCol = static_cast<std::size_t>(rightLld - rightBasePostL);
					// Mirror Java forestDist(...): non-trivial subtree pairs use the
					// precomputed delta entry plus the root update cost. The previous C++
					// version fell back to computeTreeDistanceCost(...) here, which
					// recursively rebuilt subtree TED during mapping and dominated runtime.
					pairCandidate = forestdist.at(leftLldRow, rightLldCol) + getKnownMappedTreeDistanceFromDelta(
						leftNode,
						rightNode,
						delta,
						costModel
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

template <class NodeData, class CostModel>
void appendMappedTreeEditScriptFromKnownDistances(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData>& delta,
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	const CostModel& costModel,
	std::vector<EditOperation<NodeData>>& operations
) {
	const int leftBasePostL = leftIndexer.postL_to_lld[static_cast<int>(leftRoot.postOrderId)];
	const int rightBasePostL = rightIndexer.postL_to_lld[static_cast<int>(rightRoot.postOrderId)];
	const auto forestdist = computeKnownForestDistanceMatrix(
		leftRoot,
		rightRoot,
		delta,
		leftIndexer,
		rightIndexer,
		costModel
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
			static_cast<std::size_t>(leftIndexer.postL_to_lld[static_cast<int>(leftNode.postOrderId)] - leftBasePostL);
		const std::size_t rightLldCol =
			static_cast<std::size_t>(rightIndexer.postL_to_lld[static_cast<int>(rightNode.postOrderId)] - rightBasePostL);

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
			delta,
			leftIndexer,
			rightIndexer,
			costModel,
			operations
		);
	};

	backtrack(
		backtrack,
		static_cast<std::size_t>(leftRoot.postOrderId) + 1U - static_cast<std::size_t>(leftBasePostL),
		static_cast<std::size_t>(rightRoot.postOrderId) + 1U - static_cast<std::size_t>(rightBasePostL)
	);
}

template <class NodeData, class CostModel>
void appendTreeEditScriptFromKnownDistances(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	const DPTable<NodeData>& delta,
	BoundaryPathIndexer<NodeData>& leftIndexer,
	BoundaryPathIndexer<NodeData>& rightIndexer,
	const CostModel& costModel,
	std::vector<EditOperation<NodeData>>& operations
) {
	appendMappedTreeEditScriptFromKnownDistances(
		leftRoot,
		rightRoot,
		delta,
		leftIndexer,
		rightIndexer,
		costModel,
		operations
	);
}

template <class NodeData, class CostModel>
TreeEditDistance<NodeData> reconstructTreeEditDistanceFromKnownDistances(
	CCTNode<NodeData>& leftRoot,
	CCTNode<NodeData>& rightRoot,
	AptedCacheContext<NodeData>& context,
	const DPTable<NodeData>& delta,
	const CostModel& costModel
) {
	TreeEditDistance<NodeData> result{};
	// GTED stores the final distance for the full input trees in D(root, root),
	// while the remaining cells stay as delta values used by the Java-style
	// mapping backtracker below.
	result.distance = delta.at(leftRoot, rightRoot);
	result.editOperations.reserve(
		static_cast<std::size_t>(getSubtreeSize(leftRoot, context)) +
		static_cast<std::size_t>(getSubtreeSize(rightRoot, context))
	);
	BoundaryPathIndexerCache<NodeData> indexerCache{};
	BoundaryPathIndexer<NodeData>& leftIndexer = indexerCache.forSubtree(leftRoot, 0, costModel);
	BoundaryPathIndexer<NodeData>& rightIndexer = indexerCache.forSubtree(rightRoot, 1, costModel);
	appendTreeEditScriptFromKnownDistances(
		leftRoot,
		rightRoot,
		delta,
		leftIndexer,
		rightIndexer,
		costModel,
		result.editOperations
	);
	return result;
}

template <class NodeData>
unsigned long GTEDDistanceAllPaths(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	const EncodedAptedStrategyTable& strategy,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& D,
	BoundaryPathIndexerCache<NodeData>& indexerCache,
	const auto& costModel = unitCostModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	TreeScriptMemo<NodeData>* reverseScriptMemo = nullptr
) {
	if(treeDistances != nullptr && hasInitializedDistance(*treeDistances, F, G)) {
		return getInitializedDistance(*treeDistances, F, G);
	}

	BoundaryPathIndexer<NodeData>& leftIndexer = indexerCache.forSubtree(F, 0, costModel);
	BoundaryPathIndexer<NodeData>& rightIndexer = indexerCache.forSubtree(G, 1, costModel);

	const int leftRootPreL = leftIndexer.preLByNode.at(&F);
	const int rightRootPreL = rightIndexer.preLByNode.at(&G);
	const int encodedPathId = strategy.at(leftRootPreL, rightRootPreL);

	// The strategy table stores one encoded path id per subtree pair in the original
	// input orientation (F x G). We decode ownership first, then decode path type
	// against the owning subtree's current root/size exactly like Java APTED gted(...).
	const int pathIdOffset = strategy.leftSize;
	const Side owningSide = decodeAptedPathSide(encodedPathId, pathIdOffset);
	EncodedAptedPathDescriptor descriptor = owningSide == Side::IN_F
		? decodeAptedPathDescriptor(
			  encodedPathId,
			  pathIdOffset,
			  leftRootPreL,
			  leftIndexer.sizes[leftRootPreL]
		  )
		: decodeAptedPathDescriptor(
			  encodedPathId,
			  pathIdOffset,
			  rightRootPreL,
			  rightIndexer.sizes[rightRootPreL]
		  );

	if(descriptor.side == Side::IN_F) {
		for(CCTNode<NodeData>* subtree : getRelevantSubtreesForEncodedPath(leftIndexer, leftRootPreL, descriptor.leafPreL)) {
			if(subtree != nullptr) {
				GTEDDistanceAllPaths(
					*subtree,
					G,
					strategy,
					context,
					D,
					indexerCache,
					costModel,
					treeDistances,
					scriptMemo,
					reverseScriptMemo
				);
			}
		}

		const unsigned long distance = runDeltaSinglePath(
			F,
			G,
			descriptor.type,
			context,
			D,
			indexerCache,
			costModel,
			treeDistances,
			scriptMemo,
			descriptor.leafPreL
		);
		setInitializedDistance(treeDistances, F, G, distance);
		return distance;
	}

	for(CCTNode<NodeData>* subtree : getRelevantSubtreesForEncodedPath(rightIndexer, rightRootPreL, descriptor.leafPreL)) {
		if(subtree != nullptr) {
			GTEDDistanceAllPaths(
				F,
				*subtree,
				strategy,
				context,
				D,
				indexerCache,
				costModel,
				treeDistances,
				scriptMemo,
				reverseScriptMemo
			);
		}
	}

	// Java APTED handles a G-owned path by swapping the SPF operands and carrying a
	// treesSwapped flag through the kernel. The previous C++ port transposed the full
	// DP tables here, which turned one recursive step into an O(|F|*|G|) copy and
	// dominated runtime on large trees.
	const unsigned long distance = runDeltaSinglePath(
		G,
		F,
		descriptor.type,
		context,
		D,
		indexerCache,
		costModel,
		treeDistances,
		reverseScriptMemo,
		descriptor.leafPreL,
		true
	);

	if(scriptMemo != nullptr && reverseScriptMemo != nullptr && reverseScriptMemo->contains(G, F)) {
		scriptMemo->set(F, G, invertTreeEditDistance(reverseScriptMemo->at(G, F)));
	}
	setInitializedDistance(treeDistances, F, G, distance);
	return distance;
}

template <class NodeData>
unsigned long GTEDDistanceAllPaths(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	const EncodedAptedStrategyTable& strategy,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& D,
	const auto& costModel = unitCostModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	TreeScriptMemo<NodeData>* reverseScriptMemo = nullptr
) {
	BoundaryPathIndexerCache<NodeData> indexerCache{};
	return GTEDDistanceAllPaths(
		F,
		G,
		strategy,
		context,
		D,
		indexerCache,
		costModel,
		treeDistances,
		scriptMemo,
		reverseScriptMemo
	);
}

template <class NodeData>
void GTEDAllPaths(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	const EncodedAptedStrategyTable& strategy,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& D,
	BoundaryPathIndexerCache<NodeData>& indexerCache,
	const auto& costModel = unitCostModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	TreeScriptMemo<NodeData>* reverseScriptMemo = nullptr
) {
	const unsigned long distance = GTEDDistanceAllPaths(
		F,
		G,
		strategy,
		context,
		D,
		indexerCache,
		costModel,
		treeDistances,
		scriptMemo,
		reverseScriptMemo
	);
	if(D.hasRow(F) && D.hasColumn(G)) {
		D.at(F, G) = distance;
	}
	setInitializedDistance(treeDistances, F, G, distance);
}

template <class NodeData>
void GTEDAllPaths(
	CCTNode<NodeData>& F,
	CCTNode<NodeData>& G,
	const EncodedAptedStrategyTable& strategy,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& D,
	const auto& costModel = unitCostModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	TreeScriptMemo<NodeData>* reverseScriptMemo = nullptr
) {
	BoundaryPathIndexerCache<NodeData> indexerCache{};
	GTEDAllPaths(
		F,
		G,
		strategy,
		context,
		D,
		indexerCache,
		costModel,
		treeDistances,
		scriptMemo,
		reverseScriptMemo
	);
}

template <class NodeData>
void GTED(
	CCTree<NodeData>& F,
	CCTree<NodeData>& G,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& D,
	const auto& costModel = unitCostModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	TreeScriptMemo<NodeData>* reverseScriptMemo = nullptr
) {
	F.assignPostOrderIds();
	G.assignPostOrderIds();
	assignFunctionNameIds(F, G);
	D.bindByPostOrder(F, G);
	if(treeDistances != nullptr) {
		treeDistances->bindByPostOrder(F, G);
		treeDistances->fill(DPTable<NodeData>::UNINITIALIZED);
	}
	// Main execution path:
	// 1) compute full all-path strategy as encoded path ids,
	// 2) run GTED recursion guided by that table.
	const EncodedAptedStrategyTable strategy = getOptimalStrategyAllPaths(F, G, costModel);
	BoundaryPathIndexerCache<NodeData> indexerCache{};
	GTEDAllPaths(
		*F.getActualRootNode(),
		*G.getActualRootNode(),
		strategy,
		context,
		D,
		indexerCache,
		costModel,
		treeDistances,
		scriptMemo,
		reverseScriptMemo
	);
}

template <class NodeData>
unsigned long GTEDDistance(
	CCTree<NodeData>& F,
	CCTree<NodeData>& G,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& D,
	const auto& costModel = unitCostModel,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	TreeScriptMemo<NodeData>* reverseScriptMemo = nullptr
) {
	GTED(F, G, context, D, costModel, treeDistances, scriptMemo, reverseScriptMemo);
	return D.at(*F.getActualRootNode(), *G.getActualRootNode());
}

template <class NodeData>
TreeEditDistance<NodeData> GTEDWithEditScript(
	CCTree<NodeData>& F,
	CCTree<NodeData>& G,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& D,
	const auto& costModel = unitCostModel
) {
	GTED(
		F,
		G,
		context,
		D,
		costModel,
		static_cast<DPTable<NodeData>*>(nullptr),
		static_cast<TreeScriptMemo<NodeData>*>(nullptr),
		static_cast<TreeScriptMemo<NodeData>*>(nullptr)
	);
	return reconstructTreeEditDistanceFromKnownDistances(
		*F.getActualRootNode(),
		*G.getActualRootNode(),
		context,
		D,
		costModel
	);
}

template <class NodeData>
void GTED(
	CCTree<NodeData>& F,
	CCTree<NodeData>& G,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& D,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	TreeScriptMemo<NodeData>* reverseScriptMemo = nullptr
) {
	GTED(F, G, context, D, unitCostModel, treeDistances, scriptMemo, reverseScriptMemo);
}

template <class NodeData>
unsigned long GTEDDistance(
	CCTree<NodeData>& F,
	CCTree<NodeData>& G,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& D,
	DPTable<NodeData>* treeDistances = nullptr,
	TreeScriptMemo<NodeData>* scriptMemo = nullptr,
	TreeScriptMemo<NodeData>* reverseScriptMemo = nullptr
) {
	return GTEDDistance(F, G, context, D, unitCostModel, treeDistances, scriptMemo, reverseScriptMemo);
}

template <class NodeData>
TreeEditDistance<NodeData> GTEDWithEditScript(
	CCTree<NodeData>& F,
	CCTree<NodeData>& G,
	AptedCacheContext<NodeData>& context,
	DPTable<NodeData>& D
) {
	return GTEDWithEditScript(F, G, context, D, unitCostModel);
}

namespace apted_detail {

template<class NodeData, class CostModel = UnitCostModel>
class APTED {
public:
	APTED(CCTree<NodeData>& left, CCTree<NodeData>& right, CostModel costModel)
		: left_(left),
		  right_(right),
		  costModel_(costModel) {}

	unsigned long computeDistance() {
		return GTEDDistance(left_, right_, context_, distanceTable_, costModel_);
	}

	TreeEditDistance<NodeData> computeEditScript() {
		return GTEDWithEditScript(left_, right_, context_, distanceTable_, costModel_);
	}

private:
	CCTree<NodeData>& left_;
	CCTree<NodeData>& right_;
	CostModel costModel_;
	AptedCacheContext<NodeData> context_{};
	DPTable<NodeData> distanceTable_{};
};

}

template<class NodeData>
unsigned long CCTree<NodeData>::aptedDistance(CCTree<NodeData>& other) {
	return aptedDistance(other, unitCostModel);
}

template<class NodeData>
template<class CostModel>
unsigned long CCTree<NodeData>::aptedDistance(CCTree<NodeData>& other, CostModel costModel) {
	apted_detail::APTED<NodeData, CostModel> apted(*this, other, costModel);
	return apted.computeDistance();
}

template<class NodeData>
TreeEditDistance<NodeData> CCTree<NodeData>::aptedEditScript(CCTree<NodeData>& other) {
	return aptedEditScript(other, unitCostModel);
}

template<class NodeData>
template<class CostModel>
TreeEditDistance<NodeData> CCTree<NodeData>::aptedEditScript(CCTree<NodeData>& other, CostModel costModel) {
	apted_detail::APTED<NodeData, CostModel> apted(*this, other, costModel);
	return apted.computeEditScript();
}
