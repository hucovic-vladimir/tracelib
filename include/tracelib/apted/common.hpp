#ifndef TRACELIB_APTED_COMMON_HPP
#define TRACELIB_APTED_COMMON_HPP

#include <tracelib/callingContextTree.hpp>

#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

template<class NodeData>
using EditOperation = Operation<CCTNode<NodeData>>;

template<class InsertCostFn, class DeleteCostFn, class UpdateCostFn>
struct AptedCostModel {
	InsertCostFn insertCost;
	DeleteCostFn deleteCost;
	UpdateCostFn updateCost;
};

template<class InsertCostFn, class DeleteCostFn, class UpdateCostFn>
AptedCostModel(InsertCostFn, DeleteCostFn, UpdateCostFn) -> AptedCostModel<InsertCostFn, DeleteCostFn, UpdateCostFn>;

template<class NodeData, class CostModel>
concept AptedCostModelFor = requires(
	const CostModel& costModel,
	const CCTNode<NodeData>& left,
	const CCTNode<NodeData>& right
) {
	{ std::invoke(costModel.insertCost, right) } -> std::convertible_to<unsigned long>;
	{ std::invoke(costModel.deleteCost, left) } -> std::convertible_to<unsigned long>;
	{ std::invoke(costModel.updateCost, left, right) } -> std::convertible_to<unsigned long>;
};

template <class NodeData>
inline bool sameNodeLabel(const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) {
	if(left.functionNameId != 0U && right.functionNameId != 0U) {
		return left.functionNameId == right.functionNameId;
	}
	return left.functionName == right.functionName;
}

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

template <class NodeData>
inline auto makePreferentialMatchCostModel(unsigned long baseCost = 1UL) {
	return AptedCostModel{
		[baseCost](const CCTNode<NodeData>& node) -> unsigned long {
			return node.subtreeSize * baseCost;
		},
		[baseCost](const CCTNode<NodeData>& node) -> unsigned long {
			return node.subtreeSize * baseCost;
		},
		[](const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) -> unsigned long {
			return sameNodeLabel(left, right) ? 0UL : 1UL;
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

namespace aptedDetail {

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

inline ForestDecision flipDecision(ForestDecision d) {
	switch(d) {
		case ForestDecision::DELETE_LEFT_ROOT: return ForestDecision::INSERT_LEFT_ROOT;
		case ForestDecision::INSERT_LEFT_ROOT: return ForestDecision::DELETE_LEFT_ROOT;
		default: return d;
	}
}

class ForestDecisionMatrix {
public:
	ForestDecisionMatrix() = default;

	ForestDecisionMatrix(std::size_t rows, std::size_t cols)
		: rowCount(rows), columnCount(cols), decisions(rows * cols, ForestDecision::TERMINAL) {}

	ForestDecision at(std::size_t row, std::size_t col) const {
		return decisions[row * columnCount + col];
	}

	void set(std::size_t row, std::size_t col, ForestDecision decision) {
		decisions[row * columnCount + col] = decision;
	}

	ForestDecisionMatrix transposedWithFlippedDecisions() const {
		ForestDecisionMatrix result(columnCount, rowCount);
		for(std::size_t r = 0; r < rowCount; ++r) {
			for(std::size_t c = 0; c < columnCount; ++c) {
				result.set(c, r, flipDecision(at(r, c)));
			}
		}
		return result;
	}

private:
	std::size_t rowCount = 0;
	std::size_t columnCount = 0;
	std::vector<ForestDecision> decisions;
};

template <class NodeData>
class ForwardDecisionStore {
public:
	using NodePtr = CCTNode<NodeData>*;

	void store(NodePtr leftNode, NodePtr rightNode, ForestDecisionMatrix&& matrix) {
		entries_[Key{leftNode, rightNode}] = std::move(matrix);
	}

	const ForestDecisionMatrix* lookup(NodePtr leftNode, NodePtr rightNode) const {
		auto it = entries_.find(Key{leftNode, rightNode});
		return it != entries_.end() ? &it->second : nullptr;
	}

	bool empty() const { return entries_.empty(); }
	void clear() { entries_.clear(); }

private:
	struct Key {
		NodePtr leftNode;
		NodePtr rightNode;
		bool operator==(const Key& other) const = default;
	};

	struct KeyHash {
		std::size_t operator()(const Key& k) const noexcept {
			auto h1 = std::hash<NodePtr>{}(k.leftNode);
			auto h2 = std::hash<NodePtr>{}(k.rightNode);
			return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
		}
	};

	std::unordered_map<Key, ForestDecisionMatrix, KeyHash> entries_;
};

template <class NodeData, class CostModel>
unsigned long costInsert(const CostModel& costModel, const CCTNode<NodeData>& node) {
	if constexpr(std::same_as<std::remove_cvref_t<CostModel>, UnitCostModel>) {
		(void)costModel;
		(void)node;
		return 1UL;
	}
	return static_cast<unsigned long>(std::invoke(costModel.insertCost, node));
}

template <class NodeData, class CostModel>
unsigned long costDelete(const CostModel& costModel, const CCTNode<NodeData>& node) {
	if constexpr(std::same_as<std::remove_cvref_t<CostModel>, UnitCostModel>) {
		(void)costModel;
		(void)node;
		return 1UL;
	}
	return static_cast<unsigned long>(std::invoke(costModel.deleteCost, node));
}

template <class NodeData, class CostModel>
unsigned long costMatch(const CostModel& costModel, const CCTNode<NodeData>& left, const CCTNode<NodeData>& right) {
	if constexpr(std::same_as<std::remove_cvref_t<CostModel>, UnitCostModel>) {
		(void)costModel;
		return sameNodeLabel(left, right) ? 0UL : 1UL;
	}
	return static_cast<unsigned long>(std::invoke(costModel.updateCost, left, right));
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

} // namespace aptedDetail

#endif // TRACELIB_APTED_COMMON_HPP
