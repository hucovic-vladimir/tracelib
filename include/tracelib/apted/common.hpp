#ifndef TRACELIB_APTED_COMMON_HPP
#define TRACELIB_APTED_COMMON_HPP

#include <tracelib/callingContextTree.hpp>

#include <concepts>
#include <cstddef>
#include <functional>
#include <type_traits>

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

enum class Side {
	IN_F,
	IN_G
};

enum class PathType {
	LEFT,
	RIGHT,
	INNER
};

namespace apted_detail {

template <class NodeData, class CostModel>
unsigned long costInsert(const CostModel& costModel, const CCTNode<NodeData>& node) {
	if constexpr(std::same_as<std::remove_cvref_t<CostModel>, UnitCostModel>) {
		(void)costModel;
		(void)node;
		return 1UL;
	}
	return static_cast<unsigned long>(std::invoke(costModel.insert_cost, node));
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

} // namespace apted_detail

#endif // TRACELIB_APTED_COMMON_HPP
