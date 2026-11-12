// Unit cost model with uniform insert, delete, and update costs
// Author: Vladimir Hucovic
// FIT VUT 2026

#pragma once

#include <tracelib/treedist/common.hpp>

inline constexpr auto unitInsertCost = [](const auto&) -> unsigned long {
	return 1UL;
};

inline constexpr auto unitDeleteCost = [](const auto&) -> unsigned long {
	return 1UL;
};

inline constexpr auto unitUpdateCost = [](const auto& left, const auto& right) -> unsigned long {
	return sameNodeLabel(left, right) ? 0UL : 1UL;
};

using UnitCostModel = CostModel<
	decltype(unitInsertCost),
	decltype(unitDeleteCost),
	decltype(unitUpdateCost)
>;

inline constexpr UnitCostModel unitCostModel{
	unitInsertCost,
	unitDeleteCost,
	unitUpdateCost
};
