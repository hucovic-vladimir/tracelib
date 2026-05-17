#pragma once

#include <tracelib/apted/common.hpp>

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
