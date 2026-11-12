// Object pool for reusable row vectors in strategy computation
// Author: Vladimir Hucovic
// FIT VUT 2026

#ifndef TRACELIB_TREEDIST_STRATEGY_ROW_POOL_HPP
#define TRACELIB_TREEDIST_STRATEGY_ROW_POOL_HPP

#include <algorithm>
#include <cstddef>
#include <vector>

namespace tedDetail {

template <class StrategyCost>
struct StrategyRowPool {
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
		rows.push_back(std::move(row));
	}
};

} // namespace tedDetail

#endif // TRACELIB_TREEDIST_STRATEGY_ROW_POOL_HPP
