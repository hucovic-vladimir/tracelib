// APTED and RTED optimal decomposition strategy computation
// Author: Vladimir Hucovic
// FIT VUT 2026

#ifndef TRACELIB_TREEDIST_STRATEGY_COMPUTATION_HPP
#define TRACELIB_TREEDIST_STRATEGY_COMPUTATION_HPP

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

#include <tracelib/treedist/tedEnums.hpp>
#include <tracelib/treedist/treeIndexData.hpp>
#include <tracelib/treedist/strategyTable.hpp>
#include <tracelib/treedist/strategyRowPool.hpp>

namespace tedDetail {

class StrategyComputation {
public:
	static inline EncodedStrategyTable computeAptedStrategy(
		const TreeIndexData& leftIndexer,
		const TreeIndexData& rightIndexer
	);

	static inline EncodedStrategyTable computeRtedStrategy(
		const TreeIndexData& leftIndexer,
		const TreeIndexData& rightIndexer
	);

private:
	static inline PathType classifyHeavyPathType(const TreeIndexData& indexer, int rootPreL);

	static inline EncodedStrategyTable computeOptStrategyPostL(
		const TreeIndexData& leftIndexer,
		const TreeIndexData& rightIndexer
	);

	static inline EncodedStrategyTable computeOptStrategyPostR(
		const TreeIndexData& leftIndexer,
		const TreeIndexData& rightIndexer
	);
};

inline PathType StrategyComputation::classifyHeavyPathType(const TreeIndexData& indexer, int rootPreL) {
	int sizeV = indexer.sizes[rootPreL];
	if(sizeV <= 1) {
		return PathType::LEFT;
	}
	int leaf = indexer.heavyPathLeaf[rootPreL];
	int leftLeaf = indexer.preRToPreL[indexer.preLToPreR[rootPreL] + sizeV - 1];
	int rightLeaf = rootPreL + sizeV - 1;
	if(leaf == leftLeaf) return PathType::LEFT;
	if(leaf == rightLeaf) return PathType::RIGHT;
	return PathType::INNER;
}

inline EncodedStrategyTable StrategyComputation::computeOptStrategyPostL(
	const TreeIndexData& leftIndexer,
	const TreeIndexData& rightIndexer
) {
	using StrategyCost = long long;
	const StrategyCost INF = std::numeric_limits<StrategyCost>::max() / 4;

	const int size1 = leftIndexer.getSize();
	const int size2 = rightIndexer.getSize();
	EncodedStrategyTable strategy(size1, size2);

	std::vector<std::vector<StrategyCost>> cost1L(static_cast<std::size_t>(size1));
	std::vector<std::vector<StrategyCost>> cost1R(static_cast<std::size_t>(size1));
	std::vector<std::vector<StrategyCost>> cost1I(static_cast<std::size_t>(size1));

	std::vector<StrategyCost> cost2L(static_cast<std::size_t>(size2), 0);
	std::vector<StrategyCost> cost2R(static_cast<std::size_t>(size2), 0);
	std::vector<StrategyCost> cost2I(static_cast<std::size_t>(size2), 0);
	std::vector<int> cost2Path(static_cast<std::size_t>(size2), 0);
	const std::vector<StrategyCost> leafRow(static_cast<std::size_t>(size2), 0);

	StrategyRowPool<StrategyCost> rowsToReuseL{};
	StrategyRowPool<StrategyCost> rowsToReuseR{};
	StrategyRowPool<StrategyCost> rowsToReuseI{};

	const int pathIdOffset = size1;

	for(int vPostL = 0; vPostL < size1; ++vPostL) {
		const int vPreL = leftIndexer.postLToPreL[vPostL];
		const bool isLeafV = leftIndexer.isLeaf(vPreL);
		const int parentVPreL = leftIndexer.parents[vPreL];
		const int parentVPostL = parentVPreL >= 0 ? leftIndexer.preLToPostL[parentVPreL] : -1;

		const int sizeV = leftIndexer.sizes[vPreL];
		const int leftPathVLeafPreL = leftIndexer.preRToPreL[leftIndexer.preLToPreR[vPreL] + sizeV - 1];
		const int rightPathVLeafPreL = vPreL + sizeV - 1;
		const StrategyCost krSumV = static_cast<StrategyCost>(leftIndexer.keyrootSums[vPreL]);
		const StrategyCost revKrSumV = static_cast<StrategyCost>(leftIndexer.reverseKeyrootSums[vPreL]);
		const StrategyCost descSumV = static_cast<StrategyCost>(leftIndexer.descendantSums[vPreL]);

		int* strategyRowV = strategy.rowData(vPreL);

		if(isLeafV) {
			for(int i = 0; i < size2; ++i) {
				const int rightPreL = rightIndexer.postLToPreL[i];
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
			const int wPreL = rightIndexer.postLToPreL[wPostL];
			const int parentWPreL = rightIndexer.parents[wPreL];
			const int parentWPostL = parentWPreL >= 0 ? rightIndexer.preLToPostL[parentWPreL] : -1;
			const int sizeW = rightIndexer.sizes[wPreL];

			if(rightIndexer.isLeaf(wPreL)) {
				cost2L[wPostL] = 0;
				cost2R[wPostL] = 0;
				cost2I[wPostL] = 0;
				cost2Path[wPostL] = wPreL;
			}

			StrategyCost minCost = INF;
			int strategyPath = encodePathId(vPreL, PathType::INNER, Side::IN_F, pathIdOffset);

			if(sizeV <= 1 || sizeW <= 1) {
				minCost = static_cast<StrategyCost>(std::max(sizeV, sizeW));
			}
			else {
				StrategyCost tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.keyrootSums[wPreL]) + (*costLRowV)[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(leftPathVLeafPreL, PathType::LEFT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.reverseKeyrootSums[wPreL]) + (*costRRowV)[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(rightPathVLeafPreL, PathType::RIGHT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.descendantSums[wPreL]) + (*costIRowV)[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(strategyRowV[wPreL], PathType::INNER, Side::IN_F, pathIdOffset);
				}

				const int leftPathWLeafPreL = rightIndexer.preRToPreL[rightIndexer.preLToPreR[wPreL] + sizeW - 1];
				tmpCost = static_cast<StrategyCost>(sizeW) * krSumV + cost2L[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(leftPathWLeafPreL, PathType::LEFT, Side::IN_G, pathIdOffset);
				}

				const int rightPathWLeafPreL = wPreL + sizeW - 1;
				tmpCost = static_cast<StrategyCost>(sizeW) * revKrSumV + cost2R[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(rightPathWLeafPreL, PathType::RIGHT, Side::IN_G, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeW) * descSumV + cost2I[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(cost2Path[wPostL], PathType::INNER, Side::IN_G, pathIdOffset);
				}
			}

			if(parentVPreL >= 0) {
				(*costRRowParentV)[wPostL] += minCost;
				const StrategyCost tmpCost = (*costIRowV)[wPostL] - minCost;
				if(tmpCost < (*costIRowParentV)[wPostL]) {
					(*costIRowParentV)[wPostL] = tmpCost;
					strategyRowParentV[wPreL] = strategyRowV[wPreL];
				}
				if(leftIndexer.nodeTypeR[vPreL]) {
					(*costIRowParentV)[wPostL] += (*costRRowParentV)[wPostL];
					(*costRRowParentV)[wPostL] += (*costRRowV)[wPostL] - minCost;
				}
				if(leftIndexer.nodeTypeL[vPreL]) {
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
				if(rightIndexer.nodeTypeR[wPreL]) {
					cost2I[parentWPostL] += cost2R[parentWPostL];
					cost2R[parentWPostL] += cost2R[wPostL] - minCost;
				}
				if(rightIndexer.nodeTypeL[wPreL]) {
					cost2L[parentWPostL] += cost2L[wPostL];
				}
				else {
					cost2L[parentWPostL] += minCost;
				}
			}

			strategyRowV[wPreL] = strategyPath;
		}

		if(!isLeafV) {
			rowsToReuseL.release(cost1L[vPostL]);
			rowsToReuseR.release(cost1R[vPostL]);
			rowsToReuseI.release(cost1I[vPostL]);
		}
	}

	return strategy;
}

inline EncodedStrategyTable StrategyComputation::computeOptStrategyPostR(
	const TreeIndexData& leftIndexer,
	const TreeIndexData& rightIndexer
) {
	using StrategyCost = long long;
	const StrategyCost INF = std::numeric_limits<StrategyCost>::max() / 4;

	const int size1 = leftIndexer.getSize();
	const int size2 = rightIndexer.getSize();
	EncodedStrategyTable strategy(size1, size2);

	std::vector<std::vector<StrategyCost>> cost1L(static_cast<std::size_t>(size1));
	std::vector<std::vector<StrategyCost>> cost1R(static_cast<std::size_t>(size1));
	std::vector<std::vector<StrategyCost>> cost1I(static_cast<std::size_t>(size1));

	std::vector<StrategyCost> cost2L(static_cast<std::size_t>(size2), 0);
	std::vector<StrategyCost> cost2R(static_cast<std::size_t>(size2), 0);
	std::vector<StrategyCost> cost2I(static_cast<std::size_t>(size2), 0);
	std::vector<int> cost2Path(static_cast<std::size_t>(size2), 0);
	const std::vector<StrategyCost> leafRow(static_cast<std::size_t>(size2), 0);

	StrategyRowPool<StrategyCost> rowsToReuseL{};
	StrategyRowPool<StrategyCost> rowsToReuseR{};
	StrategyRowPool<StrategyCost> rowsToReuseI{};

	const int pathIdOffset = size1;

	for(int vPreL = size1 - 1; vPreL >= 0; --vPreL) {
		const bool isLeafV = leftIndexer.isLeaf(vPreL);
		const int parentVPreL = leftIndexer.parents[vPreL];
		const int sizeV = leftIndexer.sizes[vPreL];
		const int leftPathVLeafPreL = leftIndexer.preRToPreL[leftIndexer.preLToPreR[vPreL] + sizeV - 1];
		const int rightPathVLeafPreL = vPreL + sizeV - 1;
		const StrategyCost krSumV = static_cast<StrategyCost>(leftIndexer.keyrootSums[vPreL]);
		const StrategyCost revKrSumV = static_cast<StrategyCost>(leftIndexer.reverseKeyrootSums[vPreL]);
		const StrategyCost descSumV = static_cast<StrategyCost>(leftIndexer.descendantSums[vPreL]);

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
			int strategyPath = encodePathId(vPreL, PathType::INNER, Side::IN_F, pathIdOffset);

			if(sizeV <= 1 || sizeW <= 1) {
				minCost = static_cast<StrategyCost>(std::max(sizeV, sizeW));
			}
			else {
				StrategyCost tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.keyrootSums[wPreL]) + (*costLRowV)[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(leftPathVLeafPreL, PathType::LEFT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.reverseKeyrootSums[wPreL]) + (*costRRowV)[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(rightPathVLeafPreL, PathType::RIGHT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.descendantSums[wPreL]) + (*costIRowV)[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(strategyRowV[wPreL], PathType::INNER, Side::IN_F, pathIdOffset);
				}

				const int leftPathWLeafPreL = rightIndexer.preRToPreL[rightIndexer.preLToPreR[wPreL] + sizeW - 1];
				tmpCost = static_cast<StrategyCost>(sizeW) * krSumV + cost2L[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(leftPathWLeafPreL, PathType::LEFT, Side::IN_G, pathIdOffset);
				}

				const int rightPathWLeafPreL = wPreL + sizeW - 1;
				tmpCost = static_cast<StrategyCost>(sizeW) * revKrSumV + cost2R[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(rightPathWLeafPreL, PathType::RIGHT, Side::IN_G, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeW) * descSumV + cost2I[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(cost2Path[wPreL], PathType::INNER, Side::IN_G, pathIdOffset);
				}
			}

			if(parentVPreL >= 0) {
				(*costLRowParentV)[wPreL] += minCost;
				const StrategyCost tmpCost = (*costIRowV)[wPreL] - minCost;
				if(tmpCost < (*costIRowParentV)[wPreL]) {
					(*costIRowParentV)[wPreL] = tmpCost;
					strategyRowParentV[wPreL] = strategyRowV[wPreL];
				}
				if(leftIndexer.nodeTypeL[vPreL]) {
					(*costIRowParentV)[wPreL] += (*costLRowParentV)[wPreL];
					(*costLRowParentV)[wPreL] += (*costLRowV)[wPreL] - minCost;
				}
				if(leftIndexer.nodeTypeR[vPreL]) {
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
				if(rightIndexer.nodeTypeL[wPreL]) {
					cost2I[parentWPreL] += cost2L[parentWPreL];
					cost2L[parentWPreL] += cost2L[wPreL] - minCost;
				}
				if(rightIndexer.nodeTypeR[wPreL]) {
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

inline EncodedStrategyTable StrategyComputation::computeAptedStrategy(
	const TreeIndexData& leftIndexer,
	const TreeIndexData& rightIndexer
) {
	if(leftIndexer.leafLeftmostChildCount < leftIndexer.leafRightmostChildCount) {
		return computeOptStrategyPostL(leftIndexer, rightIndexer);
	}
	return computeOptStrategyPostR(leftIndexer, rightIndexer);
}

inline EncodedStrategyTable StrategyComputation::computeRtedStrategy(
	const TreeIndexData& leftIndexer,
	const TreeIndexData& rightIndexer
) {
	using StrategyCost = long long;
	const StrategyCost INF = std::numeric_limits<StrategyCost>::max() / 4;

	const int size1 = leftIndexer.getSize();
	const int size2 = rightIndexer.getSize();
	EncodedStrategyTable strategy(size1, size2);

	std::vector<std::vector<StrategyCost>> cost1L(static_cast<std::size_t>(size1));
	std::vector<std::vector<StrategyCost>> cost1R(static_cast<std::size_t>(size1));
	std::vector<std::vector<StrategyCost>> cost1H(static_cast<std::size_t>(size1));

	std::vector<StrategyCost> cost2L(static_cast<std::size_t>(size2), 0);
	std::vector<StrategyCost> cost2R(static_cast<std::size_t>(size2), 0);
	std::vector<StrategyCost> cost2H(static_cast<std::size_t>(size2), 0);
	const std::vector<StrategyCost> leafRow(static_cast<std::size_t>(size2), 0);

	StrategyRowPool<StrategyCost> rowsToReuseL{};
	StrategyRowPool<StrategyCost> rowsToReuseR{};
	StrategyRowPool<StrategyCost> rowsToReuseH{};

	const int pathIdOffset = size1;

	for(int vPostL = 0; vPostL < size1; ++vPostL) {
		const int vPreL = leftIndexer.postLToPreL[vPostL];
		const bool isLeafV = leftIndexer.isLeaf(vPreL);
		const int parentVPreL = leftIndexer.parents[vPreL];
		const int parentVPostL = parentVPreL >= 0 ? leftIndexer.preLToPostL[parentVPreL] : -1;

		const int sizeV = leftIndexer.sizes[vPreL];
		const int leftPathVLeafPreL = leftIndexer.preRToPreL[leftIndexer.preLToPreR[vPreL] + sizeV - 1];
		const int rightPathVLeafPreL = vPreL + sizeV - 1;
		const StrategyCost krSumV = static_cast<StrategyCost>(leftIndexer.keyrootSums[vPreL]);
		const StrategyCost revKrSumV = static_cast<StrategyCost>(leftIndexer.reverseKeyrootSums[vPreL]);
		const StrategyCost descSumV = static_cast<StrategyCost>(leftIndexer.descendantSums[vPreL]);

		if(!isLeafV && cost1L[vPostL].empty()) {
			cost1L[vPostL] = rowsToReuseL.acquire(static_cast<std::size_t>(size2));
			cost1R[vPostL] = rowsToReuseR.acquire(static_cast<std::size_t>(size2));
			cost1H[vPostL] = rowsToReuseH.acquire(static_cast<std::size_t>(size2));
		}

		const std::vector<StrategyCost>* costLRowV = isLeafV ? &leafRow : &cost1L[vPostL];
		const std::vector<StrategyCost>* costRRowV = isLeafV ? &leafRow : &cost1R[vPostL];
		const std::vector<StrategyCost>* costHRowV = isLeafV ? &leafRow : &cost1H[vPostL];

		std::vector<StrategyCost>* costLRowParentV = nullptr;
		std::vector<StrategyCost>* costRRowParentV = nullptr;
		std::vector<StrategyCost>* costHRowParentV = nullptr;

		if(parentVPreL >= 0 && cost1L[parentVPostL].empty()) {
			cost1L[parentVPostL] = rowsToReuseL.acquire(static_cast<std::size_t>(size2));
			cost1R[parentVPostL] = rowsToReuseR.acquire(static_cast<std::size_t>(size2));
			cost1H[parentVPostL] = rowsToReuseH.acquire(static_cast<std::size_t>(size2));
		}
		if(parentVPreL >= 0) {
			costLRowParentV = &cost1L[parentVPostL];
			costRRowParentV = &cost1R[parentVPostL];
			costHRowParentV = &cost1H[parentVPostL];
		}

		std::fill(cost2L.begin(), cost2L.end(), 0);
		std::fill(cost2R.begin(), cost2R.end(), 0);
		std::fill(cost2H.begin(), cost2H.end(), 0);

		for(int wPostL = 0; wPostL < size2; ++wPostL) {
			const int wPreL = rightIndexer.postLToPreL[wPostL];
			const int parentWPreL = rightIndexer.parents[wPreL];
			const int parentWPostL = parentWPreL >= 0 ? rightIndexer.preLToPostL[parentWPreL] : -1;
			const int sizeW = rightIndexer.sizes[wPreL];

			if(rightIndexer.isLeaf(wPreL)) {
				cost2L[wPostL] = 0;
				cost2R[wPostL] = 0;
				cost2H[wPostL] = 0;
			}

			StrategyCost minCost = INF;
			int strategyPath = 0;

			if(sizeV <= 1 || sizeW <= 1) {
				minCost = static_cast<StrategyCost>(std::max(sizeV, sizeW));
				strategyPath = encodePathId(leftPathVLeafPreL, PathType::LEFT, Side::IN_F, pathIdOffset);
			}
			else {
				StrategyCost tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.keyrootSums[wPreL]) + (*costLRowV)[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(leftPathVLeafPreL, PathType::LEFT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.reverseKeyrootSums[wPreL]) + (*costRRowV)[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(rightPathVLeafPreL, PathType::RIGHT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.descendantSums[wPreL]) + (*costHRowV)[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					int heavyLeaf = leftIndexer.heavyPathLeaf[vPreL];
					PathType heavyType = classifyHeavyPathType(leftIndexer, vPreL);
					strategyPath = encodePathId(heavyLeaf, heavyType, Side::IN_F, pathIdOffset);
				}

				const int leftPathWLeafPreL = rightIndexer.preRToPreL[rightIndexer.preLToPreR[wPreL] + sizeW - 1];
				tmpCost = static_cast<StrategyCost>(sizeW) * krSumV + cost2L[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(leftPathWLeafPreL, PathType::LEFT, Side::IN_G, pathIdOffset);
				}

				const int rightPathWLeafPreL = wPreL + sizeW - 1;
				tmpCost = static_cast<StrategyCost>(sizeW) * revKrSumV + cost2R[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodePathId(rightPathWLeafPreL, PathType::RIGHT, Side::IN_G, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeW) * descSumV + cost2H[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					int heavyLeaf = rightIndexer.heavyPathLeaf[wPreL];
					PathType heavyType = classifyHeavyPathType(rightIndexer, wPreL);
					strategyPath = encodePathId(heavyLeaf, heavyType, Side::IN_G, pathIdOffset);
				}
			}

			if(parentVPreL >= 0) {
				if(leftIndexer.nodeTypeL[vPreL]) {
					(*costLRowParentV)[wPostL] += (*costLRowV)[wPostL];
				} else {
					(*costLRowParentV)[wPostL] += minCost;
				}
				if(leftIndexer.nodeTypeR[vPreL]) {
					(*costRRowParentV)[wPostL] += (*costRRowV)[wPostL];
				} else {
					(*costRRowParentV)[wPostL] += minCost;
				}
				if(leftIndexer.nodeTypeH[vPreL]) {
					(*costHRowParentV)[wPostL] += (*costHRowV)[wPostL];
				} else {
					(*costHRowParentV)[wPostL] += minCost;
				}
			}

			if(parentWPreL >= 0) {
				if(rightIndexer.nodeTypeL[wPreL]) {
					cost2L[parentWPostL] += cost2L[wPostL];
				} else {
					cost2L[parentWPostL] += minCost;
				}
				if(rightIndexer.nodeTypeR[wPreL]) {
					cost2R[parentWPostL] += cost2R[wPostL];
				} else {
					cost2R[parentWPostL] += minCost;
				}
				if(rightIndexer.nodeTypeH[wPreL]) {
					cost2H[parentWPostL] += cost2H[wPostL];
				} else {
					cost2H[parentWPostL] += minCost;
				}
			}

			strategy.at(vPreL, wPreL) = strategyPath;
		}

		if(!isLeafV) {
			rowsToReuseL.release(cost1L[vPostL]);
			rowsToReuseR.release(cost1R[vPostL]);
			rowsToReuseH.release(cost1H[vPostL]);
		}
	}

	return strategy;
}

} // namespace tedDetail

#endif // TRACELIB_TREEDIST_STRATEGY_COMPUTATION_HPP
