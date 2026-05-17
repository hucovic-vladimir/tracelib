#ifndef TRACELIB_APTED_ALTERNATIVE_STRATEGIES_HPP
#define TRACELIB_APTED_ALTERNATIVE_STRATEGIES_HPP

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

#include <tracelib/apted/common.hpp>
#include <tracelib/apted/strategyTable.hpp>
#include <tracelib/apted/strategyRowPool.hpp>
#include <tracelib/apted/boundaryPathIndexer.hpp>

namespace aptedDetail {

template <class NodeData>
PathType classifyHeavyPathType(
	const TreeIndexer<NodeData>& indexer, int rootPreL
) {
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

template <class NodeData>
EncodedAptedStrategyTable computeRtedStrategy(
	const TreeIndexer<NodeData>& leftIndexer,
	const TreeIndexer<NodeData>& rightIndexer
) {
	using StrategyCost = long long;
	const StrategyCost INF = std::numeric_limits<StrategyCost>::max() / 4;

	const int size1 = leftIndexer.getSize();
	const int size2 = rightIndexer.getSize();
	EncodedAptedStrategyTable strategy(size1, size2);

	std::vector<std::vector<StrategyCost>> cost1L(static_cast<std::size_t>(size1));
	std::vector<std::vector<StrategyCost>> cost1R(static_cast<std::size_t>(size1));
	std::vector<std::vector<StrategyCost>> cost1H(static_cast<std::size_t>(size1));

	std::vector<StrategyCost> cost2L(static_cast<std::size_t>(size2), 0);
	std::vector<StrategyCost> cost2R(static_cast<std::size_t>(size2), 0);
	std::vector<StrategyCost> cost2H(static_cast<std::size_t>(size2), 0);
	const std::vector<StrategyCost> leafRow(static_cast<std::size_t>(size2), 0);

	AptedStrategyRowPool<StrategyCost> rowsToReuseL{};
	AptedStrategyRowPool<StrategyCost> rowsToReuseR{};
	AptedStrategyRowPool<StrategyCost> rowsToReuseH{};

	const int pathIdOffset = size1;

	for(int vPostL = 0; vPostL < size1; ++vPostL) {
		const int vPreL = leftIndexer.postLToPreL[vPostL];
		const bool isLeafV = leftIndexer.isLeaf(vPreL);
		const int parentVPreL = leftIndexer.parents[vPreL];
		const int parentVPostL = parentVPreL >= 0 ? leftIndexer.preLToPostL[parentVPreL] : -1;

		const int sizeV = leftIndexer.sizes[vPreL];
		const int leftPathVLeafPreL = leftIndexer.preRToPreL[leftIndexer.preLToPreR[vPreL] + sizeV - 1];
		const int rightPathVLeafPreL = vPreL + sizeV - 1;
		const StrategyCost krSumV = static_cast<StrategyCost>(leftIndexer.preLToKrSum[vPreL]);
		const StrategyCost revKrSumV = static_cast<StrategyCost>(leftIndexer.preLToRevKrSum[vPreL]);
		const StrategyCost descSumV = static_cast<StrategyCost>(leftIndexer.preLToDescSum[vPreL]);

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
				strategyPath = encodeAptedPathId(leftPathVLeafPreL, PathType::LEFT, Side::IN_F, pathIdOffset);
			}
			else {
				StrategyCost tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.preLToKrSum[wPreL]) + (*costLRowV)[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(leftPathVLeafPreL, PathType::LEFT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.preLToRevKrSum[wPreL]) + (*costRRowV)[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(rightPathVLeafPreL, PathType::RIGHT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.preLToDescSum[wPreL]) + (*costHRowV)[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					int heavyLeaf = leftIndexer.heavyPathLeaf[vPreL];
					PathType heavyType = classifyHeavyPathType(leftIndexer, vPreL);
					strategyPath = encodeAptedPathId(heavyLeaf, heavyType, Side::IN_F, pathIdOffset);
				}

				const int leftPathWLeafPreL = rightIndexer.preRToPreL[rightIndexer.preLToPreR[wPreL] + sizeW - 1];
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

				tmpCost = static_cast<StrategyCost>(sizeW) * descSumV + cost2H[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					int heavyLeaf = rightIndexer.heavyPathLeaf[wPreL];
					PathType heavyType = classifyHeavyPathType(rightIndexer, wPreL);
					strategyPath = encodeAptedPathId(heavyLeaf, heavyType, Side::IN_G, pathIdOffset);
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

} // namespace aptedDetail

#endif // TRACELIB_APTED_ALTERNATIVE_STRATEGIES_HPP
