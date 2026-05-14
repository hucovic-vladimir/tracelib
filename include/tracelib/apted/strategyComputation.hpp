#ifndef TRACELIB_APTED_STRATEGY_COMPUTATION_HPP
#define TRACELIB_APTED_STRATEGY_COMPUTATION_HPP

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include <tracelib/apted/common.hpp>
#include <tracelib/apted/strategyTable.hpp>
#include <tracelib/apted/boundaryPathIndexer.hpp>

namespace aptedDetail {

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

// Full APTED all-path strategy computation (Information Systems 2016, Algorithm 1).
// - strategy table stores encoded path ids (not LRH-only choices)
// - temporary cost rows are released early and reused for unrelated subtrees
//   to reduce peak memory during strategy computation
template <class NodeData>
EncodedAptedStrategyTable computeOptStrategyPostL(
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

		int* strategyRowV = strategy.rowData(vPreL);

		// Leaf rows start with raw preL pointers for INNER-path propagation.
		// This mirrors Java strategypointer_v initialisation. During the loop each
		// entry is overwritten with a final encoded path id for (v, w).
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
			int strategyPath = encodeAptedPathId(vPreL, PathType::INNER, Side::IN_F, pathIdOffset);

			if(sizeV <= 1 || sizeW <= 1) {
				minCost = static_cast<StrategyCost>(std::max(sizeV, sizeW));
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

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.preLToDescSum[wPreL]) + (*costIRowV)[wPostL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(strategyRowV[wPreL], PathType::INNER, Side::IN_F, pathIdOffset);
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
EncodedAptedStrategyTable computeOptStrategyPostR(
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
		const int leftPathVLeafPreL = leftIndexer.preRToPreL[leftIndexer.preLToPreR[vPreL] + sizeV - 1];
		const int rightPathVLeafPreL = vPreL + sizeV - 1;
		const StrategyCost krSumV = static_cast<StrategyCost>(leftIndexer.preLToKrSum[vPreL]);
		const StrategyCost revKrSumV = static_cast<StrategyCost>(leftIndexer.preLToRevKrSum[vPreL]);
		const StrategyCost descSumV = static_cast<StrategyCost>(leftIndexer.preLToDescSum[vPreL]);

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
				StrategyCost tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.preLToKrSum[wPreL]) + (*costLRowV)[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(leftPathVLeafPreL, PathType::LEFT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.preLToRevKrSum[wPreL]) + (*costRRowV)[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(rightPathVLeafPreL, PathType::RIGHT, Side::IN_F, pathIdOffset);
				}

				tmpCost = static_cast<StrategyCost>(sizeV) * static_cast<StrategyCost>(rightIndexer.preLToDescSum[wPreL]) + (*costIRowV)[wPreL];
				if(tmpCost < minCost) {
					minCost = tmpCost;
					strategyPath = encodeAptedPathId(strategyRowV[wPreL], PathType::INNER, Side::IN_F, pathIdOffset);
				}

				const int leftPathWLeafPreL = rightIndexer.preRToPreL[rightIndexer.preLToPreR[wPreL] + sizeW - 1];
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

template <class NodeData>
EncodedAptedStrategyTable computeOptStrategyAllPaths(
	const BoundaryPathIndexer<NodeData>& leftIndexer,
	const BoundaryPathIndexer<NodeData>& rightIndexer
) {
	// Heuristic from APTED (Section 5.3): use postL strategy when the tree has
	// fewer leftmost-child leaves than rightmost-child leaves, otherwise postR.
	if(leftIndexer.leafLeftmostChildCount < leftIndexer.leafRightmostChildCount) {
		return computeOptStrategyPostL(leftIndexer, rightIndexer);
	}
	return computeOptStrategyPostR(leftIndexer, rightIndexer);
}


template <class NodeData, class CostModel>
requires AptedCostModelFor<NodeData, CostModel>
class StrategyComputation {
public:
	StrategyComputation(
		CCTree<NodeData>& left,
		CCTree<NodeData>& right,
		const CostModel& costModel
	) :
		leftRootIndexer(*left.getActualRootNode(), costModel),
		rightRootIndexer(*right.getActualRootNode(), costModel) {
	}

	StrategyComputation(const StrategyComputation&) = delete;
	StrategyComputation& operator=(const StrategyComputation&) = delete;
	StrategyComputation(StrategyComputation&&) = delete;
	StrategyComputation& operator=(StrategyComputation&&) = delete;

	EncodedAptedStrategyTable getOptimalStrategy() {
		return computeOptStrategyAllPaths(leftRootIndexer, rightRootIndexer);
	}

private:
	BoundaryPathIndexer<NodeData> leftRootIndexer;
	BoundaryPathIndexer<NodeData> rightRootIndexer;
};

template <class NodeData, class CostModel>
EncodedAptedStrategyTable getOptimalStrategyAllPaths(
	CCTree<NodeData>& F,
	CCTree<NodeData>& G,
	const CostModel& costModel
) {
	StrategyComputation<NodeData, CostModel> computation(F, G, costModel);
	return computation.getOptimalStrategy();
}

template <class NodeData>
EncodedAptedStrategyTable getOptimalStrategyAllPaths(CCTree<NodeData>& F, CCTree<NodeData>& G) {
	return getOptimalStrategyAllPaths(F, G, unitCostModel);
}

} // namespace aptedDetail

#endif // TRACELIB_APTED_STRATEGY_COMPUTATION_HPP
