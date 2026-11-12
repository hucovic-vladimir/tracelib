// Encoded strategy table for tree edit distance path selection
// Author: Vladimir Hucovic
// FIT VUT 2026

#ifndef TRACELIB_TREEDIST_STRATEGY_TABLE_HPP
#define TRACELIB_TREEDIST_STRATEGY_TABLE_HPP

#include <cstdlib>
#include <cstddef>
#include <stdexcept>

#include <tracelib/treedist/flatMatrix.hpp>
#include <tracelib/treedist/tedEnums.hpp>

namespace tedDetail {

// Encoded strategy table for full TED strategy.
// - Sign encodes LEFT path (< 0 means LEFT, > 0 means RIGHT/INNER)
// - Magnitude encodes selected path leaf preL id + 1
// - Values in [1, pathIdOffset] belong to F (left tree)
// - Values in [pathIdOffset + 1, pathIdOffset + |G|] belong to G (right tree)
//
// RIGHT vs INNER is decoded later from subtree boundaries:
// a positive path id that equals rightmost leaf preL of current subtree is RIGHT,
// otherwise it is INNER.
struct EncodedStrategyTable {
	FlatMatrix<int> matrix{};

	EncodedStrategyTable() = default;

	EncodedStrategyTable(int leftSize, int rightSize)
		: matrix(static_cast<std::size_t>(leftSize), static_cast<std::size_t>(rightSize)) {}

	void reset(int leftSize, int rightSize) {
		matrix.reset(static_cast<std::size_t>(leftSize), static_cast<std::size_t>(rightSize));
	}

	int& at(int leftPreL, int rightPreL) {
		return matrix.at(static_cast<std::size_t>(leftPreL), static_cast<std::size_t>(rightPreL));
	}

	const int& at(int leftPreL, int rightPreL) const {
		return matrix.at(static_cast<std::size_t>(leftPreL), static_cast<std::size_t>(rightPreL));
	}

	int* rowData(int leftPreL) {
		return matrix[static_cast<std::size_t>(leftPreL)];
	}

	int leftSize() const { return static_cast<int>(matrix.rows()); }
	int rightSize() const { return static_cast<int>(matrix.cols()); }
};

struct EncodedPathDescriptor {
	Side side = Side::IN_F;
	PathType type = PathType::INNER;
	int leafPreL = -1;
};

inline int encodePathId(int leafPreL, PathType pathType, Side side, int pathIdOffset) {
	if(leafPreL < 0) {
		throw std::invalid_argument("Cannot encode path id for negative preL.");
	}

	int ownerOffset = side == Side::IN_G ? pathIdOffset : 0;
	int encoded = leafPreL + ownerOffset + 1;
	if(pathType == PathType::LEFT) {
		return -encoded;
	}
	return encoded;
}

inline Side decodePathSide(int encodedPathId, int pathIdOffset) {
	if(encodedPathId == 0) {
		throw std::invalid_argument("Encoded path id cannot be zero.");
	}
	const int rawPathNode = std::abs(encodedPathId) - 1;
	return rawPathNode < pathIdOffset ? Side::IN_F : Side::IN_G;
}

inline PathType decodePathType(
	int encodedPathId,
	int pathIdOffset,
	int currentRootPreL,
	int currentSubtreeSize
) {
	if(encodedPathId == 0) {
		throw std::invalid_argument("Encoded path id cannot be zero.");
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

inline EncodedPathDescriptor decodePathDescriptor(
	int encodedPathId,
	int pathIdOffset,
	int currentRootPreL,
	int currentSubtreeSize
) {
	EncodedPathDescriptor descriptor{};
	descriptor.side = decodePathSide(encodedPathId, pathIdOffset);
	descriptor.type = decodePathType(encodedPathId, pathIdOffset, currentRootPreL, currentSubtreeSize);

	int rawPathNode = std::abs(encodedPathId) - 1;
	if(descriptor.side == Side::IN_G) {
		rawPathNode -= pathIdOffset;
	}
	descriptor.leafPreL = rawPathNode;
	return descriptor;
}

} // namespace tedDetail

#endif // TRACELIB_TREEDIST_STRATEGY_TABLE_HPP
