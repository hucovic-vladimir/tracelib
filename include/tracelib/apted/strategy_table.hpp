#ifndef TRACELIB_APTED_STRATEGY_TABLE_HPP
#define TRACELIB_APTED_STRATEGY_TABLE_HPP

#include <cstdlib>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <tracelib/apted/common.hpp>

namespace apted_detail {

// Encoded strategy table for full APTED all-path strategy.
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
};

struct EncodedAptedPathDescriptor {
	Side side = Side::IN_F;
	PathType type = PathType::INNER;
	int leafPreL = -1;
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
	descriptor.side = decodeAptedPathSide(encodedPathId, pathIdOffset);
	descriptor.type = decodeAptedPathType(encodedPathId, pathIdOffset, currentRootPreL, currentSubtreeSize);

	int rawPathNode = std::abs(encodedPathId) - 1;
	if(descriptor.side == Side::IN_G) {
		rawPathNode -= pathIdOffset;
	}
	descriptor.leafPreL = rawPathNode;
	return descriptor;
}

} // namespace apted_detail

#endif // TRACELIB_APTED_STRATEGY_TABLE_HPP
