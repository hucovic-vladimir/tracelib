// Dynamic programming table for forest distance computation in tree edit distance
// Author: Vladimir Hucovic
// FIT VUT 2026

#ifndef TRACELIB_TREEDIST_DP_TABLE_HPP
#define TRACELIB_TREEDIST_DP_TABLE_HPP

#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>

#include <tracelib/treedist/dpTableStorage.hpp>
#include <tracelib/callingContextTree.hpp>

namespace tedDetail {

template <class NodeData>
struct DPTable {
	using Node = CCTNode<NodeData>;
	using value_type = unsigned long;
	static constexpr value_type UNINITIALIZED = std::numeric_limits<value_type>::max();

	DenseTableStorage storage{};

	DPTable() = default;

	DPTable(std::size_t rows, std::size_t cols, value_type initValue = 0) {
		reset(rows, cols, initValue);
	}

	void reset(std::size_t rows, std::size_t cols, value_type initValue = 0) {
		storage.reset(rows, cols, initValue);
	}

	bool empty() const {
		return storage.empty();
	}

	std::size_t rows() const {
		return storage.rows();
	}

	std::size_t cols() const {
		return storage.cols();
	}

	void fill(value_type value) {
		storage.fill(value);
	}

	value_type& at(std::size_t row, std::size_t col) {
		return storage.at(row, col);
	}

	value_type at(std::size_t row, std::size_t col) const {
		return storage.at(row, col);
	}

	bool containsOriented(const Node& leftNode, const Node& rightNode, bool treesSwapped = false) const {
		const Node& rowNode = treesSwapped ? rightNode : leftNode;
		const Node& colNode = treesSwapped ? leftNode : rightNode;
		return storage.contains(
			static_cast<std::size_t>(rowNode.postOrderId),
			static_cast<std::size_t>(colNode.postOrderId)
		);
	}

	value_type readOriented(const Node& leftNode, const Node& rightNode, bool treesSwapped = false) const {
		const Node& rowNode = treesSwapped ? rightNode : leftNode;
		const Node& colNode = treesSwapped ? leftNode : rightNode;
		return at(
			static_cast<std::size_t>(rowNode.postOrderId),
			static_cast<std::size_t>(colNode.postOrderId)
		);
	}

	void writeOriented(const Node& leftNode, const Node& rightNode, value_type value, bool treesSwapped = false) {
		const Node& rowNode = treesSwapped ? rightNode : leftNode;
		const Node& colNode = treesSwapped ? leftNode : rightNode;
		const std::size_t rowIndex = static_cast<std::size_t>(rowNode.postOrderId);
		const std::size_t colIndex = static_cast<std::size_t>(colNode.postOrderId);
		if(rowIndex < rows() && colIndex < cols()) {
			storage.set(rowIndex, colIndex, value);
		}
	}

	void dumpDiagnostics(const std::string& label) const {
		std::cerr << "[TED-DPTable] " << label << " (" << rows() << " x " << cols() << ")\n";
		if(empty()) {
			std::cerr << "[TED-DPTable]   (empty)\n";
			return;
		}

		std::cerr << "[TED-DPTable]      ";
		for(std::size_t col = 0; col < cols(); ++col) {
			std::cerr << col << "\t";
		}
		std::cerr << "\n";

		std::unordered_map<value_type, std::size_t> frequency;
		std::size_t storedCells = 0;
		for(std::size_t row = 0; row < rows(); ++row) {
			std::cerr << "[TED-DPTable]  " << row << " | ";
			for(std::size_t col = 0; col < cols(); ++col) {
				if(storage.contains(row, col)) {
					value_type val = storage.at(row, col);
					std::cerr << val << "\t";
					++frequency[val];
					++storedCells;
				} else {
					std::cerr << "-\t";
				}
			}
			std::cerr << "\n";
		}

		value_type mostCommonValue = 0;
		std::size_t highestCount = 0;
		for(const auto& [val, count] : frequency) {
			if(count > highestCount) {
				highestCount = count;
				mostCommonValue = val;
			}
		}
		std::cerr << "[TED-DPTable]   Most common value: " << mostCommonValue
				  << " (occurs " << highestCount << " times out of "
				  << storedCells << " stored cells, "
				  << (rows() * cols()) << " total cells)\n";
	}
};

} // namespace tedDetail

#endif // TRACELIB_TREEDIST_DP_TABLE_HPP
