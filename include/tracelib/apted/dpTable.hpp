#ifndef TRACELIB_APTED_DP_TABLE_HPP
#define TRACELIB_APTED_DP_TABLE_HPP

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include <tracelib/callingContextTree.hpp>

namespace aptedDetail {

template <class NodeData>
struct DPTable {
	using Node = CCTNode<NodeData>;
	using value_type = unsigned long;
	static constexpr value_type UNINITIALIZED = std::numeric_limits<value_type>::max();

	std::vector<std::vector<value_type>> data{};

	DPTable() = default;

	DPTable(std::size_t rows, std::size_t cols, value_type initValue = 0) {
		reset(rows, cols, initValue);
	}

	void reset(std::size_t rows, std::size_t cols, value_type initValue = 0) {
		data = std::vector<std::vector<value_type>>(rows, std::vector<value_type>(cols, initValue));
	}

	bool empty() const {
		return data.empty() || data.front().empty();
	}

	std::size_t rows() const {
		return data.size();
	}

	std::size_t cols() const {
		return data.empty() ? 0 : data.front().size();
	}

	void fill(value_type value) {
		for(auto& row : data) {
			std::fill(row.begin(), row.end(), value);
		}
	}

	value_type& at(std::size_t row, std::size_t col) {
		return data.at(row).at(col);
	}

	const value_type& at(std::size_t row, std::size_t col) const {
		return data.at(row).at(col);
	}

	bool containsOriented(const Node& leftNode, const Node& rightNode, bool treesSwapped = false) const {
		const Node& rowNode = treesSwapped ? rightNode : leftNode;
		const Node& colNode = treesSwapped ? leftNode : rightNode;
		return static_cast<std::size_t>(rowNode.postOrderId) < rows() &&
			static_cast<std::size_t>(colNode.postOrderId) < cols();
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
			at(rowIndex, colIndex) = value;
		}
	}

	void dumpDiagnostics(const std::string& label) const {
		std::cout << "[APTED-DPTable] " << label << " (" << rows() << " x " << cols() << ")\n";
		if(empty()) {
			std::cout << "[APTED-DPTable]   (empty)\n";
			return;
		}

		std::cout << "[APTED-DPTable]      ";
		for(std::size_t col = 0; col < cols(); ++col) {
			std::cout << col << "\t";
		}
		std::cout << "\n";

		for(std::size_t row = 0; row < rows(); ++row) {
			std::cout << "[APTED-DPTable]  " << row << " | ";
			for(std::size_t col = 0; col < cols(); ++col) {
				std::cout << data[row][col] << "\t";
			}
			std::cout << "\n";
		}

		std::unordered_map<value_type, std::size_t> frequency;
		for(const auto& row : data) {
			for(const auto& val : row) {
				++frequency[val];
			}
		}
		value_type mostCommonValue = 0;
		std::size_t highestCount = 0;
		for(const auto& [val, count] : frequency) {
			if(count > highestCount) {
				highestCount = count;
				mostCommonValue = val;
			}
		}
		std::cout << "[APTED-DPTable]   Most common value: " << mostCommonValue
				  << " (occurs " << highestCount << " times out of "
				  << (rows() * cols()) << " cells)\n";
	}
};

} // namespace aptedDetail

#endif // TRACELIB_APTED_DP_TABLE_HPP
