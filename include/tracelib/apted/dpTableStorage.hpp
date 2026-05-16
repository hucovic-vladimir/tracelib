#ifndef TRACELIB_APTED_DP_TABLE_STORAGE_HPP
#define TRACELIB_APTED_DP_TABLE_STORAGE_HPP

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace aptedDetail {

struct DenseTableStorage {
	using value_type = unsigned long;

	std::size_t numRows = 0;
	std::size_t numCols = 0;
	std::vector<value_type> data{};

	void reset(std::size_t rows, std::size_t cols, value_type initValue = 0) {
		numRows = rows;
		numCols = cols;
		data.assign(rows * cols, initValue);
	}

	bool empty() const {
		return numRows == 0 || numCols == 0;
	}

	std::size_t rows() const {
		return numRows;
	}

	std::size_t cols() const {
		return numRows == 0 ? 0 : numCols;
	}

	void fill(value_type value) {
		std::fill(data.begin(), data.end(), value);
	}

	value_type& at(std::size_t row, std::size_t col) {
		return data[flatIndex(row, col)];
	}

	const value_type& at(std::size_t row, std::size_t col) const {
		return data[flatIndex(row, col)];
	}

	void set(std::size_t row, std::size_t col, value_type value) {
		data[flatIndex(row, col)] = value;
	}

	bool contains(std::size_t row, std::size_t col) const {
		return row < rows() && col < cols();
	}

	bool hasEntry(std::size_t row, std::size_t col) const {
		return row < rows() && col < cols();
	}

private:
	std::size_t flatIndex(std::size_t row, std::size_t col) const {
		assert(row < numRows);
		assert(col < numCols);
		return row * numCols + col;
	}
};

struct SparseTableStorage {
	using value_type = unsigned long;

	std::size_t numRows = 0;
	std::size_t numCols = 0;

	static std::uint64_t packKey(std::size_t row, std::size_t col) {
		return (static_cast<std::uint64_t>(row) << 32) | static_cast<std::uint64_t>(col);
	}

	struct PackedKeyHash {
		std::size_t operator()(std::uint64_t key) const noexcept {
			key ^= key >> 33;
			key *= 0xff51afd7ed558ccdULL;
			key ^= key >> 33;
			return static_cast<std::size_t>(key);
		}
	};

	std::unordered_map<std::uint64_t, value_type, PackedKeyHash> entries{};

	void reset(std::size_t rows, std::size_t cols, value_type /*initValue*/ = 0) {
		numRows = rows;
		numCols = cols;
		entries.clear();
	}

	bool empty() const {
		return numRows == 0 || numCols == 0;
	}

	std::size_t rows() const {
		return numRows;
	}

	std::size_t cols() const {
		return numCols;
	}

	void fill(value_type /*value*/) {
		entries.clear();
	}

	value_type& at(std::size_t row, std::size_t col) {
		return entries[packKey(row, col)];
	}

	value_type at(std::size_t row, std::size_t col) const {
		auto it = entries.find(packKey(row, col));
		return it != entries.end() ? it->second : value_type{0};
	}

	void set(std::size_t row, std::size_t col, value_type value) {
		if(value != 0) {
			entries[packKey(row, col)] = value;
		}
	}

	bool contains(std::size_t row, std::size_t col) const {
		return row < numRows && col < numCols;
	}

	bool hasEntry(std::size_t row, std::size_t col) const {
		return entries.count(packKey(row, col)) > 0;
	}
};

template<class T>
concept IsTableStorage = std::same_as<std::remove_cvref_t<T>, DenseTableStorage> ||
                         std::same_as<std::remove_cvref_t<T>, SparseTableStorage>;

} // namespace aptedDetail

#endif // TRACELIB_APTED_DP_TABLE_STORAGE_HPP
