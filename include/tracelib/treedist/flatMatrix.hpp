// Row-major flat matrix container for dense 2D storage
// Author: Vladimir Hucovic
// FIT VUT 2026

#ifndef TRACELIB_TREEDIST_FLAT_MATRIX_HPP
#define TRACELIB_TREEDIST_FLAT_MATRIX_HPP

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>

namespace tedDetail {

// Flat matrix implementation with row-major order, used for DP tables storage
template <class T>
struct FlatMatrix {
	std::size_t numRows = 0;
	std::size_t numCols = 0;
	std::vector<T> data{};

	FlatMatrix() = default;

	FlatMatrix(std::size_t rows, std::size_t cols, T initValue = T{})
		: numRows(rows), numCols(cols), data(rows * cols, initValue) {}

	void reset(std::size_t rows, std::size_t cols, T initValue = T{}) {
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

	void fill(T value) {
		std::fill(data.begin(), data.end(), value);
	}

	T& at(std::size_t row, std::size_t col) {
		assert(row < numRows);
		assert(col < numCols);
		return data[row * numCols + col];
	}

	const T& at(std::size_t row, std::size_t col) const {
		assert(row < numRows);
		assert(col < numCols);
		return data[row * numCols + col];
	}

	T* operator[](std::size_t row) {
		return data.data() + row * numCols;
	}

	const T* operator[](std::size_t row) const {
		return data.data() + row * numCols;
	}

	T* rowData(std::size_t row) {
		return data.data() + row * numCols;
	}

	const T* rowData(std::size_t row) const {
		return data.data() + row * numCols;
	}

	void set(std::size_t row, std::size_t col, T value) {
		assert(row < numRows);
		assert(col < numCols);
		data[row * numCols + col] = value;
	}

	bool contains(std::size_t row, std::size_t col) const {
		return row < numRows && col < numCols;
	}
};

} // namespace tedDetail

#endif // TRACELIB_TREEDIST_FLAT_MATRIX_HPP
