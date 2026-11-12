// Storage backend type alias for dynamic programming tables
// Author: Vladimir Hucovic
// FIT VUT 2026

#ifndef TRACELIB_TREEDIST_DP_TABLE_STORAGE_HPP
#define TRACELIB_TREEDIST_DP_TABLE_STORAGE_HPP

#include <tracelib/treedist/flatMatrix.hpp>

namespace tedDetail {

using DenseTableStorage = FlatMatrix<unsigned long>;

} // namespace tedDetail

#endif // TRACELIB_TREEDIST_DP_TABLE_STORAGE_HPP
