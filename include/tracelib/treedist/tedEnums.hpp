#ifndef TRACELIB_TREEDIST_TED_ENUMS_HPP
#define TRACELIB_TREEDIST_TED_ENUMS_HPP

namespace tedDetail {

enum class Side {
	IN_F,
	IN_G
};

enum class PathType {
	LEFT,
	RIGHT,
	INNER
};

} // namespace tedDetail

enum class StrategyType {
	APTED,
	RTED
};

#endif // TRACELIB_TREEDIST_TED_ENUMS_HPP
