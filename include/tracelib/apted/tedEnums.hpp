#ifndef TRACELIB_APTED_TED_ENUMS_HPP
#define TRACELIB_APTED_TED_ENUMS_HPP

namespace aptedDetail {

enum class Side {
	IN_F,
	IN_G
};

enum class PathType {
	LEFT,
	RIGHT,
	INNER
};

} // namespace aptedDetail

enum class StrategyType {
	APTED,
	RTED
};

#endif // TRACELIB_APTED_TED_ENUMS_HPP
