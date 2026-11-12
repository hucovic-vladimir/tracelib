// Semantic update cost computation using NLI model predictions
// Author: Vladimir Hucovic
// FIT VUT 2026

#include "tracelib/treedist/costModels/semanticUpdateCost.hpp"

#include <tracelib/treedist/modelWrappers/onnxTextEmbedder.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

namespace {

float clampProbability(float value) {
	return std::clamp(value, 0.0F, 1.0F);
}

} // namespace

namespace semanticUpdateCostDetail {

SemanticNamePair::SemanticNamePair(std::string_view leftName, std::string_view rightName) {
	if(rightName < leftName) {
		first = std::string{rightName};
		second = std::string{leftName};
	}
	else {
		first = std::string{leftName};
		second = std::string{rightName};
	}
}

bool operator==(const SemanticNamePair& left, const SemanticNamePair& right) {
	return left.first == right.first && left.second == right.second;
}

std::size_t SemanticNamePairHash::operator()(const SemanticNamePair& pair) const noexcept {
	const std::hash<std::string_view> hash{};
	const std::size_t firstHash = hash(std::string_view{pair.first});
	const std::size_t secondHash = hash(std::string_view{pair.second});
	return firstHash ^ (secondHash + 0x9e3779b97f4a7c15ULL + (firstHash << 6U) + (firstHash >> 2U));
}

LazySemanticUpdateCostCache::LazySemanticUpdateCostCache(
	tracelib::ONNXNLIDeberta& nliModel,
	SemanticUpdateCostModelConfig config
) :
	nliModelPtr(&nliModel),
	config(config) {}

LazySemanticUpdateCostCache::LazySemanticUpdateCostCache(
	std::shared_ptr<tracelib::ONNXNLIDeberta> nliModel,
	SemanticUpdateCostModelConfig config
) :
	ownedNliModel(std::move(nliModel)),
	nliModelPtr(ownedNliModel.get()),
	config(config) {
	if(nliModelPtr == nullptr) {
		throw std::invalid_argument("Semantic update cost requires a valid NLI model.");
	}
}

std::string LazySemanticUpdateCostCache::normalizedName(std::string_view name) {
	std::string key{name};
	const auto existing = normalizedNames.find(key);
	if(existing != normalizedNames.end()) {
		return existing->second;
	}

	const std::string normalized = tracelib::ONNXTextEmbedder::normalizeFunctionName(key);
	normalizedNames.emplace(std::move(key), normalized);
	return normalized;
}

unsigned long LazySemanticUpdateCostCache::updateCost(std::string_view leftName, std::string_view rightName) {
	if(leftName == rightName) {
		return 0UL;
	}

	SemanticNamePair key{leftName, rightName};
	const auto existing = updateCosts.find(key);
	if(existing != updateCosts.end()) {
		return existing->second;
	}

	const std::string leftNormalized = normalizedName(leftName);
	const std::string rightNormalized = normalizedName(rightName);
	unsigned long cost = 0UL;
	if(leftNormalized != rightNormalized) {
		if(nliModelPtr == nullptr) {
			throw std::logic_error("Semantic update cost cache has no NLI model.");
		}
		cost = computeSemanticUpdateCost(nliModelPtr->predict(leftNormalized, rightNormalized), config);
	}

	const auto [costIt, _] = updateCosts.emplace(std::move(key), cost);
	return costIt->second;
}

} // namespace semanticUpdateCostDetail

unsigned long computeSemanticUpdateCost(
	const tracelib::NLIPrediction& prediction,
	SemanticUpdateCostModelConfig config
) {
	if(config.maxUpdateCost == 0UL) {
		return 0UL;
	}

	const float contradiction = clampProbability(prediction.contradiction);
	const float contradictionThreshold = clampProbability(config.contradictionDisqualifyThreshold);
	if(contradiction >= contradictionThreshold) {
		return config.maxUpdateCost;
	}

	const float entailment = clampProbability(prediction.entailment);
	const float unmatchedEntailment = 1.0F - entailment;
	const float normalizedCost = std::pow(
		unmatchedEntailment,
		std::max(0.0F, config.entailmentCostGamma)
	);
	const auto scaledCost = static_cast<unsigned long>(
		std::ceil(static_cast<float>(config.maxUpdateCost) * normalizedCost)
	);

	return std::min(config.maxUpdateCost, scaledCost);
}
