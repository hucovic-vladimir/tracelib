#include <iostream>
#include <string>
#include <vector>

#include <tracelib.hpp>

namespace {

using NodeT = PerfFoldedNodeData;
using TreeT = CCTree<NodeT>;

void buildTreeFromPerfFolded(const std::string& inputPath, TreeT& tree) {
  auto parser = PerfFoldedParser(inputPath);
  auto builder = Builder<TreeT>();
  builder.build(&tree, &parser);
}

void printKeyCells(const StrategyArrays& strategy, TreeT& fTree, TreeT& gTree) {
  fTree.assignPostOrderIds();
  gTree.assignPostOrderIds();

  const auto* fRoot = fTree.getRootNode();
  const auto* gRoot = gTree.getRootNode();
  const auto* fActualRoot = fTree.getActualRootNode();
  const auto* gActualRoot = gTree.getActualRootNode();

  const unsigned fRootId = fRoot->postOrderId;
  const unsigned gRootId = gRoot->postOrderId;
  const unsigned fActualRootId = fActualRoot != nullptr ? fActualRoot->postOrderId : 0;
  const unsigned gActualRootId = gActualRoot != nullptr ? gActualRoot->postOrderId : 0;

  std::cout << "Post-order ids: "
            << "F(.ROOT)=" << fRootId
            << ", F(actual-root)=" << fActualRootId
            << ", G(.ROOT)=" << gRootId
            << ", G(actual-root)=" << gActualRootId
            << "\n";

  std::cout << "Key cells (actual-root x actual-root): "
            << "LF[" << fActualRootId << "][" << gActualRootId << "]="
            << strategy.LF.at(fActualRootId).at(gActualRootId)
            << ", RF[" << fActualRootId << "][" << gActualRootId << "]="
            << strategy.RF.at(fActualRootId).at(gActualRootId)
            << ", IF[" << fActualRootId << "][" << gActualRootId << "]="
            << strategy.IF.at(fActualRootId).at(gActualRootId)
            << "\n";

  std::cout << "Key cells (.ROOT x .ROOT): "
            << "LF[" << fRootId << "][" << gRootId << "]="
            << strategy.LF.at(fRootId).at(gRootId)
            << ", RF[" << fRootId << "][" << gRootId << "]="
            << strategy.RF.at(fRootId).at(gRootId)
            << ", IF[" << fRootId << "][" << gRootId << "]="
            << strategy.IF.at(fRootId).at(gRootId)
            << "\n";
}

void runCase(const std::string& caseName, const std::string& fInput, const std::string& gInput) {
  std::cout << "\n=== " << caseName << " ===\n";
  std::cout << "F input: " << fInput << "\n";
  std::cout << "G input: " << gInput << "\n";

  TreeT fTree;
  TreeT gTree;
  buildTreeFromPerfFolded(fInput, fTree);
  buildTreeFromPerfFolded(gInput, gTree);

  std::cout << "F tree:\n" << fTree.toString() << "\n";
  std::cout << "G tree:\n" << gTree.toString() << "\n";

  AptedCacheContext<NodeT> context;
  StrategyArrays strategy = getOptimalStrategy(fTree, gTree, context);

  printKeyCells(strategy, fTree, gTree);
  std::cout << strategy.toString() << "\n";
}

} // namespace

int main() {
  const std::vector<std::tuple<std::string, std::string, std::string>> cases = {
    {"chain", "input/perf-folded-strategy-chain-F.txt", "input/perf-folded-strategy-chain-G.txt"},
    {"balanced", "input/perf-folded-strategy-balanced-F.txt", "input/perf-folded-strategy-balanced-G.txt"},
    {"asymmetric", "input/perf-folded-strategy-asymmetric-F.txt", "input/perf-folded-strategy-asymmetric-G.txt"},
    {"right-bias", "input/perf-folded-strategy-right-bias-F.txt", "input/perf-folded-strategy-right-bias-G.txt"},
  };

  for(const auto& [caseName, fInput, gInput] : cases) {
    runCase(caseName, fInput, gInput);
  }

  return 0;
}
