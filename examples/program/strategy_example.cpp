#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include <tracelib.hpp>
#include <tracelib/treedist/costModels/unitCostModel.hpp>

namespace {

using NodeT = PerfFoldedNodeData;
using TreeT = CCTree<NodeT>;

void buildTreeFromPerfFolded(const std::string& inputPath, TreeT& tree) {
  auto parser = PerfFoldedParser(inputPath);
  auto builder = Builder<TreeT>();
  builder.build(&tree, &parser);
}

const char* sideName(Side side) {
  return side == Side::IN_F ? "F" : "G";
}

const char* pathTypeName(PathType type) {
  switch(type) {
    case PathType::LEFT:
      return "left";
    case PathType::RIGHT:
      return "right";
    case PathType::INNER:
      return "inner";
  }
  return "unknown";
}

template <class IndexerT>
void printDecodedCell(
    const tedDetail::EncodedStrategyTable& strategy,
    const IndexerT& fIndexer,
    const IndexerT& gIndexer,
    int fPreL,
    int gPreL) {
  const int encodedPathId = strategy.at(fPreL, gPreL);
  const Side side = tedDetail::decodePathSide(encodedPathId, strategy.leftSize());
  const tedDetail::EncodedPathDescriptor descriptor = side == Side::IN_F
      ? tedDetail::decodePathDescriptor(
            encodedPathId,
            strategy.leftSize(),
            fPreL,
            fIndexer.data.sizes.at(fPreL))
      : tedDetail::decodePathDescriptor(
            encodedPathId,
            strategy.leftSize(),
            gPreL,
            gIndexer.data.sizes.at(gPreL));

  std::cout << "cell[" << fPreL << "][" << gPreL << "]="
            << encodedPathId
            << " (" << sideName(descriptor.side)
            << ", " << pathTypeName(descriptor.type)
            << ", leafPreL=" << descriptor.leafPreL
            << ")";
}

void printStrategy(
    const tedDetail::EncodedStrategyTable& strategy,
    const tedDetail::TreeIndexer<NodeT>& fIndexer,
    const tedDetail::TreeIndexer<NodeT>& gIndexer,
    TreeT& fTree,
    TreeT& gTree) {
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

  const int fRootPreL = fIndexer.preLByNode.at(const_cast<CCTNode<NodeT>*>(fRoot));
  const int gRootPreL = gIndexer.preLByNode.at(const_cast<CCTNode<NodeT>*>(gRoot));
  const int fActualRootPreL = fIndexer.preLByNode.at(const_cast<CCTNode<NodeT>*>(fActualRoot));
  const int gActualRootPreL = gIndexer.preLByNode.at(const_cast<CCTNode<NodeT>*>(gActualRoot));

  std::cout << "Key cells (actual-root x actual-root): ";
  printDecodedCell(strategy, fIndexer, gIndexer, fActualRootPreL, gActualRootPreL);
  std::cout << "\n";

  std::cout << "Key cells (.ROOT x .ROOT): ";
  printDecodedCell(strategy, fIndexer, gIndexer, fRootPreL, gRootPreL);
  std::cout << "\n";

  std::cout << "Encoded strategy table:\n";
  for(int fPreL = 0; fPreL < strategy.leftSize(); ++fPreL) {
    for(int gPreL = 0; gPreL < strategy.rightSize(); ++gPreL) {
      std::cout << strategy.at(fPreL, gPreL) << " ";
    }
    std::cout << "\n";
  }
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

  assignFunctionNameIds(fTree, gTree);
  tedDetail::TreeIndexer<NodeT> fIndexer(*fTree.getActualRootNode(), unitCostModel);
  tedDetail::TreeIndexer<NodeT> gIndexer(*gTree.getActualRootNode(), unitCostModel);
  tedDetail::EncodedStrategyTable strategy = tedDetail::StrategyComputation::computeAptedStrategy(fIndexer.data, gIndexer.data);

  printStrategy(strategy, fIndexer, gIndexer, fTree, gTree);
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
