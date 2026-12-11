// FamilyTableSource: the art events of the fast cosmic chain, read from flat tables in the form of the upstream split
// cosmic stage 2 (Mu2e/Offline FamilySplitSource, Mu2e/Production JobConfig/cosmic/S2FamilySplitMain.fcl).
//
// Input: ROOT files written by cosmicfastsim.artout (TTrees in directory `directory`, default dump/):
//   families  one row per output event: run, subrun, ev (= n * stride + j; j = 0 is the stripped event), weight
//             (the stripped event's 1 - sum of its families' weights, which can be negative), optional n, j
//   livetime  one row per subrun: run, subrun, livetime_s (or livetime), optional primaries, area, low_e, high_e,
//             flux_constant (CosmicLivetime) and gen_count (GenEventCount)
// One file holds one stream (main or mudif): each stream is its own dataset with its own livetime.
//
// Output, with the module labels and instance names of the upstream split sample:
//   Event   EventWeight      label `weightLabel` ("FamilySplit"): the families row's weight
//   SubRun  CosmicLivetime   label `livetimeLabel`, instance `livetimeInstance` ("CosmicResampler", "mixed")
//   SubRun  GenEventCount    label `genCountLabel` ("genCounter"), only where the livetime table has gen_count
// Every subrun of the livetime table is written, also those without events, so that its livetime is kept. Events
// come in (run, subrun, ev) order. The detector steps of each event are made by StrawGasStepsFromTable (label
// compressDetStepMCs) from the same file, matched by (run, subrun, ev).
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "TDirectory.h"
#include "TFile.h"
#include "TLeaf.h"
#include "TTree.h"

#include "art/Framework/Core/FileBlock.h"
#include "art/Framework/Core/InputSourceMacros.h"
#include "art/Framework/Core/ProductRegistryHelper.h"
#include "art/Framework/IO/Sources/Source.h"
#include "art/Framework/IO/Sources/SourceHelper.h"
#include "art/Framework/IO/Sources/put_product_in_principal.h"
#include "art/Framework/Principal/EventPrincipal.h"
#include "art/Framework/Principal/RunPrincipal.h"
#include "art/Framework/Principal/SubRunPrincipal.h"
#include "canvas/Persistency/Provenance/EventAuxiliary.h"
#include "canvas/Persistency/Provenance/SubRunID.h"
#include "canvas/Persistency/Provenance/Timestamp.h"
#include "cetlib_except/exception.h"
#include "fhiclcpp/types/Atom.h"
#include "fhiclcpp/types/TableFragment.h"

#include "Offline/MCDataProducts/inc/CosmicLivetime.hh"
#include "Offline/MCDataProducts/inc/EventWeight.hh"
#include "Offline/MCDataProducts/inc/GenEventCount.hh"

namespace mu2e {

namespace {
// every leaf of a flat TTree, read as double whatever numpy dtype uproot wrote
struct Leaves {
  TTree* t{nullptr};
  std::map<std::string, TLeaf*> m;
  explicit Leaves(TTree* tree) : t(tree) {
    TIter next(t->GetListOfLeaves());
    while (auto* l = static_cast<TLeaf*>(next())) m[l->GetName()] = l;
  }
  bool has(const std::string& n) const { return m.count(n) != 0; }
  double operator()(const std::string& n) const {
    auto it = m.find(n);
    if (it == m.end()) throw cet::exception("FamilyTableSource") << "column " << n << " missing in tree " << t->GetName();
    return it->second->GetValue(0);
  }
  double get(const std::string& n, double def) const {
    auto it = m.find(n);
    return it == m.end() ? def : it->second->GetValue(0);
  }
};
}  // namespace

class FamilyTableSourceDetail {
 public:
  struct Config {
    fhicl::Atom<std::string> directory{fhicl::Name("directory"), fhicl::Comment("TFile directory of the tables"), "dump"};
    fhicl::Atom<std::string> familiesTree{fhicl::Name("familiesTree"), "families"};
    fhicl::Atom<std::string> livetimeTree{fhicl::Name("livetimeTree"), "livetime"};
    fhicl::Atom<unsigned> stride{fhicl::Name("stride"), fhicl::Comment("ev = n * stride + j, as FamilySplitSource"), 4000};
    fhicl::Atom<std::string> weightLabel{fhicl::Name("weightLabel"), "FamilySplit"};
    fhicl::Atom<std::string> livetimeLabel{fhicl::Name("livetimeLabel"), "CosmicResampler"};
    fhicl::Atom<std::string> livetimeInstance{fhicl::Name("livetimeInstance"), "mixed"};
    fhicl::Atom<std::string> genCountLabel{fhicl::Name("genCountLabel"), "genCounter"};
    fhicl::Atom<double> eventWeightSum{
        fhicl::Name("eventWeightSum"),
        fhicl::Comment("if > 0: the weights of the events of one source event n must add up to this (1 for the main "
                       "stream); only for tables that keep every family and stripped event"),
        -1.};
  };
  using Parameters = fhicl::TableFragment<Config>;  // art::Source adds fileNames, maxEvents, maxSubRuns

  FamilyTableSourceDetail(Parameters const& conf, art::ProductRegistryHelper& rh, art::SourceHelper const& sh);
  void readFile(std::string const& filename, art::FileBlock*& fb);
  bool readNext(art::RunPrincipal* const& inR, art::SubRunPrincipal* const& inSR, art::RunPrincipal*& outR,
                art::SubRunPrincipal*& outSR, art::EventPrincipal*& outE);
  void closeCurrentFile();

 private:
  struct Row {
    unsigned run, subrun;
    unsigned long ev;
    double weight;
  };
  struct SubRunRow {
    CosmicLivetime livetime;
    std::optional<GenEventCount> count;
  };

  art::SourceHelper const& sh_;
  std::string dir_, famTree_, liveTree_;
  unsigned stride_;
  std::string weightLabel_, liveLabel_, liveInstance_, countLabel_;
  double eventWeightSum_;

  std::vector<Row> rows_;                        // this file's events, sorted
  std::map<art::SubRunID, SubRunRow> subRuns_;   // this file's subruns, sorted
  std::set<art::SubRunID> seenSubRuns_;          // over all files: a subrun must not come back
  std::map<art::SubRunID, SubRunRow>::const_iterator nextSubRun_;
  size_t nextRow_{0};
  art::SubRunID current_;
  bool haveCurrent_{false};
  art::RunNumber_t lastRun_{0};
  unsigned long nEvents_{0}, nNegative_{0};

  void writeSubRun(art::SubRunID const& id, SubRunRow const& sr, art::RunPrincipal*& outR, art::SubRunPrincipal*& outSR);
};

FamilyTableSourceDetail::FamilyTableSourceDetail(Parameters const& conf, art::ProductRegistryHelper& rh,
                                                 art::SourceHelper const& sh)
    : sh_(sh),
      dir_(conf().directory()),
      famTree_(conf().familiesTree()),
      liveTree_(conf().livetimeTree()),
      stride_(conf().stride()),
      weightLabel_(conf().weightLabel()),
      liveLabel_(conf().livetimeLabel()),
      liveInstance_(conf().livetimeInstance()),
      countLabel_(conf().genCountLabel()),
      eventWeightSum_(conf().eventWeightSum()) {
  if (stride_ < 2) throw cet::exception("FamilyTableSource") << "stride must be at least 2, not " << stride_;
  rh.reconstitutes<EventWeight, art::InEvent>(weightLabel_);
  rh.reconstitutes<CosmicLivetime, art::InSubRun>(liveLabel_, liveInstance_);
  rh.reconstitutes<GenEventCount, art::InSubRun>(countLabel_);
}

void FamilyTableSourceDetail::readFile(std::string const& filename, art::FileBlock*& fb) {
  std::unique_ptr<TFile> f(TFile::Open(filename.c_str()));
  if (!f || f->IsZombie()) throw cet::exception("FamilyTableSource") << "cannot open " << filename;
  TDirectory* d = dir_.empty() ? f.get() : f->GetDirectory(dir_.c_str());
  auto* ft = d ? d->Get<TTree>(famTree_.c_str()) : nullptr;
  auto* lt = d ? d->Get<TTree>(liveTree_.c_str()) : nullptr;
  if (!ft || !lt)
    throw cet::exception("FamilyTableSource") << filename << ": no " << dir_ << "/" << famTree_ << " or " << dir_ << "/"
                                              << liveTree_ << " TTree";

  subRuns_.clear();
  {
    Leaves L(lt);
    const char* liveCol = L.has("livetime_s") ? "livetime_s" : "livetime";
    for (Long64_t i = 0; i < lt->GetEntries(); ++i) {
      lt->GetEntry(i);
      art::SubRunID id(unsigned(L("run")), unsigned(L("subrun")));
      const double live = L(liveCol);
      if (!std::isfinite(live) || live <= 0)
        throw cet::exception("FamilyTableSource") << filename << ": livetime " << live << " s in " << id;
      SubRunRow sr{CosmicLivetime((unsigned long long)(L.get("primaries", 0)), float(L.get("area", 0)),
                                  float(L.get("low_e", 0)), float(L.get("high_e", 0)), float(L.get("flux_constant", 0)),
                                  float(live)),
                   std::nullopt};
      if (L.has("gen_count")) sr.count = GenEventCount((unsigned long)(L("gen_count")));
      if (!subRuns_.emplace(id, sr).second)
        throw cet::exception("FamilyTableSource") << filename << ": two livetime rows for " << id;
      if (seenSubRuns_.count(id))
        throw cet::exception("FamilyTableSource") << filename << ": " << id << " was in an earlier file";
    }
  }

  rows_.clear();
  {
    Leaves L(ft);
    const bool hasN = L.has("n"), hasJ = L.has("j");
    for (Long64_t i = 0; i < ft->GetEntries(); ++i) {
      ft->GetEntry(i);
      Row r{unsigned(L("run")), unsigned(L("subrun")), (unsigned long)(L("ev")), L("weight")};
      if (!std::isfinite(r.weight))
        throw cet::exception("FamilyTableSource") << filename << ": weight " << r.weight << " of event " << r.ev;
      if (r.ev > static_cast<unsigned long>(std::numeric_limits<int>::max()))   // EventNtuple stores an int
        throw cet::exception("FamilyTableSource") << filename << ": event number " << r.ev << " overflows an int";
      if ((hasN && (unsigned long)(L("n")) != r.ev / stride_) || (hasJ && (unsigned long)(L("j")) != r.ev % stride_))
        throw cet::exception("FamilyTableSource") << filename << ": ev " << r.ev << " is not n * " << stride_
                                                  << " + j (n " << L.get("n", -1) << ", j " << L.get("j", -1) << ")";
      if (!subRuns_.count(art::SubRunID(r.run, r.subrun)))
        throw cet::exception("FamilyTableSource") << filename << ": event " << r.ev << " of run " << r.run << " subrun "
                                                  << r.subrun << " has no livetime row";
      rows_.push_back(r);
    }
  }
  std::sort(rows_.begin(), rows_.end(),
            [](Row const& a, Row const& b) { return std::tie(a.run, a.subrun, a.ev) < std::tie(b.run, b.subrun, b.ev); });
  for (size_t i = 1; i < rows_.size(); ++i)
    if (rows_[i].run == rows_[i - 1].run && rows_[i].subrun == rows_[i - 1].subrun && rows_[i].ev == rows_[i - 1].ev)
      throw cet::exception("FamilyTableSource") << filename << ": event " << rows_[i].ev << " twice";
  if (eventWeightSum_ > 0) {
    std::map<std::tuple<unsigned, unsigned, unsigned long>, double> sums;
    for (auto const& r : rows_) sums[{r.run, r.subrun, r.ev / stride_}] += r.weight;
    for (auto const& [k, s] : sums)
      if (std::abs(s - eventWeightSum_) > 1e-6 * std::max(1., std::abs(eventWeightSum_)))
        throw cet::exception("FamilyTableSource") << filename << ": the weights of source event " << std::get<2>(k)
                                                  << " add up to " << s << ", not " << eventWeightSum_;
  }

  nextSubRun_ = subRuns_.begin();
  nextRow_ = 0;
  haveCurrent_ = false;
  lastRun_ = 0;   // art drops its run at a file boundary
  fb = new art::FileBlock(art::FileFormatVersion(1, "FamilyTableSource"), filename);
}

void FamilyTableSourceDetail::writeSubRun(art::SubRunID const& id, SubRunRow const& sr, art::RunPrincipal*& outR,
                                          art::SubRunPrincipal*& outSR) {
  const art::Timestamp ts;
  if (id.run() != lastRun_) {
    outR = sh_.makeRunPrincipal(id.run(), ts);
    lastRun_ = id.run();
  }
  outSR = sh_.makeSubRunPrincipal(id.run(), id.subRun(), ts);
  art::put_product_in_principal(std::make_unique<CosmicLivetime>(sr.livetime), *outSR, liveLabel_, liveInstance_);
  if (sr.count) art::put_product_in_principal(std::make_unique<GenEventCount>(*sr.count), *outSR, countLabel_);
  seenSubRuns_.insert(id);
  current_ = id;
  haveCurrent_ = true;
}

bool FamilyTableSourceDetail::readNext(art::RunPrincipal* const&, art::SubRunPrincipal* const&, art::RunPrincipal*& outR,
                                       art::SubRunPrincipal*& outSR, art::EventPrincipal*& outE) {
  // the subrun of the next event, or the next subrun without events: open it first
  const bool eventsLeft = nextRow_ < rows_.size();
  const bool inCurrent = eventsLeft && haveCurrent_ &&
                         art::SubRunID(rows_[nextRow_].run, rows_[nextRow_].subrun) == current_;
  if (!inCurrent) {
    if (nextSubRun_ == subRuns_.end()) return false;
    const art::SubRunID id = nextSubRun_->first;
    writeSubRun(id, nextSubRun_->second, outR, outSR);
    ++nextSubRun_;
    const bool hasEvents = eventsLeft && art::SubRunID(rows_[nextRow_].run, rows_[nextRow_].subrun) == id;
    if (!hasEvents) return true;   // a subrun without events, written alone so that its livetime is kept
  }
  Row const& r = rows_[nextRow_++];
  outE = sh_.makeEventPrincipal(r.run, r.subrun, static_cast<art::EventNumber_t>(r.ev), art::Timestamp(), false,
                                art::EventAuxiliary::Mc);
  art::put_product_in_principal(std::make_unique<EventWeight>(r.weight), *outE, weightLabel_);
  ++nEvents_;
  if (r.weight < 0) ++nNegative_;
  return true;
}

void FamilyTableSourceDetail::closeCurrentFile() {
  std::cout << "FamilyTableSource: " << nEvents_ << " events so far, " << nNegative_ << " with a negative weight, "
            << seenSubRuns_.size() << " subruns" << std::endl;
  rows_.clear();
  subRuns_.clear();
  nextSubRun_ = subRuns_.end();
}

}  // namespace mu2e

DEFINE_ART_INPUT_SOURCE(art::Source<mu2e::FamilyTableSourceDetail>)
