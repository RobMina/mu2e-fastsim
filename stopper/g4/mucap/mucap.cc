// Geant4 reference for W11's mu- capture response: mu- at rest in a world of boxes, every secondary transported.
//   g4mucap geometry=FILE primaries=FILE out=BASE [physics=ShieldingM] [seed=1] [tmax_ns=25000] [steps=0]
// geometry: text lines (mm, the stack frame: boxes axis-aligned, no rotation)
//   world MATERIAL hx hy hz                 the world box, centred at the origin
//   box MATERIAL cx cy cz hx hy hz SCORE   SCORE 1: record the energy deposited in this box (a counter)
//   birks MATERIAL kB_mm_per_MeV           Birks constant for the quenched deposit (edep_q) in MATERIAL
// Box i (file order) has copy number i; boxes must not overlap.
// primaries: one line per event: pdg x y z ux uy uz T_MeV (here mu-, T = 0: the muon stops where it starts).
// Per event, BASE_events.csv: event, kind (0 bound decay: an anti_nu_e among the at-rest products of the muon or of
//   the muonic atom it becomes; 1 nuclear capture; 2 neither, e.g. the muon left the world), t_cap (global time of
//   the capture or decay [ns]: its nu_mu or anti_nu_e, else the latest at-rest product, as cascade X-rays and Auger
//   electrons come at the stop), the start point, the residual nucleus (Z, A; 0 if none), and the numbers of n,
//   gamma (cascade X-rays included, except those of a G4MuonicAtom host, whose counts restart at its own decay or
//   capture; ShieldingM makes none), p, d, t, He3, alpha made at rest. After a bound decay every further track is
//   killed (W11 transports the decay electron itself).
// Per energy deposit in a SCORE box (capture events only, global time < tmax_ns), BASE_deposits.csv: event, box,
//   y (the step midpoint's y [mm]: the bar coordinate), t (pre-step global time [ns]), edep [MeV], edep_q (Birks-
//   quenched, G4EmSaturation), pdg of the depositing track.
// With steps=1, BASE_steps.csv has the same deposits as full steps (the fields of Offline's CrvStep, for a stock CRV
//   readout): event, box, start and end point x0 y0 z0 x1 y1 z1 [mm], start and end global time t0 t1 [ns], start
//   momentum px py pz and end momentum magnitude p1 [MeV/c], step length [mm], edep, edep_q [MeV], pdg.
// Tracks are killed at global time > tmax_ns and neutrinos at birth. BASE.json: configuration, Geant4 version,
// counts by kind and the at-rest process names.
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4EmSaturation.hh"
#include "G4Event.hh"
#include "G4IonTable.hh"
#include "G4LogicalVolume.hh"
#include "G4LossTableManager.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PhysListFactory.hh"
#include "G4RunManager.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4UserEventAction.hh"
#include "G4UserStackingAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VModularPhysicsList.hh"
#include "G4VProcess.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "Randomize.hh"

namespace {

struct Config {
  std::string physics = "ShieldingM", geometry, primaries, out;
  long seed = 1;
  double tmax_ns = 25000.0;
  bool steps = false;
};
Config gConfig;

struct Box {
  std::string mat;
  double c[3], h[3];
  int score;
};
std::string gWorldMat;
double gWorldHalf[3];
std::vector<Box> gBoxes;
std::map<std::string, double> gBirks;

void readGeometry() {
  std::ifstream f(gConfig.geometry);
  if (!f) throw std::runtime_error("cannot read geometry " + gConfig.geometry);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream s(line);
    std::string kind;
    if (!(s >> kind) || kind[0] == '#') continue;
    if (kind == "world") {
      s >> gWorldMat >> gWorldHalf[0] >> gWorldHalf[1] >> gWorldHalf[2];
    } else if (kind == "box") {
      Box b;
      s >> b.mat >> b.c[0] >> b.c[1] >> b.c[2] >> b.h[0] >> b.h[1] >> b.h[2] >> b.score;
      if (!s) throw std::runtime_error("bad box line: " + line);
      gBoxes.push_back(b);
    } else if (kind == "birks") {
      std::string m;
      double kb;
      s >> m >> kb;
      if (!s) throw std::runtime_error("bad birks line: " + line);
      gBirks[m] = kb;
    } else {
      throw std::runtime_error("unknown geometry line: " + line);
    }
  }
  if (gWorldMat.empty()) throw std::runtime_error("geometry has no world line");
}

class Detector : public G4VUserDetectorConstruction {
 public:
  G4VPhysicalVolume* Construct() override {
    auto* nist = G4NistManager::Instance();
    auto mat = [&](const std::string& n) {
      auto* m = nist->FindOrBuildMaterial(n);
      if (!m) throw std::runtime_error("unknown NIST material " + n);
      auto it = gBirks.find(n);
      if (it != gBirks.end()) m->GetIonisation()->SetBirksConstant(it->second * mm / MeV);
      return m;
    };
    auto* world = new G4LogicalVolume(
        new G4Box("world", gWorldHalf[0] * mm, gWorldHalf[1] * mm, gWorldHalf[2] * mm), mat(gWorldMat), "world");
    auto* pw = new G4PVPlacement(nullptr, {}, world, "world", nullptr, false, 0);
    for (size_t i = 0; i < gBoxes.size(); ++i) {
      const Box& b = gBoxes[i];
      auto* lv = new G4LogicalVolume(new G4Box("box", b.h[0] * mm, b.h[1] * mm, b.h[2] * mm), mat(b.mat), "box");
      new G4PVPlacement(nullptr, G4ThreeVector(b.c[0], b.c[1], b.c[2]) * mm, lv, "box", world, false,
                        static_cast<int>(i), true);
    }
    return pw;
  }
};

struct Primary {
  int pdg;
  double x[3], u[3], T;
};
std::vector<Primary> gPrimaries;

void readPrimaries() {
  std::ifstream f(gConfig.primaries);
  if (!f) throw std::runtime_error("cannot read primaries " + gConfig.primaries);
  Primary p;
  while (f >> p.pdg >> p.x[0] >> p.x[1] >> p.x[2] >> p.u[0] >> p.u[1] >> p.u[2] >> p.T) gPrimaries.push_back(p);
  if (gPrimaries.empty()) throw std::runtime_error("no primaries in " + gConfig.primaries);
}

class Gun : public G4VUserPrimaryGeneratorAction {
 public:
  Gun() : fGun(1) {}
  void GeneratePrimaries(G4Event* e) override {
    const Primary& p = gPrimaries.at(static_cast<size_t>(e->GetEventID()));
    fGun.SetParticleDefinition(G4ParticleTable::GetParticleTable()->FindParticle(p.pdg));
    fGun.SetParticleEnergy(p.T * MeV);
    fGun.SetParticlePosition(G4ThreeVector(p.x[0], p.x[1], p.x[2]) * mm);
    fGun.SetParticleMomentumDirection(G4ThreeVector(p.u[0], p.u[1], p.u[2]).unit());
    fGun.GeneratePrimaryVertex(e);
  }

 private:
  G4ParticleGun fGun;
};

struct Event {
  int kind = 2, Z = 0, A = 0;
  double t_cap = -1;
  long nn = 0, ng = 0, np = 0, nd = 0, nt = 0, nh = 0, na = 0;
};

struct Record {
  std::ofstream ev_csv, dep_csv, step_csv;
  Event ev;
  long rows = 0, deposits = 0;
  std::map<int, long> kinds;
  std::map<std::string, long> at_rest;  // the primary's at-rest process
};
Record* gRec = nullptr;

class Stepping : public G4UserSteppingAction {
 public:
  void UserSteppingAction(const G4Step* step) override {
    G4Track* t = step->GetTrack();
    Event& ev = gRec->ev;
    const G4StepPoint* pre = step->GetPreStepPoint();
    const G4StepPoint* post = step->GetPostStepPoint();
    // the muon, or the muonic atom it becomes where the physics list has G4MuonicAtomDecay
    const bool host =
        t->GetParentID() == 0 || t->GetDefinition()->GetParticleName().find("Muonic") != std::string::npos;
    if (host) {
      const auto* sec = step->GetSecondaryInCurrentStep();
      const G4VProcess* p = post->GetProcessDefinedStep();
      const bool atRest = p && p->GetProcessType() != fTransportation && !sec->empty() &&
                          (t->GetTrackStatus() == fStopAndKill || t->GetTrackStatus() == fStopButAlive);
      if (atRest && ev.kind == 2) {
        gRec->at_rest[p->GetProcessName()]++;
        bool antiNue = false;
        double tNu = -1;  // the capture's nu_mu or the decay's anti_nu_e: made at the capture or decay time
        for (const G4Track* s : *sec) {
          const int pdg = s->GetDefinition()->GetPDGEncoding();
          if (pdg == -12) antiNue = true;
          const double ts = s->GetGlobalTime() / ns;
          if ((pdg == 14 || pdg == -12) && tNu < 0) tNu = ts;
          if (ts > ev.t_cap) ev.t_cap = ts;  // fallback: the latest (cascade X-rays and Augers come at the stop)
          if (pdg == 2112) ev.nn++;
          else if (pdg == 22) ev.ng++;
          else if (pdg == 2212) ev.np++;
          else if (pdg == 1000010020) ev.nd++;
          else if (pdg == 1000010030) ev.nt++;
          else if (pdg == 1000020030) ev.nh++;
          else if (pdg == 1000020040) ev.na++;
          const G4ParticleDefinition* d = s->GetDefinition();
          if (d->IsGeneralIon() && d->GetParticleName().find("Muonic") == std::string::npos && d->GetAtomicMass() > 4 &&
              d->GetAtomicMass() > ev.A) {
            ev.Z = d->GetAtomicNumber();
            ev.A = d->GetAtomicMass();
          }
        }
        // a muonic atom made at rest is not the end: its own decay or capture sets the kind
        bool atom = false;
        for (const G4Track* s : *sec) atom |= s->GetDefinition()->GetParticleName().find("Muonic") != std::string::npos;
        if (!atom && tNu >= 0) ev.t_cap = tNu;
        if (atom) ev.t_cap = -1, ev.nn = ev.ng = ev.np = ev.nd = ev.nt = ev.nh = ev.na = 0, ev.Z = ev.A = 0;
        else ev.kind = antiNue ? 0 : 1;
      }
      if (t->GetParentID() == 0) return;
    }
    if (post->GetGlobalTime() / ns > gConfig.tmax_ns) {
      t->SetTrackStatus(fStopAndKill);
      return;
    }
    if (ev.kind != 1) return;
    const G4VPhysicalVolume* v = pre->GetPhysicalVolume();
    if (!v || v->GetName() == "world") return;
    const int box = pre->GetTouchable()->GetCopyNumber();
    if (!gBoxes.at(static_cast<size_t>(box)).score) return;
    const double de = step->GetTotalEnergyDeposit() / MeV;
    if (de <= 0) return;
    const double dq =
        G4LossTableManager::Instance()->EmSaturation()->VisibleEnergyDepositionAtAStep(step) / MeV;
    const double y = 0.5 * (pre->GetPosition().y() + post->GetPosition().y()) / mm;
    gRec->dep_csv << gRec->rows << "," << box << "," << y << "," << pre->GetGlobalTime() / ns << "," << de << ","
                  << dq << "," << t->GetDefinition()->GetPDGEncoding() << "\n";
    if (gConfig.steps) {
      const G4ThreeVector a = pre->GetPosition() / mm, b = post->GetPosition() / mm, p = pre->GetMomentum() / MeV;
      gRec->step_csv << gRec->rows << "," << box << "," << a.x() << "," << a.y() << "," << a.z() << "," << b.x() << ","
                     << b.y() << "," << b.z() << "," << pre->GetGlobalTime() / ns << "," << post->GetGlobalTime() / ns
                     << "," << p.x() << "," << p.y() << "," << p.z() << "," << post->GetMomentum().mag() / MeV << ","
                     << step->GetStepLength() / mm << "," << de << "," << dq << ","
                     << t->GetDefinition()->GetPDGEncoding() << "\n";
    }
    gRec->deposits++;
  }
};

class Stacking : public G4UserStackingAction {
 public:
  G4ClassificationOfNewTrack ClassifyNewTrack(const G4Track* t) override {
    if (t->GetParentID() == 0) return fUrgent;
    const int a = std::abs(t->GetDefinition()->GetPDGEncoding());
    if (a == 12 || a == 14 || a == 16) return fKill;
    if (gRec->ev.kind == 0) return fKill;  // bound decay: W11 transports the decay electron itself
    if (t->GetGlobalTime() / ns > gConfig.tmax_ns) return fKill;
    return fUrgent;
  }
};

class EventAction : public G4UserEventAction {
 public:
  void BeginOfEventAction(const G4Event*) override { gRec->ev = Event(); }
  void EndOfEventAction(const G4Event* e) override {
    const Event& ev = gRec->ev;
    const Primary& p = gPrimaries.at(static_cast<size_t>(e->GetEventID()));
    gRec->ev_csv << e->GetEventID() << "," << ev.kind << "," << ev.t_cap << "," << p.x[0] << "," << p.x[1] << ","
                 << p.x[2] << "," << ev.Z << "," << ev.A << "," << ev.nn << "," << ev.ng << "," << ev.np << ","
                 << ev.nd << "," << ev.nt << "," << ev.nh << "," << ev.na << "\n";
    gRec->kinds[ev.kind]++;
    gRec->rows++;
  }
};

std::string js(const std::string& s) { return "\"" + s + "\""; }

void parse(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto eq = a.find('=');
    if (eq == std::string::npos) throw std::runtime_error("expected key=value, got " + a);
    const std::string k = a.substr(0, eq), v = a.substr(eq + 1);
    if (k == "physics") gConfig.physics = v;
    else if (k == "geometry") gConfig.geometry = v;
    else if (k == "primaries") gConfig.primaries = v;
    else if (k == "out") gConfig.out = v;
    else if (k == "seed") gConfig.seed = std::stol(v);
    else if (k == "tmax_ns") gConfig.tmax_ns = std::stod(v);
    else if (k == "steps") {
      if (v != "0" && v != "1") throw std::runtime_error("steps= takes 0 or 1, got " + v);
      gConfig.steps = v == "1";
    }
    else throw std::runtime_error("unknown key " + k);
  }
  if (gConfig.out.empty() || gConfig.geometry.empty() || gConfig.primaries.empty())
    throw std::runtime_error("geometry=, primaries= and out= are required");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    parse(argc, argv);
    readGeometry();
    readPrimaries();
  } catch (const std::exception& e) {
    std::cerr << "g4mucap: " << e.what() << "\n";
    return 2;
  }
  G4Random::setTheSeed(gConfig.seed);
  auto* rm = new G4RunManager;
  rm->SetUserInitialization(new Detector);
  G4PhysListFactory factory;
  G4VModularPhysicsList* pl = factory.GetReferencePhysList(gConfig.physics);
  if (!pl) {
    std::cerr << "g4mucap: unknown physics list " << gConfig.physics << "\n";
    return 2;
  }
  rm->SetUserInitialization(pl);
  rm->SetUserAction(new Gun);
  rm->SetUserAction(new Stepping);
  rm->SetUserAction(new Stacking);
  rm->SetUserAction(new EventAction);
  rm->Initialize();
  Record rec;
  gRec = &rec;
  rec.ev_csv.open(gConfig.out + "_events.csv");
  rec.dep_csv.open(gConfig.out + "_deposits.csv");
  rec.ev_csv << std::setprecision(10) << "event,kind,t_cap,x,y,z,Z,A,n_n,n_gamma,n_p,n_d,n_t,n_he3,n_alpha\n";
  rec.dep_csv << std::setprecision(10) << "event,box,y,t,edep,edep_q,pdg\n";
  if (gConfig.steps) {
    rec.step_csv.open(gConfig.out + "_steps.csv");
    rec.step_csv << std::setprecision(10) << "event,box,x0,y0,z0,x1,y1,z1,t0,t1,px,py,pz,p1,len,edep,edep_q,pdg\n";
  }
  const auto t0 = std::chrono::steady_clock::now();
  rm->BeamOn(static_cast<int>(gPrimaries.size()));
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  rec.ev_csv.close();
  rec.dep_csv.close();
  if (gConfig.steps) rec.step_csv.close();
  std::ostringstream o;
  o << std::setprecision(12) << "{\n \"geant4\": " << js(G4Version) << ",\n \"config\": {\"physics\": "
    << js(gConfig.physics) << ", \"geometry\": " << js(gConfig.geometry) << ", \"primaries\": "
    << js(gConfig.primaries) << ", \"seed\": " << gConfig.seed << ", \"tmax_ns\": " << gConfig.tmax_ns
    << ", \"steps\": " << (gConfig.steps ? "true" : "false") << "},\n \"rows\": " << rec.rows << ", \"deposits\": " << rec.deposits << ", \"wall_s\": " << wall
    << ",\n \"kinds\": {\"decay\": " << rec.kinds[0] << ", \"capture\": " << rec.kinds[1] << ", \"other\": "
    << rec.kinds[2] << "},\n \"at_rest_process\": {";
  bool first = true;
  for (const auto& [k, v] : rec.at_rest) o << (first ? "" : ", ") << js(k) << ": " << v, first = false;
  o << "}\n}\n";
  std::ofstream(gConfig.out + ".json") << o.str();
  delete rm;
  return 0;
}
