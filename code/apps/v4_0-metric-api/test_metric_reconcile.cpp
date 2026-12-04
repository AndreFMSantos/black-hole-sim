// Metric/disk invariants of the panel (combos.hpp): they must hold whatever widget changed the metric.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "combos.hpp"

using namespace bhs::kcuda;

namespace {
Params rn_preset() {  // the "Reissner-Nordstrom Q = 0.6" scenario
  Params p; p.a = 0.0; p.charge = 0.6; p.nt = true; p.rin = -1;
  return p;
}
}  // namespace

TEST_CASE("raising the spin into a naked singularity drops Novikov-Thorne for a Newtonian disk") {
  Params p = rn_preset();
  const MetricKind before = metric_kind(p);
  p.a = 0.9;  // a^2 + Q^2 = 1.17
  reconcile_metric(p, before);
  CHECK_FALSE(p.nt);
  CHECK(p.rin == 6.0);
  const char* why = "";
  CHECK(disk_supported(metric_kind(p), p.nt ? DiskKind::NovikovThorne : DiskKind::Newtonian, &why));
}

TEST_CASE("a naked singularity keeps a chosen inner radius") {
  Params p = rn_preset(); p.charge = 1.1; p.nt = false; p.rin = 3.5;
  reconcile_metric(p, MetricKind::NakedKN);
  CHECK(p.rin == 3.5);
}

TEST_CASE("coming back from a naked singularity restores the ISCO inner edge") {
  Params p = rn_preset(); p.nt = false; p.rin = 6.0;
  reconcile_metric(p, MetricKind::NakedKN);
  CHECK(p.rin == -1.0);
}

TEST_CASE("an inner radius given for a black hole is left alone while the metric kind does not change") {
  Params p = rn_preset(); p.rin = 8.0;
  reconcile_metric(p, MetricKind::KerrNewman);
  CHECK(p.rin == 8.0);
  CHECK(p.nt);
}

TEST_CASE("Schwarzschild-de Sitter has no spin and no Novikov-Thorne disk") {
  Params p; p.lambda = 0.01; p.a = 0.5; p.nt = true; p.rin = -1;
  reconcile_metric(p, MetricKind::SdS);
  CHECK(p.a == 0.0);
  CHECK_FALSE(p.nt);
  CHECK(p.rin == 6.0);
}

TEST_CASE("Kerr is not touched") {
  Params p; p.a = 0.99; p.nt = true; p.rin = -1;
  reconcile_metric(p, MetricKind::Kerr);
  CHECK(p.a == 0.99);
  CHECK(p.nt);
  CHECK(p.rin == -1.0);
}
