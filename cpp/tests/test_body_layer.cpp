// Unit test of the distance and cutoff helpers of the volume ("eggshell") force (cpp/src/body_layer.hpp): exact
// point-segment and point-triangle distances on hand-made cases, the bucketed query against a brute-force minimum on
// random points (with and without a cutoff), and the C^2 step.
#include <cmath>
#include <cstdio>
#include <random>
#include <string>

#include "../src/body_layer.hpp"

static int failures = 0;

static void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
  }
}

static bool near(double a, double b, double tol = 1e-13) { return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b)); }

int main() {
  using axmp::SurfaceDistance;
  // ---- one triangle in the plane z = 0 with vertices (0,0,0), (1,0,0), (0,1,0)
  {
    SurfaceDistance s(3);
    const double a[3] = {0, 0, 0}, b[3] = {1, 0, 0}, c[3] = {0, 1, 0};
    s.add(a, b, c);
    s.build();
    const double above[3] = {0.2, 0.3, 0.7};    // foot inside: the height
    const double below[3] = {0.2, 0.3, -0.4};
    const double edge[3] = {0.5, -0.3, 0.4};    // nearest point (0.5, 0, 0) on edge ab
    const double vert[3] = {1.5, -0.5, 0.0};    // nearest point is vertex b
    const double hyp[3] = {0.8, 0.8, 0.0};      // nearest point (0.5, 0.5, 0) on the hypotenuse
    check(near(s(above, 10), 0.7), "height above the interior");
    check(near(s(below, 10), 0.4), "depth below the interior");
    check(near(s(edge, 10), std::hypot(0.3, 0.4)), "distance to an edge");
    check(near(s(vert, 10), std::hypot(0.5, 0.5)), "distance to a vertex");
    check(near(s(hyp, 10), std::hypot(0.3, 0.3)), "distance to the hypotenuse");
    check(near(s(above, 0.5), 0.5), "the cutoff caps the distance");
    const double far[3] = {50, 50, 50};
    check(near(s(far, 2), 2), "a point far outside the grid returns the cutoff");
  }
  // ---- one segment in the plane
  {
    SurfaceDistance s(2);
    const double a[2] = {0, 0}, b[2] = {2, 0};
    s.add(a, b);
    s.build();
    const double p[2] = {1, 0.25}, q[2] = {-0.3, 0.4}, r[2] = {2.6, -0.8};
    check(near(s(p, 10), 0.25), "segment: interior foot");
    check(near(s(q, 10), 0.5), "segment: end a");
    check(near(s(r, 10), 1.0), "segment: end b");
  }
  // ---- bucketed query = brute force (a faceted sphere in 3D, a polygon in 2D)
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> U(-1.6, 1.6);
  {
    SurfaceDistance s(3);
    const int nt = 24, np = 12;
    auto P = [&](int i, int j, double* x) {
      const double th = M_PI * i / nt, ph = 2 * M_PI * j / np;
      x[0] = std::sin(th) * std::cos(ph);
      x[1] = std::sin(th) * std::sin(ph);
      x[2] = std::cos(th);
    };
    for (int i = 0; i < nt; ++i)
      for (int j = 0; j < np; ++j) {
        double a[3], b[3], c[3], d[3];
        P(i, j, a), P(i + 1, j, b), P(i + 1, j + 1, c), P(i, j + 1, d);
        s.add(a, b, c);
        s.add(a, c, d);
      }
    s.build();
    int bad = 0;
    for (int t = 0; t < 2000; ++t) {
      const double x[3] = {U(rng), U(rng), U(rng)};
      double brute = 1e300;
      for (size_t i = 0; i < s.size(); ++i) brute = std::min(brute, s.distance_to(i, x));
      const double cut = (t % 2) ? 1e300 : 0.3;
      if (!near(s(x, cut), std::min(brute, cut), 1e-12)) ++bad;
    }
    check(bad == 0, "3D bucketed query equals the brute-force minimum (" + std::to_string(bad) + " differ)");
  }
  {
    SurfaceDistance s(2);
    const int n = 97;
    for (int i = 0; i < n; ++i) {
      const double t0 = 2 * M_PI * i / n, t1 = 2 * M_PI * (i + 1) / n;
      const double a[2] = {std::cos(t0) * (1 + 0.3 * std::sin(5 * t0)), std::sin(t0)};
      const double b[2] = {std::cos(t1) * (1 + 0.3 * std::sin(5 * t1)), std::sin(t1)};
      s.add(a, b);
    }
    s.build();
    int bad = 0;
    for (int t = 0; t < 4000; ++t) {
      const double x[2] = {U(rng), U(rng)};
      double brute = 1e300;
      for (size_t i = 0; i < s.size(); ++i) brute = std::min(brute, s.distance_to(i, x));
      const double cut = (t % 2) ? 1e300 : 0.2;
      if (!near(s(x, cut), std::min(brute, cut), 1e-12)) ++bad;
    }
    check(bad == 0, "2D bucketed query equals the brute-force minimum (" + std::to_string(bad) + " differ)");
  }
  // ---- the step: values, C^2 ends, monotone; the cutoff thins towards an obstacle and vanishes on it
  {
    using axmp::layer_step;
    check(layer_step(-1) == 1 && layer_step(0) == 1 && layer_step(1) == 0 && layer_step(2) == 0, "step end values");
    check(near(layer_step(0.5), 0.5), "step is symmetric about s = 1/2");
    const double e = 1e-4;
    check(std::fabs(layer_step(e) - 1) < 1e-11 && std::fabs(layer_step(1 - e)) < 1e-11, "step is flat to second order");
    bool mono = true;
    for (int i = 0; i < 1000; ++i) mono = mono && layer_step((i + 1) / 1000.0) <= layer_step(i / 1000.0);
    check(mono, "step decreases");
    check(axmp::layer_cutoff(0.0, 0.0, 1.0, 0.5) == 0.0, "cutoff is zero on an obstacle");
    check(near(axmp::layer_cutoff(0.1, 10.0, 0.2, 0.5), 0.5), "cutoff uses delta_max away from obstacles");
    check(near(axmp::layer_cutoff(0.05, 0.2, 1.0, 0.5), 0.5), "cutoff thins to ratio * d_obstacle near one");
  }
  if (failures == 0) std::printf("body_layer: all checks passed\n");
  return failures == 0 ? 0 : 1;
}
