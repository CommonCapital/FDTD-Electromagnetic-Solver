// GoogleTest unit tests for the C++ Yee kernels, independent of Python.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "fdtd/kernels.hpp"

namespace {

constexpr double kC0 = 299792458.0;
constexpr double kMu0 = 1.25663706212e-6;
constexpr double kEps0 = 1.0 / (kMu0 * kC0 * kC0);

// A plain lossless grid without CPML (identity stretching coefficients).
struct Fields {
    fdtd::Grid g;
    double dx, dt;
    std::vector<double> Ez, Hx, Hy, Ca, Cb, Da_x, Db_x, Da_y, Db_y;
    std::vector<double> pex, pey, phx, phy;
    std::vector<double> one_e_x, zero_e_x, one_e_y, zero_e_y, one_h_x, zero_h_x, one_h_y,
        zero_h_y;

    Fields(std::size_t nx, std::size_t ny, bool periodic, double dx_, double dt_)
        : g{nx, ny, periodic}, dx(dx_), dt(dt_) {
        const std::size_t nyh = g.nyh();
        Ez.assign(nx * ny, 0.0);
        Hx.assign(nx * nyh, 0.0);
        Hy.assign((nx - 1) * ny, 0.0);
        Ca.assign(nx * ny, 1.0);
        Cb.assign(nx * ny, dt / kEps0);
        Da_x.assign(nx * nyh, 1.0);
        Db_x.assign(nx * nyh, dt / kMu0);
        Da_y.assign((nx - 1) * ny, 1.0);
        Db_y.assign((nx - 1) * ny, dt / kMu0);
        pex.assign(nx * ny, 0.0);
        pey.assign(nx * ny, 0.0);
        phx.assign(nx * nyh, 0.0);
        phy.assign((nx - 1) * ny, 0.0);
        one_e_x.assign(nx, 1.0);
        zero_e_x.assign(nx, 0.0);
        one_e_y.assign(ny, 1.0);
        zero_e_y.assign(ny, 0.0);
        one_h_x.assign(nx - 1, 1.0);
        zero_h_x.assign(nx - 1, 0.0);
        one_h_y.assign(nyh, 1.0);
        zero_h_y.assign(nyh, 0.0);
    }

    void step() {
        fdtd::update_h(g, Ez.data(), Hx.data(), Hy.data(), Da_x.data(), Db_x.data(),
                       Da_y.data(), Db_y.data(), phx.data(), phy.data(), one_h_y.data(),
                       zero_h_y.data(), one_h_y.data(), one_h_x.data(), zero_h_x.data(),
                       one_h_x.data(), 1.0 / dx, 1.0 / dx);
        fdtd::update_e(g, Ez.data(), Hx.data(), Hy.data(), Ca.data(), Cb.data(), pex.data(),
                       pey.data(), one_e_x.data(), zero_e_x.data(), one_e_x.data(),
                       one_e_y.data(), zero_e_y.data(), one_e_y.data(), 1.0 / dx, 1.0 / dx);
    }

    // Exact leapfrog invariant after a step: 1/2 eps E^n.E^{n+1} + 1/2 mu |H^{n+1/2}|^2.
    double energy_invariant(const std::vector<double>& ez_prev) const {
        double we = 0, wh = 0;
        for (std::size_t k = 0; k < Ez.size(); ++k) we += Ez[k] * ez_prev[k];
        for (double h : Hx) wh += h * h;
        for (double h : Hy) wh += h * h;
        return 0.5 * kEps0 * we + 0.5 * kMu0 * wh;
    }
};

}  // namespace

// 1D at the "magic" time step dt = dx / c the Yee scheme is dispersion-free:
// a right-going pulse moves exactly one cell per step.
TEST(Kernels, MagicTimeStepShiftsPulseExactly) {
    const std::size_t nx = 400;
    const double dx = 1e-8, dt = dx / kC0;
    Fields f(nx, 1, true, dx, dt);
    // right-going wave: Hy = -Ez / eta0, staggered by half a cell and half a step
    const double eta0 = kMu0 * kC0;
    auto pulse = [](double x) { return std::exp(-std::pow((x - 100.0) / 10.0, 2)); };
    for (std::size_t i = 0; i < nx; ++i) f.Ez[i] = pulse(static_cast<double>(i));
    for (std::size_t i = 0; i + 1 < nx; ++i) f.Hy[i] = -pulse(i + 0.5 + 0.5) / eta0;
    std::vector<double> initial = f.Ez;
    const int steps = 150;
    for (int n = 0; n < steps; ++n) f.step();
    double max_err = 0;
    for (std::size_t i = steps; i + 60 < nx; ++i) {
        max_err = std::max(max_err, std::abs(f.Ez[i] - initial[i - steps]));
    }
    EXPECT_LT(max_err, 1e-12);
}

// In a closed PEC box the discrete energy 1/2 eps E^n E^{n+1} + 1/2 mu H^{n+1/2} H^{n+1/2}
// is an exact invariant of the leapfrog scheme (the plain sum of squares is not).
TEST(Kernels, PecCavityConservesDiscreteEnergy) {
    const std::size_t nx = 60, ny = 50;
    const double dx = 1e-8, dt = 0.9 * dx / (kC0 * std::sqrt(2.0));
    Fields f(nx, ny, false, dx, dt);
    for (std::size_t i = 1; i + 1 < nx; ++i)
        for (std::size_t j = 1; j + 1 < ny; ++j)
            f.Ez[i * ny + j] = std::exp(-(std::pow(i - 25.0, 2) + std::pow(j - 20.0, 2)) / 20.0);
    std::vector<double> ez_prev = f.Ez;
    f.step();
    const double e0 = f.energy_invariant(ez_prev);
    double worst = 0;
    for (int n = 0; n < 2000; ++n) {
        ez_prev = f.Ez;
        f.step();
        worst = std::max(worst, std::abs(f.energy_invariant(ez_prev) / e0 - 1.0));
    }
    EXPECT_LT(worst, 1e-11);
}

// PEC edges are never written.
TEST(Kernels, PecEdgesStayZero) {
    Fields f(30, 20, false, 1e-8, 1e-8 / (kC0 * 2));
    f.Ez[15 * 20 + 10] = 1.0;
    for (int n = 0; n < 200; ++n) f.step();
    for (std::size_t i = 0; i < 30; ++i) {
        EXPECT_EQ(f.Ez[i * 20 + 0], 0.0);
        EXPECT_EQ(f.Ez[i * 20 + 19], 0.0);
    }
    for (std::size_t j = 0; j < 20; ++j) {
        EXPECT_EQ(f.Ez[0 * 20 + j], 0.0);
        EXPECT_EQ(f.Ez[29 * 20 + j], 0.0);
    }
}

// A y-uniform field on a periodic grid stays y-uniform (no spurious dEz/dy).
TEST(Kernels, PeriodicYPreservesUniformity) {
    const std::size_t nx = 80, ny = 6;
    Fields f(nx, ny, true, 1e-8, 0.5e-8 / kC0);
    for (std::size_t i = 0; i < nx; ++i)
        for (std::size_t j = 0; j < ny; ++j) f.Ez[i * ny + j] = std::exp(-std::pow(i - 40.0, 2) / 9.0);
    for (int n = 0; n < 100; ++n) f.step();
    for (std::size_t i = 0; i < nx; ++i)
        for (std::size_t j = 1; j < ny; ++j) EXPECT_DOUBLE_EQ(f.Ez[i * ny + j], f.Ez[i * ny]);
    for (double h : f.Hx) EXPECT_EQ(h, 0.0);
}

TEST(Kernels, ThreadCountIsPositive) { EXPECT_GE(fdtd::num_threads(), 1); }
