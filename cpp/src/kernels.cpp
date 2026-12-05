#include "fdtd/kernels.hpp"

#include <algorithm>

#ifdef FDTD_USE_OPENMP
#include <omp.h>
#endif

namespace fdtd {

namespace {
// Parallelise only when there is enough work to amortise thread start-up.
constexpr std::ptrdiff_t kParallelThreshold = 1 << 15;

// A CPML coefficient triple is "trivial" outside the layer: b = 1, c = 0, kappa = 1.
// There psi stays exactly zero and the stretched update reduces to plain Yee, so
// skipping psi is bit-for-bit identical and saves ~40 % of the memory traffic.
inline bool trivial(double b, double c, double k) { return b == 1.0 && c == 0.0 && k == 1.0; }

// [lo, hi): the first contiguous run of trivial entries (the interior between layers).
struct Range {
    std::ptrdiff_t lo, hi;
};
Range interior(const double* b, const double* c, const double* k, std::ptrdiff_t n) {
    std::ptrdiff_t lo = 0;
    while (lo < n && !trivial(b[lo], c[lo], k[lo])) ++lo;
    std::ptrdiff_t hi = lo;
    while (hi < n && trivial(b[hi], c[hi], k[hi])) ++hi;
    return {lo, hi};
}
}  // namespace

void update_h(const Grid& g, const double* Ez, double* Hx, double* Hy,
              const double* Da_x, const double* Db_x, const double* Da_y, const double* Db_y,
              double* psi_hx_y, double* psi_hy_x,
              const double* b_hy, const double* c_hy, const double* k_hy,
              const double* b_hx, const double* c_hx, const double* k_hx,
              double inv_dx, double inv_dy) {
    const std::ptrdiff_t nx = static_cast<std::ptrdiff_t>(g.nx);
    const std::ptrdiff_t ny = static_cast<std::ptrdiff_t>(g.ny);
    const std::ptrdiff_t nyh = static_cast<std::ptrdiff_t>(g.nyh());
    const bool per = g.periodic_y;
    [[maybe_unused]] const bool big = nx * ny > kParallelThreshold;

    // ---- Hx at (i, j + 1/2): dEz/dy
    const Range ry = interior(b_hy, c_hy, k_hy, nyh);
#ifdef FDTD_USE_OPENMP
#pragma omp parallel for schedule(static) if (big)
#endif
    for (std::ptrdiff_t i = 0; i < nx; ++i) {
        const double* ez = Ez + i * ny;
        double* hx = Hx + i * nyh;
        double* ps = psi_hx_y + i * nyh;
        const double* da = Da_x + i * nyh;
        const double* db = Db_x + i * nyh;
        auto full = [&](std::ptrdiff_t j) {
            const std::ptrdiff_t jp = (per && j == ny - 1) ? 0 : j + 1;
            const double dEy = (ez[jp] - ez[j]) * inv_dy;
            ps[j] = ps[j] * b_hy[j] + c_hy[j] * dEy;
            hx[j] = hx[j] * da[j] - db[j] * (dEy / k_hy[j] + ps[j]);
        };
        for (std::ptrdiff_t j = 0; j < ry.lo; ++j) full(j);
        const std::ptrdiff_t hi = (per && ry.hi == ny) ? ny - 1 : ry.hi;  // wrap handled by full()
        for (std::ptrdiff_t j = ry.lo; j < hi; ++j) {
            const double dEy = (ez[j + 1] - ez[j]) * inv_dy;
            hx[j] = hx[j] * da[j] - db[j] * dEy;
        }
        for (std::ptrdiff_t j = hi; j < nyh; ++j) full(j);
    }
    // ---- Hy at (i + 1/2, j): dEz/dx
#ifdef FDTD_USE_OPENMP
#pragma omp parallel for schedule(static) if (big)
#endif
    for (std::ptrdiff_t i = 0; i < nx - 1; ++i) {
        const double* ez0 = Ez + i * ny;
        const double* ez1 = Ez + (i + 1) * ny;
        double* hy = Hy + i * ny;
        double* ps = psi_hy_x + i * ny;
        const double* da = Da_y + i * ny;
        const double* db = Db_y + i * ny;
        const double b = b_hx[i], c = c_hx[i], k = k_hx[i];
        if (trivial(b, c, k)) {
            for (std::ptrdiff_t j = 0; j < ny; ++j) {
                const double dEx = (ez1[j] - ez0[j]) * inv_dx;
                hy[j] = hy[j] * da[j] + db[j] * dEx;
            }
        } else {
            for (std::ptrdiff_t j = 0; j < ny; ++j) {
                const double dEx = (ez1[j] - ez0[j]) * inv_dx;
                ps[j] = ps[j] * b + c * dEx;
                hy[j] = hy[j] * da[j] + db[j] * (dEx / k + ps[j]);
            }
        }
    }
}

void update_e(const Grid& g, double* Ez, const double* Hx, const double* Hy,
              const double* Ca, const double* Cb,
              double* psi_ez_x, double* psi_ez_y,
              const double* b_ex, const double* c_ex, const double* k_ex,
              const double* b_ey, const double* c_ey, const double* k_ey,
              double inv_dx, double inv_dy) {
    const std::ptrdiff_t nx = static_cast<std::ptrdiff_t>(g.nx);
    const std::ptrdiff_t ny = static_cast<std::ptrdiff_t>(g.ny);
    const std::ptrdiff_t nyh = static_cast<std::ptrdiff_t>(g.nyh());
    const bool per = g.periodic_y;
    const std::ptrdiff_t j0 = per ? 0 : 1;
    const std::ptrdiff_t j1 = per ? ny : ny - 1;
    [[maybe_unused]] const bool big = nx * ny > kParallelThreshold;
    const Range ry = interior(b_ey, c_ey, k_ey, ny);
    // plain-Yee j-range: trivial in y and away from the periodic wrap-around at j = 0
    const std::ptrdiff_t plo = std::max(ry.lo, std::max<std::ptrdiff_t>(j0, 1));
    const std::ptrdiff_t phi = std::max(plo, std::min(ry.hi, j1));

#ifdef FDTD_USE_OPENMP
#pragma omp parallel for schedule(static) if (big)
#endif
    for (std::ptrdiff_t i = 1; i < nx - 1; ++i) {
        double* ez = Ez + i * ny;
        double* px = psi_ez_x + i * ny;
        double* py = psi_ez_y + i * ny;
        const double* ca = Ca + i * ny;
        const double* cb = Cb + i * ny;
        const double* hy1 = Hy + i * ny;
        const double* hy0 = Hy + (i - 1) * ny;
        const double* hx = Hx + i * nyh;
        const double bx = b_ex[i], cx = c_ex[i], kx = k_ex[i];
        auto full = [&](std::ptrdiff_t j) {
            const std::ptrdiff_t jm = (per && j == 0) ? ny - 1 : j - 1;
            const double dHx = (hy1[j] - hy0[j]) * inv_dx;
            const double dHy = (hx[j] - hx[jm]) * inv_dy;
            px[j] = px[j] * bx + cx * dHx;
            py[j] = py[j] * b_ey[j] + c_ey[j] * dHy;
            const double curl = dHx / kx + px[j] - dHy / k_ey[j] - py[j];
            ez[j] = ez[j] * ca[j] + cb[j] * curl;
        };
        if (!trivial(bx, cx, kx)) {
            for (std::ptrdiff_t j = j0; j < j1; ++j) full(j);
            continue;
        }
        for (std::ptrdiff_t j = j0; j < plo; ++j) full(j);
        for (std::ptrdiff_t j = plo; j < phi; ++j) {
            const double dHx = (hy1[j] - hy0[j]) * inv_dx;
            const double dHy = (hx[j] - hx[j - 1]) * inv_dy;
            ez[j] = ez[j] * ca[j] + cb[j] * (dHx - dHy);
        }
        for (std::ptrdiff_t j = phi; j < j1; ++j) full(j);
    }
}

int num_threads() {
#ifdef FDTD_USE_OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

}  // namespace fdtd
