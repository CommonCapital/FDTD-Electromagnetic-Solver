// 2D TMz Yee update kernels with CPML (C++17, optional OpenMP).
//
// Arrays are C-contiguous row-major, indexed [i][j] = (x, y), exactly as in the
// NumPy reference implementation fdtd/kernels.py:
//
//   Ez : (nx, ny)      Hx : (nx, nyh)  with nyh = ny (periodic y) or ny - 1
//   Hy : (nx - 1, ny)
//
// The arithmetic (operation order included) mirrors the NumPy kernels so the
// two back ends agree to round-off.  These functions are free of Python and
// are unit-tested on their own with GoogleTest.
#pragma once

#include <cstddef>

namespace fdtd {

struct Grid {
    std::size_t nx;
    std::size_t ny;
    bool periodic_y;
    std::size_t nyh() const { return periodic_y ? ny : ny - 1; }
};

// Hx, Hy: n-1/2 -> n+1/2.
void update_h(const Grid& g, const double* Ez, double* Hx, double* Hy,
              const double* Da_x, const double* Db_x, const double* Da_y, const double* Db_y,
              double* psi_hx_y, double* psi_hy_x,
              const double* b_hy, const double* c_hy, const double* k_hy,
              const double* b_hx, const double* c_hx, const double* k_hx,
              double inv_dx, double inv_dy);

// Ez: n -> n+1 on interior nodes (non-periodic edges stay zero = PEC).
void update_e(const Grid& g, double* Ez, const double* Hx, const double* Hy,
              const double* Ca, const double* Cb,
              double* psi_ez_x, double* psi_ez_y,
              const double* b_ex, const double* c_ex, const double* k_ex,
              const double* b_ey, const double* c_ey, const double* k_ey,
              double inv_dx, double inv_dy);

// Number of OpenMP threads in use (1 when built without OpenMP).
int num_threads();

}  // namespace fdtd
