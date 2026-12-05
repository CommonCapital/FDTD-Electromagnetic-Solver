// pybind11 bindings: fdtd._core.update_h / update_e operate in place on NumPy arrays
// with the same signatures as the reference kernels in fdtd/kernels.py.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <string>

#include "fdtd/kernels.hpp"

namespace py = pybind11;
using Arr = py::array;

namespace {

void check(const Arr& a, const char* name, std::size_t size, bool writable) {
    if (a.dtype().kind() != 'f' || a.itemsize() != sizeof(double))
        throw std::invalid_argument(std::string(name) + ": expected float64 array");
    if (!(a.flags() & py::array::c_style))
        throw std::invalid_argument(std::string(name) + ": expected C-contiguous array");
    if (static_cast<std::size_t>(a.size()) != size)
        throw std::invalid_argument(std::string(name) + ": wrong size " +
                                    std::to_string(a.size()) + ", expected " +
                                    std::to_string(size));
    if (writable && !a.writeable())
        throw std::invalid_argument(std::string(name) + ": array is read-only");
}

const double* cptr(const Arr& a) { return static_cast<const double*>(a.data()); }
double* mptr(Arr& a) { return static_cast<double*>(a.mutable_data()); }

fdtd::Grid grid_from(const Arr& Ez, bool periodic_y) {
    if (Ez.ndim() != 2) throw std::invalid_argument("Ez must be 2D (nx, ny)");
    return {static_cast<std::size_t>(Ez.shape(0)), static_cast<std::size_t>(Ez.shape(1)),
            periodic_y};
}

void py_update_h(Arr Ez, Arr Hx, Arr Hy, Arr Da_x, Arr Db_x, Arr Da_y, Arr Db_y,
                 Arr psi_hx_y, Arr psi_hy_x, Arr b_hy, Arr c_hy, Arr k_hy, Arr b_hx,
                 Arr c_hx, Arr k_hx, double inv_dx, double inv_dy, bool periodic_y) {
    const auto g = grid_from(Ez, periodic_y);
    const std::size_t nhx = g.nx * g.nyh(), nhy = (g.nx - 1) * g.ny;
    check(Ez, "Ez", g.nx * g.ny, false);
    check(Hx, "Hx", nhx, true);
    check(Hy, "Hy", nhy, true);
    check(Da_x, "Da_x", nhx, false);
    check(Db_x, "Db_x", nhx, false);
    check(Da_y, "Da_y", nhy, false);
    check(Db_y, "Db_y", nhy, false);
    check(psi_hx_y, "psi_hx_y", nhx, true);
    check(psi_hy_x, "psi_hy_x", nhy, true);
    check(b_hy, "b_hy", g.nyh(), false);
    check(c_hy, "c_hy", g.nyh(), false);
    check(k_hy, "k_hy", g.nyh(), false);
    check(b_hx, "b_hx", g.nx - 1, false);
    check(c_hx, "c_hx", g.nx - 1, false);
    check(k_hx, "k_hx", g.nx - 1, false);
    py::gil_scoped_release release;
    fdtd::update_h(g, cptr(Ez), mptr(Hx), mptr(Hy), cptr(Da_x), cptr(Db_x), cptr(Da_y),
                   cptr(Db_y), mptr(psi_hx_y), mptr(psi_hy_x), cptr(b_hy), cptr(c_hy),
                   cptr(k_hy), cptr(b_hx), cptr(c_hx), cptr(k_hx), inv_dx, inv_dy);
}

void py_update_e(Arr Ez, Arr Hx, Arr Hy, Arr Ca, Arr Cb, Arr psi_ez_x, Arr psi_ez_y,
                 Arr b_ex, Arr c_ex, Arr k_ex, Arr b_ey, Arr c_ey, Arr k_ey, double inv_dx,
                 double inv_dy, bool periodic_y) {
    const auto g = grid_from(Ez, periodic_y);
    const std::size_t ne = g.nx * g.ny;
    check(Ez, "Ez", ne, true);
    check(Hx, "Hx", g.nx * g.nyh(), false);
    check(Hy, "Hy", (g.nx - 1) * g.ny, false);
    check(Ca, "Ca", ne, false);
    check(Cb, "Cb", ne, false);
    check(psi_ez_x, "psi_ez_x", ne, true);
    check(psi_ez_y, "psi_ez_y", ne, true);
    check(b_ex, "b_ex", g.nx, false);
    check(c_ex, "c_ex", g.nx, false);
    check(k_ex, "k_ex", g.nx, false);
    check(b_ey, "b_ey", g.ny, false);
    check(c_ey, "c_ey", g.ny, false);
    check(k_ey, "k_ey", g.ny, false);
    py::gil_scoped_release release;
    fdtd::update_e(g, mptr(Ez), cptr(Hx), cptr(Hy), cptr(Ca), cptr(Cb), mptr(psi_ez_x),
                   mptr(psi_ez_y), cptr(b_ex), cptr(c_ex), cptr(k_ex), cptr(b_ey), cptr(c_ey),
                   cptr(k_ey), inv_dx, inv_dy);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++17 Yee/CPML update kernels for fdtd (in place on NumPy arrays)";
    m.def("update_h", &py_update_h, "Advance Hx, Hy by one step in place",
          py::arg("Ez"), py::arg("Hx"), py::arg("Hy"), py::arg("Da_x"), py::arg("Db_x"),
          py::arg("Da_y"), py::arg("Db_y"), py::arg("psi_hx_y"), py::arg("psi_hy_x"),
          py::arg("b_hy"), py::arg("c_hy"), py::arg("k_hy"), py::arg("b_hx"), py::arg("c_hx"),
          py::arg("k_hx"), py::arg("inv_dx"), py::arg("inv_dy"), py::arg("periodic_y"));
    m.def("update_e", &py_update_e, "Advance Ez by one step in place",
          py::arg("Ez"), py::arg("Hx"), py::arg("Hy"), py::arg("Ca"), py::arg("Cb"),
          py::arg("psi_ez_x"), py::arg("psi_ez_y"), py::arg("b_ex"), py::arg("c_ex"),
          py::arg("k_ex"), py::arg("b_ey"), py::arg("c_ey"), py::arg("k_ey"),
          py::arg("inv_dx"), py::arg("inv_dy"), py::arg("periodic_y"));
    m.def("num_threads", &fdtd::num_threads, "OpenMP threads available (1 without OpenMP)");
#ifdef FDTD_USE_OPENMP
    m.attr("openmp") = true;
#else
    m.attr("openmp") = false;
#endif
}
