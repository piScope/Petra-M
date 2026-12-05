"""
Numba evaluation of rational products with the mixed coordinate term dropped.
"""
from numba import njit
from numpy import array, complex128

from petram.helper.ra import cpd_func

__all__ = ("ra_prod", "approxed_cpd_func", "create_cpd_func_approx")


def ra_prod(f, g):
    """
    Return a Numba-compiled approximation to the product f(x)*g(y).

    Inputs are poly_fraction functions with constants c0, residues c_arr,
    and poles d_arr. Preserve constant and single-pole terms. For each
    mixed term use c*m/(d*n-x*n-y*d), dropping x*y from (x-d)*(y-n).

    The returned scalar function accepts real or complex x and y and
    captures copies of the coefficients at construction time.
    """
    f0, g0 = complex(f.c0), complex(g.c0)
    c = array(f.c_arr, dtype=complex128, copy=True)
    d = array(f.d_arr, dtype=complex128, copy=True)
    m = array(g.c_arr, dtype=complex128, copy=True)
    n = array(g.d_arr, dtype=complex128, copy=True)
    single_x, single_y = g0*c, f0*m
    mixed = c[:, None]*m[None, :]
    pole_products = d[:, None]*n[None, :]

    @njit("complex128(complex128, complex128)", error_model="numpy")
    def F(x, y):
        value = f0*g0
        for j in range(len(d)):
            if single_x[j] != 0:
                value += single_x[j]/(x-d[j])
        for k in range(len(n)):
            if single_y[k] != 0:
                value += single_y[k]/(y-n[k])
        for j in range(len(d)):
            for k in range(len(n)):
                if mixed[j, k] != 0:
                    value += mixed[j, k]/(pole_products[j, k]-x*n[k]-y*d[j])
        return value

    return F


class approxed_cpd_func(cpd_func):
    """
    CPD function with the mixed x*y term dropped from each RA product.

    Construct from a cpd_func with two rational coordinates. Calls retain
    the interface F(x, y, *parameters). Parameter interpolation and
    set_method() behave as in cpd_func; each mode's rational product is
    evaluated by a Numba-compiled ra_prod function.
    """

    def __init__(self, cpd):
        if len(cpd.poly_funcs) != 2:
            raise ValueError("RA product approximation requires two rational coordinates")
        if any(len(group) != cpd.idim for group in cpd.poly_funcs):
            raise ValueError("Each rational coordinate must have one function per CPD mode")

        super().__init__(cpd.poly_funcs, cpd.param, dict(enumerate(cpd.paramx)),
                         method=cpd.method, complex=cpd.complex)
        self.ra_products = tuple(ra_prod(f, g)
                                 for f, g in zip(*cpd.poly_funcs))

    def __call__(self, x, y, *parameters):
        if self.param_func is None:
            from scipy.interpolate import RegularGridInterpolator

            self.param_func = [RegularGridInterpolator(self.paramx,
                                                       self.param[i],
                                                       method=self.method,
                                                       bounds_error=True)
                               for i in range(self.idim)]

        ans = 0j if self.complex else 0.0
        for interpolate, product in zip(self.param_func, self.ra_products):
            ans = ans + interpolate(parameters)*product(x, y)
        return ans


def create_cpd_func_approx(cpd):
    """
    Return an approxed_cpd_func using ra_prod for each pair of mode factors.
    """
    return approxed_cpd_func(cpd)
