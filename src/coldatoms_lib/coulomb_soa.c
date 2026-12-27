/* Portable uniform-charge Coulomb kernel: SoA packing and pair symmetry. */
#include <math.h>
#include <stddef.h>
#include "forces.h"

#if defined(_MSC_VER)
#define restrict __restrict
#endif

static void coulomb_soa(int n, double scale, double delta,
                       const double *restrict x, const double *restrict y,
                       const double *restrict z, double *restrict fx,
                       double *restrict fy, double *restrict fz)
{
    for (int i = 0; i < n; ++i) {
        const double xi = x[i], yi = y[i], zi = z[i];
        double sx = 0., sy = 0., sz = 0.;
#ifdef CA_USE_OMP_SIMD
#pragma omp simd reduction(+:sx,sy,sz)
#endif
        for (int j = i + 1; j < n; ++j) {
            const double dx = xi - x[j], dy = yi - y[j], dz = zi - z[j];
            const double r2 = dx*dx + dy*dy + dz*dz + delta;
            const double a = scale / (r2 * sqrt(r2));
            const double fdx = a*dx, fdy = a*dy, fdz = a*dz;
            sx += fdx;
            sy += fdy;
            sz += fdz;
            fx[j] -= fdx;
            fy[j] -= fdy;
            fz[j] -= fdz;
        }
        fx[i] += sx;
        fy[i] += sy;
        fz[i] += sz;
    }
}

/* Caller owns 6*n doubles of reusable, nonoverlapping workspace.
 * Packing and unpacking are included in each invocation. */
void ca_coulomb_force_soa(const double *positions, double charge, double dt,
                         int n, double delta, double k, double *forces,
                         double *workspace)
{
    if (n <= 1) return;
    double *x = workspace, *y = x+n, *z = y+n;
    double *fx = z+n, *fy = fx+n, *fz = fy+n;
    for (int i = 0; i < n; ++i) {
        x[i] = positions[3*i];
        y[i] = positions[3*i+1];
        z[i] = positions[3*i+2];
        fx[i] = forces[3*i];
        fy[i] = forces[3*i+1];
        fz[i] = forces[3*i+2];
    }

    coulomb_soa(n, charge*charge*dt*k, delta, x, y, z, fx, fy, fz);
    for (int i = 0; i < n; ++i) {
        forces[3*i] = fx[i];
        forces[3*i+1] = fy[i];
        forces[3*i+2] = fz[i];
    }
}

