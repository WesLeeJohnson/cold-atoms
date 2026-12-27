#ifndef COLDATOMS_FORCES_H
#define COLDATOMS_FORCES_H

void ca_coulomb_force (const double *positions, double charge, double dt,
	int num_ptcls, double delta, double k, double *forces);

/* Experimental opt-in uniform-charge kernel. Workspace points to at least
 * 6*num_ptcls nonoverlapping doubles, owned and reused by the caller. */
void ca_coulomb_force_soa(const double *positions, double charge, double dt,
    int num_ptcls, double delta, double k, double *forces, double *workspace);

void ca_coulomb_force_per_particle_charge(const double *positions,
	const double *charge, double dt,
	int num_ptcls, double delta, double k,
	double *forces);

void ca_harmonic_trap_forces(const double *positions, double q,
	double kx, double ky, double kz, double phi,
	double dt, int num_ptcls, double *forces);

void ca_harmonic_trap_forces_per_particle_charge(
	const double *positions, const double *q,
	double kx, double ky, double kz, double phi,
	double dt, int num_ptcls, double *forces);

#endif
