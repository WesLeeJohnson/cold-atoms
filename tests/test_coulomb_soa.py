"""Regression checks for the opt-in uniform-charge SoA kernel."""
import unittest
from itertools import product

import numpy as np
import coldatoms
import coldatoms_lib


class TestCoulombSoA(unittest.TestCase):
    def test_forces_momentum_and_permutation(self):
        rng = np.random.default_rng(41)
        for n in (1, 2, 3, 10, 101, 200):
            x = rng.normal(size=(n, 3))
            w = np.empty(6*n)
            for q, dt, delta in ((1., .01, 0.), (-2., -.1, .25), (0., .1, .5)):
                initial = rng.normal(size=x.shape)
                expected, actual = initial.copy(), initial.copy()
                coldatoms_lib.coulomb_force(x,q,dt,delta,1.7,expected)
                coldatoms_lib.coulomb_force_soa(x,q,dt,delta,1.7,actual,w)
                np.testing.assert_allclose(actual,expected,rtol=2e-13,atol=2e-12)
                np.testing.assert_allclose((actual-initial).sum(axis=0),0.,atol=2e-12)
                order = rng.permutation(n)
                perm = np.ascontiguousarray(initial[order])
                coldatoms_lib.coulomb_force_soa(np.ascontiguousarray(x[order]),q,dt,delta,1.7,perm,w)
                np.testing.assert_allclose(perm,actual[order],rtol=2e-13,atol=2e-12)

    def test_workspace_guard_and_empty(self):
        x = np.zeros((2,3)); f = np.zeros_like(x)
        with self.assertRaises(ValueError):
            coldatoms_lib.coulomb_force_soa(x,1.,1.,1.,1.,f,np.empty(11))
        storage = np.zeros(12)
        with self.assertRaises(ValueError):
            coldatoms_lib.coulomb_force_soa(storage[:6].reshape(2,3),1.,1.,1.,1.,f,storage)
        coldatoms_lib.coulomb_force_soa(x[:0],1.,1.,1.,1.,f[:0],np.empty(0))
        np.testing.assert_array_equal(f,0.)

    def test_opt_in_and_workspace_reuse(self):
        e = coldatoms.Ensemble(num_ptcls=2)
        e.x[:] = [[0.,0.,0.],[1.,0.,0.]]
        e.ensemble_properties['charge'] = 1.
        baseline = coldatoms.CoulombForce()
        simd = coldatoms.CoulombForce(use_simd=True)
        expected = np.zeros_like(e.x)
        baseline.force(.01,e,expected)
        for _ in range(2):
            actual = np.zeros_like(e.x)
            simd.force(.01,e,actual)
            np.testing.assert_allclose(actual,expected,rtol=2e-13)
            if _ == 0:
                scratch = simd._simd_workspace
            else:
                self.assertIs(scratch,simd._simd_workspace)

    def test_conservative_energy_and_timestep_convergence(self):
        x0 = np.array(list(product([-.7,.7],repeat=3)))
        rng = np.random.default_rng(7)
        x0 += .05*rng.normal(size=x0.shape)
        v0 = .12*rng.normal(size=x0.shape)
        n = len(x0); spring = np.array([1.,.8,1.3]); delta=.02
        upper = np.triu_indices(n,1)
        def energy(x,v):
            r=x[upper[0]]-x[upper[1]]
            return .5*np.sum(v*v)+.5*np.sum(spring*x*x)+np.sum(1/np.sqrt(np.sum(r*r,axis=1)+delta))
        def evolve(dt,soa):
            x,v=x0.copy(),v0.copy(); w=np.empty(6*n)
            def accel(x):
                f=np.ascontiguousarray(-spring*x)
                args=(x,1.,1.,delta,1.,f)
                if soa:
                    coldatoms_lib.coulomb_force_soa(*args,w)
                else:
                    coldatoms_lib.coulomb_force(*args)
                return f
            e0=energy(x,v); a=accel(x); peak=0.
            for _ in range(round(4/dt)):
                v+=.5*dt*a; x+=dt*v; a=accel(x); v+=.5*dt*a
                peak=max(peak,abs(energy(x,v)-e0)/abs(e0))
            return peak,x,v
        base,bx,bv=evolve(.004,False)
        fine,fx,fv=evolve(.004,True)
        half,_,_=evolve(.002,True)
        self.assertLess(max(base,fine),2e-4)
        self.assertLess(half,.3*fine)
        np.testing.assert_allclose(fx,bx,rtol=2e-11,atol=2e-12)
        np.testing.assert_allclose(fv,bv,rtol=2e-11,atol=2e-12)
