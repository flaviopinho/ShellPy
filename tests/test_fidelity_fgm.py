"""Testes do modelo FGM independente e do peso proprio graduado."""
import numpy as np
import pytest
import sympy as sym
from shellpy import MidSurfaceGeometry, RectangularMidSurfaceDomain, xi1_, xi2_
from shellpy.fsdt7_eas import stiffness_matrix
from examples.fidelity_model.modelos.criar_casca_fgm import (
    criar_casca_fgm, fracao_material_2, vetor_peso_proprio_fgm)
from examples.fidelity_model.modelos.pos_processamento_esforcos import (
    recuperar_parametros_eas, calcular_em_ponto)


def inputs(k=0):
    return dict(zip(('X1','X2','X3','X4','X5','X6','X7','X8'),
                    (40.,.2,.005,30.,3.,.2,2500.,k)))


@pytest.mark.parametrize('k',[-4.,-1.,-1e-12,0.,1e-12,1.,4.])
def test_fraction(k):
    z=np.linspace(-.1,.1,201)
    v=fracao_material_2(z,.2,k)
    assert np.isfinite(v).all() and np.all(np.diff(v)>0)
    np.testing.assert_allclose(v[[0,-1]],[0,1],atol=1e-14)
    np.testing.assert_allclose(v,1-fracao_material_2(-z,.2,-k),atol=2e-15)
    if abs(k)<1e-10:
        np.testing.assert_allclose(v,z/.2+.5,atol=2e-13)


def test_material_mapping_and_defaults():
    shell,eas,integration=criar_casca_fgm(inputs())
    z=np.array([-.1,0,.1])
    np.testing.assert_allclose(shell.material.E(z),[30e9,60e9,90e9])
    np.testing.assert_allclose(shell.material.density(z),[2500,4250,6000])
    np.testing.assert_allclose(shell.material.nu(z),.2)
    assert integration==(30,30,9)
    assert shell.displacement_expansion.number_of_degrees_of_freedom()==180
    assert len(eas._mapping)==29  # ShellPy remove o modo EAS puramente constante.


@pytest.mark.parametrize('key,value',[('X8',4.1),('X8',np.nan),('X7',0),('X6',.5),('X3',0)])
def test_invalid_inputs(key,value):
    p=inputs()
    p[key]=value
    with pytest.raises(ValueError): criar_casca_fgm(p)


def test_missing_x8():
    p=inputs()
    del p['X8']
    with pytest.raises(ValueError,match='X8'): criar_casca_fgm(p)


class RigidVerticalFields:
    """Uma translacao vertical e um diretor vertical: u3=1 ou v3=1."""
    def number_of_degrees_of_freedom(self): return 2
    def shape_function(self,i,r,t):
        out=np.zeros((6,)+r.shape)
        out[2+3*i]=1.
        return out


def test_weight_against_analytic_flat_plate():
    shell,_,_=criar_casca_fgm(inputs(),modos_radiais=4)
    shell.mid_surface_geometry=MidSurfaceGeometry(sym.Matrix([xi1_,xi2_,0]))
    shell.mid_surface_domain=RectangularMidSurfaceDomain(0.,2.,0.,3.)
    shell.displacement_expansion=RigidVerticalFields()
    force=vetor_peso_proprio_fgm(shell,2,2,3)
    # Linear rho(z): exact zeroth/first moments, area=6, h=.2, g=10.
    expected=-10*6*np.array([.2*(2500+6000)/2, .2**2*(6000-2500)/12])
    np.testing.assert_allclose(force,expected,rtol=1e-13)
    shell.material.density_0=2500.
    np.testing.assert_allclose(vetor_peso_proprio_fgm(shell,2,2,3),[-30000.,0.],atol=1e-10)


def test_full_hf_assembly_solve_and_postprocess():
    shell,eas,integration=criar_casca_fgm(inputs(2.))
    force=vetor_peso_proprio_fgm(shell,*integration)
    stiffness=stiffness_matrix(shell,eas,*integration)
    assert force.shape==(180,) and stiffness.shape==(180,180)
    np.testing.assert_allclose(stiffness,stiffness.T,rtol=1e-10,atol=1e-4)
    u=np.linalg.solve(stiffness,force)
    assert np.linalg.norm(stiffness@u-force)/np.linalg.norm(force)<1e-8
    alpha=recuperar_parametros_eas(shell,eas,u,integration)
    for r in (1e-6,20.):
        result=calcular_em_ponto(shell,u,r,0.,n_z=12,eas_field=eas,eas_alpha=alpha)
        assert np.isfinite(result['U_global_m']).all()
        assert all(np.isfinite(result[c]) for c in ('M11_N','M22_N','M12_N'))
