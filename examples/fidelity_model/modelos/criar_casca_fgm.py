"""HF paraboloidal FGM, independente dos modelos sanduiche e LF.

Entradas X1...X8: L [m], H/L, h/L, Ei [GPa], Ee/Ei, nu, rho1 [kg/m3], k.
V2 = expm1(k*s)/expm1(k), s=z/h+1/2; para k=0, V2=s.
Face z=-h/2: Ei, rho1. Face z=+h/2: Ee, rho2=6000 kg/m3.
Poisson e constante (X6); g=10 m/s2. A coordenada z acompanha a normal
do ShellPy, nao a coordenada vertical global. O LF nao e modificado.

Uso (nao dispara calculos ao importar):
    shell, eas, integracao = criar_casca_fgm(linha_com_X1_a_X8)
    F = vetor_peso_proprio_fgm(shell, *integracao)
    K = stiffness_matrix(shell, eas, *integracao)  # fsdt7_eas
    U = np.linalg.solve(K, F)

IMPORTANTE: usar vetor_peso_proprio_fgm, nao o SelfWeight de gamma constante.
Integra rho(z)*g contra u+z*v, com o jacobiano volumetrico da casca,
incluindo o primeiro momento da densidade. n_z e numero de SUBDIVISOES,
com 4 pontos Gauss por subdivisao, nao numero de pontos Gauss.
Padrao HF: 30 modos radiais, 1 circunferencial, integracao (30,30,9).
Esta implementacao nao valida a convergencia desses parametros para FGM.
"""
from dataclasses import dataclass
from functools import partial

import numpy as np
import sympy as sym
from shellpy import Shell, ConstantThickness, RectangularMidSurfaceDomain, MidSurfaceGeometry, xi1_, xi2_
from shellpy.expansions.enriched_cosine_expansion import EnrichedCosineExpansion
from shellpy.fsdt7_eas.EAS_expansion import EasExpansion
from shellpy.materials.functionally_graded_material import FunctionallyGradedMaterial
from shellpy.materials.shell_density import shell_density
from shellpy.numeric_integration.gauss_integral import gauss_weights_simple_integral
from shellpy.numeric_integration.integral_weights import double_integral_weights


@dataclass(frozen=True)
class PesoProprioFGM:
    """Marcador exclusivo: impede usar silenciosamente o peso constante antigo."""
    gravidade: float = 10.0


def fracao_material_2(z, h, k):
    """Fracao exponencial normalizada da fase Ee, rho2. Aceita arrays."""
    h, k = float(h), float(k)
    if not np.isfinite(h) or h <= 0 or not np.isfinite(k) or not -4 <= k <= 4:
        raise ValueError('Exige h>0 e X8=k finito no intervalo [-4,4]')
    s = np.asarray(z, dtype=float)/h + .5
    if not np.isfinite(s).all() or np.any(s < -1e-12) or np.any(s > 1+1e-12):
        raise ValueError('z deve estar dentro da espessura [-h/2,h/2]')
    s = np.clip(s, 0., 1.)
    return s if k == 0 else np.expm1(k*s)/np.expm1(k)


def criar_casca_fgm(entradas, *, modos_radiais=30, integracao=(30, 30, 9)):
    """Recebe mapping com X1...X8 numericos ou strings, retorna shell/eas/integracao.

    SampleID e outras colunas podem estar presentes; nao sao usadas na fisica.
    X8 e obrigatorio, nunca sorteado ou preenchido automaticamente.
    """
    missing = [f'X{i}' for i in range(1,9) if f'X{i}' not in entradas]
    if missing:
        raise ValueError('Entradas ausentes: '+', '.join(missing))
    x = np.array([float(entradas[f'X{i}']) for i in range(1,9)])
    if not np.isfinite(x).all():
        raise ValueError('X1...X8 devem ser finitos')
    L, ratio_H, ratio_h, Ei_GPa, ratio_E, nu, rho1, k = x
    if L <= 2e-6 or min(ratio_H, ratio_h, Ei_GPa, ratio_E, rho1) <= 0:
        raise ValueError('Dimensoes, modulos e densidade devem ser positivos; L>2e-6')
    if not -1 < nu < .5 or not -4 <= k <= 4:
        raise ValueError('Exige -1<nu<0.5 e -4<=X8<=4')
    if type(modos_radiais) is not int or modos_radiais < 4:
        raise ValueError('Use pelo menos 4 modos radiais inteiros na base enriquecida')
    if len(integracao) != 3 or any(type(n) is not int or n < 1 for n in integracao):
        raise ValueError('Integracao deve conter tres numeros inteiros positivos de subdivisoes')
    h, H, Ei = L*ratio_h, L*ratio_H, Ei_GPa*1e9
    # Suficiente para manter o mapeamento normal regular neste paraboloide.
    if 4*H*h/L**2 >= 1:
        raise ValueError('Espessura excede o limite de regularidade do mapeamento da casca')
    domain = RectangularMidSurfaceDomain(1e-6, L/2, 0, 2*np.pi)
    geometry = MidSurfaceGeometry(sym.Matrix([
        xi1_*sym.cos(xi2_), xi1_*sym.sin(xi2_),
        sym.Float(H)*(1-4*xi1_**2/sym.Float(L)**2)]))
    # Na classe existente, Vc=1 seleciona o constituinte de sufixo _0.
    material = FunctionallyGradedMaterial(
        E_0=ratio_E*Ei, E_1=Ei, nu_0=nu, nu_1=nu,
        density_0=6000., density_1=rho1,
        Vc=partial(fracao_material_2, h=h, k=k))
    fields = ('u1','u2','u3','v1','v2','v3')
    bc = {f:{'xi1':('F','S'), 'xi2':('R','R')} for f in fields}
    expansion = EnrichedCosineExpansion({f:(modos_radiais,1) for f in fields}, domain, bc)
    eas = EasExpansion({'eas':(modos_radiais,1)}, domain,
                       {'eas':{'xi1':('F','F'), 'xi2':('R','R')}})
    shell = Shell(geometry, ConstantThickness(h), domain, material, expansion, PesoProprioFGM())
    return shell, eas, tuple(integracao)


def vetor_peso_proprio_fgm(shell, n_x=30, n_y=30, n_z=9):
    """Retorna F para K U = F, gravidade global -Z, por trabalho virtual 3D.

    F_i = integral rho(z)*g . [u_i + z*v_i] sqrtG det(shifter) dr dtheta dz.
    Usa a mesma cinematica u+z*v da energia cinetica FSDT6/7 do ShellPy.
    Nao aproxima a densidade pelo valor no centro nem por gamma constante.
    """
    if not isinstance(shell.load, PesoProprioFGM):
        raise TypeError('Carregamento deve ser PesoProprioFGM')
    if any(type(n) is not int or n < 1 for n in (n_x,n_y,n_z)):
        raise ValueError('Subdivisoes de integracao devem ser inteiros positivos')
    r, theta, w = double_integral_weights(shell.mid_surface_domain, n_x,n_y,gauss_weights_simple_integral)
    h = shell.thickness(r,theta)
    z, wz = gauss_weights_simple_integral((-h/2,h/2),n_z)
    geometry = shell.mid_surface_geometry
    jac = geometry.determinant_shifter_tensor(r,theta,z)
    if np.any(jac <= 0) or not np.isfinite(jac).all():
        raise ValueError('Jacobiano volumetrico nao positivo ou nao finito')
    rho = shell_density(shell.material,r,theta,z)
    area = geometry.sqrtG(r,theta)*w
    mass0 = np.sum(rho*jac*wz,axis=-1)*area
    mass1 = np.sum(rho*z*jac*wz,axis=-1)*area
    reciprocal = geometry.reciprocal_base(r,theta)
    ndof = shell.displacement_expansion.number_of_degrees_of_freedom()
    force = np.zeros(ndof)
    for i in range(ndof):
        field = shell.displacement_expansion.shape_function(i,r,theta)
        uz = sum(field[a]*reciprocal[a][2] for a in range(3))
        vz = sum(field[a+3]*reciprocal[a][2] for a in range(3))
        force[i] = -shell.load.gravidade*np.sum(uz*mass0+vz*mass1)
    if not np.isfinite(force).all():
        raise ValueError('Vetor de carga nao finito')
    return force
