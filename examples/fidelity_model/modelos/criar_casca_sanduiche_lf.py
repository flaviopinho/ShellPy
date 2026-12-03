import numpy as np
import sympy as sym

# ShellPy core imports
from shellpy import (
    Shell,
    ConstantThickness,
    RectangularMidSurfaceDomain,
    MidSurfaceGeometry,
    xi1_, xi2_,
)
from shellpy.expansions.enriched_cosine_expansion import EnrichedCosineExpansion
from shellpy.fsdt7_eas.EAS_expansion import EasExpansion
from shellpy.materials.isotropic_homogeneous_linear_elastic_material import IsotropicHomogeneousLinearElasticMaterial
from shellpy.materials.laminate_orthotropic_material import Lamina, LaminateOrthotropicMaterial
from shellpy.shell_loads.shell_conservative_load import SelfWeight


def criar_casca_parabolica(params, fidelidade="HF"):

    L = params["L"]  # Vão / Diâmetro da base (m)
    H = params["H_L"] * L  # Altura máxima (m)
    e = params["e_L"] * L  # Espessura (m)

    Ei = params["Ei_GPa"] * 1e9  # Módulo do 1/3 central (Pa)
    Ee = params["Ee_Ei"] * Ei  # Módulo das bordas (Pa)
    nu = params["nu"]
    rho = params["rho"]  # Massa específica (kg/m³)
    g = 10  # Aceleração da gravidade (m/s²)
    gamma = rho * g  # Peso específico (N/m³)

    # 2. Definição do Domínio e Geometria (Paraboloide de Revolução)
    # xi1_ atua como a coordenada radial 'r' (de 0 a L/2)
    # xi2_ atua como a coordenada circunferencial 'theta' (de 0 a 2*pi)
    # Evitamos o 0 exato no raio para mitigar singularidades no polo em cascas de revolução
    r_min = 1e-6
    r_max = L / 2.0

    rectangular_domain = RectangularMidSurfaceDomain(r_min, r_max, 0, 2 * np.pi)

    H_sym = sym.Float(H)
    L_sym = sym.Float(L)
    Z_sym = H_sym * (1 - 4 * (xi1_ ** 2) / (L_sym ** 2))

    R_ = sym.Matrix([
        xi1_ * sym.cos(xi2_),  # X
        xi1_ * sym.sin(xi2_),  # Y
        Z_sym  # Z
    ])

    mid_surface_geometry = MidSurfaceGeometry(R_)
    thickness = ConstantThickness(e)

    # 3. Definição dos Módulos (Isotrópicos) para o Sanduíche
    # Ei = Núcleo (1/3 central da espessura)
    # Ee = Faces/Bordas (1/3 inferior e 1/3 superior)

    # Módulos de cisalhamento (G = E / 2(1+nu))
    Gi = Ei / (2.0 * (1.0 + nu))
    Ge = Ee / (2.0 * (1.0 + nu))

    angle = 0.0  # Ângulo irrelevante para material isotrópico

    # Lâmina 1 (Borda Inferior): Módulo Ee
    L1 = Lamina(
        E_11=Ee, E_22=Ee, E_33=Ee,
        nu_12=nu, nu_13=nu, nu_23=nu,
        G_12=Ge, G_13=Ge, G_23=Ge,
        density=rho, angle=angle, thickness=2/3
    )

    # Lâmina 2 (1/3 Central / Núcleo): Módulo Ei
    L2 = Lamina(
        E_11=Ei, E_22=Ei, E_33=Ei,
        nu_12=nu, nu_13=nu, nu_23=nu,
        G_12=Gi, G_13=Gi, G_23=Gi,
        density=rho, angle=angle, thickness=2/3
    )
    if fidelidade == "HF":

        material = LaminateOrthotropicMaterial(
            [L1, L2, L1],
            thickness
        )

    else:  # LF

        material = IsotropicHomogeneousLinearElasticMaterial(
            Ei,
            nu,
            rho
        )

    # 4. Definição da Fidelidade (Graus de Liberdade e Integração)
    if fidelidade == "HF":
        n_modos = 30
        n_modos_c = 1
        integral_x, integral_y, integral_z = 30, 30, 9
    else:  # "LF"
        n_modos = 10
        n_modos_c = 1
        integral_x, integral_y, integral_z = 10, 10, 5

    expansion_size = {
        "u1": (n_modos, n_modos_c), "u2": (n_modos, n_modos_c), "u3": (n_modos, n_modos_c),
        "v1": (n_modos, n_modos_c), "v2": (n_modos, n_modos_c), "v3": (n_modos, n_modos_c),
    }

    # 5. Condições de Contorno (Apoiada na borda externa r = L/2)
    # xi1 -> r (F no polo r=0, S na borda r=L/2)
    # xi2 -> theta (R = Periódico)
    boundary_conditions = {
        "u1": {"xi1": ("F", "S"), "xi2": ("R", "R")},
        "u2": {"xi1": ("F", "S"), "xi2": ("R", "R")},
        "u3": {"xi1": ("F", "S"), "xi2": ("R", "R")},
        "v1": {"xi1": ("F", "S"), "xi2": ("R", "R")},
        "v2": {"xi1": ("F", "S"), "xi2": ("R", "R")},
        "v3": {"xi1": ("F", "S"), "xi2": ("R", "R")},
    }

    displacement_field = EnrichedCosineExpansion(
        expansion_size,
        rectangular_domain,
        boundary_conditions,
    )

    eas_field = EasExpansion(
        {"eas": (n_modos, n_modos_c)},
        rectangular_domain,
        {"eas": {"xi1": ("F", "F"), "xi2": ("R", "R")}},
    )

    # 6. Carregamento (Peso Próprio)
    # Construção de um vetor simbólico apontando para baixo (-Z).
    # Como não há suporte nativo imediato, injetamos como vetor de força na geometria.
    load = SelfWeight(gamma)

    # 7. Montagem do modelo Shell
    shell = Shell(
        mid_surface_geometry,
        thickness,
        rectangular_domain,
        material,
        displacement_field,
        load=load  # Passamos a matriz simbólica para ser operada pelo ShellPy
    )

    # Retorna o objeto shell e os dados de integração para uso na matriz de rigidez
    return shell, eas_field, (integral_x, integral_y, integral_z)

