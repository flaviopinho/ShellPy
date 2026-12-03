import sympy as sym
import numpy as np

from ._tensor_product import TensorProductExpansion
from ..mid_surface_domain import RectangularMidSurfaceDomain
from .simple_expansions import constant_value_expansion, fourier_expansion_for_periodic_solutions


class EnrichedCosineExpansion(TensorProductExpansion):
    """
    Define a displacement expansion using enriched cosine functions
    """


    def _determine_equations(self):

        cosine_set_functions = {}
        # Fields with the same family, domain, boundary conditions, and mode
        # count share the same functions. Reusing them avoids repeated
        # symbolic differentiation and lambdification without changing the
        # approximation basis.
        reusable_sets = {}
        for field_, bc in self._boundary_conditions.items():

            maximum_modes = [t for t in self._mapping if t[0] == field_]
            if not maximum_modes:
                maximum_modes_xi1 = 0
                maximum_modes_xi2 = 0
            else:
                maximum_modes_xi1 = max(t[1] for t in maximum_modes)
                maximum_modes_xi2 = max(t[2] for t in maximum_modes)

            for direction, BC in bc.items():
                if direction == "xi1":
                    maximum_mode = maximum_modes_xi1
                else:
                    maximum_mode = maximum_modes_xi2

                family = "C1" if field_ == "u3" else "C0"
                cache_key = (direction, BC, maximum_mode, family)
                if cache_key in reusable_sets:
                    cosine_set_functions[(field_, direction)] = reusable_sets[cache_key]
                    continue

                if BC == ("O", "O"):
                    if maximum_mode != 1:
                        raise ValueError("expansion_size must be 1 when BC is ('O', 'O')")
                    cosine_set_functions[(field_, direction)] = constant_value_expansion(3)

                elif BC == ("R", "R"):
                    cosine_set_functions[(field_, direction)] = fourier_expansion_for_periodic_solutions(
                        self._edges[direction], 3, maximum_mode+1)
                else:
                    if field_ == 'u3':
                        cosine_set_functions[(field_, direction)] = EnrichedCosineExpansion._generate_set_C1(BC, self._edges[direction], 3, maximum_mode+5)
                    else:
                        cosine_set_functions[(field_, direction)] = EnrichedCosineExpansion._generate_set_C0(BC, self._edges[direction], 3, maximum_mode+5)

                reusable_sets[cache_key] = cosine_set_functions[(field_, direction)]

        equations = lambda xi1, xi2, field, i, j, derivative1, derivative2: (
                cosine_set_functions[field, "xi1"][(i - 1, derivative1)](xi1)
                * cosine_set_functions[field, "xi2"][(j - 1, derivative2)](xi2)
        )
        return equations


    @staticmethod
    def _generate_set_C0(boundary_conditions, boundary, maximum_derivative=3, maximum_mode = 10):
        xi_, j_, x_= sym.symbols('xi_ j_ x_')

        a = boundary[0]
        b = boundary[1]
        L = b - a

        xi_ = (2 * x_ - (a+b))/L

        Fc = []
        Fc.append(1/4*(3*xi_+1)*(xi_-1))
        Fc.append(1/4*(3*xi_-1)*(xi_+1))
        Fcj = sym.cos(sym.pi/2*(j_-3)*(xi_+1))-Fc[0]+((-1) ** j_)*Fc[1]

        functions_set = {}
        for derivative in range(maximum_derivative):
            count = 0
            for point in range(2):
                if boundary_conditions[point] == "F":
                    functions_set[(count, derivative)] = sym.lambdify(x_, Fc[point].diff(x_, derivative))
                    count += 1
                elif boundary_conditions[point] != "S":
                    raise ValueError("Boundary condition must be 'F' or 'S' for C0 cosine set")

            for point in range(3, maximum_mode):
                functions_set[(count, derivative)] = sym.lambdify(x_, Fcj.subs(j_, point).diff(x_, derivative))
                count += 1

        return functions_set

    @staticmethod
    def _generate_set_C1(boundary_conditions, boundary, maximum_derivative = 3, maximum_mode = 10):
        xi_, j_, x_= sym.symbols('xi_ j_ x_')

        a = boundary[0]
        b = boundary[1]
        L = b - a

        xi_ = (2 * x_ - (a+b))/L

        Fc = []
        Fc.append(sym.simplify(-1 / 16 * (3 * xi_ + 1) * (5 * xi_ + 7) * (xi_ - 1) ** 2))
        Fc.append(sym.simplify(L / 32 * (xi_ + 1) * (5 * xi_ + 1) * (xi_ - 1) ** 2))
        Fc.append(sym.simplify(-1 / 16 * (3 * xi_ - 1) * (5 * xi_ - 7) * (xi_ + 1) ** 2))
        Fc.append(sym.simplify(L / 32 * (xi_ - 1) * (5 * xi_ - 1) * (xi_ + 1) ** 2))
        Fcj = sym.simplify(sym.cos(sym.pi/2*(j_-5)*(xi_+1))-Fc[0]+((-1) ** j_)*Fc[2])

        functions_set = {}
        for derivative in range(maximum_derivative):
            count = 0
            for point in range(2):
                if boundary_conditions[point] == "F":
                    functions_set[(count, derivative)] = sym.lambdify(x_, Fc[2*point].diff(x_, derivative))
                    count += 1
                    functions_set[(count, derivative)] = sym.lambdify(x_, Fc[2*point+1].diff(x_, derivative))
                    count += 1
                elif boundary_conditions[point] == "S":
                    functions_set[(count, derivative)] = sym.lambdify(x_, Fc[2*point+1].diff(x_, derivative))
                    count += 1
                elif boundary_conditions[point] == "FC":
                    functions_set[(count, derivative)] = sym.lambdify(x_, Fc[2 * point].diff(x_, derivative))
                    count += 1
                elif boundary_conditions[point] != "C":
                    raise ValueError("Boundary condition must be 'F', 'S', 'FC' or 'C' for C1 cosine set")

            for point in range(5, maximum_mode):
                functions_set[(count, derivative)] = sym.lambdify(x_, Fcj.subs(j_, point).diff(x_, derivative))
                count += 1

        return functions_set


