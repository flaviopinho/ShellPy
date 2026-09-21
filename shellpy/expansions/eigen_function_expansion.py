import numpy as np
from ._tensor_product import TensorProductExpansion
from shellpy import RectangularMidSurfaceDomain
from .determine_eigen_functions import determine_eigenfunctions
from .simple_expansions import constant_value_expansion, fourier_expansion_for_periodic_solutions


class EigenFunctionExpansion(TensorProductExpansion):
    """
    Define a displacement expansion using trigonometric functions obtained from an eigen problem
    """


    def _determine_equations(self):
        l1 = self._edges["xi1"][1] - self._edges["xi1"][0]
        l2 = self._edges["xi2"][1] - self._edges["xi2"][0]

        b1 = self._edges["xi1"][0]
        b2 = self._edges["xi2"][0]

        eigen_functions = {}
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

                if BC == ("O", "O"):
                    if maximum_mode != 1:
                        raise ValueError("expansion_size must be 1 when BC is ('O', 'O')")
                    eigen_functions[(field_, direction)] = constant_value_expansion(3)

                elif BC == ("R", "R"):
                    eigen_functions[(field_, direction)] = fourier_expansion_for_periodic_solutions(
                        (0, 1), 3, maximum_mode + 1)
                else:
                    eigen_functions[(field_, direction)] = determine_eigenfunctions(BC, 3, maximum_mode + 3)

        equations = lambda xi1, xi2, field, i, j, derivative1, derivative2: (
                eigen_functions[field, "xi1"][(i - 1, derivative1)]((xi1 - b1) / l1)
                * eigen_functions[field, "xi2"][(j - 1, derivative2)]((xi2 - b2) / l2)
                * (1 / l1 ** derivative1) * (1 / l2 ** derivative2))
        return equations

