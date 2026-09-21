import numpy as np
from numpy import polynomial as P

from ..mid_surface_domain import RectangularMidSurfaceDomain
from ._tensor_product import TensorProductExpansion

from .simple_expansions import fourier_expansion_for_periodic_solutions


class GenericPolynomialSeries(TensorProductExpansion):
    """
    Defines a displacement expansion using polynomials for standard boundaries (S, F, C)
    and Fourier series for periodic boundaries (R).
    """

    def __init__(self, function, expansion_size, rectangular_domain: RectangularMidSurfaceDomain, boundary_conditions,
                 mapping=None):
        """
        Create a displacement expansion
        :param function: np.polynomial.Legendre or np.polynomial.Chebyshev
        :param expansion_size: Dict of tuple.
                               example: expansion_size = {"u1": (5, 5), "u2": (5, 5), "u3": (5, 5)}
        :param rectangular_domain: RectangularMidSurfaceDomain object representing the domain.
        :param boundary_conditions: Dict of dicts of tuples
                                    example:
                                    boundary_conditions = {"u1": {"xi1": ("S", "S"), "xi2": ("R", "R")},
                                                           "u2": {"xi1": ("S", "S"), "xi2": ("R", "R")}, ...}
        :param mapping: Optional. List of tuples specifying which modes are included.
        """
        self.function = function
        super().__init__(expansion_size, rectangular_domain, boundary_conditions, mapping)

    def _determine_equations(self):
        """
        Determines the 1D equations for each field and direction, then combines them
        into a 2D lambda function for shape function evaluations.
        """
        # This dictionary stores the 1D functions for each direction
        functions_1d = {}

        for field, bc_dict in self._boundary_conditions.items():
            # Retrieve the maximum number of modes for this displacement field
            max_modes = [t for t in self._mapping if t[0] == field]
            max_mode_xi1 = max(t[1] for t in max_modes) if max_modes else 0
            max_mode_xi2 = max(t[2] for t in max_modes) if max_modes else 0

            for direction, bc_tuple in bc_dict.items():
                max_mode = max_mode_xi1 if direction == "xi1" else max_mode_xi2
                edges = self._edges[direction]

                # If the boundary condition is R-R (periodic), use the Fourier expansion
                if bc_tuple == ("R", "R"):
                    # The Fourier function returns a dict: {(mode, derivative): lambda x: ...}
                    functions_1d[(field, direction)] = fourier_expansion_for_periodic_solutions(
                        edges, 3, max_mode + 1
                    )
                else:
                    # For non-periodic boundaries, use the Chebyshev/Legendre polynomial logic
                    functions_1d[(field, direction)] = self._generate_polynomial_set(
                        edges, bc_tuple, max_mode
                    )

        # Create a 2D lambda function that combines both directions
        equations = lambda xi1, xi2, field, i, j, deriv1, deriv2: (
                functions_1d[(field, "xi1")][(i - 1, deriv1)](xi1) *
                functions_1d[(field, "xi2")][(j - 1, deriv2)](xi2)
        )

        return equations

    def _generate_polynomial_set(self, edges, boundary_conditions, maximum_mode, maximum_derivative=3):
        """
        Generates 1D functions using Legendre/Chebyshev polynomials for a specific direction.
        :param edges: Tuple representing the start and end of the domain.
        :param boundary_conditions: Tuple representing left and right boundary conditions (e.g., ("S", "F")).
        :param maximum_mode: Integer for the maximum expansion mode.
        :param maximum_derivative: Integer for the required highest derivative.
        :return: A dictionary in the format {(mode, derivative): lambda x: value}
        """
        left_bc, right_bc = boundary_conditions

        # 1. Determine the boundary condition polynomial B(x)
        def get_bc_poly(edge_val, bc_type):
            if bc_type in ("F", "O"):
                return P.Polynomial([1])
            elif bc_type == "S":
                return P.Polynomial([edge_val, -1])
            elif bc_type == "C":
                return P.Polynomial([edge_val, -1]) ** 2
            else:
                raise ValueError(f"Invalid boundary condition type: {bc_type}")

        poly_bc = get_bc_poly(edges[0], left_bc) * get_bc_poly(edges[1], right_bc)

        functions_set = {}

        # 2. Generate the basis functions P_i(x) multiplied by B(x)
        for i in range(1, maximum_mode + 1):
            coeff = [0] * i
            coeff[i - 1] = 1

            # Generate the basis (Legendre or Chebyshev) and convert it to a standard polynomial
            base_poly = self.function(coeff, domain=list(edges)).convert(kind=P.Polynomial)

            # U_i(x) = B(x) * P_i(x)
            u_poly = poly_bc * base_poly

            # Store the derivatives as lambda functions for fast evaluation
            for deriv in range(maximum_derivative):
                u_deriv = u_poly.deriv(deriv)

                # CAUTION: Local scope must be forced in the Python lambda (using default arguments)
                functions_set[(i - 1, deriv)] = lambda x, p=u_deriv: p(x)

        return functions_set

def LegendreSeries(expansion_size, rectangular_domain, boundary_conditions, mapping=None):
    """Build a tensor-product Legendre expansion."""
    return GenericPolynomialSeries(
        P.Legendre, expansion_size, rectangular_domain, boundary_conditions, mapping
    )


def ChebyshevSeries(expansion_size, rectangular_domain, boundary_conditions, mapping=None):
    """Build a tensor-product Chebyshev expansion."""
    return GenericPolynomialSeries(
        P.Chebyshev, expansion_size, rectangular_domain, boundary_conditions, mapping
    )
