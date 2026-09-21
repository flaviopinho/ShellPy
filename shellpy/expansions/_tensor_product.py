"""Shared DOF mapping and evaluation for separable two-coordinate Ritz bases.

Subclasses provide ``_determine_equations`` with physical-coordinate derivatives.
Component indices follow ``displacement_field_index``; modes are one-based,
whereas the public DOF index is zero-based. Array axes precede the spatial grid.
"""
import numpy as np

from ..displacement_expansion import DisplacementExpansion, displacement_field_index
from ..mid_surface_domain import RectangularMidSurfaceDomain


class TensorProductExpansion(DisplacementExpansion):
    """Common evaluator for eigenfunction and enriched-cosine expansions."""

    def __init__(self, expansion_size, rectangular_domain: RectangularMidSurfaceDomain, boundary_conditions,
                 mapping=None):
        """
        Create a displacement expansion
        :param expansion_size: Dict of tuple.
                               example: expansion_size = {"u1": (5, 5),
                                                          "u2": (5, 5),
                                                          "u3": (5, 5)}
        :param rectangular_domain: Dict of tuples.
                        example:
                        edges = {"xi1": (0, a),
                                 "xi2": (0, b)}
        :param boundary_conditions: Dict of dicts of tuples
                                    example:
                                    boundary_conditions = {"u1": {"xi1": ("S", "S"),
                                                                  "xi2": ("S", "S")},
                                                           "u2": {"xi1": ("S", "S"),
                                                                  "xi2": ("S", "S")},
                                                           "u3": {"xi1": ("S", "S"),
                                                                  "xi2": ("S", "S")}

        :param mapping: List of tuples. Example: [('u1', 1, 1), ('u2, 1, 2), ...]
                        Specify which modes are included in the expansion.
                        Must be compatible with expansion size
        """

        self._validate_definition(expansion_size, boundary_conditions, mapping)
        self._expansion_size = expansion_size
        if mapping is None:
            self._mapping = self._set_mapping()
        else:
            self._mapping = mapping
        self._edges = rectangular_domain.edges
        self._boundary_conditions = boundary_conditions
        self._equations = self._determine_equations()

        self._number_of_fields = len(expansion_size)

        self.cache = {}

    @staticmethod
    def _validate_definition(expansion_size, boundary_conditions, mapping):
        """Reject malformed bases before numerical assembly starts."""
        unknown = set(expansion_size) - set(displacement_field_index)
        if unknown:
            raise ValueError(f"Unknown field names: {sorted(unknown)}")
        if len(expansion_size) not in (3, 5, 6):
            raise ValueError("An expansion must define 3, 5, or 6 displacement fields")
        for field, size in expansion_size.items():
            if len(size) != 2 or any(type(order) is not int or order < 0 for order in size):
                raise ValueError(f"Expansion size for {field} must contain two non-negative integers")
            if field not in boundary_conditions or set(boundary_conditions[field]) != {"xi1", "xi2"}:
                raise ValueError(f"Boundary conditions for {field} must define xi1 and xi2")
        if mapping is None:
            return
        for field, mode1, mode2 in mapping:
            if field not in expansion_size:
                raise ValueError(f"Unknown field in mapping: {field}")
            # ``expansion_size`` gives the number of selected modes in each
            # direction.  A custom mapping stores the actual one-based mode
            # numbers, which may be sparse (for example 1, 3, 5) and therefore
            # greater than those counts.
            if (type(mode1) is not int or mode1 < 1
                    or type(mode2) is not int or mode2 < 1):
                raise ValueError(
                    f"Mapping mode {(field, mode1, mode2)} must use positive integer indices"
                )


    def _set_mapping(self):
        mapping = []
        self._dof = 0
        for key, value in self._expansion_size.items():
            displacement_field = key
            m = value[0]
            n = value[1]
            for i in range(1, m + 1):
                for j in range(1, n + 1):
                    _i = i
                    _j = j
                    mapping.append((displacement_field, _i, _j))
                    self._dof += 1

        return mapping


    def mapping(self, n):
        """
        :param n: n-th degree of freedom
        :return: A list containing the correspondent field and mode1 and mode2 of the n-th dof
        """
        return self._mapping[n]


    def number_of_degrees_of_freedom(self):
        return len(self._mapping)


    def shape_function(self, n, xi1, xi2, derivative1=0, derivative2=0):
        """
        Determine the shape function and its derivatives for the coordinates xi1 and xi2
        :param n: index of the n-th shape function
        :param xi1: curvilinear coordinate 1
        :param xi2: curvilinear coordinate 2
        :param derivative1: Optional. Positive integer that represents the derivative of xi1
        :param derivative2: Optional. Positive integer that represents the derivative of xi2
        :return: A vector that contains the value of the shape function for the coordinates xi1 and xi2
        """

        u = np.zeros((self._number_of_fields,) + np.shape(xi1), dtype=np.float64)
        vec = self._mapping[n]
        field = self._mapping[n][0]
        k = displacement_field_index[field]
        i = vec[1]
        j = vec[2]
        c = self._equations(xi1, xi2, field, i, j, derivative1, derivative2)
        u[k] = c
        return u


    def shape_function_first_derivatives(self, n, xi1, xi2):
        """
        Determine the first derivative of the shape function with respect to xi1 and xi2
        :param n: index of the n-th shape function
        :param xi1: curvilinear coordinate 1
        :param xi2: curvilinear coordinate 2
        :return: Returns a matrix (numpy ndarray) that contains the derivative of the shape_functions
        """
        du = np.zeros((self._number_of_fields, 2) + np.shape(xi1), dtype=np.float64)
        field = self._mapping[n][0]
        k = displacement_field_index[field]
        i = self._mapping[n][1]
        j = self._mapping[n][2]

        for derivative_index, derivatives in enumerate(((1, 0), (0, 1))):
            du[k, derivative_index] = self._equations(xi1, xi2, field, i, j, *derivatives)

        return du


    def shape_function_second_derivatives(self, n, xi1, xi2):
        """
        Determine the second derivative of the shape function with respect to xi1 and xi2
        :param n: index of the n-th shape function
        :param xi1: curvilinear coordinate 1
        :param xi2: curvilinear coordinate 2
        :return: Returns a tensor (numpy ndarray) that contains the derivative of the shape_functions
        """
        ddu = np.zeros((self._number_of_fields, 2, 2) + np.shape(xi1), dtype=np.float64)
        field = self._mapping[n][0]
        k = displacement_field_index[field]
        i = self._mapping[n][1]
        j = self._mapping[n][2]

        for jj, derivatives_j in enumerate(((1, 0), (0, 1))):
            for kk, derivatives_k in enumerate(((1, 0), (0, 1))):
                derivatives = (derivatives_j[0] + derivatives_k[0], derivatives_j[1] + derivatives_k[1])
                ddu[k, jj, kk] = self._equations(xi1, xi2, field, i, j, *derivatives)

        return ddu


    def __call__(self, *args, **kwargs):
        U = args[0]
        xi1 = args[1]
        xi2 = args[2]

        result = np.zeros((self.number_of_fields(),) + np.shape(xi1))

        for i in range(self.number_of_degrees_of_freedom()):
            result = result + self.shape_function(i, xi1, xi2, 0, 0) * U[i]

        return result


    def number_of_fields(self):
        return self._number_of_fields

