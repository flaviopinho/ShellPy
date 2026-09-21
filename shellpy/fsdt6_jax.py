"""JAX internal force and tangent matrix for the six-parameter FSDT model."""

import jax
import jax.numpy as jnp
import numpy as np

from .fsdt6.constitutive_matrix_in_shell_frame import constitutive_matrix_in_shell_frame
from .fsdt6.constitutive_matriz_in_material_frame import constitutive_matrix_in_material_frame
from .fsdt6.shear_correction_factor import shear_correction_factor
from .fsdt7_eas_jax.jax_strain_vector import fsdt7_total_strain_vector_jax
from .numeric_integration.default_integral_division import (
    n_integral_default_x,
    n_integral_default_y,
    n_integral_default_z,
)
from .numeric_integration.gauss_integral import gauss_weights_simple_integral
from .numeric_integration.integral_weights import double_integral_weights

jax.config.update("jax_enable_x64", True)


def _total_strain_energy(u, phi, dphi, c0, c1, c2, c3, c4, weights,
                         christoffel, curvature, metric_contravariant):
    fields = jnp.einsum("n,ni...->i...", u, phi)
    derivatives = jnp.einsum("n,nid...->id...", u, dphi)
    epsilon0, epsilon1, epsilon2 = fsdt7_total_strain_vector_jax(
        fields[:3], derivatives[:3], fields[3:6], derivatives[3:6],
        christoffel, curvature, metric_contravariant,
    )

    l0 = (jnp.einsum("ijxy,jxy->ixy", c0, epsilon0)
          + jnp.einsum("ijxy,jxy->ixy", c1, epsilon1)
          + jnp.einsum("ijxy,jxy->ixy", c2, epsilon2))
    l1 = (jnp.einsum("ijxy,jxy->ixy", c1, epsilon0)
          + jnp.einsum("ijxy,jxy->ixy", c2, epsilon1)
          + jnp.einsum("ijxy,jxy->ixy", c3, epsilon2))
    l2 = (jnp.einsum("ijxy,jxy->ixy", c2, epsilon0)
          + jnp.einsum("ijxy,jxy->ixy", c3, epsilon1)
          + jnp.einsum("ijxy,jxy->ixy", c4, epsilon2))
    return 0.5 * (
        jnp.einsum("ixy,ixy,xy->", l0, epsilon0, weights)
        + jnp.einsum("ixy,ixy,xy->", l1, epsilon1, weights)
        + jnp.einsum("ixy,ixy,xy->", l2, epsilon2, weights)
    )


_internal_force_uncompiled = jax.grad(_total_strain_energy, argnums=0)
_internal_force = jax.jit(_internal_force_uncompiled)


@jax.jit
def _force_and_tangent(u, *constants):
    force = _internal_force_uncompiled(u, *constants)
    tangent = jax.jacfwd(_internal_force_uncompiled, argnums=0)(u, *constants)
    return force, tangent


@jax.jit
def _tangent_product(u, direction, *constants):
    """Evaluate a tangent-vector product without materializing the tangent."""
    return jax.jvp(
        lambda coefficients: _internal_force_uncompiled(coefficients, *constants),
        (u,), (direction,),
    )[1]


def fsdt6_strain_energy_internal_force_tangent_matrix_jax(
        shell, n_x=n_integral_default_x, n_y=n_integral_default_y,
        n_z=n_integral_default_z, integral_method=gauss_weights_simple_integral,
        include_jvp=False):
    """Precompute a shell and return JIT-compiled derivative callbacks.

    Set ``include_jvp=True`` to receive a third callback ``tangent_product(u, v)``
    for matrix-free Newton-Krylov solvers. The default two-value return keeps
    the existing dense-tangent API unchanged.
    """
    xi1, xi2, weights_xy = double_integral_weights(
        shell.mid_surface_domain, n_x, n_y, integral_method
    )
    thickness = shell.thickness(xi1, xi2)
    xi3, weights_z = integral_method((-thickness / 2, thickness / 2), n_z)
    determinant = shell.mid_surface_geometry.determinant_shifter_tensor(xi1, xi2, xi3)
    integration_weights = shell.mid_surface_geometry.sqrtG(xi1, xi2) * weights_xy

    material_matrix = np.copy(constitutive_matrix_in_material_frame(
        shell.mid_surface_geometry, shell.material, (xi1, xi2, xi3)
    ))
    if material_matrix.ndim == 2:
        material_matrix = np.einsum("ij,xyz->ijxyz", material_matrix, xi3 ** 0)
    kappa_x, kappa_y, kappa_xy = shear_correction_factor(
        material_matrix, xi3, weights_z, determinant
    )
    material_matrix[4, 4] *= kappa_x[..., np.newaxis]
    material_matrix[3, 3] *= kappa_y[..., np.newaxis]
    material_matrix[3, 4] *= kappa_xy[..., np.newaxis]
    material_matrix[4, 3] *= kappa_xy[..., np.newaxis]

    shell_matrix = constitutive_matrix_in_shell_frame(
        shell.mid_surface_geometry, material_matrix, (xi1, xi2, xi3)
    )
    weighted_determinant = determinant * weights_z
    moments = [
        np.einsum("ijxyz,xyz->ijxy", shell_matrix,
                  xi3 ** order * weighted_determinant, optimize=True)
        for order in range(5)
    ]

    n_dof = shell.displacement_expansion.number_of_degrees_of_freedom()
    surface_shape = np.shape(xi1)
    phi = np.empty((n_dof, 6) + surface_shape)
    dphi = np.empty((n_dof, 6, 2) + surface_shape)
    for index in range(n_dof):
        phi[index] = shell.displacement_expansion.shape_function(index, xi1, xi2)
        dphi[index] = shell.displacement_expansion.shape_function_first_derivatives(
            index, xi1, xi2
        )

    constants = tuple(jnp.asarray(value) for value in (
        phi, dphi, *moments, integration_weights,
        shell.mid_surface_geometry.christoffel_symbols(xi1, xi2),
        shell.mid_surface_geometry.curvature_tensor_mixed_components(xi1, xi2),
        shell.mid_surface_geometry.metric_tensor_contravariant_components_extended(xi1, xi2),
    ))

    def get_internal_force(displacements):
        return _internal_force(jnp.asarray(displacements), *constants)

    def get_internal_force_and_tangent_matrix(displacements):
        return _force_and_tangent(jnp.asarray(displacements), *constants)

    if include_jvp:
        def get_tangent_product(displacements, direction):
            return _tangent_product(
                jnp.asarray(displacements), jnp.asarray(direction), *constants
            )

        return (get_internal_force, get_internal_force_and_tangent_matrix,
                get_tangent_product)

    return get_internal_force, get_internal_force_and_tangent_matrix


__all__ = ["fsdt6_strain_energy_internal_force_tangent_matrix_jax"]
