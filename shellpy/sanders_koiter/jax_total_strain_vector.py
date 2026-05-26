import jax.numpy as jnp
from ..midsurface_geometry import MidSurfaceGeometry


def total_strain_vector_jax(mid_surface_geometry: MidSurfaceGeometry, u_phys, du_phys, ddu_phys, xi1, xi2):
    """
    Computes the total strain components (membrane and curvature change) for a shell
    based on the Sanders-Koiter theory, including NON-LINEAR curvature terms,
    using JAX for automatic differentiation.

    Parameters:
    -----------
    mid_surface_geometry : MidSurfaceGeometry
        Geometric object containing metric tensors, Christoffel symbols, and curvatures.
    u_phys : jnp.ndarray
        Interpolated physical displacement field [u1, u2, u3].
    du_phys : jnp.ndarray
        First derivatives of the displacement field with respect to xi1, xi2.
    ddu_phys : jnp.ndarray
        Second derivatives of the displacement field with respect to xi1, xi2.
    xi1, xi2 : jnp.ndarray
        Curvilinear coordinates at the integration points.

    Returns:
    --------
    gamma_voigt : jnp.ndarray
        Total Membrane strain vector in Voigt notation [e11, e22, g12].
    rho_voigt : jnp.ndarray
        Total Curvature change vector in Voigt notation [k11, k22, k12].
    """

    def to_voigt_2d_jax(eps):
        """
        Converts a 2x2 tensor to a Voigt notation vector [11, 22, 12].
        Uses engineering shear strain (gamma_12 = eps_12 + eps_21).
        """
        return jnp.stack([
            eps[0, 0],  # e11
            eps[1, 1],  # e22
            (eps[0, 1] + eps[1, 0])  # gamma_12 (Engineering shear strain)
        ], axis=0)

    # --- 1. Geometry Acquisition ---
    G_contra = mid_surface_geometry.metric_tensor_contravariant_components_extended(xi1, xi2)
    K = mid_surface_geometry.curvature_tensor_mixed_components(xi1, xi2)
    C = mid_surface_geometry.christoffel_symbols(xi1, xi2)
    dC = mid_surface_geometry.christoffel_symbols_first_derivative(xi1, xi2)

    # --- 2. Covariant Derivatives ---
    dcu = du_phys - jnp.einsum('jia..., j...->ia...', C, u_phys)
    ddcu = ddu_phys - \
           jnp.einsum('jia..., jb...->iab...', C, du_phys) - \
           jnp.einsum('jiab..., j...->iab...', dC, u_phys) - \
           jnp.einsum('jib..., ja...->iab...', C, dcu)

    # --- 3. Linear Membrane Strain (gamma_lin) ---
    dcu_inplane = dcu[0:2, 0:2]
    gamma_lin = 0.5 * (dcu_inplane + jnp.swapaxes(dcu_inplane, 0, 1))

    # --- 4. Non-linear Membrane Strain (gamma_nl) ---
    # dcu_contra: i_contra, alpha, x, y
    dcu_contra = jnp.einsum('mi..., i... -> m...', G_contra, dcu)
    gamma_nl = 0.5 * jnp.einsum('pa..., pb... -> ab...', dcu_contra, dcu)

    # --- 5. Linear Curvature Change (rho_lin) ---
    dcu3 = dcu[2, :]
    ddcu3 = ddcu[2, :, :]

    rho_base = jnp.einsum('gab..., g... -> ab...', C[0:2, 0:2, 0:2], dcu3) - ddcu3
    f1_lin = jnp.einsum('sa..., bs... -> ab...', K, gamma_lin)
    f2_lin = jnp.einsum('sb..., as... -> ab...', K, gamma_lin)

    rho_lin = rho_base - 0.5 * (f1_lin + f2_lin)

    # --- 7. Final Total Strains ---
    # Returns the combined linear and non-linear strains converted to Voigt notation
    return to_voigt_2d_jax(gamma_lin + gamma_nl), to_voigt_2d_jax(rho_lin)