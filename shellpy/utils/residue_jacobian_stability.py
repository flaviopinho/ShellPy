import numpy as np


def shell_residue(F_int, F_ext, x, *args):
    u = x[:-1]
    p = x[-1]

    index_labels = "abcdefghijklmnopqrstuvwxyz"

    F_int_tot = sum(
        np.einsum(
            f"i{index_labels[:len(t.shape) - 1]},{','.join(index_labels[:len(t.shape) - 1])}->i",
            t, *[u] * (len(t.shape) - 1), optimize=True
        )
        for t in F_int
    )

    return F_int_tot + F_ext * p


def shell_jacobian(J_int, F_ext, x, *args):
    u = x[:-1]

    index_labels = "abcdefghijklmnopqrstuvwxyz"

    J_int_tot = J_int[0] + sum(
        np.einsum(
            f"ij{index_labels[:len(t.shape) - 2]},{','.join(index_labels[:len(t.shape) - 2])}->ij",
            t, *[u] * (len(t.shape) - 2), optimize=True
        )
        for t in J_int[1:]
    )

    return np.hstack((J_int_tot, F_ext[:, np.newaxis]))


def shell_stability(u, J, model, *args):
    """Classify stability with the eigenvalues of a general tangent matrix."""
    Jx = -J[:model['n'], :model['n']]
    eigen_values = np.linalg.eigvals(Jx)
    return _classify_eigenvalues(eigen_values)


def shell_stability_symmetric(u, J, model, *args):
    """Classify a conservative shell using the faster symmetric eigensolver.

    The structural block must be symmetric within ``model['symmetry_tolerance']``
    (default ``1e-8`` relative Frobenius norm). A clear exception prevents this
    optimization from silently being used with a nonconservative tangent.
    """
    Jx = -J[:model['n'], :model['n']]
    scale = max(np.linalg.norm(Jx), np.finfo(float).eps)
    relative_asymmetry = np.linalg.norm(Jx - Jx.T) / scale
    tolerance = model.get('symmetry_tolerance', 1e-8)
    if relative_asymmetry > tolerance:
        raise ValueError(
            "shell_stability_symmetric requires a symmetric structural tangent; "
            f"relative asymmetry is {relative_asymmetry:.3e}"
        )
    eigen_values = np.linalg.eigvalsh((Jx + Jx.T) * 0.5)
    return _classify_eigenvalues(eigen_values)


def _classify_eigenvalues(eigen_values):
    """Return the stability indicator and critical-point classification."""

    real_part = np.real(eigen_values)
    imaginary_part = np.imag(eigen_values)
    stability = np.max(real_part)
    tol_real = 1e-8
    tol_imag = 1e-8
    positive = real_part > tol_real
    positive_count = np.sum(positive)
    has_imaginary_part = np.any(np.abs(imaginary_part[positive]) > tol_imag)

    if positive_count == 2 and has_imaginary_part:
        point_type = 'H'
    elif positive_count == 1:
        point_type = 'SN'
    elif positive_count == 0:
        point_type = 'PR'
    else:
        point_type = 'BC'

    return stability, point_type
