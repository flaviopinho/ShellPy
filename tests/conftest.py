"""Shared pytest configuration."""

import matplotlib


# Tests must not depend on a desktop display or an installed GUI toolkit.
matplotlib.use("Agg")
