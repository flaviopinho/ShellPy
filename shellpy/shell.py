from typing import Callable, Any

from .displacement_expansion import DisplacementExpansion
from .mid_surface_domain import MidSurfaceDomain
from .midsurface_geometry import MidSurfaceGeometry


class Shell:
    """Inputs shared by shell formulations and numerical assemblers.

    The object does not select a shell theory. Callers pass it to a routine in
    the Koiter, Sanders-Koiter, or FSDT packages.
    """

    def __init__(self,
                 mid_surface_geometry: MidSurfaceGeometry,
                 thickness: Callable[[Any, Any], Any],
                 mid_surface_domain: MidSurfaceDomain,
                 material,
                 displacement_field: DisplacementExpansion,
                 load):
        self.mid_surface_geometry = mid_surface_geometry
        self.thickness = thickness
        self.mid_surface_domain = mid_surface_domain
        self.material = material
        self.displacement_expansion = displacement_field
        self.load = load
