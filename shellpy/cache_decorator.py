import hashlib
from functools import wraps
import numpy as np

# Shared only by @cache_function. Method results remain local to each instance.
cache_global = {}


def generate_hash(value):
    """Hash supported values by content; reject objects without a cache contract."""
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Object arrays cannot be cached safely")
        metadata = repr((value.shape, value.dtype.descr)).encode()
        return hashlib.sha256(metadata + b"\0" + value.tobytes(order="C")).hexdigest()
    elif value is None or type(value) in (int, float, complex, str, bool, bytes):
        return hashlib.sha256(repr((type(value).__name__, value)).encode()).hexdigest()
    elif isinstance(value, np.generic):
        return generate_hash(np.asarray(value))
    elif isinstance(value, tuple):

        return hashlib.sha256(
            "".join(generate_hash(v) for v in value).encode()
        ).hexdigest()

    else:
        raise TypeError("Argument has no supported content-based cache key")


def make_cache_key(func, *args, **kwargs):
    """Build a key from function identity and immutable argument content."""
    args_hash = tuple(generate_hash(arg) for arg in args)
    kwargs_hash = tuple((k, generate_hash(v)) for k, v in sorted(kwargs.items()))
    return (func, args_hash, kwargs_hash)


def cache_method(func):
    """Decorator to store the cache of instance methods.

    - The cache is stored within the instance itself (`self.cache`).
    - If the result is already in the cache, it is returned directly.
    - Otherwise, the function is executed, and the result is stored.
    """

    @wraps(func)
    def wrapper(self, *args, **kwargs):
        try:
            cache_key = make_cache_key(func, *args, **kwargs)
        except TypeError:
            return func(self, *args, **kwargs)

        # Check if the result is already cached
        if cache_key in self.cache:
            return self.cache[cache_key]

        # Compute the result and store it in the instance's cache
        result = func(self, *args, **kwargs)
        self.cache[cache_key] = result
        #print("Caching method result: ", len(self.cache), func.__name__)
        return result

    return wrapper


def cache_function(func):
    """Decorator to store the cache of global functions.

    - Uses the global dictionary `cache_global` to store function results.
    - If the function has been called with the same arguments before, the cached result is returned.
    - Otherwise, the function is executed, and its result is stored.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            cache_key = make_cache_key(func, *args, **kwargs)
        except TypeError:
            return func(*args, **kwargs)

        # Check if the result is already in the global cache
        if cache_key in cache_global:
            return cache_global[cache_key]

        # Execute the function and store the result in the global cache
        result = func(*args, **kwargs)
        cache_global[cache_key] = result
        #print("Caching function result: ", len(cache_global), func.__name__)

        return result

    return wrapper


def clear_cache(shell=None):
    """Clear global results and caches owned by objects in ``shell``."""
    cache_global.clear()
    if shell is not None:
        for owner in (shell.mid_surface_geometry, shell.material):
            instance_cache = getattr(owner, "cache", None)
            if instance_cache is not None:
                instance_cache.clear()

