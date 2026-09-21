"""Isolated cache tests, runnable without the shell solver dependencies.

Run with: python -m unittest discover -s tests -p test_cache_regression.py
"""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "shellpy_cache_under_test",
    Path(__file__).resolve().parents[1] / "shellpy" / "cache_decorator.py",
)
cache = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cache)


class CacheRegressionTests(unittest.TestCase):
    def setUp(self):
        cache.clear_cache()

    def tearDown(self):
        cache.clear_cache()

    def test_array_shape_and_dtype_are_part_of_key(self):
        @cache.cache_function
        def describe(value):
            return value.shape, value.dtype

        flat = np.arange(4, dtype=np.int64)
        for value in (flat, flat.reshape(2, 2), flat.view(np.float64)):
            self.assertEqual(describe(value), (value.shape, value.dtype))

    def test_scalar_types_are_distinct(self):
        @cache.cache_function
        def describe(value):
            return type(value)

        for value in (1, "1", True, 1.0, None):
            self.assertIs(describe(value), type(value))

    def test_different_functions_with_same_name_are_independent(self):
        def factory(offset):
            @cache.cache_function
            def evaluate(value):
                return value + offset
            return evaluate

        first, second = factory(1), factory(2)
        self.assertEqual(first(10), 11)
        self.assertEqual(second(10), 12)

    def test_mutable_objects_bypass_cache(self):
        class Material:
            def __init__(self, modulus):
                self.modulus = modulus

        @cache.cache_function
        def modulus(material):
            return material.modulus

        first, second = Material(10), Material(20)
        self.assertEqual(modulus(first), 10)
        self.assertEqual(modulus(second), 20)
        first.modulus = 30
        self.assertEqual(modulus(first), 30)

    def test_equal_arrays_reuse_result_and_mutation_recomputes(self):
        calls = []

        @cache.cache_function
        def total(value):
            calls.append(1)
            return value.sum()

        value = np.arange(6).reshape(2, 3)
        self.assertEqual(total(value), 15)
        self.assertEqual(total(np.asfortranarray(value)), 15)
        self.assertEqual(len(calls), 1)
        value[0, 0] = 10
        self.assertEqual(total(value), 25)
        self.assertEqual(len(calls), 2)

    def test_object_array_bypasses_cache(self):
        @cache.cache_function
        def first(value):
            return value[0][0]

        value = np.empty(1, dtype=object)
        value[0] = [1]
        self.assertEqual(first(value), 1)
        value[0][0] = 2
        self.assertEqual(first(value), 2)

    def test_method_cache_is_per_instance(self):
        class Example:
            def __init__(self, offset):
                self.cache = {}
                self.offset = offset

            @cache.cache_method
            def evaluate(self, value):
                return self.offset + value

        self.assertEqual(Example(1).evaluate(10), 11)
        self.assertEqual(Example(2).evaluate(10), 12)

    def test_clear_cache_accepts_objects_without_material_cache(self):
        class Owner:
            pass

        shell = Owner()
        shell.mid_surface_geometry = Owner()
        shell.mid_surface_geometry.cache = {"geometry": 1}
        shell.material = Owner()
        cache.clear_cache(shell)
        self.assertEqual(shell.mid_surface_geometry.cache, {})


if __name__ == "__main__":
    unittest.main()
