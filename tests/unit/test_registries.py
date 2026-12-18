import unittest

from mmctr.core.registry import ComponentRegistry, ComponentSpec, RegistryError
from mmctr.models.common.components.fusion_registry import FUSION_REGISTRY
from mmctr.models.common.components.pooling_registry import POOLING_REGISTRY
from mmctr.models.common.registry import MODEL_REGISTRY


class RegistryTests(unittest.TestCase):
    def test_aliases_resolve_to_canonical_names(self):
        self.assertEqual("dnn_mm_seq", MODEL_REGISTRY.canonical_name("dnn_seq"))
        self.assertEqual("psrq", MODEL_REGISTRY.canonical_name("mcca"))
        self.assertEqual("psrq", MODEL_REGISTRY.spec("mcca").name)
        self.assertEqual("mean", POOLING_REGISTRY.canonical_name("average"))
        self.assertEqual("concatenate", FUSION_REGISTRY.canonical_name("cat"))
        self.assertEqual("sum", FUSION_REGISTRY.canonical_name("add"))
        self.assertEqual("mean", FUSION_REGISTRY.canonical_name("average"))

    def test_duplicate_alias_is_rejected(self):
        registry = ComponentRegistry("fixture")
        registry.register(ComponentSpec("first", "builtins", "str", aliases=("old",)))
        with self.assertRaisesRegex(RegistryError, "duplicate"):
            registry.register(ComponentSpec("second", "builtins", "int", aliases=("old",)))


if __name__ == "__main__":
    unittest.main()
