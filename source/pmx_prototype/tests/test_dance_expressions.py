"""Check VMD weight interpolation and PMX-indexed split meshes without Kit."""

from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
from pxr import Usd, UsdGeom, UsdSkel

from source.pmx_prototype.runtime.dance_expressions import DanceExpressions


class DanceExpressionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.vmd = Path(directory.name) / 'motion.vmd'
        keys = [('A', 2, .75), ('A', 0, 0), ('A', 4, -.25), ('unbound', 2, 1), ('idle', 0, 0)]
        records = b''.join(struct.pack('<15sIf', name.encode('cp932'), frame, weight)
                           for name, frame, weight in keys)
        self.vmd.write_bytes(b'Vocaloid Motion Data 0002'.ljust(30, b'\0') + bytes(20)
                             + struct.pack('<II', 0, len(keys)) + records)
        positions = [(-1, 0, 0), (1, 0, 0), (0, 1, 0), (0, 1, 1)]
        self.model = dict(vertices=[(point,) for point in positions],
                          vertex_morphs={3: ('Ａ', [(0, (0, 2, 4)), (3, (2, 0, 0))])})
        self.stage = Usd.Stage.CreateInMemory()
        UsdSkel.Root.Define(self.stage, '/Character')
        UsdSkel.Animation.Define(self.stage, '/Character/Animation')
        self.points = np.asarray(positions)[:, [0, 2, 1]] * .5
        self.add_mesh('Body', [0, 1, 2, 1, 2, 3])
        self.add_mesh('Part_00', [0, 1, 2])
        self.add_mesh('Part_01', [1, 2, 3])

    def add_mesh(self, name, vertices):
        mesh = UsdGeom.Mesh.Define(self.stage, f'/Character/{name}')
        mesh.CreatePointsAttr(self.points.tolist())
        mesh.CreateFaceVertexIndicesAttr(vertices)
        mesh.CreateFaceVertexCountsAttr([3] * (len(vertices) // 3))
        UsdSkel.BindingAPI.Apply(mesh.GetPrim()).CreateJointIndicesPrimvar(False, 1).Set([0] * len(self.points))

    def test_fractional_frame_and_report(self):
        expressions = DanceExpressions(self.model, self.vmd)
        self.assertEqual(expressions.tokens, {'A': 'Morph_3'})
        self.assertEqual(expressions.unmatched, ['unbound'])
        for frame, expected in [(0, 0), (.5, .1875), (2, .75), (3.5, 0), (4.5, -.25)]:
            self.assertEqual(list(expressions.weights_at(frame)), [expected])

    def test_bind_split_meshes_and_transform_displacements(self):
        expressions = DanceExpressions(self.model, self.vmd)
        weights = expressions.bind(self.stage, '/Character')
        weights.Set(expressions.weights_at(2))
        expected = {'Body': ([0, 3], [[0, 2, 1], [1, 0, 0]]),
                    'Part_00': ([0], [[0, 2, 1]]), 'Part_01': ([3], [[1, 0, 0]])}
        for name, (indices, offsets) in expected.items():
            binding = UsdSkel.BindingAPI(self.stage.GetPrimAtPath(f'/Character/{name}'))
            self.assertEqual(list(binding.GetBlendShapesAttr().Get()), ['Morph_3'])
            targets = binding.GetBlendShapeTargetsRel().GetTargets()
            self.assertEqual(len(targets), 1)
            shape = UsdSkel.BlendShape.Get(self.stage, targets[0])
            self.assertEqual(list(shape.GetPointIndicesAttr().Get()), indices)
            np.testing.assert_array_equal(np.asarray(shape.GetOffsetsAttr().Get()), offsets)
        self.assertEqual(list(weights.Get()), [.75])

    def test_reject_mismatched_vertex_order(self):
        mesh = UsdGeom.Mesh.Get(self.stage, '/Character/Part_01')
        mesh.GetPointsAttr().Set(self.points[[0, 1, 3, 2]].tolist())
        with self.assertRaisesRegex(ValueError, 'PMX morph vertices do not match'):
            DanceExpressions(self.model, self.vmd).bind(self.stage, '/Character')


if __name__ == '__main__':
    unittest.main()
