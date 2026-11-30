"""Drive UsdSkel vertex blend shapes from the source VMD dance clock."""

import numpy as np
from pxr import UsdGeom, UsdSkel, Vt

from source.pmx_prototype.load_vmd import name_key, read_morph_tracks


class DanceExpressions:
    def __init__(self, model, vmd):
        tracks = read_morph_tracks(vmd)
        active = {name for name, keys in tracks.items() if any(keys.values())}
        self._morphs = {}
        self.tokens = {}
        self.bound_meshes = {}
        for index, (name, offsets) in model['vertex_morphs'].items():
            key = name_key(name)
            if key not in active or not offsets:
                continue
            if key in self.tokens:
                raise ValueError(f'Ambiguous PMX morph name: {name!r}')
            token = f'Morph_{index}'
            self.tokens[key] = token
            self._morphs[token] = (name, offsets)
        self.unmatched = sorted(active - self.tokens.keys())
        self._points = np.array([vertex[0] for vertex in model['vertices']], dtype=float)[:, [0, 2, 1]]
        keyframes = {frame for name in self.tokens for frame in tracks[name]}
        self._frames = np.array(sorted({0} | keyframes))
        self._samples = np.empty((len(self._frames), len(self.tokens)), dtype=np.float32)
        for column, name in enumerate(self.tokens):
            frames, weights = zip(*sorted(tracks[name].items()))
            self._samples[:, column] = np.interp(self._frames, frames, weights)

    def weights_at(self, frame):
        hi = int(np.searchsorted(self._frames, frame))
        if hi == 0:
            values = self._samples[0]
        elif hi == len(self._frames):
            values = self._samples[-1]
        elif self._frames[hi] == frame:
            values = self._samples[hi]
        else:
            lo = hi - 1
            alpha = (frame - self._frames[lo]) / (self._frames[hi] - self._frames[lo])
            values = (1 - alpha) * self._samples[lo] + alpha * self._samples[hi]
        return Vt.FloatArray.FromNumpy(values)

    def bind(self, stage, character_root):
        """Author targets on the model's original PMX-indexed meshes."""
        if not self._morphs:
            return None
        root = stage.GetPrimAtPath(character_root)
        body = UsdGeom.Mesh.Get(stage, root.GetPath().AppendChild('Body'))
        if not body:
            raise ValueError('The character USD is missing its PMX-indexed Body mesh')
        body_points = np.asarray(body.GetPointsAttr().Get())
        if body_points.shape != self._points.shape:
            raise ValueError('USD Body and PMX must use the same vertex indices')
        pmx_height = np.ptp(self._points[:, 2])
        scale = np.ptp(body_points[:, 2]) / pmx_height if pmx_height > 0 else 0
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Cannot infer the PMX to USD vertex scale')
        expected = self._points.copy()
        expected[:, 2] -= expected[:, 2].min()
        expected *= scale

        morphs = {}
        for token, (name, offsets) in self._morphs.items():
            vertices, values = zip(*offsets)
            indices, inverse = np.unique(vertices, return_inverse=True)
            displacements = np.zeros((len(indices), 3), dtype=np.float32)
            np.add.at(displacements, inverse, np.asarray(values)[:, [0, 2, 1]] * scale)
            morphs[token] = (name, indices, displacements)

        animation = UsdSkel.Animation.Get(stage, root.GetPath().AppendChild('Animation'))
        if animation.GetBlendShapesAttr().HasAuthoredValueOpinion():
            raise ValueError('The source animation already defines blend shapes')
        bound_meshes = {}
        for prim in root.GetChildren():
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            binding = UsdSkel.BindingAPI(prim)
            if not binding.GetJointIndicesPrimvar():
                continue
            used = np.unique(mesh.GetFaceVertexIndicesAttr().Get())
            points = np.asarray(mesh.GetPointsAttr().Get())
            tokens, targets = [], []
            for token, (name, indices, displacements) in morphs.items():
                mask = np.isin(indices, used)
                if not mask.any():
                    continue
                selected = indices[mask]
                if len(points) != len(expected) or not np.allclose(points[selected], expected[selected], rtol=0, atol=1e-5):
                    raise ValueError(f'PMX morph vertices do not match {mesh.GetPath()}')
                path = root.GetPath().AppendPath(f'Expressions/{prim.GetName()}/{token}')
                shape = UsdSkel.BlendShape.Define(stage, path)
                shape.GetPrim().SetDisplayName(name)
                shape.CreatePointIndicesAttr(Vt.IntArray.FromNumpy(selected.astype(np.int32)))
                shape.CreateOffsetsAttr(Vt.Vec3fArray.FromNumpy(displacements[mask]))
                tokens.append(token)
                targets.append(path)
            if tokens:
                binding.CreateBlendShapesAttr(tokens)
                binding.CreateBlendShapeTargetsRel().SetTargets(targets)
                bound_meshes[str(prim.GetName())] = len(tokens)
        if not bound_meshes:
            raise ValueError('No skinned USD meshes use the matched PMX morph vertices')
        self.bound_meshes = bound_meshes
        animation.CreateBlendShapesAttr(list(self.tokens.values()))
        return animation.CreateBlendShapeWeightsAttr()

    def report(self):
        return dict(matched=self.tokens, unmatched_active=self.unmatched,
                    mesh_targets=self.bound_meshes)
