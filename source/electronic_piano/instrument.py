"""Map independent key travel to note events and optional virtual presses."""

import numpy as np

from .layout import KEYS, RETURN_ANGLE


class PhysicalKeyboard:
    def __init__(self, root_path, audio):
        self.root_path = root_path.rstrip("/")
        self.audio = audio
        self.body_notes = {f"{self.root_path}/Keys/{key.prim_name}": key.midi for key in KEYS}
        self._notes_by_joint = {key.prim_name: key.midi for key in KEYS}
        self._articulation = None
        self._held = {}
        self.active_notes = set()

    @property
    def connected(self):
        return self._articulation is not None

    def connect(self, stage_id):
        import omni.physics.tensors as tensors

        view = tensors.create_simulation_view("numpy", stage_id, backend="physx")
        # A fixed-base articulation's tensor path is the rigid base link.
        articulation = view.create_articulation_view(f"{self.root_path}/Body")
        if articulation.count != 1:
            raise RuntimeError(f"PhysX could not find the piano articulation at {self.root_path}")
        metadata = articulation.shared_metatype
        names = list(metadata.dof_names)
        if not metadata.fixed_base or set(names) != set(self._notes_by_joint):
            raise RuntimeError(f"Invalid piano articulation layout at {self.root_path}: {names}")
        self._notes = [self._notes_by_joint[name] for name in names]
        self._indices = {midi: i for i, midi in enumerate(self._notes)}
        self._limits = articulation.get_dof_limits()[0, :, 1].copy()
        self._press_until = np.zeros(len(names))
        self._driven = np.zeros(len(names), dtype=bool)
        self._articulation_indices = np.array([0], dtype=np.uint32)
        self._elapsed = 0.0
        self._simulation = view
        self._articulation = articulation

    def set_source(self, source, midi):
        """Set or release one input source; a note may be held by several sources."""
        if midi is None:
            self._held.pop(source, None)
        elif self.connected and midi != self._held.get(source):
            index = self._indices[midi]
            self._held[source] = midi
            # Keep a quick click long enough for the physical key to reach the trigger point.
            self._press_until[index] = self._elapsed + 0.055

    def step(self, dt):
        """Read positions after a physics step and set drive targets for the next step."""
        self._elapsed += dt
        travel = self._articulation.get_dof_positions()[0] / self._limits
        down = {self._notes[i] for i in np.flatnonzero(travel >= 0.38)}
        up = {self._notes[i] for i in np.flatnonzero(travel <= 0.18)}
        for midi in sorted(self.active_notes & up):
            self.audio.note_off(midi)
            self.active_notes.remove(midi)
        new_notes = sorted(down - self.active_notes)
        if new_notes:
            speed = self._articulation.get_dof_velocities()[0] / self._limits
            for midi in new_notes:
                velocity = float(np.clip(0.17 + 0.029 * speed[self._indices[midi]], 0.17, 1.0))
                self.audio.note_on(midi, velocity)
                self.active_notes.add(midi)

        held = self._press_until > self._elapsed
        for midi in self._held.values():
            held[self._indices[midi]] = True
        if not np.array_equal(held, self._driven):
            targets = np.where(held, 0.975 * self._limits, np.radians(RETURN_ANGLE)).astype(np.float32)
            self._articulation.set_dof_position_targets(targets[None, :], self._articulation_indices)
            self._driven = held

    def clear_inputs(self):
        self._held.clear()
        if self.connected:
            self._press_until.fill(0)
        self.audio.set_sustain(False)

    def disconnect(self):
        self.clear_inputs()
        self.active_notes.clear()
        self.audio.silence()
        self._articulation = None
        self._simulation = None
