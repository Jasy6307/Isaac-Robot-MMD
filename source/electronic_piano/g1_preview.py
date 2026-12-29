"""Play the Aster 61 with the seated G1+ in Isaac Sim."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from .g1_jingle_fingering import FingeredJingleBellsPerformance
from .g1_o30_fingering import O30JingleBellsPerformance
from .g1_song import TwinklePerformance
from .preview import PROJECT, PreviewPlayer, open_preview, run


STAGE_FILE = PROJECT / "assets" / "electronic_piano" / "G1_Aster61.usda"
O30_STAGE_FILE = STAGE_FILE.with_name("G1_O30_Aster61.usda")
ROBOT_PATH = "/World/G1Plus"
ROBOT_BASE = f"{ROBOT_PATH}/Geometry/pelvis"
OVERVIEW = "/World/G1Overview"
FINGERS = "/World/G1Fingers"
HEAD_CAMERA = f"{ROBOT_PATH}/Geometry/head_link/camera_left_reference_link/HeadCamera"
CAMERAS = {"head": HEAD_CAMERA, "overview": OVERVIEW, "fingers": FINGERS}
SONGS = {"twinkle": TwinklePerformance, "jingle-bells": FingeredJingleBellsPerformance}


class HandController:
    """Drive the articulated hands during playback and individual presses."""

    songs = SONGS
    demo_hands = ("lh", "rh")

    def __init__(self, stage, stage_id):
        self.stage_id = stage_id
        self.joints = stage.GetPrimAtPath(f"{ROBOT_PATH}/Physics")
        self.seated_angles = {}
        for prim in self.joints.GetChildren():
            position = prim.GetAttribute("state:angular:physics:position")
            if position:
                self.seated_angles[prim.GetName()] = np.radians(position.Get())
        self.articulation = None
        self.elapsed = 0.0
        self.started = {}
        self.demo = []
        self.song = None

    def connect(self):
        import omni.physics.tensors as tensors

        view = tensors.create_simulation_view("numpy", self.stage_id, backend="physx")
        articulation = view.create_articulation_view(ROBOT_BASE)
        if articulation.count != 1 or not articulation.shared_metatype.fixed_base:
            raise RuntimeError("Cannot find the seated G1+ articulation")
        names = list(articulation.shared_metatype.dof_names)
        self.names = names
        self.rest = np.array([self.seated_angles[name] for name in names], dtype=np.float32)
        self.indices = np.array([0], dtype=np.uint32)
        self.strikes = {}
        for hand in self.demo_hands:
            name = f"{hand}_index_mcp_pitch"
            prim = self.joints.GetChild(name)
            self.strikes[hand] = (names.index(name), np.radians(prim.GetAttribute("piano:strikePosition").Get()))
        self.targets = self.rest.copy()
        self.articulation = articulation
        self.simulation = view

    def strike(self, hand):
        if self.song is None:
            self.started.setdefault(hand, self.elapsed)

    def play_demo(self):
        if not self.demo and self.song is None:
            self.demo = [(self.elapsed + delay, hands) for delay, hands in (
                (0.20, ("lh",)), (0.89, ("rh",)), (2.09, ("lh", "rh")),
            )]

    def play_twinkle(self):
        self.play_song("twinkle")

    def play_song(self, title):
        if self.articulation is not None and self.song is None and not self.started and not self.demo:
            self.song = self.songs[title](self.names, self.rest, self.elapsed)

    @staticmethod
    def _press_fraction(time):
        if time < 0.46:
            u = time / 0.46
        elif time < 0.63:
            return 1.0
        else:
            u = max(0.0, (1.09 - time) / 0.46)
        return u * u * (3.0 - 2.0 * u)

    def step(self, dt):
        self.elapsed += dt
        if self.song is not None:
            self._apply_targets(self.song.sample(self.elapsed))
            if self.song.is_finished(self.elapsed):
                self.song = None
            return
        if self.demo and self.elapsed >= self.demo[0][0]:
            _, hands = self.demo.pop(0)
            for hand in hands:
                self.strike(hand)
        if not self.started and np.array_equal(self.targets, self.rest):
            return
        targets = self.rest.copy()
        for hand, time in tuple(self.started.items()):
            age = self.elapsed - time
            if age >= 1.09:
                self.started.pop(hand)
                continue
            index, strike = self.strikes[hand]
            targets[index] += (strike - self.rest[index]) * self._press_fraction(age)
        self._apply_targets(targets)

    def _apply_targets(self, targets):
        if not np.array_equal(targets, self.targets):
            self.articulation.set_dof_position_targets(targets[None, :], self.indices)
            self.targets = targets

    def release(self):
        self.started.clear()
        self.demo.clear()

    def disconnect(self):
        self.release()
        self.song = None
        self.articulation = None
        self.simulation = None


class O30HandController(HandController):
    songs = {"jingle-bells": O30JingleBellsPerformance}
    demo_hands = ()

    def connect(self):
        super().connect()
        self.speed = np.radians([self.joints.GetChild(name).GetAttribute("physxJoint:maxJointVelocity").Get()
                                 for name in self.names]).astype(np.float32)

    def step(self, dt):
        self.step_seconds = dt
        super().step(dt)

    def _apply_targets(self, targets):
        velocity = np.clip((targets - self.targets) / self.step_seconds, -self.speed, self.speed)
        self.articulation.set_dof_velocity_targets(velocity[None, :], self.indices)
        super()._apply_targets(targets)

class SeatedPlayer(PreviewPlayer):
    controller = HandController
    control_hints = (
        "F8   Twinkle, Twinkle, Little Star    ·    F9   Jingle Bells",
        "F5   Overview    ·    F6   Fingers    ·    F7   Head camera",
        "1   Left index   ·   4   Right index   ·   Enter demo   ·   Space sustain",
    )

    def __init__(self, context, viewport_window, timeline, audio, *, demo=False, song=None):
        self.robot = self.controller(context.get_stage(), context.get_stage_id())
        self.demo_on_start = demo
        self.song_on_start = "twinkle" if song is True else song
        super().__init__(context, viewport_window, timeline, audio)

    def _keyboard_event(self, event):
        key = event.event
        kinds, inputs = self.ci.KeyboardEventType, self.ci.KeyboardInput
        cameras = {inputs.F5: OVERVIEW, inputs.F6: FINGERS, inputs.F7: HEAD_CAMERA}
        songs = {key: song for key, song in ((inputs.F8, "twinkle"), (inputs.F9, "jingle-bells"))
                 if song in self.robot.songs}
        demo = (inputs.KEY_1, inputs.KEY_4, inputs.ENTER) if self.robot.demo_hands else ()
        reserved = (*demo, *songs, *cameras)
        modifiers = (self.ci.KEYBOARD_MODIFIER_FLAG_CONTROL | self.ci.KEYBOARD_MODIFIER_FLAG_ALT
                     | self.ci.KEYBOARD_MODIFIER_FLAG_SUPER)
        if (key.type != kinds.CHAR and key.input in reserved and not key.modifiers & modifiers
                and self.window.focused and (key.input in cameras or self.timeline.is_playing())):
            if key.type == kinds.KEY_PRESS:
                if key.input in cameras:
                    self.viewport.camera_path = cameras[key.input]
                elif key.input in songs:
                    self.robot.play_song(songs[key.input])
                elif key.input == inputs.ENTER:
                    self.robot.play_demo()
                else:
                    self.robot.strike("lh" if key.input == inputs.KEY_1 else "rh")
            return False
        return super()._keyboard_event(event)

    def _physics_step(self, dt, context):
        super()._physics_step(dt, context)
        if self.robot.articulation is None:
            self.robot.connect()
            if self.demo_on_start:
                self.robot.play_demo()
                self.demo_on_start = False
            if self.song_on_start:
                self.robot.play_song(self.song_on_start)
                self.song_on_start = None
        self.robot.step(dt)

    def _pause(self, event):
        self.robot.release()
        super()._pause(event)

    def _stop(self, event):
        self.robot.disconnect()
        super()._stop(event)

    def close(self):
        self.robot.disconnect()
        super().close()

    @property
    def ready(self):
        return super().ready and self.robot.articulation is not None

    @property
    def playback_complete(self):
        return self.ready and not (self.demo_on_start or self.song_on_start or self.robot.song
                                   or self.robot.demo or self.robot.started or self.keys.active_notes)


class O30SeatedPlayer(SeatedPlayer):
    controller = O30HandController
    control_hints = (
        "F9   Jingle Bells",
        "F5   Overview    ·    F6   Fingers    ·    F7   Head camera",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument("--demo", action="store_true", help="Play the two-hand demonstration once on startup")
    startup.add_argument("--song", choices=SONGS, help="Play a song once on startup")
    parser.add_argument("--hands", choices=("o6", "o30"), default="o6", help="Select the G1+ hand asset")
    parser.add_argument("--view", choices=CAMERAS, default="head", help="Choose the initial view")
    parser.add_argument("--snapshot", type=Path, help="Save the initial view as a PNG")
    parser.add_argument("--exit-after-playback", action="store_true", help="Close Isaac Sim after the startup playback")
    args = parser.parse_args()
    if args.exit_after_playback and not (args.demo or args.song):
        parser.error("--exit-after-playback requires --demo or --song")
    stage_file, player = STAGE_FILE, SeatedPlayer
    if args.hands == "o30":
        if args.demo or args.song == "twinkle":
            parser.error("The O30 performance is calibrated for --song jingle-bells")
        stage_file, player = O30_STAGE_FILE, O30SeatedPlayer
    app = open_preview(stage_file)
    try:
        stop_when = (lambda player: player.playback_complete) if args.exit_after_playback else None
        run(app, args.snapshot, player_factory=partial(player, demo=args.demo, song=args.song),
            camera=CAMERAS[args.view], stop_when=stop_when)
    finally:
        app.close()


if __name__ == "__main__":
    main()
