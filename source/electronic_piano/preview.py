"""Open Aster 61 in Isaac Sim and play it with the mouse or computer keyboard."""

import argparse
import os
from pathlib import Path

from .layout import MIDI_FIRST, MIDI_LAST, MODEL_NAME, MODEL_PRIM, note_name


PROJECT = Path(__file__).resolve().parents[2]
STAGE_FILE = PROJECT / "assets" / "electronic_piano" / f"{MODEL_PRIM}_Studio.usda"
PIANO_PATH = f"/World/{MODEL_PRIM}"
CAMERA_PATH = "/World/Camera"
PREVIEW_SIZE = (960, 600)
LOW_KEYS = "Z S X D C V G B H N J M".split()
HIGH_KEYS = "Q KEY_2 W KEY_3 E R KEY_5 T KEY_6 Y KEY_7 U I KEY_9 O KEY_0 P LEFT_BRACKET EQUAL RIGHT_BRACKET".split()


def open_preview(stage_file):
    if not stage_file.is_file():
        raise FileNotFoundError(stage_file)
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaacsim import SimulationApp

    width, height = PREVIEW_SIZE
    return SimulationApp({
        "headless": False, "open_usd": str(stage_file), "renderer": "MinimalRendering", "minimal_shading_mode": 2,
        "anti_aliasing": 2,
        "width": width, "height": height, "window_width": 1100, "window_height": 720,
        "limit_cpu_threads": 6, "fast_shutdown": True,
        "extra_args": [
            "--/rtx/useViewLightingMode=true",
            "--/rtx/sceneDb/ambientLightIntensity=0.35",
            # Pace the timeline from wall time and cap application updates at 60 Hz.
            "--/app/runLoops/main/manualModeEnabled=false",
            "--/app/player/useFixedTimeStepping=false",
            "--/app/runLoops/main/rateLimitEnabled=true",
            "--/app/runLoops/main/rateLimitFrequency=60",
            # Let PhysX catch up after a frame of up to 250 ms at its original step size.
            "--/persistent/simulation/minFrameRate=4",
        ],
    })


def screen_rect(window, ui):
    frame = window.frame
    dpi = ui.Workspace.get_dpi_scale() or 1.0
    return tuple(dpi * value for value in (frame.screen_position_x, frame.screen_position_y,
                                            frame.computed_width, frame.computed_height))


class PreviewPlayer:
    control_hints = (
        "Click or drag  ·  Space sustain  ·  Arrow keys shift octave",
        "Lower    Z S X D C V G B H N J M",
        "Upper    Q 2 W 3 E R 5 T 6 Y 7 U",
    )

    def __init__(self, context, viewport_window, timeline, audio):
        import carb.input as ci
        import omni.appwindow
        import omni.physx
        import omni.ui as ui
        from isaacsim.core.simulation_manager import SimulationEvent, SimulationManager
        from pxr import UsdGeom
        from .instrument import PhysicalKeyboard

        self.ci = ci
        self.ui = ui
        self.stage_id = context.get_stage_id()
        self.window, self.viewport = viewport_window, viewport_window.viewport_api
        self.timeline = timeline
        self.audio = audio
        self.keys = PhysicalKeyboard(PIANO_PATH, audio)
        self.query = omni.physx.get_physx_scene_query_interface()
        self.kit_window = omni.appwindow.get_default_app_window()
        self.input = ci.acquire_input_interface()
        self.keyboard = self.kit_window.get_keyboard()
        self.mouse = self.kit_window.get_mouse()
        self.keyboard_sources = set()
        self.pointer_note = None
        self.dragging = False
        self.octave = 0
        self.note_keys = {getattr(ci.KeyboardInput, key): start + i
                          for start, row in ((48, LOW_KEYS), (60, HIGH_KEYS)) for i, key in enumerate(row)}
        self.led = UsdGeom.Imageable(context.get_stage().GetPrimAtPath(f"{PIANO_PATH}/Body/ActivityLight"))
        self._last_status = None

        self._build_hud()
        self.subscriptions = [
            self.input.subscribe_to_input_events(self._keyboard_event, device=self.keyboard, order=0),
            self.input.subscribe_to_input_events(self._mouse_event, device=self.mouse, order=0),
        ]
        self.manager = SimulationManager
        self.callbacks = [
            self.manager.register_callback(self._physics_step, SimulationEvent.PHYSICS_POST_STEP),
            self.manager.register_callback(self._pause, SimulationEvent.SIMULATION_PAUSED),
            self.manager.register_callback(self._stop, SimulationEvent.SIMULATION_STOPPED),
        ]

    def _build_hud(self):
        ui = self.ui
        caption = {"color": ui.color("#B8CDD0"), "font_size": 12}
        panel = self.window.get_frame(f"{MODEL_PRIM}Player")
        with panel:
            with ui.VStack():
                ui.Spacer()
                with ui.HStack(height=87):
                    ui.Spacer(width=16)
                    with ui.ZStack(width=412):
                        ui.Rectangle(style={"background_color": ui.color("#111D23EE"),
                                            "border_color": ui.color("#39575B"), "border_width": 1,
                                            "border_radius": 8}, opaque_for_mouse_events=False)
                        with ui.HStack():
                            ui.Spacer(width=14)
                            with ui.VStack(spacing=4):
                                ui.Spacer(height=8)
                                self.status = ui.Label(f"{MODEL_NAME.upper()}   /   READY", height=16,
                                                       style={"color": ui.color("#79E9CB"), "font_size": 15})
                                for hint in self.control_hints:
                                    ui.Label(hint, height=13, style=caption)
                    ui.Spacer()
                ui.Spacer(height=16)

    def _keyboard_event(self, event):
        ci = self.ci
        key = event.event
        if key.type == ci.KeyboardEventType.CHAR:
            return True
        if key.type == ci.KeyboardEventType.KEY_RELEASE and key.input in self.keyboard_sources:
            self.keyboard_sources.discard(key.input)
            if key.input == ci.KeyboardInput.SPACE:
                self.audio.set_sustain(False)
            else:
                self.keys.set_source(key.input, None)
            return False

        reserved = (ci.KeyboardInput.SPACE, ci.KeyboardInput.LEFT, ci.KeyboardInput.RIGHT)
        modifiers = ci.KEYBOARD_MODIFIER_FLAG_ALT | ci.KEYBOARD_MODIFIER_FLAG_CONTROL | ci.KEYBOARD_MODIFIER_FLAG_SUPER
        if (not self.timeline.is_playing() or not self.window.focused or key.modifiers & modifiers
                or (key.input not in self.note_keys and key.input not in reserved)):
            return True
        if key.type != ci.KeyboardEventType.KEY_PRESS:
            return False
        if key.input == ci.KeyboardInput.SPACE:
            self.audio.set_sustain(True)
            self.keyboard_sources.add(key.input)
        elif key.input in reserved:
            change = 1 if key.input == ci.KeyboardInput.RIGHT else -1
            self.octave = max(-1, min(2, self.octave + change))
        else:
            midi = self.note_keys[key.input] + 12 * self.octave
            if MIDI_FIRST <= midi <= MIDI_LAST:
                self.keyboard_sources.add(key.input)
                self.keys.set_source(key.input, midi)
        return False

    def pick_note(self, pixel_x, pixel_y):
        from pxr import Gf

        x, y, width, height = screen_rect(self.window, self.ui)
        if width <= 0 or height <= 0:
            return None
        nx = 2 * (pixel_x - x) / width - 1
        ny = 1 - 2 * (pixel_y - y) / height
        _, viewport = self.viewport.map_ndc_to_texture((nx, ny))
        if viewport is None:
            return None
        unproject = viewport.ndc_to_world
        origin = unproject.Transform(Gf.Vec3d(nx, ny, -1))
        far_point = unproject.Transform(Gf.Vec3d(nx, ny, 0.5))
        direction = (far_point - origin).GetNormalized()
        hit = self.query.raycast_closest(tuple(origin), tuple(direction), 25.0)
        return self.keys.body_notes.get(str(hit.get("rigidBody", "")))

    def _mouse_event(self, event):
        mouse = event.event
        event_type = self.ci.MouseEventType
        if mouse.type == event_type.LEFT_BUTTON_UP and self.dragging:
            self.keys.set_source("mouse", None)
            self.pointer_note = None
            self.dragging = False
            return False
        if not self.timeline.is_playing() or not self.keys.connected:
            return True
        if mouse.type == event_type.LEFT_BUTTON_DOWN:
            if mouse.modifiers & self.ci.KEYBOARD_MODIFIER_FLAG_ALT:
                return True
            self.pointer_note = self.pick_note(mouse.pixel_coords.x, mouse.pixel_coords.y)
            if self.pointer_note is not None:
                self.dragging = True
                self.keys.set_source("mouse", self.pointer_note)
                return False
        elif mouse.type == event_type.MOVE and self.dragging:
            midi = self.pick_note(mouse.pixel_coords.x, mouse.pixel_coords.y)
            if self.pointer_note != midi:
                self.keys.set_source("mouse", midi)
                self.pointer_note = midi
            return False
        return True

    def _physics_step(self, dt, _context):
        if not self.keys.connected:
            self.keys.connect(self.stage_id)
        self.keys.step(dt)

    def _pause(self, _event):
        self.release_inputs()
        self.audio.silence()

    def _stop(self, _event):
        self._pause(_event)
        self.keys.disconnect()

    def release_inputs(self):
        self.keyboard_sources.clear()
        self.pointer_note = None
        self.dragging = False
        self.keys.clear_inputs()

    def update_hud(self):
        from pxr import UsdGeom
        if (self.keyboard_sources or self.dragging) and not self.kit_window.is_focused():
            self.release_inputs()
        notes = tuple(sorted(self.keys.active_notes))
        state = (notes, self.audio.sustain, self.octave, self.timeline.is_playing())
        if state != self._last_status:
            names = "  ".join(note_name(midi) for midi in notes[:9])
            status = (names or "READY") if state[3] else "PAUSED"
            pedal = "   ·   SUSTAIN" if state[1] else ""
            register = f"   ·   {self.octave:+d} OCT" if state[2] else ""
            self.status.text = f"{MODEL_NAME.upper()}   /   {status}{pedal}{register}"
            if self._last_status is None or bool(notes) != bool(self._last_status[0]):
                self.led.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if notes else UsdGeom.Tokens.invisible)
            self._last_status = state

    def close(self):
        for subscription in self.subscriptions:
            self.input.unsubscribe_to_input_events(subscription)
        for callback in self.callbacks:
            self.manager.deregister_callback(callback)
        self.keys.disconnect()

    @property
    def ready(self):
        return self.keys.connected


def run(app, snapshot, *, player_factory=PreviewPlayer, camera=CAMERA_PATH, stop_when=None):
    import omni.timeline
    import omni.usd
    from omni.kit.async_engine import run_coroutine
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport_window
    from .audio import PianoAudio

    context = omni.usd.get_context()
    stage = context.get_stage()
    if not stage or not stage.GetPrimAtPath(PIANO_PATH):
        raise RuntimeError(f"Could not load the {MODEL_NAME} demo stage at {STAGE_FILE}")
    stage.SetEditTarget(stage.GetSessionLayer())
    window = get_active_viewport_window()
    viewport = window.viewport_api
    viewport.camera_path = camera
    viewport.fill_frame = False
    viewport.resolution = (1536, 960) if snapshot else PREVIEW_SIZE
    window.focus()
    timeline = omni.timeline.get_timeline_interface()
    audio = PianoAudio()
    player = None
    capture = None
    try:
        player = player_factory(context, window, timeline, audio)
        # Consume the elapsed setup time while the timeline is still idle.
        app.update()
        timeline.play()
        for _ in range(28):
            app.update()
            if player.ready:
                break
        if not player.ready:
            raise RuntimeError("The demonstration physics did not start")
        print(f"{MODEL_PRIM.upper()}_READY notes={len(player.keys.body_notes)} mixer={audio.mixer.get_init()}", flush=True)
        snapshot_done = snapshot is None
        frames = 0
        while app.is_running() and context.get_stage_id() == player.stage_id:
            app.update()
            player.update_hud()
            frames += 1
            if snapshot and frames == 36:
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                capture = run_coroutine(capture_viewport_to_file(viewport, str(snapshot.resolve())).wait_for_result())
            if capture is not None and capture.done():
                capture.result()
                if not snapshot.is_file():
                    raise RuntimeError(f"Could not capture {snapshot}")
                print(f"{MODEL_PRIM.upper()}_SNAPSHOT {snapshot.resolve()}", flush=True)
                capture = None
                snapshot_done = True
                viewport.resolution = PREVIEW_SIZE
            if stop_when is not None and snapshot_done and stop_when(player):
                print(f"{MODEL_PRIM.upper()}_PLAYBACK_COMPLETE", flush=True)
                break
    finally:
        if capture is not None and not capture.done():
            capture.cancel()
        if player is not None:
            player.close()
        timeline.stop()
        audio.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Save the initial rendered view to a PNG")
    args = parser.parse_args()
    app = open_preview(STAGE_FILE)
    try:
        run(app, args.snapshot)
    finally:
        app.close()


if __name__ == "__main__":
    main()
