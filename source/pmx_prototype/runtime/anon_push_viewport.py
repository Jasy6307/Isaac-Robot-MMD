"""Show Inspector forces and translate a held mouse drag into a horizontal force."""

import json
import math
import time

from source.pmx_prototype.training.anon_character_push import MANUAL_PUSH_MAX


def drag_force(start, end, viewport_height, camera_right):
    dx, dy = end[0] - start[0], start[1] - end[1]
    distance = math.hypot(dx, dy) / viewport_height
    if distance < .007:
        return None
    right_x, right_y = camera_right
    angle = math.degrees(math.atan2(dx*right_y + dy*right_x, dx*right_x - dy*right_y))
    return dict(strength=min(1., distance/.24), world_angle_degrees=angle)


class PushViewport:
    """A viewport overlay backed by the body worker's applied-force receipt."""

    HOLD_SECONDS = 1.8
    APPLIED = (1., .65, .19, 1.)
    DRAG = (.30, .84, 1., 1.)

    def __init__(self, window, can_drag):
        import carb.input
        import omni.appwindow
        import omni.ui as ui
        from omni.ui import scene as sc
        from pxr import Gf

        self.can_drag = can_drag
        self.input = carb.input.acquire_input_interface()
        self.mouse = omni.appwindow.get_default_app_window().get_mouse()
        self.left_button = carb.input.MouseInput.LEFT_BUTTON
        self.Gf = Gf
        self.viewport = window.viewport_api
        self.waist = None
        self.drag = None
        self.held_force = None
        self.last_drag = None
        self.last_push = None
        self.expires = 0.
        self.geometry_frame = window.get_frame('anon.policy.push-vector')
        self.geometry_frame.opaque_for_mouse_events = False
        with self.geometry_frame:
            self.scene_view = sc.SceneView()
            with self.scene_view.scene:
                sc.Screen(gesture=sc.DragGesture(mouse_button=0, modifiers=carb.input.KEYBOARD_MODIFIER_FLAG_SHIFT,
                                                 on_began_fn=self.begin_drag, on_changed_fn=self.move_drag,
                                                 on_ended_fn=self.end_drag))
                self.arrow = sc.Transform(visible=False)
                with self.arrow:
                    self.outline = [sc.Line([0., 0., 0.], [0., 0., 0.], thickness=8.,
                                            color=(.055, .075, .10, 1.)) for _ in range(3)]
                    self.lines = [sc.Line([0., 0., 0.], [0., 0., 0.], thickness=4.,
                                          color=self.APPLIED) for _ in range(3)]
        self.viewport.add_scene_view(self.scene_view)
        self.readout_frame = window.get_frame('anon.policy.push-readout')
        self.readout_frame.opaque_for_mouse_events = False
        self.readout_frame.visible = False
        with self.readout_frame:
            with ui.VStack(opaque_for_mouse_events=False):
                ui.Spacer(height=24)
                with ui.HStack(height=62, opaque_for_mouse_events=False):
                    ui.Spacer()
                    with ui.ZStack(width=450, opaque_for_mouse_events=False):
                        ui.Rectangle(style={'background_color':0xee231c16, 'border_radius':8},
                                     opaque_for_mouse_events=False)
                        with ui.VStack(spacing=2, opaque_for_mouse_events=False):
                            ui.Spacer(height=7)
                            self.title = ui.Label('', height=25, alignment=ui.Alignment.CENTER,
                                                  style={'font_size':19, 'color':0xfff5ede3},
                                                  opaque_for_mouse_events=False)
                            self.detail = ui.Label('', height=17, alignment=ui.Alignment.CENTER,
                                                   style={'font_size':13, 'color':0xffdbd0c4},
                                                   opaque_for_mouse_events=False)
                            ui.Spacer(height=7)
                    ui.Spacer()
                ui.Spacer()

    def clear(self):
        self.drag = None
        self.held_force = None
        self.last_drag = None
        self.expires = 0.
        self.arrow.visible = False
        self.readout_frame.visible = False

    def show(self, origin, direction, fraction, color, title, detail):
        x, y, z = origin
        dx, dy = direction
        length = .28 + .69*fraction
        head = .13 + .04*fraction
        tip = (x + dx*length, y + dy*length, z)
        back_x, back_y = tip[0] - dx*head, tip[1] - dy*head
        left = (back_x - dy*head*.52, back_y + dx*head*.52, z)
        right = (back_x + dy*head*.52, back_y - dx*head*.52, z)
        segments = ((origin, tip), (tip, left), (tip, right))
        for stroke, edge, (start, end) in zip(self.lines, self.outline, segments, strict=True):
            stroke.start = edge.start = start
            stroke.end = edge.end = end
            stroke.color = color
        self.title.text = title
        self.detail.text = detail
        self.arrow.visible = True
        self.readout_frame.visible = True

    def update(self, waist, state):
        self.waist = tuple(map(float, waist))
        if state.get('reset'):
            self.last_push = None
            self.clear()
        if 'applied_push_json' in state:
            push = json.loads(str(state['applied_push_json']))
            self.last_push = push
            self.last_drag = None
            self.expires = time.monotonic() + self.HOLD_SECONDS
            fx, fy, _ = push['force']
            force = math.hypot(fx, fy)
            self.show(tuple(push['origin']), (fx/force, fy/force), push['delta_speed']/MANUAL_PUSH_MAX, self.APPLIED,
                      f'PUSH   {push["delta_speed"]:.3f} m/s   ·   {force:,.0f} N',
                      f'{push["relative_angle_degrees"]:+.0f}° relative   ·   '
                      f'{push["impulse_ns"]:.2f} N·s   ·   {push["duration_seconds"]*1000:.1f} ms')
        elif self.held_force is not None and 'applied_drag_json' in state:
            drag = json.loads(str(state['applied_drag_json']))
            self.last_drag = drag
            self.expires = 0.
            fx, fy, _ = drag['force']
            force = math.hypot(fx, fy)
            self.show(self.waist, (fx/force, fy/force), drag['strength'], self.DRAG,
                      f'DRAG FORCE   {force:,.0f} N', f'{drag["relative_angle_degrees"]:+.0f}° relative')
        elif self.last_drag is not None:
            self.hide_drag()

    def tick(self):
        if self.expires and time.monotonic() >= self.expires:
            self.expires = 0.
            self.arrow.visible = self.readout_frame.visible = False

    def active_drag(self):
        if self.drag is not None and (not self.can_drag() or not self.input.get_mouse_value(self.mouse,self.left_button)):
            self.end_drag()
        return self.held_force

    def begin_drag(self, sender):
        if self.waist is None or not self.can_drag():
            return
        point, inside = self.viewport.map_ndc_to_texture_pixel(sender.gesture_payload.mouse)
        width, height = self.viewport.resolution
        center = self.viewport.world_to_ndc.Transform(self.Gf.Vec3d(*self.waist))
        waist_pixel = ((center[0]+1)*width/2, (1-center[1])*height/2)
        if not inside or height <= 0 or math.dist(point, waist_pixel) > .065*height:
            return
        camera_right = self.viewport.view.GetInverse().TransformDir(self.Gf.Vec3d(1., 0., 0.))
        self.clear()
        self.drag = (point, height, (camera_right[0], camera_right[1]))

    def move_drag(self, sender):
        if self.drag is None:
            return
        point, _ = self.viewport.map_ndc_to_texture_pixel(sender.gesture_payload.mouse)
        start, height, camera_right = self.drag
        self.held_force = drag_force(start, point, height, camera_right)
        if self.held_force is None:
            self.hide_drag()

    def hide_drag(self):
        if self.last_drag is not None:
            self.last_drag = None
            self.arrow.visible = self.readout_frame.visible = False

    def end_drag(self, sender=None):
        self.drag = self.held_force = None
        self.hide_drag()

    def close(self):
        self.viewport.remove_scene_view(self.scene_view)
        self.geometry_frame.clear()
        self.readout_frame.clear()
