"""Relay through a spot on the desk: shelf D11 <-> TurtleBot (n / j).

D11 is reachable only with the reversed arm (J1 ~180 deg from the handle: the upper arm of
the normal pose hits the shelf rack), and with the tray held there is no way from D11 to the
TurtleBot (study notes/reach_study_2026-11-20). So the tray goes over the desk:

  D11 (reversed arm) -> lift, pull out, up -> tray turned in place -> carried with the tool
  tilted <= --relay-tilt over a 2 cm grid (Dijkstra) -> straightened, put down on a desk
  spot -> empty arm switched to the normal pose (OMPL, the tray on the desk an obstacle) ->
  regrasped (fingers turned 180 deg when that is what works: J6 stays within +-180) ->
  turned, carried tilted over the TurtleBot box -> lowered tilted, straightened, put in.

TurtleBot -> D11 is the same motion backwards. Everything is planned before anything moves,
from the measured poses (TurtleBot marker / tray handle markers): fast numeric IK on the
URDF (scipy) + MoveIt collision checks with the held tray attached to the TCP, then the
joint paths run through move_group's execute_trajectory.
"""
import heapq
import math
import os
import shlex
import sys
import time

import numpy as np
from scipy.optimize import least_squares

from mycobot_calibration.geometry import rot_z
from mycobot_calibration.handeye_node import ARM_JOINTS
from mycobot_calibration.moveit_client import _wait
from mycobot_tasks.red_cube_hover import DOWN, Stop

# joint windows [rad] = mycobot_bridge driver.yaml joint_min/max_deg (J6 +-180)
LO = np.radians([-168.0, -135.0, -145.0, -145.0, -168.0, -180.0])
HI = -LO
TOUCH = ['gripper_connection', 'gripper_base', 'gripper_left1', 'gripper_left2', 'gripper_left3',
         'gripper_right1', 'gripper_right2', 'gripper_right3', 'gripper_tcp']
TRAY_ID = 'relay_tray'
# what the tray stands on (place_scene names): its contacts with these are normal there
D11_ON, DESK_ON, BOX_ON = ('shelf_fork',), ('desk',), ('bot_box',)   # NOT desk_cables: a tray put on the
# lying cables slid 4 cm / turned 26 deg on release (real r 11-26 16:15)
TMP_ID = 'relay_tray_plan'
BASE_PAD_ID = 'relay_tray_basepad'   # the held tray grown by --relay-base-pad (_contacts)
BASE_PARTS = {'base', 'link1', 'robot_mount'}   # only these count against BASE_PAD_ID
RACK_PAD_ID = 'relay_tray_rackpad'   # the held tray grown by --relay-rack-pad (_contacts)
RACK_PARTS = {'shelf_rack', 'shelf_stored'}   # only these count against RACK_PAD_ID (+ stored trays)
# the clearance copies of the held tray: (object id, option, parts that count, label)
PAD_COPIES = ((BASE_PAD_ID, 'relay_base_pad', BASE_PARTS, 'base pad'),
              (RACK_PAD_ID, 'relay_rack_pad', RACK_PARTS, 'rack pad'))
# empty arm travelling into / out of D11: fingers closed (inside the held tray's envelope,
# the way it was checked with the tray); opened over the handle only
CLOSED = 0.0


def _skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def seg(a, b, step=0.005):
    """Points from a (excluded) to b (included) every <= step."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / step)))
    return [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]


def _plan_logged(name):
    """Decorator: one --relay-plan-log CSV row per top-level relay plan (nested plans, e.g.
    relay_plan_b inside relay_plan_desk, are part of the outer row): time, mode, which plan,
    ok / fail / timeout, seconds, the clearance used, the run options."""
    def deco(fn):
        def wrap(self, *args, **kw):
            depth = getattr(self, '_rl_plan_depth', 0)
            self._rl_plan_depth = depth + 1
            if depth == 0:
                self._rl_pad_used = None
            t0, res, err = time.monotonic(), 'ok', ''
            try:
                return fn(self, *args, **kw)
            except BaseException as e:
                res = 'timeout' if isinstance(e, PlanTimeout) else \
                    ('fail' if isinstance(e, (Stop, RelayFail)) else type(e).__name__)
                err = (str(e).splitlines() or [''])[0][:200]
                raise
            finally:
                self._rl_plan_depth = depth
                if depth == 0:
                    self._plan_log_row(name, time.monotonic() - t0, res, err)
        wrap.__name__, wrap.__doc__ = fn.__name__, fn.__doc__
        return wrap
    return deco


class PlanTimeout(Stop):
    """Planning took longer than --relay-plan-timeout (not retried with less clearance)."""


class RelayFail(Exception):
    pass


class RelayMixin:
    def _check(self):
        """The stop key, and while planning the --relay-plan-timeout deadline."""
        super()._check()
        dl = getattr(self, '_rl_deadline', None)
        if dl is not None and time.monotonic() > dl:
            raise PlanTimeout(f'relay planning took longer than --relay-plan-timeout '
                              f'{self.args.relay_plan_timeout:.0f} s: given up')

    def _plan_deadline(self):
        """Context: the planning deadline (the outermost caller sets it)."""
        import contextlib

        @contextlib.contextmanager
        def cm():
            owner = getattr(self, '_rl_deadline', None) is None
            if owner:
                t = self.args.relay_plan_timeout
                self._rl_deadline = time.monotonic() + t if t > 0 else None
                self._rl_box_dead = set()
            try:
                yield
            finally:
                if owner:
                    self._rl_deadline = None
        return cm()

    # ------------------------------------------------------------------ setup
    def relay_setup(self):
        if getattr(self, '_rl_arm', None) is not None:
            return
        from moveit_msgs.srv import GetMotionPlan, GetStateValidity
        from mycobot_calibration.kin_calib import Arm
        from mycobot_tasks import place_scene as ps
        self._rl_arm = Arm(self._relay_urdf(), tip='gripper_tcp')
        self._rl_sv = self.node.create_client(GetStateValidity, 'check_state_validity')
        self._rl_plan = self.node.create_client(GetMotionPlan, 'plan_kinematic_path')
        if not (self._rl_sv.wait_for_service(timeout_sec=5.0) and
                self._rl_plan.wait_for_service(timeout_sec=5.0)):
            raise Stop('move_group check_state_validity / plan_kinematic_path not available')
        self._rl_rng = np.random.default_rng(0)
        self._rl_world = set(ps.NAMES) | {TRAY_ID, TMP_ID, 'bot_keepout', 'calibration_table'}
        self._rl_attached = False

    def _relay_urdf(self):
        """robot_description of the running robot_state_publisher (same calibration as
        move_group), else --relay-urdf, else the xacro without a calibration file."""
        from rcl_interfaces.srv import GetParameters
        cli = self.node.create_client(GetParameters, '/robot_state_publisher/get_parameters')
        if cli.wait_for_service(timeout_sec=3.0):
            res = _wait(cli.call_async(GetParameters.Request(names=['robot_description'])), 5.0)
            if res is not None and res.values and res.values[0].string_value:
                return res.values[0].string_value
        if self.args.relay_urdf:
            with open(os.path.expanduser(self.args.relay_urdf)) as f:
                return f.read()
        import subprocess
        from ament_index_python.packages import get_package_share_directory
        x = os.path.join(get_package_share_directory('mycobot_description'), 'urdf',
                         'mycobot_320_pi_2022', 'pro_320_pi_2022_force_gripper.urdf.xacro')
        print('relay: no robot_description from robot_state_publisher: xacro without a '
              'calibration file', flush=True)
        return subprocess.run(['xacro', x], capture_output=True, text=True, check=True).stdout

    # ------------------------------------------------------------------ geometry
    def _desk_tip(self):
        """Finger tip z with the tray on the desk: the tray bottom --place-drop over the desk
        top (released there; the same height grasps it, 1 mm less deep: 11-26)."""
        return self._desk_geo[3] + self._tip_to_bottom() + self.args.place_drop

    def _tip_to_bottom(self):
        a = self.args
        return a.tray_height - a.grasp_depth          # finger tips over the tray bottom

    def _tray_attached(self, pad=0.0, oid=TRAY_ID):
        """The held tray as an AttachedCollisionObject on gripper_tcp (TCP z down), grown by
        pad on every side (clearance check)."""
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
        from shape_msgs.msg import SolidPrimitive
        L, W, H = self.args.relay_tray
        ac = AttachedCollisionObject(link_name='gripper_tcp', touch_links=TOUCH)
        o = ac.object
        o.id, o.header.frame_id, o.operation = oid, 'gripper_tcp', CollisionObject.ADD
        o.primitives = [SolidPrimitive(type=SolidPrimitive.BOX,
                                       dimensions=[L + 2 * pad, W + 2 * pad, H + 2 * pad])]
        p = Pose()
        p.position.z = self._tip_to_bottom() - H / 2      # body from the bottom up H
        p.orientation.w = 1.0
        o.primitive_poses = [p]
        return ac

    def _tray_world(self, q, oid=TRAY_ID, pad=0.0):
        """World collision object of the tray where the TCP at joints q holds it (grown by
        pad on every side)."""
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import CollisionObject
        from scipy.spatial.transform import Rotation
        from shape_msgs.msg import SolidPrimitive
        L, W, H = self.args.relay_tray
        T = self._rl_arm.fk(q)
        c = T[:3, 3] + T[:3, 2] * (self._tip_to_bottom() - H / 2) + [0, 0, 0.002]
        o = CollisionObject()
        o.id, o.header.frame_id, o.operation = oid, 'base', CollisionObject.ADD
        o.primitives = [SolidPrimitive(type=SolidPrimitive.BOX,
                                       dimensions=[L + 2 * pad, W + 2 * pad, H + 2 * pad])]
        p = Pose()
        p.position.x, p.position.y, p.position.z = (float(v) for v in c)
        qx, qy, qz, qw = Rotation.from_matrix(T[:3, :3]).as_quat()
        p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = \
            float(qx), float(qy), float(qz), float(qw)
        o.primitive_poses = [p]
        return o

    def _scene(self, world=(), attached=()):
        from moveit_msgs.msg import PlanningScene
        from moveit_msgs.srv import ApplyPlanningScene
        req = ApplyPlanningScene.Request(scene=PlanningScene(is_diff=True))
        req.scene.robot_state.is_diff = True
        req.scene.world.collision_objects = list(world)
        req.scene.robot_state.attached_collision_objects = list(attached)
        res = _wait(self.mv.scene.call_async(req), 5.0)
        return res is not None and res.success

    def _remove_world(self, oid):
        from moveit_msgs.msg import CollisionObject
        o = CollisionObject()
        o.id, o.header.frame_id, o.operation = oid, 'base', CollisionObject.REMOVE
        self._scene(world=[o])

    def _desk_on(self):
        """What the held tray may touch at the desk top: the desk; while picking a tray that
        already stands on the desk (e, self._desk_pick) also the cables lying there (it may
        lie on them). Putting a tray down (r, n, j): not on the cables (11-26: slid 4 cm)."""
        return DESK_ON + (('desk_cables',) if getattr(self, '_desk_pick', False) else ())

    def relay_clear(self):
        """No relay tray left in the scene (world copy; the attached one only if ours)."""
        for oid in (TRAY_ID, TMP_ID):
            self._remove_world(oid)
        if self._rl_attached:
            self._detach(None)

    def _attach(self):
        self._remove_world(TRAY_ID)
        self._scene(attached=[self._tray_attached()])
        self._rl_attached = True

    def _detach(self, q):
        """Held tray -> world object where it stands (q None: just drop it)."""
        from moveit_msgs.msg import AttachedCollisionObject, CollisionObject
        ac = AttachedCollisionObject(link_name='gripper_tcp')
        ac.object.id, ac.object.operation = TRAY_ID, CollisionObject.REMOVE
        self._scene(attached=[ac])
        self._rl_attached = False
        self._remove_world(TRAY_ID)          # MoveIt may have put it back into the world
        if q is not None:
            self._scene(world=[self._tray_world(q)])

    def _desk(self):
        """(desk box centre xy, size xy, yaw, desk top z) from place_scene."""
        from mycobot_tasks import place_scene as ps
        sa = ps.parse(shlex.split(self.args.scene_args) + self.bot_extra + list(getattr(self, 'd11_extra', [])))
        objs, info = ps.build(sa)
        c, s, y = objs['desk'][0]
        return np.array(c[:2], float), np.array(s[:2], float), float(y), float(info['desk_top'])

    def on_desk(self, xy, yaw, margin=0.01):
        c, s, dy, _ = self._desk_geo
        L, W = self.args.relay_tray[:2]
        for u in (-L / 2, L / 2):
            for v in (-W / 2, W / 2):
                p = np.asarray(xy, float) + rot_z(yaw)[:2, :2] @ np.array([u, v])
                d = rot_z(-dy)[:2, :2] @ (p - c)
                if abs(d[0]) > s[0] / 2 - margin or abs(d[1]) > s[1] / 2 - margin:
                    return False
        return True

    def desk_spots(self, yaw):
        """Desk spot candidates (handle midpoint xy) for the tray at tool yaw: --relay-spots,
        or (default) a 2 cm grid over the desk from the layout: radius within
        --relay-spot-r, the whole tray on the desk (1 cm in from its edges); the radius
        nearest the middle of that range first."""
        a = self.args
        if a.relay_spots:
            return [tuple(map(float, s)) for s in a.relay_spots if self.on_desk(s, yaw)]
        c, sz, dy, _ = self._desk_geo
        r0, r1 = a.relay_spot_r
        R = rot_z(dy)[:2, :2]
        out = []
        for u in np.arange(-sz[0] / 2, sz[0] / 2 + 1e-9, 0.02):
            for v in np.arange(-sz[1] / 2, sz[1] / 2 + 1e-9, 0.02):
                p = c + R @ np.array([u, v])
                p = np.round(p / 0.02) * 0.02          # on the carry grid
                r = float(np.linalg.norm(p))
                if r0 <= r <= r1 and self.on_desk(p, yaw):
                    out.append((float(p[0]), float(p[1])))
        out = sorted(set(out), key=lambda p: abs(math.hypot(*p) - (r0 + r1) / 2))
        return out

    # ------------------------------------------------------------------ IK
    # IK: scipy least_squares with the analytic Jacobian (the joint axes from the FK) instead
    # of finite differences, solver tolerances 1e-6 (the acceptance is unchanged): the same
    # solutions (300 test poses: joints within 0.06 deg), ~2x faster (planning was ~90 % IK)
    def _fkj(self, q):
        """T base -> TCP and the world z axis / origin of each arm joint (ARM_JOINTS order;
        the URDF joint axes are all z). Same T as self._rl_arm.fk."""
        jt = getattr(self, '_rl_fkj', None)
        if jt is None or jt[0] is not self._rl_arm:
            arm = self._rl_arm
            ax_z = all(ax is None or np.allclose(ax, [0, 0, 1]) for _, _, ax in arm.joints)
            jt = (arm, ax_z, [(arm.index.get(n), T0[:3, :3].copy(), T0[:3, 3].copy(), ax)
                              for n, T0, ax in arm.joints])
            self._rl_fkj = jt
        arm, ax_z, joints = jt
        if not ax_z:                        # (not this robot) generic: finite differences
            return arm.fk(q), None, None
        R, pt = np.eye(3), np.zeros(3)
        Z, O = np.zeros((6, 3)), np.zeros((6, 3))
        for i, R0, p0, ax in joints:
            pt = pt + R @ p0
            R = R @ R0
            if ax is not None:
                Z[i], O[i] = R[:, 2], pt
                c, s_ = math.cos(q[i]), math.sin(q[i])
                R = R @ np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, pt
        return T, Z, O

    def _fk_cached(self):
        """FK + joint axes memo for one solve (fun and jac at the same q)."""
        memo = {}

        def get(q):
            k = q.tobytes()
            if k not in memo:
                memo.clear()
                memo[k] = self._fkj(q)
            return memo[k]
        return get

    def _ik_v(self, p, yaw, q0):
        """Tool straight down at p, heading yaw, near q0 (joint windows LO..HI) or None."""
        R = rot_z(yaw) @ DOWN
        get = self._fk_cached()

        def f(q):
            T = get(q)[0]
            return np.r_[(T[:3, 3] - p) * 10, (T[:3, :3].T @ R - np.eye(3)).ravel() * 0.3]

        def jac(q):
            T, Z, O = get(q)
            Rt, pt = T[:3, :3], T[:3, 3]
            J = np.zeros((12, 6))
            for i in range(6):
                J[:3, i] = np.cross(Z[i], pt - O[i]) * 10
                J[3:, i] = (-(Rt.T @ _skew(Z[i])) @ R).ravel() * 0.3
            return J
        r = least_squares(f, np.clip(q0, LO, HI), bounds=(LO, HI),
                          **self._ik_opts(jac, get, q0))
        return r.x if np.linalg.norm(r.fun) < 3e-3 else None

    def _ik_opts(self, jac, get, q0):
        if get(np.clip(np.asarray(q0, float), LO, HI))[1] is None:
            return {}                       # generic axes: as before (finite differences)
        return dict(jac=jac, ftol=1e-6, xtol=1e-6, gtol=1e-6)

    def _ik_t(self, p, yaw, q0, tilt=None):
        """TCP at p, tool z within tilt of straight down, x heading yaw, near q0. Inside
        the limit the tilt is still pulled toward 0 (--relay-tilt-weight): the tray tilts
        only as much as the arm needs there, level wherever it can be."""
        tl = math.radians(self.args.relay_tilt) if tilt is None else tilt
        w = self.args.relay_tilt_weight
        get = self._fk_cached()

        def f(q):
            T = get(q)[0]
            ang = math.acos(max(-1.0, min(1.0, -T[2, 2])))
            hx = math.atan2(T[1, 0], T[0, 0])
            return np.r_[(T[:3, 3] - p) * 10, max(0.0, ang - tl) * 3,
                         math.remainder(hx - yaw, 2 * math.pi) * 0.5, ang * w,
                         (q - q0) * 0.02]

        def jac(q):
            T, Z, O = get(q)
            Rt, pt = T[:3, :3], T[:3, 3]
            ang = math.acos(max(-1.0, min(1.0, -T[2, 2])))
            sa = max(math.sqrt(max(0.0, 1.0 - T[2, 2] ** 2)), 1e-9)   # d ang = d T22 / sin
            den = max(T[0, 0] ** 2 + T[1, 0] ** 2, 1e-12)
            J = np.zeros((12, 6))
            for i in range(6):
                dR = _skew(Z[i]) @ Rt
                J[:3, i] = np.cross(Z[i], pt - O[i]) * 10
                da = dR[2, 2] / sa
                J[3, i] = da * 3 if ang > tl else 0.0
                J[4, i] = (T[0, 0] * dR[1, 0] - T[1, 0] * dR[0, 0]) / den * 0.5
                J[5, i] = da * w
            J[6:, :] = np.eye(6) * 0.02
            return J
        r = least_squares(f, np.clip(q0, LO, HI), bounds=(LO, HI),
                          **self._ik_opts(jac, get, q0))
        return r.x if np.linalg.norm(r.fun[:5]) < 4e-3 else None

    def _ik_any(self, p, yaw, flip, n=40):
        """Vertical IK with J1 within 60 deg of the direction to p (flip: the opposite one,
        reversed arm), collision free with the gripper open (no tray held)."""
        b = math.atan2(p[1], p[0]) + (math.pi if flip else 0.0)
        for _ in range(n):
            self._check()
            q0 = self._rl_rng.uniform(LO, HI)
            q0[0] = math.remainder(b + self._rl_rng.normal(0, 0.3), 2 * math.pi)
            q = self._ik_v(p, yaw, q0)
            if q is not None and abs(math.remainder(q[0] - b, 2 * math.pi)) < math.radians(60) \
                    and not self._contacts(q, held=False):
                return q
        return None

    def _ik_many(self, p, yaw, flip, k=3, n=60, apart=20.0):
        """Up to k different grasp poses as _ik_any (joints >= apart deg apart from each
        other), the one nearest the joint middle first."""
        b = math.atan2(p[1], p[0]) + (math.pi if flip else 0.0)
        out = []
        for _ in range(n):
            self._check()
            q0 = self._rl_rng.uniform(LO, HI)
            q0[0] = math.remainder(b + self._rl_rng.normal(0, 0.3), 2 * math.pi)
            q = self._ik_v(p, yaw, q0)
            if q is None or abs(math.remainder(q[0] - b, 2 * math.pi)) >= math.radians(60):
                continue
            if any(math.degrees(float(np.max(np.abs(q - o)))) < apart for o in out):
                continue
            if self._contacts(q, held=False):
                continue
            out.append(q)
            if len(out) >= k:
                break
        return sorted(out, key=lambda q: float(np.sum(np.abs(q))))

    # ------------------------------------------------------------------ collisions
    def _contacts(self, q, held=True, touch=(), pad=None, at_tray=None, grip=None, base_pad=True):
        """Colliding pairs at q (gripper --hold-grip with the tray / --grasp-open without).
        touch: names of the scene objects the tray bottom stands on right now (putting down
        / just lifted, see _touching): tray contacts with exactly those are normal and
        ignored, with anything else not. base-desk is always reported: ignored.
        grip: gripper opening of the empty arm (default --grasp-open). base_pad: also the
        --relay-base-pad copy (contacts with BASE_PARTS reported as '<part>(base pad)')."""
        from moveit_msgs.msg import RobotState
        from moveit_msgs.srv import GetStateValidity
        from sensor_msgs.msg import JointState
        a = self.args
        if pad is None:                       # planning: --relay-plan-pad clearance
            pad = a.relay_plan_pad
        rq = GetStateValidity.Request(group_name='arm')
        rq.robot_state = RobotState(
            joint_state=JointState(name=ARM_JOINTS + ['gripper_controller'],
                                   position=[float(v) for v in q] +
                                   [float(a.hold_grip if held else
                                          (a.grasp_open if grip is None else grip))]),
            attached_collision_objects=self._held_objects(pad, base_pad) if held else [], is_diff=False)
        r = _wait(self._rl_sv.call_async(rq), 20.0)
        if r is None:
            raise Stop('check_state_validity: no answer')
        out = set()
        for c in r.contacts:
            pr = tuple(sorted((c.contact_body_1, c.contact_body_2)))
            if pr == ('base', 'desk'):
                continue
            skip = False
            for pid, _, parts, name in PAD_COPIES:   # clearance copies: only their parts count
                if pid in pr:
                    other = set(pr) - {pid}
                    if not other or not other <= parts:
                        skip = True
                        break
                    pr = tuple(sorted((TRAY_ID, other.pop() + f'({name})')))
            if skip:
                continue
            if touch and TRAY_ID in pr and (set(pr) - {TRAY_ID}) <= set(touch):
                continue
            # empty fingers at the handle of a tray standing in the world (at_tray = its
            # body top z): the fingers straddle the handle above the body: not a collision
            if at_tray is not None and TRAY_ID in pr and (set(pr) - {TRAY_ID}) <= set(TOUCH) \
                    and self._rl_arm.fk(q)[2, 3] < at_tray + 0.01:
                continue
            out.add(pr)
        return sorted(out)

    def _held_objects(self, pad, base_pad=True):
        """The held tray (grown by pad) + its --relay-base-pad / --relay-rack-pad copies
        (each when bigger than pad): a copy only counts against its parts (BASE_PARTS /
        RACK_PARTS, see _contacts). base_pad False: no copies (real contacts only)."""
        out = [self._tray_attached(pad)]
        if not base_pad:
            return out
        for pid, opt, _, _ in PAD_COPIES:
            if pid == RACK_PAD_ID and not getattr(self, '_rl_rack_on', False):
                continue          # the rack pad: only on the tilted carry grid (_grid)
            bp = getattr(self.args, opt, 0.0) or 0.0
            if bp > pad:
                out.append(self._tray_attached(bp, pid))
        return out

    def _touching(self, q, surfaces):
        """surfaces [(z, object names)]: -> the names of those with the tray bottom within
        --relay-touch over their z (the tray is put on / taken from them now)."""
        z = self._rl_arm.fk(q)[2, 3] - self._tip_to_bottom()
        return set().union(*[set(n) for s, n in surfaces if z < s + self.args.relay_touch])

    # ------------------------------------------------------------------ path pieces
    def _chain(self, q, pts, yaw, held=True, tilt=False, surfaces=(), label=''):
        """Chained IK along pts (each step <= --max-step-jump), every 2nd point (and the
        last) collision checked. -> joint list or RelayFail."""
        a, out = self.args, []
        for i, p in enumerate(pts):
            self._check()
            qn = self._ik_t(p, yaw, q) if tilt else self._ik_v(p, yaw, q)
            if qn is None:
                raise RelayFail(f'{label}: no IK at {np.round(p * 1000).astype(int)} mm')
            if math.degrees(float(np.max(np.abs(qn - q)))) > a.max_step_jump:
                raise RelayFail(f'{label}: IK branch jump at {np.round(p * 1000).astype(int)} mm')
            if i % 2 == 0 or i == len(pts) - 1:
                c = self._contacts(qn, held, touch=self._touching(qn, surfaces) if surfaces else ())
                if c:
                    raise RelayFail(f'{label}: collision at {np.round(p * 1000).astype(int)} mm '
                                    f'{c[:2]}')
            out.append(qn)
            q = qn
        return out

    def _turn(self, q, p, y0, y1, tilt, label):
        out = []
        n = max(2, int(abs(math.degrees(y1 - y0)) / 3))
        for t in np.linspace(0, 1, n + 1)[1:]:
            self._check()
            y = y0 + (y1 - y0) * t
            qn = self._ik_t(p, y, q) if tilt else self._ik_v(p, y, q)
            if qn is None or math.degrees(float(np.max(np.abs(qn - q)))) > self.args.max_step_jump:
                raise RelayFail(f'{label}: turn stuck at {math.degrees(y):.0f} deg (J6 '
                                f'{math.degrees(q[5]):.0f})')
            # every step (3 deg) checked: a big turn near the arm base sweeps the tray
            # corners over it although both ends are clear
            c = self._contacts(qn)
            if c:
                raise RelayFail(f'{label}: collision at {math.degrees(y):.0f} deg {c[:2]}')
            out.append(qn)
            q = qn
        return out

    def _straighten(self, q, p, yaw, label):
        out, tl = [], math.radians(self.args.relay_tilt)
        for t in np.linspace(0, 1, 21)[1:]:
            qn = self._ik_t(p, yaw, q, tilt=tl * (1 - t) + 1e-3)
            if qn is None or math.degrees(float(np.max(np.abs(qn - q)))) > self.args.max_step_jump:
                raise RelayFail(f'{label}: straightening stuck at {math.degrees(tl * (1 - t)):.0f} '
                                f'deg (J6 {math.degrees(q[5]):.0f})')
            out.append(qn)
            q = qn
        qn = self._ik_v(p, yaw, q)
        if qn is None or math.degrees(float(np.max(np.abs(qn - q)))) > self.args.max_step_jump:
            raise RelayFail(f'{label}: no exact vertical pose')
        if self._contacts(qn):
            raise RelayFail(f'{label}: collision when straightened')
        return out + [qn]

    def _grid(self, S, qS, yaw, goals, label, cap=None, rack_cost=False):
        """The tilted carry grid search (_grid_run) with the --relay-rack-pad copy on: the
        carry out of the shelf passes the rack panel end (11-27 sim: 5 mm = exactly the plan
        pad, 1 deg servo error hits it); the turn at the pull point (9 mm) cannot have more.
        rack_cost: --relay-rack-cost on (the carry out of the shelf only)."""
        gen = self._grid_run(S, qS, yaw, goals, label, cap, rack_cost)
        while True:                    # on only while the search itself runs, not between
            self._rl_rack_on = True    # the goals it yields (the caller's own checks)
            try:
                item = next(gen)
            except StopIteration:
                return
            finally:
                self._rl_rack_on = False
            yield item

    def _rack_near(self, q, pad):
        """The held tray grown by pad touches the shelf rack at q (a clearance probe, not a
        collision: only the RACK_PAD_ID copy, only RACK_PARTS count)."""
        from moveit_msgs.msg import RobotState
        from moveit_msgs.srv import GetStateValidity
        from sensor_msgs.msg import JointState
        rq = GetStateValidity.Request(group_name='arm')
        rq.robot_state = RobotState(
            joint_state=JointState(name=ARM_JOINTS + ['gripper_controller'],
                                   position=[float(v) for v in q] + [float(self.args.hold_grip)]),
            attached_collision_objects=[self._tray_attached(pad, RACK_PAD_ID)], is_diff=False)
        r = _wait(self._rl_sv.call_async(rq), 20.0)
        if r is None:
            raise Stop('check_state_validity: no answer')
        return any(RACK_PAD_ID in (c.contact_body_1, c.contact_body_2) and
                   ({c.contact_body_1, c.contact_body_2} - {RACK_PAD_ID}) <= RACK_PARTS
                   for c in r.contacts)

    def _rack_pen(self, q):
        """--relay-rack-cost: how many of its distances the held tray at q is closer to the
        shelf rack than (0 = farther than all). Biggest distance first: one probe when clear."""
        n = 0
        for pad in sorted((float(v) for v in (self.args.relay_rack_cost or ())), reverse=True):
            if not self._rack_near(q, pad):
                break
            n += 1
        return n

    def _grid_run(self, S, qS, yaw, goals, label, cap=None, rack_cost=False):
        """A* over the --relay-carry-z plane (2 cm grid, tool tilted <= --relay-tilt, tray
        held) from S toward the goals (heuristic: straight distance to the nearest goal not
        reached yet). A generator: yields (goal, joint path) as each goal is reached, so the
        caller stops as soon as one works out; ends when none is left / nothing reachable /
        cap points settled (self._rl_grid_capped = True).
        rack_cost (--relay-rack-cost / --relay-rack-cost-w, 11-27): an edge whose end has the
        tray closer to the shelf rack than k of the distances costs (1 + k * w) times its
        length: not refused (the start next to the rack must stay plannable), the search
        takes a way farther from the rack when there is one. Costs only grow, so the
        straight-distance heuristic stays admissible."""
        a, z = self.args, self.args.relay_carry_z
        rack_w = float(getattr(a, 'relay_rack_cost_w', 0.0) or 0.0) \
            if rack_cost and getattr(a, 'relay_rack_cost', None) else 0.0
        self._rl_grid_capped = False
        x0, x1, y0, y1 = a.relay_grid
        xs = np.round(np.arange(x0, x1 + 1e-9, 0.02), 3)
        ys = np.round(np.arange(y0, y1 + 1e-9, 0.02), 3)
        goals = [tuple(map(float, g)) for g in goals]
        nodes = [(float(x), float(y)) for x in xs for y in ys
                 if math.hypot(x, y) >= a.relay_min_r] + goals
        S = tuple(map(float, S))
        left, done = set(goals), set()

        def h(v):
            return min((math.dist(v, g) for g in left), default=0.0)
        if getattr(a, 'relay_grid_lazy', False):
            yield from self._grid_lazy(S, qS, yaw, goals, nodes, left, done, h, label, cap,
                                       rack_w)
            return
        best, qof, par, eq, pq = {S: 0.0}, {S: qS}, {}, {}, [(h(S), S)]
        while pq and left:
            self._check()
            _, u = heapq.heappop(pq)
            if u in done:
                continue
            done.add(u)
            if cap and len(done) > cap and u not in left:
                print(f'  relay {label}: grid capped at {cap} points (quick pass), next', flush=True)
                self._rl_grid_capped = True
                return
            d = best[u]
            if u in left:
                left.discard(u)
                path, v = [], u
                while v != S:
                    path = eq[v] + path
                    v = par[v]
                print(f'  relay {label}: grid {len(done)} points settled -> goal '
                      f'({u[0]:+.2f}, {u[1]:+.2f})', flush=True)
                yield u, path
                if not left:
                    return
                pq = [(best[v] + h(v), v) for _, v in pq]        # nearest goal changed
                heapq.heapify(pq)
            for v in nodes:
                dv = math.dist(u, v)
                if v in done or dv > 0.03 or dv < 1e-9 or d + dv >= best.get(v, 1e9):
                    continue
                qq, e, ok = qof[u], [], True
                for p in seg([u[0], u[1], z], [v[0], v[1], z]):
                    qn = self._ik_t(p, yaw, qq)
                    if qn is None or math.degrees(float(np.max(np.abs(qn - qq)))) > a.max_step_jump:
                        ok = False
                        break
                    e.append(qn)
                    qq = qn
                # every point of the edge (5 mm apart), not only its end: between two clear
                # grid points the tray edge can still graze the arm base (dense check)
                if not ok or any(self._contacts(qe) for qe in e[::-1]):
                    continue
                if rack_w:
                    dv *= 1.0 + rack_w * self._rack_pen(qq)
                    if d + dv >= best.get(v, 1e9):
                        continue
                best[v], qof[v], par[v], eq[v] = d + dv, qq, u, e
                heapq.heappush(pq, (best[v] + h(v), v))
        print(f'  relay {label}: grid {len(done)} points settled, '
              f'{len(left)}/{len(goals)} goals not reached', flush=True)

    def _grid_edge(self, u, v, qu, yaw):
        """One carry grid edge u -> v (tray held, tilted): IK every 5 mm from qu (no joint
        step over --max-step-jump) and every point collision checked. -> joint points or
        None."""
        a, z = self.args, self.args.relay_carry_z
        qq, e = qu, []
        for p in seg([u[0], u[1], z], [v[0], v[1], z]):
            qn = self._ik_t(p, yaw, qq)
            if qn is None or math.degrees(float(np.max(np.abs(qn - qq)))) > a.max_step_jump:
                return None
            e.append(qn)
            qq = qn
        # every point of the edge (5 mm apart), not only its end: between two clear grid
        # points the tray edge can still graze the arm base (dense check)
        if any(self._contacts(qe) for qe in e[::-1]):
            return None
        return e

    def _grid_lazy(self, S, qS, yaw, goals, nodes, left, done, h, label, cap, rack_w):
        """_grid_run with lazy edge checks (--relay-grid-lazy, 11-30): a neighbour goes into
        the queue at its straight length, its IK + collision check (_grid_edge) runs only
        when it comes out of the queue (before: every edge of every settled point, most of
        them never used; ~85 % of the plan time). A failed edge is dropped (the other ways
        into that point stay queued); the rack cost, known only after the IK, can only make
        an edge dearer: it goes back into the queue at its real cost. The same smallest
        cost as before; between ways of equal cost the one found first. Every edge on the
        path is checked exactly as before."""
        import itertools
        cnt = itertools.count()
        best, qof, par, eq = {}, {}, {}, {}
        # (f, g, v, tie, u, checked edge or None, joints at v)
        pq = [(h(S), 0.0, S, next(cnt), None, [], qS)]
        while pq and left:
            self._check()
            _, g, v, _, u, e, qv = heapq.heappop(pq)
            if v in done:
                continue
            if u is not None and qv is None:              # not checked yet
                e = self._grid_edge(u, v, qof[u], yaw)
                if e is None:
                    continue
                qv = e[-1]
                if rack_w:
                    g2 = best[u] + math.dist(u, v) * (1.0 + rack_w * self._rack_pen(qv))
                    if g2 > g + 1e-12:                    # dearer than queued: back in
                        heapq.heappush(pq, (g2 + h(v), g2, v, next(cnt), u, e, qv))
                        continue
            done.add(v)
            best[v], qof[v] = g, qv
            if u is not None:
                par[v], eq[v] = u, e
            if cap and len(done) > cap and v not in left:
                print(f'  relay {label}: grid capped at {cap} points (quick pass), next', flush=True)
                self._rl_grid_capped = True
                return
            if v in left:
                left.discard(v)
                path, w = [], v
                while w != S:
                    path = eq[w] + path
                    w = par[w]
                print(f'  relay {label}: grid {len(done)} points settled -> goal '
                      f'({v[0]:+.2f}, {v[1]:+.2f})', flush=True)
                yield v, path
                if not left:
                    return
                pq = [(t[1] + h(t[2]),) + t[1:] for t in pq]   # nearest goal changed
                heapq.heapify(pq)
            for w in nodes:
                dw = math.dist(v, w)
                if w in done or dw > 0.03 or dw < 1e-9:
                    continue
                heapq.heappush(pq, (g + dw + h(w), g + dw, w, next(cnt), v, None, None))
        print(f'  relay {label}: grid {len(done)} points settled, '
              f'{len(left)}/{len(goals)} goals not reached', flush=True)

    def _desk_keepout(self):
        """World boxes --relay-desk-clear high on the desk top (empty-arm OMPL moves keep
        that far above it), a --relay-desk-clear-r square around the arm base left out (the
        base / supports / lower links are there). [] = off."""
        from geometry_msgs.msg import Pose
        from moveit_msgs.msg import CollisionObject
        from shape_msgs.msg import SolidPrimitive
        a = self.args
        H, rb = a.relay_desk_clear, a.relay_desk_clear_r
        if H <= 0:
            return []
        if getattr(self, '_desk_geo', None) is None:
            self._desk_geo = self._desk()
        c, sz, dy, top = self._desk_geo
        Ri = rot_z(-dy)[:2, :2]
        b = Ri @ (np.zeros(2) - c)                      # the arm base in the desk frame
        x0, x1, y0, y1 = -sz[0] / 2, sz[0] / 2, -sz[1] / 2, sz[1] / 2
        ex0, ex1, ey0, ey1 = b[0] - rb, b[0] + rb, b[1] - rb, b[1] + rb
        rects = [(x0, min(ex0, x1), y0, y1), (max(ex1, x0), x1, y0, y1),
                 (max(ex0, x0), min(ex1, x1), y0, min(ey0, y1)),
                 (max(ex0, x0), min(ex1, x1), max(ey1, y0), y1)]
        o = CollisionObject()
        o.id, o.header.frame_id, o.operation = 'relay_desk_keepout', 'base', CollisionObject.ADD
        R = rot_z(dy)[:2, :2]
        qz, qw = math.sin(dy / 2), math.cos(dy / 2)
        for u0, u1, v0, v1 in rects:
            if u1 - u0 < 1e-3 or v1 - v0 < 1e-3:
                continue
            m = c + R @ np.array([(u0 + u1) / 2, (v0 + v1) / 2])
            p = Pose()
            p.position.x, p.position.y, p.position.z = float(m[0]), float(m[1]), float(top + H / 2)
            p.orientation.z, p.orientation.w = float(qz), float(qw)
            o.primitives.append(SolidPrimitive(type=SolidPrimitive.BOX,
                                               dimensions=[u1 - u0, v1 - v0, H]))
            o.primitive_poses.append(p)
        return [o] if o.primitives else []

    def _ompl(self, qa, qb, label, grip=None):
        """Empty arm qa -> qb: OMPL kept --relay-desk-clear above the desk top (start / goal
        inside that layer, or no way: WARNING, then without it, as before)."""
        keep = self._desk_keepout()
        if keep:
            self._scene(world=keep)
            try:
                return self._ompl_raw(qa, qb, label, grip)
            except RelayFail as e:
                self.say(f'WARNING: {label}: no way {self.args.relay_desk_clear * 100:.0f} cm '
                         f'over the desk ({e}): planned without that margin')
            finally:
                self._remove_world('relay_desk_keepout')
        return self._ompl_raw(qa, qb, label, grip)

    def _ompl_raw(self, qa, qb, label, grip=None):
        """Empty arm qa -> qb (OMPL, gripper open / grip), re-checked every 2 deg."""
        from moveit_msgs.msg import Constraints, JointConstraint, RobotState
        from moveit_msgs.srv import GetMotionPlan
        from sensor_msgs.msg import JointState
        a = self.args
        for k in range(6):
            self._check()
            rq = GetMotionPlan.Request()
            r = rq.motion_plan_request
            r.start_state = RobotState(joint_state=JointState(
                name=ARM_JOINTS + ['gripper_controller'],
                position=[float(v) for v in qa] +
                [float(a.grasp_open if grip is None else grip)]))
            r.group_name, r.num_planning_attempts, r.allowed_planning_time = 'arm', 5, 10.0
            r.max_velocity_scaling_factor = r.max_acceleration_scaling_factor = 0.3
            r.goal_constraints = [Constraints(joint_constraints=[
                JointConstraint(joint_name=j, position=float(v), tolerance_above=0.005,
                                tolerance_below=0.005, weight=1.0) for j, v in zip(ARM_JOINTS, qb)])]
            res = _wait(self._rl_plan.call_async(rq), 40.0)
            if res is None or res.motion_plan_response.error_code.val != 1:
                continue
            jt = res.motion_plan_response.trajectory.joint_trajectory
            idx = [list(jt.joint_names).index(j) for j in ARM_JOINTS]
            pts = [np.array(p.positions)[idx] for p in jt.points]
            dense = []
            for u, v in zip(pts, pts[1:]):
                m = max(1, int(math.degrees(float(np.max(np.abs(v - u)))) / 2))
                dense += [u + (v - u) * t for t in np.linspace(0, 1, m + 1)[1:]]
            if any(self._contacts(q, held=False, grip=grip) for q in dense):
                continue
            return dense + [np.asarray(qb, float)]
        raise RelayFail(f'{label}: no collision-free OMPL path')

    # ------------------------------------------------------------------ planning
    def _box_yaw_late(self, y):
        """True: tool yaw y (base frame) lies in --relay-box-yaw-late [lo, hi] deg: tried
        after the other one (not dropped)."""
        band = list(getattr(self.args, 'relay_box_yaw_late', None) or [])
        if len(band) < 2:
            return False
        d = math.degrees(math.remainder(y, 2 * math.pi))
        return band[0] <= d <= band[1]

    def _yaws(self, lr_yaw):
        """Tool yaws that pinch the handle with tray L -> R lr_yaw (fingers either way)."""
        y = lr_yaw + math.radians(self.args.grip_yaw_offset)
        return [math.remainder(y, 2 * math.pi), math.remainder(y + math.pi, 2 * math.pi)]

    def _d11_nominal_for(self, d11):
        """The D11 nominal for --d11-correct: self._d11_nominal (xy / L->R from the D11
        reference or layout, set by n) at the measured height, when the measured tray is
        off it by more than 0.3 mm / 0.2 deg and at most --d11-correct-max. Else None (the
        plan goes from the measured pose as before)."""
        a = self.args
        n = getattr(self, '_d11_nominal', None)
        if n is None or not getattr(a, 'd11_correct', False):
            return None
        h, hn = np.asarray(d11['h'], float), np.asarray(n['h'], float)
        dxy = float(np.linalg.norm(h[:2] - hn[:2]))
        # the tray is symmetric about its handle: L->R mod 180
        dyaw = abs(math.degrees(math.remainder(float(d11['lr']) - float(n['lr']), math.pi)))
        lim_xy, lim_yaw = a.d11_correct_max
        if dxy < 3e-4 and dyaw < 0.2:
            return None
        if dxy > lim_xy or dyaw > lim_yaw:
            print(f'  relay D11: tray {dxy * 1000:.1f} mm / {dyaw:.1f} deg off the nominal '
                  f'(> --d11-correct-max): planned from where it is', flush=True)
            return None
        lr = float(d11['lr']) + math.remainder(float(n['lr']) - float(d11['lr']), math.pi)
        return dict(h=np.array([hn[0], hn[1], h[2]]), lr=lr)

    def _d11_shift(self, meas, nom, y0, qd_nom, q_up_nom, tag):
        """--d11-correct: approach / grasp / lift at the measured tray (tool yaw y0 + the
        yaw difference, the IK branch next to the nominal grasp qd_nom), then held over to
        the nominal lifted pose (straight at that height, then the small turn) ending at
        q_up_nom, where the nominal way goes on. -> (approach, lift, shift) or RelayFail."""
        a = self.args
        hm, hn = np.asarray(meas['h'], float), np.asarray(nom['h'], float)
        dy = math.remainder(float(meas['lr']) - float(nom['lr']), math.pi)
        ym = y0 + dy
        pg, pa = hm - [0, 0, a.grasp_depth], hm + [0, 0, a.approach_above]
        pan = hn + [0, 0, a.approach_above]
        surf = hm[2] - a.tray_height
        qd = self._ik_v(pg, ym, qd_nom)
        if qd is None or math.degrees(float(np.max(np.abs(qd - qd_nom)))) > 15.0:
            raise RelayFail(f'{tag}: D11 correction: no grasp pose next to the nominal one')
        if self._contacts(qd, held=False):
            raise RelayFail(f'{tag}: D11 correction: grasp pose collides')
        up = self._chain(qd, seg(pg, pa), ym, held=False, label=f'{tag}: approach (measured)')
        approach = up[::-1] + [qd]
        lift = self._chain(qd, seg(pg, pa), ym, surfaces=[(surf, D11_ON)],
                           label=f'{tag}: lift (measured)')
        shift = self._chain(lift[-1], seg(pa, pan, 0.002), ym, label=f'{tag}: over to the nominal')
        q = shift[-1]
        if abs(dy) > 1e-4:
            shift += self._turn(q, pan, ym, y0, False, f'{tag}: turn to the nominal')
        qe = shift[-1]
        off = math.degrees(float(np.max(np.abs(qe - q_up_nom))))
        if off > 1.0:     # another IK solution there: no joint-space jump, plan as before
            raise RelayFail(f'{tag}: D11 correction ends {off:.1f} deg from the nominal way')
        shift.append(np.asarray(q_up_nom, float))
        print(f'  relay D11 correction: tray {np.linalg.norm(hm[:2] - hn[:2]) * 1000:.1f} mm / '
              f'{math.degrees(dy):+.1f} deg off the nominal: grasped there, lifted, moved over '
              f'(+{len(shift)} poses)', flush=True)
        return approach, lift, shift

    def plan_leg_a(self, d11, desk=None):
        """D11 -> desk spot. d11 = dict(h=handle top xyz, lr=tray L -> R yaw).
        desk: the tray as it stands on the desk (measured: j part 2): that one spot, the
        turn ends at its tool yaw (any turn angle) instead of +-90 and a desk spot grid.
        A generator: yields dict(steps, spot, yc, q_up, q_rel) for every desk spot that
        works from D11 (q_up: empty arm over the tray on the desk), spots within 5 cm of
        one in self._rl_bad_spots (desk -> TurtleBot failed there) skipped; RelayFail
        when none is left."""
        a = self.args
        # --d11-correct (n): the tray off the D11 nominal (reference xy / yaw, measured
        # height) by <= --d11-correct-max: everything planned from the nominal; the real
        # tray grasped where it is, lifted, then moved over the nominal grasp point (same
        # height) -> the rest is the nominal way (clearances as for a centred tray)
        meas = d11
        nom = self._d11_nominal_for(d11) if desk is None else None
        if nom is not None:
            d11 = nom
        h = np.asarray(d11['h'], float)
        surf = h[2] - a.tray_height
        pg, pa = h - [0, 0, a.grasp_depth], h + [0, 0, a.approach_above]
        desk_tip = self._desk_tip()
        zc = a.relay_carry_z
        why = []
        rad = h[:2] / max(1e-6, np.linalg.norm(h[:2]))
        perp = np.array([rad[1], -rad[0]])
        # out of the shelf: 2 cm sideways (either way, or not), then straight toward the base
        # to --relay-pull-r, then up to the carry height
        pulls = [(s, rad * a.relay_pull_r + perp * s) for s in (0.02, -0.02, 0.0)]
        for flip in (True, False):
            for y0 in self._yaws(d11['lr']):
                tag = f"D11 {'reversed' if flip else 'normal'} arm, tool yaw {math.degrees(y0):.0f}"
                qds = self._ik_many(pg, y0, flip, self.args.relay_grasp_tries)
                if not qds:
                    why.append(f'{tag}: no grasp pose')
                    continue
                # several grasp poses (IK branches): one whose pull out hits the rack /
                # itself is not the only way
                for gi, qd in enumerate(qds):
                    try:
                        up = self._chain(qd, seg(pg, pa), y0, held=False, label=f'{tag}: approach')
                        approach = up[::-1] + [qd]          # from over the handle (start point) down
                        lift = self._chain(qd, seg(pg, pa), y0, surfaces=[(surf, D11_ON)],
                                           label=f'{tag}: lift')
                        shift = None
                        if nom is not None:
                            approach, lift, shift = self._d11_shift(meas, d11, y0, qd, lift[-1], tag)
                    except RelayFail as e:
                        why.append(str(e))
                        continue
                    for side, pu in pulls:
                        p1 = np.array([pa[0] + perp[0] * side, pa[1] + perp[1] * side, pa[2]])
                        P = np.array([pu[0], pu[1], zc])
                        try:
                            pull = self._chain(lift[-1], seg(pa, p1) + seg(p1, [pu[0], pu[1], pa[2]]) +
                                               seg([pu[0], pu[1], pa[2]], P), y0, label=f'{tag}: pull out')
                        except RelayFail as e:
                            why.append(str(e))
                            continue
                        if desk is None:
                            turns = (90.0, -90.0)
                        else:
                            turns = tuple(math.degrees(math.remainder(yd - y0, 2 * math.pi))
                                          for yd in self._yaws(desk['lr']))
                        for turn in turns:
                            yc = y0 + math.radians(turn)
                            try:
                                tq = self._turn(pull[-1], P, y0, yc, False, f'{tag}: turn {turn:+.0f}')
                            except RelayFail as e:
                                why.append(str(e))
                                continue
                            spots = self.desk_spots(yc) if desk is None else \
                                [(float(desk['h'][0]), float(desk['h'][1]))]
                            if not spots:
                                why.append(f'{tag}: turn {turn:+.0f}: no spot candidate on the desk')
                                continue
                            reached = set()
                            for s, path in self._grid(P[:2], tq[-1], yc, spots, f'{tag} turn {turn:+.0f}',
                                                      rack_cost=True):
                                reached.add(s)
                                if any(math.dist(s, b) < 0.05 for b in self._rl_bad_spots):
                                    continue
                                ps_ = np.array([s[0], s[1], zc])
                                pd = np.array([s[0], s[1], desk_tip])
                                try:
                                    q = (path or tq)[-1]
                                    st = self._straighten(q, ps_, yc, f'spot {s}')
                                    down = self._chain(st[-1], seg(ps_, pd, 0.003), yc,
                                                       surfaces=[(self._desk_geo[3], self._desk_on())],
                                                       label=f'spot {s}: down')
                                    upe = self._chain(down[-1], seg(pd, ps_), yc, held=False,
                                                      label=f'spot {s}: empty up')
                                except RelayFail as e:
                                    why.append(str(e))
                                    continue
                                # in empty along the way the tray comes out (fingers closed),
                                # opened over the handle
                                enter = pull[::-1] + ((shift[::-1] + [lift[-1]]) if shift else []) + \
                                    [approach[0]]
                                steps = [('traj', enter, ('in over the handle on D11 (fingers closed)',
                                                          'out of the shelf (fingers closed)')),
                                         ('fingers', (CLOSED, a.grasp_open),
                                          ('open over the handle', 'close for the way out')),
                                         ('traj', approach[1:], ('down to the handle on D11', 'up from D11')),
                                         ('grasp', None, ('close: tray from D11', 'open: tray on D11')),
                                         ('traj', lift + (shift or []) + pull,
                                          ('lift, pull out of the shelf, up',
                                           'down, into the shelf, put down')),
                                         ('traj', tq, (f'turn the tray {turn:+.0f}', f'turn the tray {-turn:+.0f}')),
                                         ('traj', path, ('carry (tilted) to the desk spot',
                                                             'carry (tilted) to the shelf')),
                                         ('traj', st + down, ('straighten, put down on the desk',
                                                              'lift off the desk, tilt')),
                                         ('release', None, ('open: tray on the desk', 'close: tray from the desk')),
                                         ('traj', upe, ('empty hand up', 'empty hand down to the tray'))]
                                print(f'  relay leg A: {tag}, pull to ({pu[0]:+.3f}, {pu[1]:+.3f}), turn '
                                      f'{turn:+.0f}, desk spot ({s[0]:+.2f}, {s[1]:+.2f})', flush=True)
                                yield dict(steps=steps, spot=np.array(s), yc=yc, q_up=upe[-1],
                                           q_rel=down[-1])
                            why += [f'{tag}: turn {turn:+.0f}: spot {t} not reached tilted'
                                    for t in spots if t not in reached]
        raise RelayFail('D11 <-> desk: no way\n    ' + '\n    '.join(why[-12:]))

    def _desk_lift(self, qn, pd, s, yg, tag, why):
        """The tray at the desk spot s (tips at pd, grasp joints qn) up to the carry height:
        straight up; a far tray (straight up -> no IK / wrist branch jump near the reach
        limit) instead lifted only --relay-low-lift, pulled --relay-low-pull toward the base
        at that height, then up (user 11-26: trays at ~28-30 cm). The empty hand: straight up
        over the tray, as high as it goes (the arm switch ends there).
        -> (lift joints, empty-hand-up joints, carry point over the end) or RelayFail."""
        a = self.args
        zc = a.relay_carry_z
        surf = [(self._desk_geo[3], self._desk_on())]
        top = np.array([s[0], s[1], zc])
        try:
            lift = self._chain(qn, seg(pd, top), yg, surfaces=surf, label=f'{tag}: lift')
            upe = self._chain(qn, seg(pd, top), yg, held=False, label=f'{tag}: empty')
            return lift, upe, top
        except RelayFail as e:
            first = e
        r = float(np.hypot(s[0], s[1]))
        u = np.array([s[0], s[1], 0.0]) / max(r, 1e-9)
        low = pd + [0.0, 0.0, a.relay_low_lift]
        for pull in a.relay_low_pull:
            if pull <= 0 or r - pull < 0.15:
                continue
            p2l = low - u * pull
            p2 = np.array([p2l[0], p2l[1], zc])
            try:
                l1 = self._chain(qn, seg(pd, low), yg, surfaces=surf, label=f'{tag}: low lift')
                l2 = self._chain(l1[-1], seg(low, p2l), yg, surfaces=surf,
                                 label=f'{tag}: pull {pull * 100:.0f} cm in')
                l3 = self._chain(l2[-1], seg(p2l, p2), yg, surfaces=surf, label=f'{tag}: up')
            except RelayFail as e:
                why.append(str(e))
                continue
            upe = None
            for hu in (zc - pd[2], 0.08, a.approach_above + 0.02):
                try:
                    upe = self._chain(qn, seg(pd, pd + [0.0, 0.0, hu]), yg, held=False,
                                      label=f'{tag}: empty up {hu * 100:.0f} cm')
                    break
                except RelayFail as e:
                    why.append(str(e))
            if upe is None:
                continue
            print(f'  relay {tag}: far desk tray ({r * 1000:.0f} mm): lifted '
                  f'{a.relay_low_lift * 100:.0f} cm, pulled {pull * 100:.0f} cm in, then up',
                  flush=True)
            return l1 + l2 + l3, upe, p2
        raise first

    def plan_leg_b(self, A, bot, q_from):
        """Desk spot -> TurtleBot box. bot = dict(h=handle top xyz in the box, lr=L -> R).
        q_from: empty arm now (over the desk tray). -> dict(steps)."""
        a = self.args
        s, yc = A['spot'], A['yc']
        desk_tip = self._desk_tip()
        zc = a.relay_carry_z
        ps_, pd = np.array([s[0], s[1], zc]), np.array([s[0], s[1], desk_tip])
        h = np.asarray(bot['h'], float)
        surf = h[2] - a.tray_height
        G = (float(h[0]), float(h[1]))
        pput = h - [0, 0, a.grasp_depth - a.place_drop]
        why, dead = [], set()
        # pass 1 (--relay-grid-budget): only the turn at the desk spot, every grid search
        # capped: a tool yaw that cannot reach the box (J6 limit) no longer costs a whole
        # grid search before the one that works; pass 2: everything, no cap (as before)
        passes = [(True, b) for b in a.relay_grid_budget if b > 0] + [(False, None)]
        for quick, cap in passes:
            for gflip in (math.pi, 0.0):
                yg = math.remainder(yc + gflip, 2 * math.pi)
                tag = f'regrasp {math.degrees(gflip):.0f}'
                qn = self._ik_any(pd, yg, False)
                if qn is None:
                    why.append(f'{tag}: no normal grasp at the desk spot')
                    continue
                try:
                    lift, upe, ps_ = self._desk_lift(qn, pd, s, yg, tag, why)
                except RelayFail as e:
                    why.append(str(e))
                    continue
                # the box yaw needing the smaller turn first (the other one runs J6 to its
                # limit); a box tool yaw in --relay-box-yaw-late last (11-30: real 50 and sim
                # 20 tries there, none worked, each cost a capped grid search ~16 s)
                for yb in sorted(self._yaws(bot['lr']),
                                 key=lambda y: (self._box_yaw_late(y),
                                                abs(math.remainder(y - yg, 2 * math.pi)))):
                    if quick and self._box_yaw_late(yb):
                        continue                     # late yaws: the full (last) pass only
                    d = math.remainder(yb - yg, 2 * math.pi)
                    tb = f'{tag}, box tool yaw {math.degrees(yb):.0f}'
                    yb = yg + d
                    ok = False
                    key = (gflip, round(yb, 3))
                    bkey = (round(float(s[0]), 3), round(float(s[1]), 3)) + key
                    box_dead = self.__dict__.setdefault('_rl_box_dead', set())
                    if bkey in box_dead:
                        continue                     # reached the box before, no way down
                    reached = False
                    for pre, tq, path, where in self._turn_ways(lift[-1], ps_, yg, yb, G, tb, why,
                                                                 quick, key in dead, cap):
                        q = (path or tq)[-1]
                        reached = True
                        # putting it in the box: the centre first; no way down there -> up to
                        # --relay-place-shift off it (toward the base first), from over the box
                        # shifted spots only in the last (full) pass: costly, rarely needed
                        for off in self._place_offsets(G, bot.get('place', False) and not quick):
                            Go = (G[0] + off[0], G[1] + off[1])
                            ho = h + [off[0], off[1], 0.0]
                            pputo = pput + [off[0], off[1], 0.0]
                            otag = '' if not any(off) else \
                                f' ({off[0] * 1000:+.0f}, {off[1] * 1000:+.0f}) mm off the box centre'
                            try:
                                shift = [] if not any(off) else self._chain(
                                    q, seg([G[0], G[1], zc], [Go[0], Go[1], zc]), yb, tilt=True,
                                    label=f'{tb}: over the box{otag}')
                            except RelayFail as e:
                                why.append(str(e))
                                continue
                            q2 = shift[-1] if shift else q
                            for hs in (0.08, 0.05, 0.02):
                                pz = ho + [0, 0, hs]
                                try:
                                    dsc = shift + self._chain(q2, seg([Go[0], Go[1], zc], pz), yb, tilt=True,
                                                              label=f'{tb}{otag}: tilted descent to +{hs * 100:.0f} cm')
                                    st = self._straighten(dsc[-1], pz, yb, f'{tb}{otag}: +{hs * 100:.0f} cm')
                                    down = self._chain(st[-1], seg(pz, pputo, 0.003), yb,
                                                       surfaces=[(surf, BOX_ON)],
                                                       label=f'{tb}{otag}: into the box')
                                    out = self._chain(down[-1], seg(pputo, ho + [0, 0, a.approach_above]),
                                                      yb, held=False, label=f'{tb}{otag}: up out of the box')
                                    ok = True
                                    break
                                except RelayFail as e:
                                    why.append(str(e))
                            if ok:
                                if any(off):
                                    self.say(f'relay: the box centre has no way down: placed{otag}')
                                break
                        if ok:
                            break
                    if quick and self._rl_spot_dead:
                        dead.add(key)                # no need to try the desk spot turn again
                    if reached and not ok and not quick:
                        box_dead.add(bkey)           # over the box but no way down: not again
                        print(f'  relay {tb}: over the box, no way down into it (centre / '
                              'shifted): not tried again', flush=True)
                    if not ok:
                        continue
                    # the empty arm switch with the tray on the desk as an obstacle
                    self._scene(world=[self._tray_world(A['q_rel'], TMP_ID)])
                    try:
                        sw = self._ompl(q_from, upe[-1], 'arm switch over the desk tray', grip=CLOSED)
                    except RelayFail as e:
                        why.append(str(e))
                        continue
                    finally:
                        self._remove_world(TMP_ID)
                    # the arm switch with the fingers closed (more room over the desk tray),
                    # opened over it again before going down
                    steps = [('fingers', (a.grasp_open, CLOSED), ('close for the arm switch',
                                                                  'open over the tray on the desk')),
                             ('traj', sw, ('arm switch (empty, fingers closed, over the tray on the desk)',
                                           'arm switch back (empty, fingers closed, over the tray on the desk)')),
                             ('fingers', (CLOSED, a.grasp_open), ('open over the tray on the desk',
                                                                  'close for the arm switch back')),
                             ('traj', upe[::-1][1:] + [qn], (f'down to the tray (fingers turned '
                                                             f'{math.degrees(gflip):.0f})', 'empty hand up')),
                             ('grasp', None, ('close: tray from the desk', 'open: tray on the desk')),
                             ('traj', lift, ('lift off the desk', 'put down on the desk')),
                             ('traj', pre, (f'carry (tilted) to the turn point {where}',
                                            'carry (tilted) to the desk spot')),
                             ('traj', tq, (f'turn the tray {math.degrees(d):+.0f} {where}',
                                           f'turn the tray {-math.degrees(d):+.0f} {where}')),
                             ('traj', path, ('carry (tilted) over the TurtleBot',
                                             'carry (tilted) to the ' + ('turn point' if pre else 'desk spot'))),
                             ('traj', dsc + st + down, ('lower tilted, straighten, into the box',
                                                        'lift out of the box, tilt, up')),
                             ('release', None, ('open: tray in the box', 'close: tray from the box')),
                             ('traj', out, ('empty hand up', 'down to the handle in the box')),
                             # closed before the arm moves on (j / r backwards: comes closed,
                             # opened here over the handle)
                             ('fingers', (a.grasp_open, CLOSED), ('close over the box',
                                                                  'open over the handle in the box'))]
                    print(f'  relay leg B: {tb}, turned {where}, straightened at +{hs * 100:.0f} cm',
                          flush=True)
                    return dict(steps=steps, yb=yb)
        raise RelayFail('desk <-> TurtleBot: no way\n    ' + '\n    '.join(why[-12:]))

    def _place_offsets(self, G, place):
        """Where in the box: the centre, then (placing only) points --relay-place-shift off
        it (each distance in turn, e.g. 5 then 10 mm), toward the arm base first, then
        diagonally, sideways, away: [(dx, dy)]."""
        out = [(0.0, 0.0)]
        if not place:
            return out
        r = math.hypot(*G)
        ui = (-G[0] / r, -G[1] / r) if r > 1e-6 else (-1.0, 0.0)   # toward the base
        up = (-ui[1], ui[0])
        for d in self.args.relay_place_shift:
            if d <= 0:
                continue
            k = d / math.sqrt(2)
            out.append((ui[0] * d, ui[1] * d))
            out += [((ui[0] + up[0] * b) * k, (ui[1] + up[1] * b) * k) for b in (1, -1)]
            out += [(up[0] * d * b, up[1] * d * b) for b in (1, -1)]
            out += [((-ui[0] + up[0] * b) * k, (-ui[1] + up[1] * b) * k) for b in (1, -1)]
            out.append((-ui[0] * d, -ui[1] * d))
        return out

    def box_shift_max(self, h, lr):
        """Placing: how far the tray (handle midpoint h, L -> R yaw lr, body --relay-tray) can
        go from h straight toward the arm base axis and stay inside the TurtleBot box with
        --bot-place-wall to its walls (box = self.bot marker pose + --bot-box-offset, inner
        size from place_scene --box-inner). Works for any tray size / box direction.
        -> (s_max [m], text) ; s_max < 0: not inside even at h."""
        from mycobot_tasks import place_scene as ps
        a, b = self.args, self.bot
        Lb, Wb = ps.parse(shlex.split(a.scene_args) + list(self.bot_extra)).box_inner[:2]
        yb = float(b['yaw'])
        cb, sb = math.cos(yb), math.sin(yb)
        off = a.bot_box_offset
        centre = np.asarray(b['p'][:2], float) + np.array([cb * off[0] - sb * off[1],
                                                           sb * off[0] + cb * off[1]])
        to_box = lambda v: np.array([cb * v[0] + sb * v[1], -sb * v[0] + cb * v[1]])  # noqa: E731
        L, W = a.relay_tray[:2]                # across the bar (fingers), along the bar (L -> R)
        d = lr - yb                            # L -> R direction in the box frame
        half = np.array([abs(math.cos(d)) * W / 2 + abs(math.sin(d)) * L / 2,
                         abs(math.sin(d)) * W / 2 + abs(math.cos(d)) * L / 2])
        free = np.array([Lb / 2, Wb / 2]) - half - a.bot_place_wall
        o = to_box(np.asarray(h[:2], float) - centre)        # tray centre in the box frame
        r = math.hypot(float(h[0]), float(h[1]))
        v = to_box(-np.asarray(h[:2], float) / max(r, 1e-9))  # toward the base, box frame
        s_max = math.inf
        for k in range(2):
            if abs(o[k]) > free[k]:
                s_max = min(s_max, -1.0)
            elif v[k] > 1e-9:
                s_max = min(s_max, (free[k] - o[k]) / v[k])
            elif v[k] < -1e-9:
                s_max = min(s_max, (free[k] + o[k]) / -v[k])
        txt = (f'box {Lb * 100:.0f} x {Wb * 100:.0f} cm, tray {half[0] * 200:.0f} x '
               f'{half[1] * 200:.0f} cm in it, wall gap >= {a.bot_place_wall * 1000:.0f} mm')
        return s_max, txt

    def relay_check_box_r(self, h, what, place=False, lr=None):
        """The TurtleBot box (place spot / tray in it) within --bot-r-range of the arm base
        axis? Placing (place=True, lr = tray L -> R yaw) farther than --bot-place-r: the tray
        goes toward the base inside the box to --bot-place-r, as far as the box walls allow
        (box_shift_max: box direction + tray size, --bot-place-wall left).
        Else Stop at once (no planning: out there it fails after minutes). -> h (moved)."""
        a = self.args
        lo, hi = a.bot_r_range
        h = np.asarray(h, float)
        r = math.hypot(float(h[0]), float(h[1]))
        rng = f'{lo * 1000:.0f}..{hi * 1000:.0f} mm'
        if not place and lo <= r <= hi:
            self.say(f'{what} {r * 1000:.0f} mm from the arm base (ok: {rng})')
            return h
        rt = a.bot_place_r                  # placing: the tray handle no farther than this
        if place and lo <= r <= rt:
            self.say(f'{what} {r * 1000:.0f} mm from the arm base (ok: {rng})')
            return h
        if place and r > rt:
            need = r - rt
            if lr is None or self.bot is None:
                s_max, txt = 0.0, 'box pose unknown'
            else:
                s_max, txt = self.box_shift_max(h, lr)
            if need <= s_max:
                out = h.copy()
                out[:2] = h[:2] * (rt / r)
                self.say(f'{what} {r * 1000:.0f} mm from the arm base: the tray put '
                         f'{need * 1000:.0f} mm toward the arm base inside the box (up to '
                         f'{s_max * 1000:.0f} mm possible: {txt}), at {rt * 1000:.0f} mm '
                         f'({out[0] * 1000:.0f}, {out[1] * 1000:.0f}) mm (r picks it up there)')
                return out
            hi2 = rt + max(0.0, s_max)
            raise Stop(f'{what} {r * 1000:.1f} mm from the arm base: the tray must go '
                       f'{need * 1000:.0f} mm toward the base inside the box to {rt * 1000:.0f} mm, '
                       f'the walls allow {max(0.0, s_max) * 1000:.0f} mm ({txt}): move the Burger '
                       f'{(r - hi2) * 1000:.0f} mm closer (not planned)')
        move = (f'move the Burger {(r - hi) * 1000:.0f} mm closer' if r > hi else
                f'move the Burger {(lo - r) * 1000:.0f} mm farther away')
        raise Stop(f'{what} {r * 1000:.1f} mm from the arm base, outside {rng}: {move} '
                   '(not planned)')

    def _turn_ways(self, q0, ps_, yg, yb, G, tb, why, quick=False, skip_spot=False, cap=None):
        """Desk spot (lifted to the carry height, tool yaw yg, arm at q0) -> over the box G
        with the tool at yb: where the tray is turned. First right at the desk spot (short);
        a desk spot near the arm base sweeps the 15 cm tray over the base there, so then
        carried unturned (tilted grid) to a turn point farther out, 35 / 70 % of the way
        to the box or over the box itself, turned there, carried on.
        A generator: yields (pre, turn, post, where) joint paths; failures into why.
        quick: only the turn at the desk spot, the grid capped at cap points;
        self._rl_spot_dead = that way is impossible (turn blocked / grid exhausted, not
        capped). skip_spot: leave the desk spot turn out (known dead)."""
        a, zc = self.args, self.args.relay_carry_z
        d = math.degrees(yb - yg)
        cap = cap if quick else None
        self._rl_spot_dead = False
        if not skip_spot:
            try:
                tq = self._turn(q0, ps_, yg, yb, True, f'{tb}: turn {d:+.0f} at the desk spot')
                post = next((p for _, p in self._grid(ps_[:2], tq[-1], yb, [G], tb, cap)), None)
                if post is None:
                    why.append(f'{tb}: the box not reached tilted')
                    self._rl_spot_dead = not self._rl_grid_capped
                else:
                    yield [], tq, post, 'at the desk spot'
            except RelayFail as e:
                why.append(str(e))
                self._rl_spot_dead = True
        if quick:
            return
        S, Gv = np.asarray(ps_[:2], float), np.asarray(G, float)
        cands = [tuple(np.round(S + (Gv - S) * f, 3)) for f in (0.35, 0.7)] + [tuple(map(float, G))]
        for T, pre in self._grid(ps_[:2], q0, yg, cands, f'{tb} unturned'):
            q1 = (pre or [q0])[-1]
            P = np.array([T[0], T[1], zc])
            where = 'over the box' if math.dist(T, G) < 1e-6 else f'at ({T[0]:+.2f}, {T[1]:+.2f})'
            try:
                tq = self._turn(q1, P, yg, yb, True, f'{tb}: turn {d:+.0f} {where}')
            except RelayFail as e:
                why.append(str(e))
                continue
            if math.dist(T, G) < 1e-6:
                post = []
            else:
                post = next((p for _, p in self._grid(T, tq[-1], yb, [G], f'{tb} turned')), None)
                if post is None:
                    why.append(f'{tb}: turned {where}, the box not reached tilted')
                    continue
            yield pre, tq, post, where

    def relay_verify(self, steps, title, start_tray=True):
        """Every planned path checked again densely (joints <= 1 deg apart), as it will run:
        the tray attached while held, standing in the world where it was put down (and,
        start_tray, where it stands before the first grasp). Once as planned (any contact
        -> Stop) and once with the tray grown by --relay-pad (contacts there = less than
        that clearance: reported). -> list of the close spots."""
        a = self.args
        H = a.relay_tray[2]
        t0 = time.monotonic()
        first_grasp = next(i for i, (k, *_) in enumerate(steps) if k == 'grasp')
        q_g = next(d[-1] for k, d, _ in reversed(steps[:first_grasp]) if k == 'traj' and d)
        res = {}
        # the empty gripper opening at the start: before the first fingers step (no tray
        # taken / put before it), else --grasp-open
        fw0 = a.grasp_open
        for k, d, _ in steps:
            if k in ('grasp', 'release'):
                break
            if k == 'fingers':
                fw0 = d[0]
                break
        for pad in (0.0, a.relay_pad):
            held, prev, bad, fw = False, None, [], fw0
            tray_top = None
            if start_tray:
                self._scene(world=[self._tray_world(q_g, TRAY_ID, pad)])
                tray_top = self._rl_arm.fk(q_g)[2, 3] - self._tip_to_bottom() + H
            try:
                for kind, data, (label, _) in steps:
                    self._check()
                    if kind == 'grasp':
                        held, tray_top = True, None
                        self._remove_world(TRAY_ID)
                        continue
                    if kind == 'fingers':
                        fw = data[1]
                        continue
                    if kind == 'release':
                        held, fw = False, a.grasp_open
                        self._scene(world=[self._tray_world(prev, TRAY_ID, pad)])
                        tray_top = self._rl_arm.fk(prev)[2, 3] - self._tip_to_bottom() + H
                        continue
                    if not data:
                        continue
                    pts = ([prev] if prev is not None else []) + list(data)
                    dense = [pts[0]]
                    for u, v in zip(pts, pts[1:]):
                        m = max(1, int(math.ceil(math.degrees(float(np.max(np.abs(v - u)))))))
                        dense += [u + (v - u) * t for t in np.linspace(0, 1, m + 1)[1:]]
                    hit = {}
                    for q in dense:
                        touch = self._touching(q, self._rl_surfaces) if held else ()
                        # pad 0 = real contacts only; the near report also the base pad
                        for pr in self._contacts(q, held, touch, pad,
                                                 None if held else tray_top, grip=fw,
                                                 base_pad=pad > 0):
                            hit[pr] = hit.get(pr, 0) + 1
                    if hit:
                        bad.append((label, len(dense), hit))
                    prev = data[-1]
            finally:
                self._remove_world(TRAY_ID)
            res[pad] = bad
        if res[0.0]:
            raise Stop(f'{title}: COLLISION in the dense check (nothing moved):\n' + '\n'.join(
                f'  {lb}: {sum(h.values())} of {n} poses, {sorted(h)[:3]}' for lb, n, h in res[0.0]))
        near = res[a.relay_pad]
        self.say(f'{title}: dense collision check OK ({time.monotonic() - t0:.0f} s)' +
                 ('' if not near else f'; closer than {a.relay_pad * 1000:.0f} mm in '
                  f'{len(near)} paths:'))
        for lb, n, h in near:
            print(f'    {lb}: {sum(h.values())} of {n} poses: '
                  + ', '.join(f'{p[0]}-{p[1]} x{c}' for p, c in sorted(h.items())[:4]), flush=True)
        return near

    def relay_start_tray(self, steps):
        """The tray where it stands before the first grasp into the scene (so the move to
        the start goes around it; the grasp takes it out again)."""
        i = next(i for i, (k, *_) in enumerate(steps) if k == 'grasp')
        q_g = next(d[-1] for k, d, _ in reversed(steps[:i]) if k == 'traj' and d)
        if self.args.go:
            self._scene(world=[self._tray_world(q_g)])

    @staticmethod
    def relay_reverse(steps):
        """The same motion backwards: paths reversed, grasp <-> release. A forward path
        holds the points after its start (= the end of the path before), so backwards it
        drops its own last point (where the arm is) and ends at that start."""
        prev, start = None, {}
        for i, (kind, data, _) in enumerate(steps):
            if kind == 'traj' and data:
                start[i] = prev
                prev = data[-1]
        out = []
        for i in reversed(range(len(steps))):
            kind, data, (lf, lb) = steps[i]
            if kind == 'traj':
                if not data:
                    continue
                back = list(reversed(data))[1:] + ([start[i]] if start[i] is not None else [])
                out.append(('traj', back, (lb, lf)))
            elif kind == 'fingers':
                out.append(('fingers', (data[1], data[0]), (lb, lf)))
            else:
                out.append(({'grasp': 'release', 'release': 'grasp'}[kind], None, (lb, lf)))
        return out

    def _times(self, pts, held=False, fast=False):
        """Durations of the steps between joint points pts: smooth start / stop along the
        path. Path metric per step = finger tip travel + tool rotation x --relay-lever (a
        tray edge); speed <= --relay-tcp-speed and every joint <= --relay-speed (holding:
        --relay-held-tcp-speed / --relay-held-speed), speeding
        up / slowing down at <= --relay-accel (forward / backward pass), 0 at both ends.
        fast: the empty way home after the hand-over (--relay-home-speed /
        --relay-home-tcp-speed, the accel scaled like the tip speed)."""
        a = self.args
        # holding the tray: --relay-held-speed / --relay-held-tcp-speed, own values (11-30:
        # the tip limit used to be scaled by held/empty joint speed, so --relay-speed 0.5
        # slowed the held tip to 0.042 m/s); on the real arm 0.25 rad/s held did not lower
        # the error off the path, 1.20 vs 1.22 deg, mostly J2
        if held:
            js, ts = a.relay_held_speed, a.relay_held_tcp_speed
        else:
            js, ts = a.relay_speed, a.relay_tcp_speed
        acc = a.relay_accel
        if fast and not held:
            # accel scaled like the tip speed, from the held tip speed (a faster empty
            # --relay-tcp-speed must not lower the home accel)
            js, ts = a.relay_home_speed, a.relay_home_tcp_speed
            acc = a.relay_accel * (ts / a.relay_held_tcp_speed
                                   if a.relay_held_tcp_speed > 0 else 1.0)
        T = [self._rl_arm.fk(q) for q in pts]
        n = len(pts) - 1
        if n < 1:
            return []
        m, lim = [], []
        for i in range(n):
            d = float(np.linalg.norm(T[i + 1][:3, 3] - T[i][:3, 3]))
            R = T[i][:3, :3].T @ T[i + 1][:3, :3]
            ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
            mi = max(d + ang * a.relay_lever, 1e-5)
            J = float(np.max(np.abs(np.asarray(pts[i + 1]) - np.asarray(pts[i]))))
            m.append(mi)
            lim.append(min(ts, js * mi / J if J > 1e-9 else 1e9))
        v = [0.0] * (n + 1)
        for i in range(n):                                  # speeding up
            cap = min(lim[i], lim[i + 1]) if i + 1 < n else 0.0
            v[i + 1] = min(cap, math.sqrt(v[i] ** 2 + 2 * acc * m[i]))
        for i in reversed(range(n)):                        # slowing down
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * acc * m[i]))
        out = []
        for i in range(n):
            s = v[i] + v[i + 1]
            out.append(max(0.01, 2 * m[i] / s if s > 1e-6 else 2 * math.sqrt(m[i] / acc)))
        return out

    def relay_summary(self, steps, title):
        """Steps with their duration (as they will run), most tray tilt and fastest finger
        tip speed: the numbers for 'does anything slide out of the tray'."""
        qs = [q for k, d, _ in steps if k == 'traj' for q in d]
        j6 = np.degrees([q[5] for q in qs])
        tot, worst = 0.0, 0.0
        lines = []
        held = False
        for k, d, (lf, _) in steps:
            if k != 'traj':
                if k in ('grasp', 'release'):
                    held = k == 'grasp'
                lines.append(f'    {k:7s} {lf}')
                continue
            if not d:
                continue
            dts = self._times(list(d), held)
            Ts = [self._rl_arm.fk(q) for q in d]
            tilt = max(math.degrees(math.acos(max(-1.0, min(1.0, -T[2, 2])))) for T in Ts)
            sp = max([float(np.linalg.norm(Ts[i + 1][:3, 3] - Ts[i][:3, 3])) / dt
                      for i, dt in enumerate(dts)] or [0.0])
            tot += sum(dts)
            if held:
                worst = max(worst, tilt)
            lines.append(f'    traj    {lf} ({len(d)} pts, {sum(dts):.1f} s, tilt <= {tilt:.1f} deg, '
                         f'tip <= {sp * 1000:.0f} mm/s){"" if held else "  [empty]"}')
        self.say(f'{title}: {sum(k == "traj" for k, *_ in steps)} paths, {len(qs)} points, about '
                 f'{tot:.0f} s, J6 {j6.min():.0f}..{j6.max():.0f} deg, tray tilt <= {worst:.1f} deg, '
                 f'accel <= {self.args.relay_accel:.2f} m/s2')
        for ln in lines:
            print(ln, flush=True)

    # ------------------------------------------------------------------ running
    def _execute(self, qs, label, expect=None, held=False, fast=False):
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        a = self.args
        self.wait_still()
        q0 = self.node.q()
        if q0 is None:
            raise Stop('no joint_states')
        # expect: where the path before ended (the planned start of this one); qs[0] is
        # already the first step away from it
        ref = qs[0] if expect is None else expect
        off = math.degrees(float(np.max(np.abs(q0 - ref))))
        if off > 3.0:
            raise Stop(f'{label}: the arm is {off:.1f} deg away from the planned start')
        pts = [q0] + list(qs)
        dts = [dt / self.sim_speed() for dt in self._times(pts, held, fast)]
        jt, t = JointTrajectory(joint_names=list(ARM_JOINTS)), 0.0
        for v, dt in zip(pts, [0.0] + dts):
            t += dt
            jt.points.append(JointTrajectoryPoint(
                positions=[float(x) for x in v],
                time_from_start=Duration(sec=int(t), nanosec=int((t % 1.0) * 1e9))))
        self.say(f'moving: {label} ({len(qs)} points, {t:.1f} s)')
        self.mv.label(label + (' [fast]' if fast and not held else ''),
                      getattr(self, 'track_mode', ''), held)
        ok, msg = self.mv.execute(jt)
        self._check()
        if not ok:
            raise Stop(f'{label}: execution failed ({msg})')

    def _execute_parts(self, parts, expect=None):
        """Held paths [(points, label), ...] that follow each other as one trajectory: every
        part timed on its own (_times: 0 speed at both ends, as when run one by one), the
        times added up; one start check, one settle at the very end."""
        from builtin_interfaces.msg import Duration
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
        self.wait_still()
        q0 = self.node.q()
        if q0 is None:
            raise Stop('no joint_states')
        first, label0 = parts[0]
        ref = first[0] if expect is None else expect
        off = math.degrees(float(np.max(np.abs(q0 - ref))))
        if off > 3.0:
            raise Stop(f'{label0}: the arm is {off:.1f} deg away from the planned start')
        jt, t = JointTrajectory(joint_names=list(ARM_JOINTS)), 0.0
        jt.points.append(JointTrajectoryPoint(positions=[float(x) for x in q0],
                                              time_from_start=Duration(sec=0, nanosec=0)))
        prev, n, each = q0, 0, []
        for qs, _ in parts:
            pts = [prev] + list(qs)
            dts = [dt / self.sim_speed() for dt in self._times(pts, True)]
            for v, dt in zip(pts[1:], dts):
                t += dt
                jt.points.append(JointTrajectoryPoint(
                    positions=[float(x) for x in v],
                    time_from_start=Duration(sec=int(t), nanosec=int((t % 1.0) * 1e9))))
            each.append(sum(dts))
            n += len(qs)
            prev = qs[-1]
        names = ' + '.join(lb for _, lb in parts)
        self.say(f'moving: {names} (one trajectory, {n} points, {t:.1f} s: '
                 + ', '.join(f'{x:.1f}' for x in each) + ' s)')
        self.mv.label(names, getattr(self, 'track_mode', ''), True)
        ok, msg = self.mv.execute(jt)
        self._check()
        if not ok:
            raise Stop(f'{names}: execution failed ({msg})')

    def relay_run(self, steps, start=None):
        """Run planned relay steps (one confirm per step). start: where the first path was
        planned from (its points begin one step after it). The arm must be there (<= 3 deg,
        _execute). None: the first path's own first point (the caller moved the arm
        there, relay_go_to(first))."""
        a = self.args
        expect = start
        merge = getattr(self, 'track_mode', '') in (a.relay_merge_held or ())
        steps = list(steps)
        i = 0
        while i < len(steps):
            kind, data, (label, _) = steps[i]
            i += 1
            self._check()
            if kind == 'traj':
                if not data:
                    continue
                # --relay-merge-held (e / r): the held paths that follow each other (lift,
                # turn, carry, lower) as ONE trajectory: each part keeps its own speed
                # profile and still stops at its end (same motion), but no settle
                # corrections / wait in between (11-30: 1.0-1.7 s each)
                group = [(data, label)]
                if merge and self.holding:
                    while i < len(steps) and steps[i][0] == 'traj':
                        if steps[i][1]:
                            group.append((steps[i][1], steps[i][2][0]))
                        i += 1
                names = ' + '.join(lb for _, lb in group)
                self.confirm(names)
                if a.go:
                    if len(group) == 1:
                        self._execute(data, label, expect, held=self.holding)
                    else:
                        self._execute_parts(group, expect)
                else:
                    self.say(f'(dry run) {names}')
                expect = group[-1][0][-1]
            elif kind == 'grasp':
                self.confirm(label)
                ok, txt = self.grasp_check(self.gripper(False))
                self.say(txt + ('' if ok else ' : MISSED'))
                if not ok:
                    self.gripper(True, a.grasp_open)
                    raise Stop(f'{label}: nothing between the fingers (gripper open again)')
                self.holding = True
                if a.go:
                    self._attach()
            elif kind == 'fingers':
                self.confirm(label)
                self._fingers(data[1])
            elif kind == 'release':
                self.confirm(label)
                self.gripper(True, a.grasp_open)
                self.holding, self.grip = False, None
                if a.go:
                    self._detach(self.node.q())

    def relay_fail_home(self, why, q_start=None):
        """An error before anything is carried (no tray seen there, TurtleBot not found, no
        plan): ERROR logged, the empty arm back to the home pose (else q_start) with the
        gripper closed, then Stop(why). The stop key (x / SPACE): no move, Stop at once."""
        if self._abort.is_set():
            raise Stop(why)
        first = why.splitlines()[0]
        self.say(f'ERROR: {first}')
        try:
            self.node.get_logger().error(first)
        except Exception:  # noqa: BLE001
            pass
        target = self.relay_home_q if self.relay_home_q is not None else q_start
        if self.args.go and target is not None and not self.holding:
            self.say('back to home (error)')
            try:
                self.relay_go_to(target, 'back to home (error)', grip=CLOSED)
            except Stop as e:
                why += f'\n  (back to home failed: {e})'
        raise Stop(why)

    def relay_home(self, grip):
        """After the hand-over (--relay-end home): back to the home pose (OMPL; the tray just
        put down is still an obstacle), then the gripper closed. grip: the fingers now."""
        a = self.args
        if a.relay_end != 'home':
            return
        if self.relay_home_q is None:
            self.say('no home pose: the arm stays here')
            return
        self.confirm('back to home, then close the gripper')
        if a.go:
            self.relay_go_to(self.relay_home_q, 'back to home', grip=grip, fast=True)
            self._fingers(CLOSED)
        else:
            self.say('(dry run) back to home, gripper closed')

    def _fingers(self, w):
        """Empty gripper to opening w (CLOSED = closed)."""
        if w <= CLOSED + 1e-6:
            self.gripper(False)
        else:
            self.gripper(True, w)

    def sim_speed(self):
        """--sim-speed in the simulation (fake driver), else 1."""
        return max(0.05, self.args.sim_speed) if self.conn in ('fake', None) else 1.0

    def relay_go_to(self, q, label, grip=None, fast=False):
        """From wherever the arm is to the first planned point: OMPL (empty arm, up to 6
        tries, every 2 deg re-checked: the start over D11 is a narrow gap between the rack
        and the mast where one OMPL path often fails MoveIt's own path check).
        grip: the gripper opening on the way (default --grasp-open). fast: the OMPL part at
        --relay-home-speed (the straight-up part beside the tray just put down stays slow)."""
        grip = self.args.grasp_open if grip is None else grip
        self._fingers(grip)
        self.wait_still()
        q0 = self.node.q()
        if q0 is None:
            raise Stop('no joint_states')
        if math.degrees(float(np.max(np.abs(q0 - q)))) < 1.0:
            return
        # first straight up (tool orientation kept) when the goal is higher: a joint-space
        # OMPL path from a low, reaching pose dips down before it rises
        up = self._lift_path(q0, q, grip)
        start = up[-1] if up else q0
        try:
            path = self._ompl(start, q, label, grip=grip)
        except RelayFail as e:
            raise Stop(f'{e} (from the arm pose now)')
        if up:
            self._execute(up, f'{label}: straight up first', expect=q0)
        self._execute(path, label, expect=start, fast=fast)

    def _lift_path(self, q0, q, grip):
        """Empty arm at q0 -> straight up (tool orientation kept) toward the TCP height of
        q, at most --relay-lift-max, 5 mm steps, collision checked. [] = not needed (goal not
        2 cm higher) or not possible (then OMPL from q0 as before)."""
        a = self.args
        if a.relay_lift_max <= 0:
            return []
        T0, Tq = self._rl_arm.fk(q0), self._rl_arm.fk(q)
        dz = min(float(Tq[2, 3] - T0[2, 3]), a.relay_lift_max)
        if dz < 0.02:
            return []
        p0, R0 = T0[:3, 3], T0[:3, :3]
        out, qc = [], np.asarray(q0, float)
        for i, p in enumerate(seg(p0, p0 + [0, 0, dz])):
            qn = self._ik_R(p, R0, qc)
            if qn is None or math.degrees(float(np.max(np.abs(qn - qc)))) > a.max_step_jump:
                self.say(f'straight up first: stopped after {i * 5} mm (IK)')
                break
            if (i % 2 == 0) and self._contacts(qn, held=False, grip=grip):
                self.say(f'straight up first: stopped after {i * 5} mm (collision)')
                break
            out.append(qn)
            qc = qn
        if out and self._contacts(out[-1], held=False, grip=grip):
            out = out[:-1]
        return out if len(out) >= 4 else []

    def _ik_R(self, p, R, q0):
        """TCP at p with the orientation R (any), near q0, or None (as _ik_v)."""
        get = self._fk_cached()

        def f(q):
            T = get(q)[0]
            return np.r_[(T[:3, 3] - p) * 10, (T[:3, :3].T @ R - np.eye(3)).ravel() * 0.3]

        def jac(q):
            T, Z, O = get(q)
            Rt, pt = T[:3, :3], T[:3, 3]
            J = np.zeros((12, 6))
            for i in range(6):
                J[:3, i] = np.cross(Z[i], pt - O[i]) * 10
                J[3:, i] = (-(Rt.T @ _skew(Z[i])) @ R).ravel() * 0.3
            return J
        r = least_squares(f, np.clip(q0, LO, HI), bounds=(LO, HI),
                          **self._ik_opts(jac, get, q0))
        return r.x if np.linalg.norm(r.fun) < 3e-3 else None

    # ------------------------------------------------------------------ poses
    def relay_d11_file(self):
        """D11 tray pose from the layout export (--relay-d11): dict(h, lr)."""
        import yaml
        with open(os.path.expanduser(self.args.relay_d11)) as f:
            d = yaml.safe_load(f)
        return dict(h=np.array(d['handle_xyz'], float), lr=math.radians(d['yaw_lr_deg']))

    def relay_bot_place(self):
        """TurtleBot place (self.bot from the marker): dict(h, lr)."""
        b = self.bot
        return dict(h=np.array([b['place_xy'][0], b['place_xy'][1],
                                b['place_z'] + self.args.tray_height], float),
                    lr=float(b['place_yaw']), place=True)

    def relay_layout(self):
        """--layout-poses (simulation): the poses as arranged in RViz (ros2 run mycobot_tasks
        layout writes them on every change), read now: no camera, no restart needed.
        -> dict(d11, bot_place, bot_tray); self.bot from the layout marker."""
        self._bot_turn_pads = None          # layout poses: no measured turned tray
        import yaml
        if self.conn not in ('fake', None):
            raise Stop(f'--layout-poses is for the simulation (driver {self.conn!r}): the real '
                       'run measures the TurtleBot / tray with the camera')

        def load(k):
            with open(os.path.join(os.path.expanduser(self.args.layout_dir), f'layout_{k}.yaml')) as f:
                return yaml.safe_load(f)
        b, tb, d = load('bot'), load('tray_bot'), load('tray')
        self.say(f"layout poses ({b['stamp']}): no camera")
        self.bot = self.bot_from_marker(b['marker_xyz'], math.radians(b['yaw_deg']))
        return dict(d11=dict(h=np.array(d['handle_xyz'], float), lr=math.radians(d['yaw_lr_deg'])),
                    bot_place=self.relay_bot_place(),
                    # the tray in the box as n leaves it: marker +x + --bot-yaw-offset
                    bot_tray=dict(h=np.array(tb['handle_xyz'], float),
                                  lr=math.radians(tb['yaw_lr_deg'] + self.args.bot_yaw_offset)))

    def _relay_key(self, *poses):
        """Cache key: the poses (1 mm / 0.5 deg) + scene + relay options."""
        a = self.args
        from mycobot_tasks import place_scene as ps
        lay = os.path.expanduser(ps.LAYOUT)
        return (tuple(np.round(np.concatenate([p['h'] for p in poses]) * 1000)),
                tuple(round(math.degrees(p['lr']) * 2) for p in poses),
                a.scene_args, tuple(self.bot_extra), tuple(getattr(self, 'd11_extra', [])),
                os.path.getmtime(lay) if '--layout' in a.scene_args and os.path.exists(lay) else 0,
                tuple(a.relay_tray), a.relay_tilt, a.relay_carry_z, tuple(a.relay_spots or ()),
                tuple(a.relay_spot_r), tuple(a.relay_plan_pads), self._relay_key_more())

    def _relay_key_more(self):
        """Options the plans depend on beyond the poses (a changed one must not reuse)."""
        a = self.args
        return (a.relay_pull_r, getattr(a, 'relay_base_pad', 0.0),
                getattr(a, 'relay_rack_pad', 0.0), tuple(getattr(a, 'relay_rack_cost', None) or ()),
                getattr(a, 'relay_rack_cost_w', 0.0),
                a.grasp_depth, a.place_drop,
                a.tray_height, a.approach_above, tuple(a.relay_spots_bot or ()),
                tuple(getattr(a, 'relay_box_yaw_late', None) or ()),
                bool(getattr(a, 'relay_grid_lazy', False)),
                bool(getattr(a, 'd11_correct', False)),
                None if getattr(self, '_d11_nominal', None) is None else
                (tuple(np.round(np.asarray(self._d11_nominal['h'], float) * 1000)),
                 round(math.degrees(float(self._d11_nominal['lr'])) * 2)))

    def _with_pads(self, plan, label):
        """plan() with the held tray grown by each --relay-plan-pad value in turn (the most
        clearance first, e.g. 5 -> 3 -> 0 mm): the first that works. Its clearance is said;
        0 mm = WARNING (a tight path: watch it on the real robot)."""
        a = self.args
        pads = list(a.relay_plan_pads)
        over = getattr(self, '_bot_turn_pads', None)
        if over and 'TurtleBot' in label:      # tray turned in the box (bot_tray_wall_check)
            pads = list(over)
        err = None
        dl = self._plan_deadline()
        dl.__enter__()
        # --relay-pad-share: each clearance gets its share of --relay-plan-timeout (11-27: one
        # shared deadline let a slow 5 mm search use all of it, 3 mm never tried); the last
        # one gets what is left. Within an outer deadline (owner elsewhere) never past it.
        outer, t0 = self._rl_deadline, time.monotonic()
        T = float(a.relay_plan_timeout or 0.0)
        share = [float(v) for v in (getattr(a, 'relay_pad_share', None) or [])]
        try:
            for i, pad in enumerate(pads):
                a.relay_plan_pad = pad
                last = i + 1 == len(pads)
                if T > 0 and share and not last:
                    end = t0 + T * sum(share[:i + 1])
                    self._rl_deadline = end if outer is None else min(outer, end)
                else:
                    self._rl_deadline = outer
                try:
                    out = plan()
                except Stop as e:
                    if self._abort.is_set():
                        raise
                    timed = isinstance(e, PlanTimeout)
                    if timed and (last or (outer is not None and time.monotonic() >= outer)):
                        raise
                    err = e
                    if not last:
                        why = (f'not found in its {self._rl_deadline - t0:.0f} s share' if timed
                               else 'no way')
                        self.say(f'{label}: {why} with {pad * 1000:.0f} mm clearance around '
                                 f'the tray: trying {pads[i + 1] * 1000:.0f} mm')
                    continue
                finally:
                    self._rl_deadline = outer
                self._rl_pad_used = pad
                if pad <= 0.0:
                    self.say(f'WARNING: {label} planned with NO clearance margin around the '
                             'tray (tight: real servo error can touch)')
                else:
                    self.say(f'{label}: planned with {pad * 1000:.0f} mm clearance around the tray')
                return out
        finally:
            a.relay_plan_pad = a.relay_plan_pads[0]     # the default again (pads may be overridden)
            dl.__exit__(None, None, None)
        raise err

    def _plan_log_row(self, name, sec, res, err):
        """Append one row to --relay-plan-log ('' = off); never fails the plan."""
        a = self.args
        path = os.path.expanduser(getattr(a, 'relay_plan_log', '') or '')
        if not path:
            return
        try:
            import csv
            new = not os.path.exists(path)
            with open(path, 'a', newline='') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['time', 'mode', 'plan', 'result', 'plan_s', 'pad_mm',
                                'base_pad_mm', 'conn', 'error', 'argv'])
                pad = getattr(self, '_rl_pad_used', None)
                w.writerow([time.strftime('%Y-%m-%d %H:%M:%S'), getattr(self, 'track_mode', ''),
                            name, res, f'{sec:.1f}',
                            '' if pad is None or res != 'ok' else f'{pad * 1000:.0f}',
                            f'{float(getattr(a, "relay_base_pad", 0.0) or 0.0) * 1000:.0f}',
                            getattr(self, 'conn', '') or '', err,
                            ' '.join(shlex.quote(v) for v in sys.argv[1:])])
        except OSError as e:
            self.say(f'plan log {path}: {e}')

    def relay_plan_a(self, d11):
        return self._with_pads(lambda: self._relay_plan_a_once(d11), 'D11 -> desk')

    @_plan_logged('desk -> TurtleBot')
    def relay_plan_b(self, A, bot, q_from):
        return self._with_pads(lambda: self._relay_plan_b_once(A, bot, q_from), 'desk -> TurtleBot')

    @_plan_logged('whole way')
    def relay_plan(self, d11, bot):
        return self._with_pads(lambda: self._relay_plan_once(d11, bot), 'D11 <-> TurtleBot')

    def _relay_plan_a_once(self, d11):
        """n, first part: D11 -> desk spot only (the TurtleBot is measured after the tray is
        on the desk). The first desk spot that works from D11. -> A (see plan_leg_a)."""
        self.relay_setup()
        self._desk_geo = self._desk()
        self.relay_clear()
        a = self.args
        self._rl_surfaces = [(float(d11['h'][2]) - a.tray_height, D11_ON),
                             (self._desk_geo[3], self._desk_on())]
        key = ('A',) + self._relay_key(d11)
        cached = getattr(self, '_rl_cache_a', None)
        if cached is not None and cached[0] == key:
            self.say('relay plan D11 -> desk: same pose and scene as the last plan, reused')
            return cached[1]
        t0 = time.monotonic()
        self._rl_bad_spots = []
        self._rl_rng = np.random.default_rng(0)      # the same poses -> the same plan
        try:
            for A in self.plan_leg_a(d11):
                why = self._regrasp_ok(A)
                if why is None:
                    break
                sp = tuple(A['spot'])
                self._rl_bad_spots.append(sp)
                self.say(f'relay: desk spot ({sp[0]:+.2f}, {sp[1]:+.2f}) works from D11 but '
                         f'{why}: next spot')
                if len(self._rl_bad_spots) >= a.relay_max_spots:
                    raise RelayFail(f'{len(self._rl_bad_spots)} desk spots tried '
                                    '(--relay-max-spots)')
        except RelayFail as e:
            raise Stop(f'relay plan D11 -> desk failed:\n  {e}')
        self._rl_cache_a = (key, A)
        self.say(f'relay plan D11 -> desk OK in {time.monotonic() - t0:.0f} s: desk spot '
                 f'({A["spot"][0]:+.2f}, {A["spot"][1]:+.2f})')
        return A

    @_plan_logged('desk -> D11')
    def relay_plan_a_desk(self, d11, desk):
        """j part 2: D11 <-> the tray as measured on the desk (desk = dict(h, lr)), the
        planned D11 pose d11. -> A (plan_leg_a; run backwards by the caller) or Stop."""
        return self._with_pads(lambda: self._relay_plan_a_desk_once(d11, desk),
                               'desk -> D11')

    def _relay_plan_a_desk_once(self, d11, desk):
        self.relay_setup()
        a = self.args
        self._rl_surfaces = [(float(d11['h'][2]) - a.tray_height, D11_ON),
                             (self._desk_geo[3], self._desk_on())]
        # the tray on the desk is the one this plan takes: not an obstacle while planning
        self._remove_world(TRAY_ID)
        self._rl_bad_spots = []
        self._rl_rng = np.random.default_rng(0)
        t0 = time.monotonic()
        try:
            A = next(self.plan_leg_a(d11, desk))
        except RelayFail as e:
            raise Stop(f'relay plan desk -> D11 (tray as measured) failed:\n  {e}')
        self.say(f'relay plan desk -> D11 OK in {time.monotonic() - t0:.0f} s (tray as '
                 f'measured on the desk)')
        return A

    def _regrasp_ok(self, A):
        """Quick check of a desk spot before the TurtleBot is known: the normal arm can take
        the tray there with the fingers turned 180 deg and lift it to the carry height (the
        regrasp the box needs: study notes 2026-11-23; 0 deg runs J6 to its limit at the
        box). -> None or why not."""
        a = self.args
        s, yc = A['spot'], A['yc']
        pd = np.array([s[0], s[1], self._desk_tip()])
        ps_ = np.array([s[0], s[1], a.relay_carry_z])
        yg = math.remainder(yc + math.pi, 2 * math.pi)
        qn = self._ik_any(pd, yg, False)
        if qn is None:
            return 'no normal-arm grasp there (fingers turned 180)'
        try:
            self._desk_lift(qn, pd, s, yg, 'regrasp 180', [])
        except RelayFail as e:
            return str(e)
        return None

    def _relay_plan_b_once(self, A, bot, q_from):
        """n, second part: desk spot (tray standing there, arm empty at q_from) ->
        TurtleBot box. -> B (see plan_leg_b) or Stop."""
        a = self.args
        self._rl_surfaces = [s for s in self._rl_surfaces if s[1] != BOX_ON] + \
            [(float(bot['h'][2]) - a.tray_height, BOX_ON)]
        # the tray standing on the desk (world object since the release) is the one to be
        # held here: planned without it (plan_leg_b puts it in as an obstacle for the empty
        # arm switch only); the caller puts it back
        self._remove_world(TRAY_ID)
        self._rl_rng = np.random.default_rng(1)
        t0 = time.monotonic()
        try:
            B = self.plan_leg_b(A, bot, q_from)
        except RelayFail as e:
            raise Stop(f'relay plan desk -> TurtleBot failed:\n  {e}')
        self.say(f'relay plan desk -> TurtleBot OK in {time.monotonic() - t0:.0f} s')
        return B

    # ------------------------------------------------------------------ desk <-> TurtleBot only
    def relay_desk_A(self, d, prefer=None):
        """A tray standing on the desk (d = dict(h=handle top xyz, lr=L -> R)) as leg A
        leaves it -> the A dict plan_leg_b needs (spot, yc, q_rel), or None (no normal-arm
        grasp there). prefer: tool yaw tried first (n: the one leg A put it down with)."""
        pd = np.array([d['h'][0], d['h'][1], self._desk_tip()])
        yaws = self._yaws(d['lr'])
        if prefer is not None:
            yaws.sort(key=lambda y: abs(math.remainder(y - prefer, 2 * math.pi)))
        for yc in yaws:
            q = self._ik_any(pd, yc, False)
            if q is not None:
                return dict(spot=np.array(d['h'][:2], float), yc=yc, q_rel=q)
        return None

    def relay_desk_cands(self):
        """Desk tray poses to try: --relay-desk, else the automatic desk spots (see
        desk_spots), each with the tool along / across the base direction."""
        a = self.args
        z = self._desk_geo[3] + a.tray_height
        if a.relay_desk:
            x, y, yd = a.relay_desk
            lr = math.radians(yd)
            if not self.on_desk((x, y), lr + math.radians(a.grip_yaw_offset)):
                raise Stop(f'--relay-desk {x:.3f},{y:.3f},{yd:.0f}: the tray '
                           f'({a.relay_tray[0] * 100:.0f} x {a.relay_tray[1] * 100:.0f} cm) is '
                           'not on the desk there (1 cm in from its edges)')
            return [dict(h=np.array([x, y, z]), lr=lr)]
        out, off = [], math.radians(a.grip_yaw_offset)
        for k in (0.0, math.pi / 2):
            for i, s in enumerate(self.desk_spots(0.0)):
                th = math.atan2(s[1], s[0]) + k
                if self.on_desk(s, th):
                    # given spots (--relay-spots): in the order given (both yaws of a spot
                    # before the next spot); auto: the radius nearest the middle of
                    # --relay-spot-r first
                    rank = float(i) if a.relay_spots else \
                        abs(math.hypot(*s) - sum(a.relay_spot_r) / 2)
                    out.append((rank, len(out), dict(h=np.array([s[0], s[1], z]), lr=th - off)))
        return [d for *_, d in sorted(out, key=lambda t: (t[0], t[1]))]

    @_plan_logged('desk <-> TurtleBot')
    def relay_plan_desk(self, bot, q_from, desk=None):
        """Desk <-> TurtleBot only (plan_leg_b): desk = the tray on the desk, or None: the
        poses of relay_desk_cands tried (at most --relay-max-spots). q_from: the arm now.
        -> (A, B) or Stop (nothing moved)."""
        a = self.args
        self._rl_surfaces = [(self._desk_geo[3], self._desk_on())]
        cands = [desk] if desk is not None else self.relay_desk_cands()[:a.relay_max_spots]
        if not cands:
            raise Stop('no desk spot candidate (--relay-desk / --relay-spot-r)')
        why = []
        with self._plan_deadline():
            return self._relay_plan_desk_cands(cands, bot, q_from, why)

    def _relay_plan_desk_cands(self, cands, bot, q_from, why):
        for d in cands:
            tag = (f'desk tray ({d["h"][0] * 1000:.0f}, {d["h"][1] * 1000:.0f}) mm, L->R '
                   f'{math.degrees(d["lr"]):.0f} deg')
            A = self.relay_desk_A(d)
            if A is None:
                why.append(f'{tag}: no normal-arm grasp')
                continue
            try:
                B = self.relay_plan_b(A, bot, q_from)
            except Stop as e:
                if self._abort.is_set() or isinstance(e, PlanTimeout):
                    raise
                why.append(f'{tag}: ' + ' / '.join(str(e).splitlines()[1:3]).strip())
                self.say(f'relay: {tag}: no way, next')
                continue
            self.say(f'relay desk <-> TurtleBot: {tag}')
            return A, B
        raise Stop('relay plan desk <-> TurtleBot failed, nothing moved:\n  ' + '\n  '.join(why[-4:]))

    def _relay_plan_once(self, d11, bot):
        """Both legs; the same poses (1 mm / 0.5 deg) and scene as the last plan -> that
        plan again (e.g. a dry run first, then --go / auto)."""
        self.relay_setup()
        self._desk_geo = self._desk()
        self.relay_clear()
        a = self.args
        from mycobot_tasks import place_scene as ps
        lay = os.path.expanduser(ps.LAYOUT)
        key = (tuple(np.round(np.r_[d11['h'], bot['h']] * 1000)),
               round(math.degrees(d11['lr']) * 2), round(math.degrees(bot['lr']) * 2),
               a.scene_args, tuple(self.bot_extra), tuple(getattr(self, 'd11_extra', [])),
               os.path.getmtime(lay) if '--layout' in a.scene_args and os.path.exists(lay) else 0,
               tuple(a.relay_tray), a.relay_tilt, a.relay_carry_z, tuple(a.relay_spots or ()),
               tuple(a.relay_spot_r), tuple(a.relay_plan_pads), self._relay_key_more())
        self._rl_surfaces = [(float(d11['h'][2]) - a.tray_height, D11_ON),
                             (self._desk_geo[3], self._desk_on()),
                             (float(bot['h'][2]) - a.tray_height, BOX_ON)]
        cached = getattr(self, '_rl_cache', None)
        if cached is not None and cached[0] == key:
            self.say('relay plan: same poses and scene as the last plan, reused')
            return cached[1], cached[2]
        t0 = time.monotonic()
        self._rl_rng = np.random.default_rng(0)      # the same poses -> the same plan
        # desk spots in turn until the desk -> TurtleBot part works from one of them
        self._rl_bad_spots, whyb, B = [], [], None
        try:
            for A in self.plan_leg_a(d11):
                try:
                    B = self.plan_leg_b(A, bot, A['q_up'])
                    break
                except RelayFail as e:
                    sp = tuple(A['spot'])
                    self._rl_bad_spots.append(sp)
                    whyb.append(f'desk spot ({sp[0]:+.2f}, {sp[1]:+.2f}): {e}')
                    self.say(f'relay: desk spot ({sp[0]:+.2f}, {sp[1]:+.2f}) works from D11, '
                             f'not to the TurtleBot: next spot')
                    if len(self._rl_bad_spots) >= a.relay_max_spots:
                        raise RelayFail(f'{len(whyb)} desk spots tried (--relay-max-spots)')
        except RelayFail as e:
            raise Stop('relay plan failed, nothing moved:\n  ' + '\n  '.join(whyb[-3:] + [str(e)]))
        if B is None:
            raise Stop('relay plan failed, nothing moved:\n  ' + '\n  '.join(whyb[-3:]))
        self._rl_cache = (key, A, B)
        self.say(f'relay plan OK in {time.monotonic() - t0:.0f} s: desk spot '
                 f'({A["spot"][0]:+.2f}, {A["spot"][1]:+.2f})')
        return A, B
