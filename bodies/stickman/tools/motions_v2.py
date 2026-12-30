"""New motion files for the character the user is now judging. Nothing here edits an existing motion:
each one is built from the old file and written to a new name.

walk_v2   longer stride, deeper hip bob, wider arm swing, and a head nod in step with the bob
sit_chair_v2  seated at chair height so the pose reads as sitting on something
sit_floor_v3  hips on the floor, legs out front - not a squat
sleep_settled lying down and held, no descent
"""
import json, os, copy
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOT = os.path.join(ROOT, 'motions')


def load(n): return json.load(open(os.path.join(MOT, n + '.json')))
def save(n, d):
    p = os.path.join(MOT, n + '.json'); json.dump(d, open(p, 'w'), indent=1); print('wrote', p)


def walk():
    d = copy.deepcopy(load('walk')); d['name'] = 'walk_v2'
    d['_comment'] = 'walk_v2: front view: arm swing 30 (was 24), hip bob left as walk (0.2565/0.225), head nod 2.6 in step with the bob. foot_z is depth in this rig, left as it was'
    d['leg']['foot_z']['keys'] = [[0.22, 0.117, 'linear'], [0.78, -0.117, 'hermite']]   # depth, not screen stride
    d['leg']['foot_z']['slope'] = -0.41785714
    d['leg']['foot_lift']['keys'] = [[0.22, 0.0, 'linear'], [0.78, 0.0, 'smooth'], [1.0, 0.04, 'smooth']]
    d['arm']['swing_deg']['keys'] = [[0.25, -30, 'smooth'], [0.75, 30, 'smooth']]
    # front view: the stride cue is the swing foot lifting and crossing toward the centre line
    d['leg']['foot_in'] = {'keys': [[0.0, 0.030, 'smooth'], [0.10, 0.0, 'smooth'], [0.80, 0.0, 'smooth'],
                                    [0.95, 0.030, 'smooth']]}
    d['body']['hip_height']['keys'] = [[0.0, 0.2565, 'smooth'], [0.25, 0.225, 'smooth'],
                                       [0.5, 0.2565, 'smooth'], [0.75, 0.225, 'smooth']]
    # the nod runs at the bob's frequency: two nods per stride cycle
    d['body']['head_tilt_deg'] = {'keys': [[0.0, 0.0, 'smooth'], [0.125, 2.6, 'smooth'],
                                           [0.25, 0.0, 'smooth'], [0.375, -2.6, 'smooth'],
                                           [0.5, 0.0, 'smooth'], [0.625, 2.6, 'smooth'],
                                           [0.75, 0.0, 'smooth'], [0.875, -2.6, 'smooth'],
                                           [1.0, 0.0, 'smooth']]}
    save('walk_v2', d)


def sit_chair():
    d = copy.deepcopy(load('sit')); d['name'] = 'sit_chair_v2'
    d['_comment'] = 'sit_chair_v2: seat at 0.265 H (a chair, not a stool), hips back, shins vertical, feet flat'
    ik = d['side']['ik']
    ik['hip_height'] = {'keys': [[0, 0.3275, 'smooth'], [12, 0.3275, 'smooth'], [40, 0.265, 'smooth'],
                                 [80, 0.265, 'smooth'], [108, 0.3275, 'smooth']]}
    ik['hip_x'] = {'keys': [[0, 0.0, 'smooth'], [12, 0.0, 'smooth'], [40, -0.115, 'smooth'],
                            [80, -0.115, 'smooth'], [108, 0.0, 'smooth']]}
    ik['torso'] = {'keys': [[0, 0, 'smooth'], [12, 0, 'smooth'], [27, -26, 'smooth'], [40, -3, 'smooth'],
                            [80, -3, 'smooth'], [93, -28, 'smooth'], [108, 0, 'smooth']]}
    ik['foot_x'] = {'keys': [[0, 0.0, 'smooth'], [60, 0.045, 'smooth']]}
    ik['foot_x_f'] = {'keys': [[0, -0.012, 'smooth'], [60, 0.033, 'smooth']]}
    ik['forearm'] = {'keys': [[0, 8, 'smooth'], [12, 8, 'smooth'], [27, 24, 'smooth'], [40, 62, 'smooth'],
                              [80, 62, 'smooth'], [93, 22, 'smooth'], [108, 8, 'smooth']]}
    save('sit_chair_v2', d)


def sit_floor():
    d = copy.deepcopy(load('sit')); d['name'] = 'sit_floor_v3'
    d['_comment'] = 'sit_floor_v3: hips on the floor at 0.062 H, legs out in front, knees up, torso upright - not a squat'
    ik = d['side']['ik']
    ik['hip_height'] = {'keys': [[0, 0.3275, 'smooth'], [12, 0.3275, 'smooth'], [40, 0.062, 'smooth'],
                                 [80, 0.062, 'smooth'], [108, 0.3275, 'smooth']]}
    ik['hip_x'] = {'keys': [[0, 0.0, 'smooth'], [12, 0.0, 'smooth'], [40, -0.04, 'smooth'],
                            [80, -0.04, 'smooth'], [108, 0.0, 'smooth']]}
    ik['torso'] = {'keys': [[0, 0, 'smooth'], [12, 0, 'smooth'], [27, -24, 'smooth'], [40, 4, 'smooth'],
                            [80, 4, 'smooth'], [93, -26, 'smooth'], [108, 0, 'smooth']]}
    ik['head'] = {'keys': [[0, 0, 'smooth'], [12, 0, 'smooth'], [27, 16, 'smooth'], [40, 2, 'smooth'],
                           [80, 2, 'smooth'], [93, 20, 'smooth'], [108, 0, 'smooth']]}
    ik['foot_x'] = {'keys': [[0, 0.0, 'smooth'], [60, 0.135, 'smooth']]}
    ik['foot_x_f'] = {'keys': [[0, -0.012, 'smooth'], [60, 0.105, 'smooth']]}
    ik['foot_angle'] = {'keys': [[0, 0, 'smooth'], [60, 0, 'smooth']]}
    ik['upper_arm'] = {'keys': [[0, 2, 'smooth'], [12, 2, 'smooth'], [27, 30, 'smooth'], [40, -16, 'smooth'],
                                [80, -16, 'smooth'], [93, 34, 'smooth'], [108, 2, 'smooth']]}
    ik['forearm'] = {'keys': [[0, 8, 'smooth'], [12, 8, 'smooth'], [27, 24, 'smooth'], [40, 26, 'smooth'],
                              [80, 26, 'smooth'], [93, 22, 'smooth'], [108, 8, 'smooth']]}
    save('sit_floor_v3', d)


def sleep():
    d = copy.deepcopy(load('sleep_side')); d['name'] = 'sleep_settled'
    d['_comment'] = ('sleep_settled: the lying pose held, with breathing. No descent: the character is already '
                     'down at frame 0 and stays down, so a shot cuts in on a body that is asleep.')
    d['frames'] = 120
    ik = d['side']['ik']
    ik['torso'] = {'keys': [[0, 68.0, 'smooth'], [60, 67.0, 'smooth'], [119, 68.0, 'smooth']]}
    ik['head'] = {'keys': [[0, -8.0, 'smooth'], [60, -9.5, 'smooth'], [119, -8.0, 'smooth']]}
    ik['hip_x'] = {'keys': [[0, -0.235, 'smooth'], [119, -0.235, 'smooth']]}
    ik['hip_height'] = {'keys': [[0, 0.053, 'smooth'], [60, 0.056, 'smooth'], [119, 0.053, 'smooth']]}
    ik['upper_arm'] = {'keys': [[0, -6.0, 'smooth'], [60, -3.0, 'smooth'], [119, -6.0, 'smooth']]}
    ik['forearm'] = {'keys': [[0, 16.0, 'smooth'], [60, 20.0, 'smooth'], [119, 16.0, 'smooth']]}
    for k in ('foot_x', 'foot_x_f', 'foot_y', 'foot_angle'):
        ik[k] = {'keys': [[0, ik[k]['keys'][0][1], 'smooth'], [119, ik[k]['keys'][0][1], 'smooth']]}
    save('sleep_settled', d)




def walk_side():
    """A side walk cycle built as hip + foot targets, so the stride is a real one on screen.
    Stance foot travels 0.11 H behind, swing foot reaches 0.11 H in front, two hip bobs per cycle,
    head nodding with the bob."""
    d = {'name': 'walk_side_v2', 'views': ['side'], 'fps': 24, 'frames': 48, 'video_loops': 2,
         '_comment': 'side walk, stride 0.22 H, cadence 1.0 s, head nod in step with the hip bob',
         'side': {'ik': {}, 'offset': {'n': 0.0, 'f': 0.5}}}
    ik = d['side']['ik']
    ik['hip_height'] = {'keys': [[0.0, 0.300, 'smooth'], [0.3, 0.287, 'smooth'], [0.5, 0.300, 'smooth'],
                                 [0.8, 0.287, 'smooth'], [1.0, 0.300, 'smooth']]}
    ik['hip_x'] = {'keys': [[0.0, 0.0, 'linear'], [1.0, 0.0, 'linear']]}
    ik['foot_x'] = {'keys': [[0.0, 0.11, 'linear'], [0.6, -0.11, 'linear'],
                             [0.8, 0.02, 'smooth'], [1.0, 0.11, 'linear']]}
    ik['foot_y'] = {'keys': [[0.0, 0.0, 'linear'], [0.6, 0.0, 'smooth'], [0.8, 0.055, 'smooth'],
                             [1.0, 0.0, 'smooth']]}
    ik['foot_angle'] = {'keys': [[0.0, 6.0, 'smooth'], [0.3, 0.0, 'smooth'], [0.6, -8.0, 'smooth'],
                                 [0.8, 4.0, 'smooth'], [1.0, 6.0, 'smooth']]}
    ik['torso'] = {'keys': [[0.0, 3.0, 'smooth'], [0.25, 3.6, 'smooth'], [0.5, 3.0, 'smooth'],
                            [0.75, 3.6, 'smooth'], [1.0, 3.0, 'smooth']]}
    ik['head'] = {'keys': [[0.0, -1.0, 'smooth'], [0.25, 1.8, 'smooth'], [0.5, -1.0, 'smooth'],
                           [0.75, 1.8, 'smooth'], [1.0, -1.0, 'smooth']]}
    ik['upper_arm'] = {'keys': [[0.0, 22.0, 'smooth'], [0.5, -22.0, 'smooth'], [1.0, 22.0, 'smooth']]}
    ik['forearm'] = {'keys': [[0.0, 18.0, 'smooth'], [0.5, 32.0, 'smooth'], [1.0, 18.0, 'smooth']]}
    ik['upper_arm_f'] = {'keys': [[0.0, -22.0, 'smooth'], [0.5, 22.0, 'smooth'], [1.0, -22.0, 'smooth']]}
    ik['forearm_f'] = {'keys': [[0.0, 32.0, 'smooth'], [0.5, 18.0, 'smooth'], [1.0, 32.0, 'smooth']]}
    ik['hand'] = {'keys': [[0.0, 0.0, 'linear'], [1.0, 0.0, 'linear']]}
    n = d['frames']                                    # keys were written in phase: store frames
    for tr in ik.values():
        tr['keys'] = [[round(k[0] * n, 4)] + list(k[1:]) for k in tr['keys']]
    save('walk_side_v2', d)


if __name__ == '__main__':
    walk(); sit_chair(); sit_floor(); sleep(); walk_side()


def sit_chair_v3():
    """sit_chair_v3: a chair seat, not a stool - hip at shin height (0.196 H), thigh horizontal,
    shin vertical, feet flat in front. The v2 seat height (0.265) left the leg dead straight."""
    d = json.load(open('motions/sit_chair_v2.json'))
    d['name'] = 'sit_chair_v3'
    d['_comment'] = ('sit_chair_v3: hip 0.196 H = ankle 0.053 + shin 0.143, so the thigh is level and the '
                     'shin drops vertical to a flat foot. Feet 0.145 H in front of the hips (thigh length).')
    ik = d['side']['ik']
    ik['hip_height']['keys'] = [[0, 0.3275, 'smooth'], [12, 0.3275, 'smooth'], [40, 0.196, 'smooth'],
                                [80, 0.196, 'smooth'], [108, 0.3275, 'smooth']]
    ik['hip_x']['keys'] = [[0, 0.0, 'smooth'], [12, 0.0, 'smooth'], [40, -0.085, 'smooth'],
                           [80, -0.085, 'smooth'], [108, 0.0, 'smooth']]
    ik['foot_x']['keys'] = [[0, 0.0, 'smooth'], [60, 0.076, 'smooth']]
    ik['foot_x_f']['keys'] = [[0, -0.012, 'smooth'], [60, 0.064, 'smooth']]
    ik['torso']['keys'] = [[0, 0, 'smooth'], [12, 0, 'smooth'], [27, -24, 'smooth'], [40, 0, 'smooth'],
                           [80, 0, 'smooth'], [93, -26, 'smooth'], [108, 0, 'smooth']]
    ik['head']['keys'] = [[0, 0, 'smooth'], [12, 0, 'smooth'], [27, 18, 'smooth'], [40, 0, 'smooth'],
                          [80, 0, 'smooth'], [93, 20, 'smooth'], [108, 0, 'smooth']]
    ik['upper_arm']['keys'] = [[0, 2, 'smooth'], [12, 2, 'smooth'], [27, 34, 'smooth'], [40, 26, 'smooth'],
                               [80, 26, 'smooth'], [93, 38, 'smooth'], [108, 2, 'smooth']]
    ik['forearm']['keys'] = [[0, 8, 'smooth'], [12, 8, 'smooth'], [27, 24, 'smooth'], [40, 44, 'smooth'],
                             [80, 44, 'smooth'], [93, 22, 'smooth'], [108, 8, 'smooth']]
    d['seat'] = {'surface_height_H': 0.143, 'hip_x_from_feet_H': -0.145, 'hip_height_H': 0.196, 'edge_x_H': -0.06}
    save('sit_chair_v3', d)


def sit_floor_v4():
    """sit_floor_v4: hips on the floor, both legs straight out along the floor in front. A tucked
    (knees-up) floor sit reads as a squat at film size; straight legs cannot."""
    d = json.load(open('motions/sit_floor_v3.json'))
    d['name'] = 'sit_floor_v4'
    d['_comment'] = ('sit_floor_v4: hips on the floor at 0.053 H, legs extended straight forward along the '
                     'floor to 0.244 H, torso leaning back 8 deg, hands on the floor behind the hips.')
    ik = d['side']['ik']
    ik['hip_height']['keys'] = [[0, 0.3275, 'smooth'], [12, 0.3275, 'smooth'], [40, 0.053, 'smooth'],
                                [80, 0.053, 'smooth'], [108, 0.3275, 'smooth']]
    ik['hip_x']['keys'] = [[0, 0.0, 'smooth'], [12, 0.0, 'smooth'], [40, -0.030, 'smooth'],
                           [80, -0.030, 'smooth'], [108, 0.0, 'smooth']]
    ik['foot_x']['keys'] = [[0, 0.0, 'smooth'], [60, 0.260, 'smooth']]
    ik['foot_x_f']['keys'] = [[0, -0.012, 'smooth'], [60, 0.238, 'smooth']]
    ik['torso']['keys'] = [[0, 0, 'smooth'], [12, 0, 'smooth'], [27, -24, 'smooth'], [40, 8, 'smooth'],
                           [80, 8, 'smooth'], [93, -26, 'smooth'], [108, 0, 'smooth']]
    ik['head']['keys'] = [[0, 0, 'smooth'], [12, 0, 'smooth'], [27, 16, 'smooth'], [40, -2, 'smooth'],
                          [80, -2, 'smooth'], [93, 20, 'smooth'], [108, 0, 'smooth']]
    ik['upper_arm']['keys'] = [[0, 2, 'smooth'], [12, 2, 'smooth'], [27, 30, 'smooth'], [40, -38, 'smooth'],
                               [80, -38, 'smooth'], [93, 34, 'smooth'], [108, 2, 'smooth']]
    ik['forearm']['keys'] = [[0, 8, 'smooth'], [12, 8, 'smooth'], [27, 24, 'smooth'], [40, 6, 'smooth'],
                             [80, 6, 'smooth'], [93, 22, 'smooth'], [108, 8, 'smooth']]
    save('sit_floor_v4', d)


sit_chair_v3()
sit_floor_v4()
