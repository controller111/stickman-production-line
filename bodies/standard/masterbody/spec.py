"""Load the measured master-body specification and expose per-view joint geometry."""
import os
import re
import math

BUILTIN = {
    'rows': {
        'top of hair': 0.0, 'neck (collar top)': 0.407,
        'chin (head bottom, incl. chin shadow)': 0.416,
        'shoulder pivot': 0.443, 'elbow pivot': 0.567,
        'hip pivot': 0.670, 'wrist pivot': 0.685,
        'knee pivot': 0.830, 'ankle pivot': 0.929, 'sole': 1.0,
    },
    # Front/back offsets from the centreline. The side-view leg is vertical.
    'skeleton': {
        'shoulder': (0.1205, 0.443), 'elbow': (0.1550, 0.567),
        'wrist': (0.1670, 0.685), 'hip': (0.0550, 0.670),
        'knee': (0.0590, 0.830), 'ankle': (0.0640, 0.929),
    },
    'widths': {
        'head incl. ears': 0.463, 'head face box': 0.344,
        'torso at shoulders': 0.278, 'shoulder pivot span': 0.242,
        'torso at waist': 0.174, 'torso at hips': 0.232,
        'thigh': 0.091, 'calf': 0.055, 'ankle': 0.047,
        'upper arm': 0.058, 'forearm': 0.050,
    },
    'depths': {
        'head': 0.440, 'torso': 0.182, 'hips': 0.200,
        'thigh': 0.112, 'calf': 0.089, 'shoe length': 0.158,
    },
}


def find_spec(explicit=None):
    cands = [explicit] if explicit else []
    here = os.path.dirname(os.path.abspath(__file__))
    for start in (os.getcwd(), here):
        d = start
        for _ in range(6):
            cands.append(os.path.join(d, 'characters', 'master-body', 'spec.md'))
            d = os.path.dirname(d)
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def parse(path):
    txt = open(path, encoding='utf-8').read()
    rows, widths = {}, {}
    sec = ''
    for line in txt.splitlines():
        if line.startswith('## '):
            sec = line[3:].strip().lower()
            continue
        m = re.match(r'\|\s*([^|]+?)\s*\|\s*([0-9]+\.[0-9]+)', line)
        if m and not set(m.group(1)) <= set('-: '):
            if sec.startswith('rows'):
                rows[m.group(1).strip()] = float(m.group(2))
            elif sec.startswith('widths'):
                widths[m.group(1).strip()] = float(m.group(2))
    sk = {}
    for m in re.finditer(r'^\s+(shoulder|elbow|wrist|hip|knee|ankle)\s+\(\+\-([0-9]+\.[0-9]+),\s*([0-9]+\.[0-9]+)\)', txt, re.M):
        sk[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    dep = {}
    m = re.search(r'head ([0-9]+\.[0-9]+) with hair.*?torso ([0-9]+\.[0-9]+).*?hips ([0-9]+\.[0-9]+).*?thigh ([0-9]+\.[0-9]+).*?calf ([0-9]+\.[0-9]+).*?shoe length ([0-9]+\.[0-9]+)', txt, re.S)
    if m:
        dep = dict(zip(['head', 'torso', 'hips', 'thigh', 'calf', 'shoe length'], map(float, m.groups())))
    return {'rows': rows, 'skeleton': sk, 'widths': widths, 'depths': dep}


def load(explicit=None):
    path = find_spec(explicit)
    data = None
    if path:
        try:
            data = parse(path)
            ok = len(data['skeleton']) == 6 and len(data['rows']) >= 9 and len(data['depths']) == 6
            if not ok:
                print(f'[spec] {path}: could not read every table, falling back to built-in numbers')
                data = None
        except Exception as e:
            print('[spec] parse error:', e)
            data = None
    src = path if data else 'built-in copy of spec.md numbers'
    if not data:
        data = {k: dict(v) for k, v in BUILTIN.items()}

    S, R = data['skeleton'], data['rows']
    d = lambda a, b: math.hypot(S[a][0] - S[b][0], S[a][1] - S[b][1])
    g = lambda k: [v for kk, v in R.items() if kk.startswith(k)][0]
    y = {'neck': g('neck'), 'shoulder': g('shoulder'), 'elbow': g('elbow'),
         'hip': g('hip'), 'wrist': g('wrist'), 'knee': g('knee'),
         'ankle': g('ankle'), 'sole': g('sole')}

    arm_lengths = {'upper_arm': d('shoulder', 'elbow'), 'forearm': d('elbow', 'wrist')}
    side_lengths = {**arm_lengths, 'thigh': y['knee'] - y['hip'], 'shin': y['ankle'] - y['knee']}
    front_lengths = {**arm_lengths, 'thigh': d('hip', 'knee'), 'shin': d('knee', 'ankle')}
    front_joints = {}
    for name, (x, yy) in S.items():
        front_joints[f'{name}_L'] = (-x, yy - y['hip'])
        front_joints[f'{name}_R'] = (x, yy - y['hip'])
    front_joints['neck'] = (0.0, y['neck'] - y['hip'])
    arm_dx1 = S['elbow'][0] - S['shoulder'][0]
    arm_dx2 = S['wrist'][0] - S['elbow'][0]
    side_joints = {
        'neck': (0.0, y['neck'] - y['hip']),
        'shoulder': (0.0, y['shoulder'] - y['hip']),
        'elbow': (arm_dx1, y['elbow'] - y['hip']),
        'wrist': (arm_dx1 + arm_dx2, y['wrist'] - y['hip']),
        'hip': (0.0, 0.0), 'knee': (0.0, y['knee'] - y['hip']),
        'ankle': (0.0, y['ankle'] - y['hip']),
        'sole': (0.0, y['sole'] - y['hip']),
    }
    data['y'] = y
    data['lengths'] = side_lengths  # master_body is the side-profile renderer
    data['view_lengths'] = {'side': side_lengths, 'front': front_lengths, 'back': dict(front_lengths)}
    data['view_joints'] = {
        'side': side_joints,
        'front': front_joints,
        'back': dict(front_joints),
    }
    data['source'] = src
    return data
