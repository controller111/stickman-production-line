import os, sys, unittest, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stickman import pose, motion, draw

class Slim(unittest.TestCase):
    def test_side_soles_and_bones(self):
        for name in ('walk_slow', 'run', 'sit'):
            m = motion.load(name); low = []
            for i in range(240):
                O = pose.side(m, i/240)
                for t in 'ab':
                    low.append(O['ankle_'+t][1]+pose.shoe_low(O['foot_'+t]))
                    for a, b, L in (('hip', 'knee', pose.THIGH), ('knee', 'ankle', pose.SHIN), ('shoulder', 'elbow', pose.UPPER), ('elbow', 'wrist', pose.FORE)):
                        self.assertAlmostEqual(float(np.linalg.norm(O[a+'_'+t]-O[b+'_'+t])), L, 6, name)
            print('  %s lowest sole %.5f H' % (name, min(low))); self.assertGreater(min(low), -1e-4, name)
    def test_front_back_motions_solve(self):
        for name in ('walk', 'walk_slow', 'run', 'jump', 'flight'):
            m = motion.load(name)
            for view in ('front', 'back'):
                for i in range(48):
                    O = pose.front(m, view, i/48)
                    if m.get('ground', True):
                        for t in 'ab': self.assertGreaterEqual(O['ankle_'+t][1], pose.ANKLE_H-1e-6, name)
    def test_side_flight_off_ground(self):
        m = motion.load('flight')
        for i in range(48): self.assertGreater(min(pose.side(m, i/48)['ankle_'+t][1] for t in 'ab'), 0.1)
    def test_every_outfit_draws_in_every_view(self):
        for name in draw.OUTFITS:
            for view in ('front', 'side', 'back'):
                img = np.full((800, 600, 3), 255, np.uint8); draw.character(img, pose.standing(view), name, (300, 780), 640)
                self.assertGreater(int((img < 200).any(2).sum()), 5000, name)

if __name__ == '__main__': unittest.main()
