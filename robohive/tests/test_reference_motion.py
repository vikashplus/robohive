import unittest

import numpy as np

from robohive.logger.reference_motion import ReferenceMotion


class TestReferenceMotion(unittest.TestCase):
    def test_interpolate_between_nonuniform_samples(self):
        motion = ReferenceMotion({
            'time': np.array([0., 0.1, 0.5]),
            'robot': np.array([[0., 0.], [2., -1.], [6., 3.]]),
            'robot_vel': np.array([[0.], [-2.], [6.]]),
            'object': np.array([[0.], [4.], [8.]]),
        })

        frame = motion.get_reference(0.2)
        np.testing.assert_allclose(frame.robot, [3., 0.], atol=1e-12)
        np.testing.assert_allclose(frame.robot_vel, [0.], atol=1e-12)
        np.testing.assert_allclose(frame.object, [5.])

    def test_interpolate_without_optional_tracks(self):
        motion = ReferenceMotion({
            'time': np.array([0., 1., 2.]),
            'robot': np.array([[2.], [6.], [8.]]),
        })

        frame = motion.get_reference(0.25)
        np.testing.assert_allclose(frame.robot, [3.])
        self.assertIsNone(frame.robot_vel)
        self.assertIsNone(frame.object)
