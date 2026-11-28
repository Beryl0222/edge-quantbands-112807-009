"""核对采集端提供的样本协议。"""
import unittest

import numpy

from materials import manifest, read


class CaptureTest(unittest.TestCase):
    def test_capture_examples(self):
        events = manifest()
        tensors = {name: read(name) for name in events['tensors']}
        self.assertTrue(any(row[4] == "inf" for row in events["rows"]))
        self.assertTrue(any(row[3] < events["refinements"][row[0]] < row[4] for row in events["rows"] if row[0] in events["refinements"]))
        self.assertTrue(events["requests"][0][1]-events["requests"][0][2] < events["requests"][-1][1]-events["requests"][-1][2])
