import unittest
from music import ROOT,generate,read_notes,midi,SCALE

class Tests(unittest.TestCase):
    def test_model(self):
        notes=generate(42,1.25,32)
        self.assertEqual(notes,[SCALE[i] for i in read_notes(ROOT/'sample.mid')])
        self.assertEqual(len(notes),32)
        self.assertNotEqual(notes,generate(13,1.25,32))
        self.assertEqual(midi(notes),(ROOT/'sample.mid').read_bytes())
        corpus=[read_notes(f) for f in (ROOT/'corpus').glob('*.mid')]
        self.assertEqual(len(corpus),48)
        self.assertNotIn([SCALE.index(n) for n in notes],corpus)
