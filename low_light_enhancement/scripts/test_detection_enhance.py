import sys,unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from detection_enhance import LowLightEnhancer

class EnhancementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine=LowLightEnhancer('cpu')
        cls.image=np.random.default_rng(253).random((16,24,3),dtype=np.float32)*.25

    def test_identity_and_native_shape(self):
        np.testing.assert_array_equal(self.engine.enhance(self.image,strength=0),self.image)
        result=self.engine.enhance(self.image)
        self.assertEqual(result.shape,self.image.shape)
        self.assertTrue(np.isfinite(result).all() and result.min()>=0 and result.max()<=1)

    def test_blend_is_exact_convex_combination(self):
        full=self.engine.enhance(self.image,strength=1)
        partial=self.engine.enhance(self.image,strength=.25)
        np.testing.assert_allclose(partial,.75*self.image+.25*full,atol=1e-7)

    def test_invalid_inputs(self):
        for kwargs in [{'strength':-1},{'strength':float('nan')},{'denoise_strength':-1},{'steps':3}]:
            with self.assertRaises(ValueError): self.engine.enhance(self.image,**kwargs)
        with self.assertRaises(ValueError): self.engine.enhance(np.full((4,4,3),np.nan,dtype=np.float32))

if __name__=='__main__':unittest.main()
