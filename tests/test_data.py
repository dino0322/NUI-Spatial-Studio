import numpy as np
import pytest
from training.prepare_dataset import split_for
from evaluation.evaluate_depth import compare_depth

def test_group_split_repeatable():
    assert split_for('same-original')==split_for('same-original')
    assert set(split_for(str(i)) for i in range(1000))=={'train','val','style_test'}

def test_depth_affine_invariance_and_mask():
    a=np.arange(100,dtype=float).reshape(10,10);b=a*3+7
    b[0,0]=np.nan
    metrics=compare_depth(a,b)
    assert metrics['aligned_mae']<1e-8
    assert metrics['spearman']==pytest.approx(1)
    assert metrics['valid_pixels']==99
    with pytest.raises(ValueError):compare_depth(np.ones((2,2)),np.ones((2,2)))
