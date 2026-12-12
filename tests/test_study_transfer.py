from itertools import combinations, product

import numpy as np
import pytest
import torch

from research.phytoadapt import study_model as sm
from research.phytoadapt import study_predict as api
from research.phytoadapt import study_repeat as sr
from research.phytoadapt import study_scores as sc
from research.phytoadapt.drought_contrasts import stratum
from research.phytoadapt.drought_matrices import kitaake_map
from research.phytoadapt.public_history import selected
from research.phytoadapt.study_train import split


def test_identity_and_treatment():
    template = '1\t.\tgene\t.\t.\t.\t.\t.\tgene_id "{}"; db_xref "Phytozome:OsKitaake{}";'
    assert kitaake_map([template.format(k, v) for k, v in
                        [("a",1),("b",1),("c",2),("c",3),("d",4)]]) == {"d":"OsKitaake4"}
    assert stratum("PRJNA637522", "B73_WS1", "B73", "leaf", 1)
    assert not stratum("PRJNA637522", "B73_WS2", "B73", "leaf", 1)
    assert not stratum("PRJNA637522", "B73_WS1", "B73", "leaf", 0)
    assert not stratum("PRJNA573054", "Stress OE-1", "DH4866", "leaf", 1)
    assert not stratum("PRJNA530826", "D1-1", "rice", "stem and leaf", 1)


def test_no_withheld_information_in_history():
    rows = [dict(source=s,tissue=t) for s,t in
            [("a","leaf"),("a","root"),("b","leaf"),("b","shoot"),("c","shoot")]]
    dna = np.zeros((4,640))
    values = np.random.default_rng(3).random((5,3,4))
    before = list(sm.episodes("plant",rows,values,dna))
    values[:2] *= 100
    after = list(sm.episodes("plant",rows,values,dna))
    assert sum(e.weight for e in before) == pytest.approx(1.)
    assert before[0].support == ("b","c")
    assert selected(rows, "a", "leaf") == {"b":([rows[2]],True), "c":([rows[4]],False)}
    np.testing.assert_array_equal(before[0].history, after[0].history)
    np.testing.assert_array_equal(before[0].history[:,0,0], values[2,0])
    assert not np.allclose(before[0].target, after[0].target)
    with pytest.raises(ValueError, match="Source overlap"):
        split({"plant":before,"other":after}, "plant")


@pytest.mark.parametrize("mode",sm.MODES)
def test_masks_equivariance_and_gradients(mode):
    model = sm.StudySet(mode)
    x = torch.rand(4,3,5)
    valid = torch.tensor([[True,True,False]]*4)
    dna = torch.rand(4,640)
    mu, std = model(x, valid, dna)
    sm.loss(mu, std, torch.rand_like(mu)).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    x[:,2] += 100
    x[:,:,0] *= -1
    y, sig = model(x.flip(1), valid.flip(1), dna)
    torch.testing.assert_close(y, mu if mode == "dna" else -mu)
    torch.testing.assert_close(sig, std)


def test_all_splits_identity_unequal_replicates():
    def halves(a):
        return [(np.mean(a[list(i)]), np.delete(a,i).mean()) for i in combinations(range(len(a)),len(a)//2)]
    a, b = np.array([1.,2.,5.]), np.array([3.,4.,7.,8.])
    products = [(x-y)*(z-w) for (x,z),(y,w) in product(halves(b),halves(a))]
    delta = b.mean()-a.mean()
    se = np.sqrt(b.var(ddof=1)/len(b)+a.var(ddof=1)/len(a))
    d, v, _ = sr.aggregate(np.array([[delta,se,a.mean()]]))
    assert d*d-v == pytest.approx(np.mean(products))


def test_level_ablation():
    x = torch.rand(4,3,8)
    mask = torch.ones(4,3,dtype=torch.bool)
    model = sr.RepeatSet("level_only")
    y = model(x, mask)
    x[:,:,:5] *= 50
    x[:,:,6:] *= 50
    torch.testing.assert_close(model(x,mask),y)
    model = sr.RepeatSet("blind_level")
    y = model(x, mask)
    x[:,:,5] *= 50
    torch.testing.assert_close(model(x,mask),y)


def test_ties():
    np.testing.assert_allclose(sc.fractional_top(np.array([1.,2.,2.,4.]),2),[0,.5,.5,1])
    assert sc.amplitude(np.zeros(10),np.arange(10.))["top20"] == pytest.approx(.2)


def test_external_cpu_bundle(tmp_path):
    example = api.BUNDLE/"history.csv"
    names, x = api.inputs(example,"PRJEB31651")
    out = tmp_path/"result.csv"
    api.save(names, api.infer(x,"maize"), out)
    truth = np.genfromtxt(api.BUNDLE/"example.csv",delimiter=",",skip_header=1,usecols=(1,2,3))
    actual = np.genfromtxt(out,delimiter=",",skip_header=1,usecols=(1,2,3))
    np.testing.assert_allclose(actual,truth,atol=1e-5)
    with pytest.raises(ValueError, match="leakage"):
        api.inputs(example,"PRJNA378714")
    malformed = tmp_path/"invalid.csv"
    malformed.write_text(example.read_text() + example.read_text().splitlines()[1]+"\n")
    with pytest.raises(ValueError, match="Repeated"):
        api.inputs(malformed,"hidden")


def test_extended_cpu_bundle():
    genes, x = api.inputs(api.BUNDLE/"extended.csv","PRJEB31651")
    result = api.infer(x, "maize")
    expected = np.genfromtxt(api.BUNDLE/"extended_example.csv",delimiter=",",skip_header=1,usecols=(1,2,3,4))
    assert len(genes) == len(expected) == 50
    np.testing.assert_allclose(result[np.argsort(-result[:,3])],expected,atol=1e-5)
    with pytest.raises(ValueError, match="six studies"):
        api.infer(x[:,:2],"maize")
