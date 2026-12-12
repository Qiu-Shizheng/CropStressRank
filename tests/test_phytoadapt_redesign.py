import gzip
import json

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix

from research.phytoadapt.data import read_and_audit
from research.phytoadapt.field_context import SeasonalKernel, neighborhood
from research.phytoadapt.field_gate import features, ReliabilityGate
from research.phytoadapt.field_missing import bracket
from research.phytoadapt.pair_eval import cluster_interval, metrics
from research.phytoadapt.pair_model import PairReadout, alignment, objective
from research.phytoadapt.response_features import words
from research.phytoadapt.response_pairs import annotation, promoter_sequences, separate
from research.phytoadapt.rice_populations import populations
from research.phytoadapt.saturation_eval import by_gene
from research.phytoadapt.track_pairs import segments
from research.phytoadapt.track_transfer import subsets
from research.phytoadapt.track_comparison import bootstrap, rank_statistics
from research.phytoadapt.pair_specificity import matched


@pytest.mark.parametrize("key",["protein_similarity_cluster","partition_component"])
def test_new_partition_leak(tmp_path,key):
    rows = [dict(record_id=i,gene_key=i,species="rice",protein_sequence=p,split=s,
                 **{key:"x"}) for i,(p,s) in enumerate([("AA","train"),("CT","val")])]
    f = tmp_path/"rows"
    f.write_text("\n".join(map(json.dumps,rows)))
    with pytest.raises(ValueError, match="leakage"):
        read_and_audit(f)


def test_direct_cited_imp_only(tmp_path):
    f = tmp_path/"gaf.gz"
    with gzip.open(f,"wt") as h:
        for i,(code,ref,qualifier) in enumerate([("IMP","PMID:2","involved_in"),
                                                 ("IMP","PMID:3","NOT|involved_in"),
                                                 ("IEA","PMID:4","enables"),
                                                 ("IMP","GO_REF:3","involved_in")]):
            row = ["AGI_LocusCode",f"AT1G0000{i}","",qualifier,"GO:0009414",ref,code,"","P",
                   "","","protein","taxon:3702","20250101","TAIR","",""]
            h.write("\t".join(row)+"\n")
    mapping,audit = annotation(f,"arabidopsis")
    assert list(mapping)==["AT1G00000"]
    assert mapping["AT1G00000"]["water_deprivation"]=={"PMID:2"}
    assert audit["negated_skipped"]==1


def test_effective_dna_and_papers_filtered():
    def item(k,dna,paper,split):
        return dict(component="f",cluster="c",dna=dna,aa=k,split=split,pmids=[paper])
    keep,dropped = separate([item("A","AAG","p1","train"),item("C","CTT","p2","rice"),
                             item("D","CCT","p1","rice"),item("E","AAA","p3","rice")])
    assert len(keep)==2 and not keep[-1]["distant"]
    assert sum(dropped["rice"].values())==2


def test_upstream_bounds(tmp_path):
    f = tmp_path/"dna"
    f.write_text(">a|x::1:5-2055(-)\n"+"G"*2050+"\n")
    assert promoter_sequences(f)=={"X":"G"*2048}
    f.write_text(">a|x::1:5-2055(-)\nG\n")
    with pytest.raises(ValueError):
        promoter_sequences(f)


def test_word_views_never_cross_a_block():
    x = words("AACCGGTT","ACGT",(2,),4)
    assert x.sum()==6 and x[0,6]==0 and x[1,6]==0
    assert words("AAAANAAA","ACGT",(2,),4).sum()==5


def test_training_masks_and_inputs():
    model = PairReadout(8,12,width=16).eval()
    a,b = torch.randn(5,8),torch.randn(5,12)
    assert torch.equal(model(a,b,"protein")[0],model(a*0,b,"protein")[0])
    assert torch.equal(model(a,b,"dna")[0],model(a,b*0,"dna")[0])
    assert alignment(model,[a,a],[b,b],torch.zeros(5),True).item()==0
    output, study = model(a,b,"interaction")
    output.retain_grad()
    objective(output,study,torch.zeros_like(output),torch.tensor([0.,1.,0.,1.,1.]),
              torch.ones(7),torch.tensor(1.),True).backward()
    assert output.grad[0].abs().sum()==0 and output.grad[1].abs().sum()>0


def test_ranking_ties_and_no_positives():
    y = np.array([1,0,0,0,0])
    m = metrics(y,np.ones(5))
    assert m["hits"]==.2 and m["ap_lift"]==1
    assert "ap" not in metrics(np.zeros(5),np.zeros(5))
    ci = cluster_interval(y,np.ones(5),np.arange(5),draws=100)
    np.testing.assert_allclose(ci["bounds_ap_lift_recall"][1:], [[1,1],[.2,.2]])


def test_field_parity_and_missing_se():
    a = np.array([1.,0.,-3.])
    se = np.array([np.nan,.2,.3])
    gate = ReliabilityGate(True)
    x,y = (torch.from_numpy(features(t,se)) for t in (a,-a))
    assert torch.isfinite(x).all() and x[0,-1]==0
    torch.testing.assert_close(gate(x),-gate(y))
    m = SeasonalKernel()
    x = torch.rand(20,11)
    y = x.clone()
    y[:,:3] *= -1
    torch.testing.assert_close(m(x),-m(y))


def test_dates_do_not_bridge_recovery():
    basis = dict(genotype="A",tissue="Leaf",phase="Pre:Drought")
    cells = [dict(**basis,time_point=i) for i in ("28","21")]
    cells.append(dict(basis,phase="Pre:Recovery",time_point="25"))
    assert [r["time_point"] for r in neighborhood(cells[1],cells)]==["21","21","28"]
    assert bracket([10,20],12)=={10:.8,20:.2}
    assert bracket([10,20],25)=={20:1.}
    assert bracket([],10)=={}


def test_unmatched_nuclei_excluded_and_missing_rejected():
    mat = csr_matrix(np.ones((2,15),dtype=np.int64))
    assert populations(mat,list(range(-1,14))).sum()==28
    with pytest.raises(ValueError):
        populations(mat,[1]*15)


def test_single_source_has_no_bootstrap():
    x = np.zeros((2,2))
    assert by_gene(x,{"model":x},np.array(["a","a"]))=={}


def test_disjoint_tracks_and_training_intersection():
    with pytest.raises(ValueError,match="overlap"):
        segments(["1 0 10 train","1 9 20 test"])
    assert segments(["1 0.0 10 train","1 10 20 test"])["1"][1]==(10,20,"test")
    rows = [{"split":k} for k in ("train","train","val","rice","train")]
    signal = np.ones((5,4))
    signal[-1,0] = np.nan
    train, held = subsets(rows,signal,np.array(["train","test","train","test","train"]))
    assert train.tolist()==[True,False,False,False,False]
    assert not any((train & v).any() for v in held.values())
    assert np.flatnonzero(held["rice_root_author_test"]).tolist()==[3]


def test_matching_does_not_use_same_component():
    result = matched(np.arange(6).reshape(3,2),np.array([True,False,False]),
                     np.array(["a","a","b"]),np.array([.7,.8,.2]),neighbors=1)
    assert result["concordance"]==1


def test_paired_bootstrap_matches_explicit_weighted_records():
    y = np.array([0,1,0,1,0])
    score = np.array([.3,.3,.2,.1,.1])
    weight = np.array([1,2,0,3,2])
    actual = rank_statistics(y,score,weight)
    expected = metrics(np.repeat(y,weight),np.repeat(score,weight))
    np.testing.assert_allclose(actual,[expected[k] for k in ("ap","ap_lift","recall")])
    report = bootstrap(y,{"observed":score,"control":score},np.arange(5),repeats=50)
    np.testing.assert_array_equal(report["observed_minus_comparator"]["control"],np.zeros((3,2)))
