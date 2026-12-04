import numpy as np
from scipy.spatial import ConvexHull

import benchmark_ood_recorded_tolerance as experiment


def test_ood_measures_role_marginals_and_joint_arrangement_separately():
    reference=np.array([[[0.,0.],[1.,1.]],[[1.,0.],[0.,1.]],
                        [[0.,1.],[1.,0.]],[[1.,1.],[0.,0.]]])
    hulls=[ConvexHull(reference[:,i]) for i in range(2)]
    in_sample=experiment.spatial_metrics(reference[0],reference,hulls)
    assert in_sample["target_nn_m"]==in_sample["object_nn_m"]==in_sample["joint_nn_m"]==0
    assert not in_sample["both_outside"]
    novel=experiment.spatial_metrics([[-.2,.5],[1.2,.5]],reference,hulls)
    assert novel["both_outside"]
    assert novel["target_nn_m"]>0 and novel["object_nn_m"]>0
    assert novel["score"]>in_sample["score"]
    # Novel pairing can have familiar marginals: report that distinction.
    paired=experiment.spatial_metrics([[0.,0.],[0.,0.]],reference,hulls)
    assert paired["target_nn_m"]==paired["object_nn_m"]==0
    assert paired["joint_nn_m"]>0
    assert not paired["both_outside"]
