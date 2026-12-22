import torch
import pytorch3d.transforms as pt

torch.manual_seed(0)
aa = torch.randn(200, 3) * 0.7
R = pt.axis_angle_to_matrix(aa)
# orthonormal?
I = torch.eye(3).expand_as(R)
assert torch.allclose(R @ R.transpose(-1, -2), I, atol=1e-4), "not orthonormal"
# axis_angle round trip via MATRIX (axis_angle itself is multi-valued for |angle|>pi)
aa2 = pt.matrix_to_axis_angle(R)
R_from_aa2 = pt.axis_angle_to_matrix(aa2)
assert torch.allclose(R, R_from_aa2, atol=1e-4), ("axis_angle", (R - R_from_aa2).abs().max().item())
# 6d round trip
d6 = pt.matrix_to_rotation_6d(R)
R3 = pt.rotation_6d_to_matrix(d6)
assert torch.allclose(R, R3, atol=1e-4), ("6d", (R - R3).abs().max().item())
# euler round trip
e = torch.randn(200, 3) * 0.3
Re = pt.euler_angles_to_matrix(e, "XYZ")
e2 = pt.matrix_to_euler_angles(Re, "XYZ")
Re2 = pt.euler_angles_to_matrix(e2, "XYZ")
assert torch.allclose(Re, Re2, atol=1e-4), ("euler", (Re - Re2).abs().max().item())
# quaternion round trip
q = torch.nn.functional.normalize(torch.randn(200, 4), dim=-1)
Rq = pt.quaternion_to_matrix(q)
q2 = pt.matrix_to_quaternion(Rq)
Rq2 = pt.quaternion_to_matrix(q2)
assert torch.allclose(Rq, Rq2, atol=1e-4), ("quat", (Rq - Rq2).abs().max().item())
print("ALL ROTATION ROUND-TRIPS PASS (pytorch3d shim numerically correct)")
