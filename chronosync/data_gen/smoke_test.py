"""CPU/GPU smoke test: tiny U|V and V|U ERDMs for 2 epochs, then a short ChronoSync rollout.

Run from chronosync/ after:
    python data_gen/fhn.py --n 64 --mode cond --out smoke/FHN_cond.pt
    python data_gen/fhn.py --n 8 --mode joint --out smoke/FHN_joint_test.pt --seed 1
The error it prints is meaningless (2 epochs); it only checks the pipeline runs.
"""
import sys, glob, torch
sys.path.insert(0, ".")
from dataclasses import replace
import chronosync.train as tr
from run_train import apply_patches
apply_patches(tr)  # Windows single-device etc.; the authors' train.py stays unchanged
from chronosync.inference import load_erdm_dataspace, erdm_joint_rolling_sample_coupled
base = dict(data_path="smoke/FHN_cond.pt", erdm_max_epochs=2, batch_size=8, c_base=16,
            blocks_per_stage=(1,1,1,1), rolling_roll_steps=16)
for tgt, oth in (("U","V"),("V","U")):
    tr.main(replace(tr.cfg, target_field=tgt, other_field=oth, out_dir=f"checkpoints_smoke/{tgt}", **base))
bu = load_erdm_dataspace(glob.glob("checkpoints_smoke/U/erdm/last.ckpt")[0], "cpu")
bv = load_erdm_dataspace(glob.glob("checkpoints_smoke/V/erdm/last.ckpt")[0], "cpu")
d = torch.load("smoke/FHN_joint_test.pt"); B, W = 2, 16
U, V = d["U"][:B,None], d["V"][:B,None]
iu, iv = d["initU"][:B,None], d["initV"][:B,None]
up, vp = erdm_joint_rolling_sample_coupled(bu, bv, init_u_full=iu, init_v_full=iv,
    x0_init_u=(U[:,:,:W]-bu.mu_o)/bu.sd_o, x0_init_v=(V[:,:,:W]-bv.mu_o)/bv.sd_o,
    roll_steps=W, n_cln=1, num_frames=20, N_steps=4, splitting_mode="lie",
    lambda_heun=0.25, n_boot_roll=1, verbose=False)
print("pred", tuple(up.shape), "relL2 U", (torch.linalg.norm(up-U[:,:,:21])/torch.linalg.norm(U[:,:,:21])).item())
