from timing3 import MotionLibrary,root,torch,prepare,fingerprint
torch.set_num_threads(2)
seen=set()
for name in ('stage_d_m01','U1_holdout_v1','U2_blind','U3_train','U3_blind'):
    bank=MotionLibrary(root/name/'library')
    seen.update(fingerprint(bank.get(k)[0]) for k in bank.clips)
prepare([(2,f,3,34,72,r) for f in (1,0) for r in (12,13,15,16)],'U3_speed','K',seen)
