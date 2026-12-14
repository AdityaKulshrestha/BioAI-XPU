import os, sys, torch
from torch.profiler import profile, ProfilerActivity
from boltz.main import cli
with profile(activities=[ProfilerActivity.CPU], with_stack=True, record_shapes=True) as prof:
    cli(sys.argv[1:], standalone_mode=False)
ka = prof.key_averages(group_by_stack_n=6)
rows=[e for e in ka if e.key in ("aten::_local_scalar_dense","aten::nonzero","aten::item","aten::_linalg_svd","aten::index","aten::masked_select")]
for e in sorted(rows,key=lambda e:-e.count)[:12]:
    print(e.key,e.count,round(e.cpu_time_total/1e3),"ms")
    print("  ", " <- ".join(e.stack[:5]).replace(os.getcwd() + "/",""))
