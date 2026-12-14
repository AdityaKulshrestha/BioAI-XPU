import sys
import torch
from torch.profiler import profile, ProfilerActivity
from boltz.main import cli

args = sys.argv[1:]
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU], record_shapes=False) as prof:
    try:
        cli(args, standalone_mode=False)
    finally:
        torch.xpu.synchronize()
with open("profile_table_xpu.txt", "w") as f:
    f.write(prof.key_averages().table(sort_by="xpu_time_total", row_limit=30, max_name_column_width=70))
with open("profile_table_cpu.txt", "w") as f:
    f.write(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20, max_name_column_width=70))
prof.export_chrome_trace("trace.json")
