import ast, shutil, sys
p = "/opt/qwen4/venv/lib/python3.12/site-packages/vllm/model_executor/models/config.py"
s = open(p).read()
if "[drafter-training]" in s:
    print("already patched"); sys.exit()
old = '            "dflash",  # [t2w-dflash-taps]\n        }:'
new = ('            "dflash",  # [t2w-dflash-taps]\n'
       '            "extract_hidden_states",  # [drafter-training] hidden-state export for DFlash2 fine-tuning\n'
       '        }:')
assert s.count(old) == 1, "pattern not found"
shutil.copy2(p, "/root/drafter/config.py.pre-extract")
s = s.replace(old, new)
ast.parse(s)
open(p, "w").write(s)
print("patched")
