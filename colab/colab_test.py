import subprocess, time
def sh(c):
    print("\n$",c,flush=True); t=time.time()
    p=subprocess.Popen("cd /content && "+c,shell=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    for l in p.stdout: print(l,end="",flush=True)
    p.wait(); print(f"[exit {p.returncode}, {time.time()-t:.0f}s]",flush=True)
    if p.returncode: raise SystemExit(1)
sh("python training/prepare_data.py --shards 1")
sh("ls -l train.bin val.bin")
sh("python training/train.py --out test --steps 50 --batch 32 --accum 4")
sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv")
sh("python training/train.py --out test --steps 60 --batch 32 --accum 4")  # checks resume
sh("python inference/generate.py --ckpt test/model.pt --tokens 40")
