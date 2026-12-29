"""Whole-device NVML monitoring for the local Windows Isaac host."""
import ctypes as c
import json
import os
from pathlib import Path
import threading
import time


class Meter:
    def __init__(self):
        self.lib = c.WinDLL("nvml.dll") if os.name=="nt" else c.CDLL("libnvidia-ml.so.1")
        self.gpu=c.c_void_p()
        self.check(self.lib.nvmlInit_v2())
        self.check(self.lib.nvmlDeviceGetHandleByIndex_v2(0,c.byref(self.gpu)))
        self.samples=[]
        self.stop=threading.Event()
        self.read()
        self.thread=threading.Thread(target=self._run,daemon=True)
        self.thread.start()

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError("NVML status "+str(status))

    def read(self):
        m=(c.c_ulonglong*3)()
        u=(c.c_uint*2)()
        self.check(self.lib.nvmlDeviceGetMemoryInfo(self.gpu,c.byref(m)))
        self.check(self.lib.nvmlDeviceGetUtilizationRates(self.gpu,c.byref(u)))
        self.total=m[0]/2**20
        self.samples.append((time.time(),m[1]/2**20,u[0]))
        return m[1]/2**20

    def _run(self):
        while not self.stop.wait(.10):
            self.read()

    def report(self,start=0):
        self.read()
        if not self.thread.is_alive():
            raise RuntimeError("GPU monitor stopped")
        a=self.samples[start:]
        free=min(x[1] for x in a)
        return dict(total_mib=round(self.total),min_free_mib=round(free),
                    free_pct=round(100*free/self.total,2),gpu_pct=round(sum(x[2] for x in a)/len(a),1))

    def finish(self,path):
        self.stop.set()
        self.thread.join()
        path.write_text(json.dumps(self.samples))
        self.lib.nvmlShutdown()


def write(path, value):
    path=Path(path)
    temp=path.with_suffix(".writing")
    temp.write_text(value,encoding="utf8")
    os.replace(temp,path)


def dashboard(folder):
    rows=[]
    for p in folder.glob("*/events.jsonl"):
        for line in p.read_text(encoding="utf8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    rows.sort(key=lambda x:x["ts"])
    template=Path(__file__).with_name('d20.html').read_text(encoding="utf8")
    payload=json.dumps(rows,ensure_ascii=False).replace('<',r'\u003c')
    write(folder/'dashboard.html',template.replace('/*DATA*/',payload))
