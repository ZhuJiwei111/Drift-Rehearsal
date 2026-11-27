"""Independent anchored CIEDE2000, source LPIPS and source DINO similarity."""
from __future__ import annotations
import argparse,importlib.metadata,json,os
from pathlib import Path
import numpy as np
from PIL import Image
from .results import generation_paths, image_references
from .data import PACKAGE_ROOT,load_tasks,select_tasks,load_color_reference_plan
from .scoring import delta_e00 as color
from .scoring.pixel_evidence import _resize_for

def anchored_delta(task,source,images,reference_plan):
    """Compute only the domains supplied by the validated fixed plan."""
    result=[]
    for turn,(current,cell) in enumerate(zip(images,reference_plan),1):
        state=cell["state"];ref=cell["reference_turn"]
        record=dict(index=task["index"],turn=turn,reference_turn=ref)
        if state=="NA_RESET":
            record.update(delta_e00=None,state=state)
        else:
            anchor=source if ref==0 else images[ref-1]
            reference=color.read_rgb(anchor,512)
            sample=color.read_rgb(current,512,(reference.shape[1],reference.shape[0]))
            delta=color.delta_e00(color.srgb_lab(reference),color.srgb_lab(sample))
            record.update(delta_e00=float(delta.mean()),state=state)
        result.append(record)
    return result

class SourceLPIPS:
    def __init__(self,alexnet):
        import torch,lpips
        if importlib.metadata.version("lpips")!="0.1.4":raise ValueError("LPIPS 0.1.4 is required")
        if not Path(alexnet).is_file():raise FileNotFoundError(alexnet)
        self.torch=torch
        self.net=lpips.LPIPS(net="alex",version="0.1",pretrained=True,pnet_rand=True,
                            verbose=False,eval_mode=True).cpu().float().eval()
        trunk=torch.load(alexnet,map_location="cpu",weights_only=True)
        features={name:trunk["features."+name.split(".",1)[1]]
                  for name in self.net.net.state_dict()}
        self.net.net.load_state_dict(features,strict=True)
        self.net.requires_grad_(False)
    def tensor(self,path):
        with Image.open(path) as image:rgb=np.asarray(image.convert("RGB"),dtype=np.uint8)
        return self.torch.from_numpy(_resize_for(rgb,256).copy()).permute(2,0,1).unsqueeze(0).float()/127.5-1
    def evaluate(self,source,current):
        with self.torch.inference_mode():
            return float(self.net(self.tensor(source),self.tensor(current)).flatten()[0])

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark",type=Path,default=PACKAGE_ROOT/"MTERBenchmark")
    p.add_argument("--tasks-file",type=Path,help="Task file relative to --benchmark")
    p.add_argument("--generated",type=Path,required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--split",help="Method split in the Parquet result dataset")
    p.add_argument("--dino-model",type=Path,required=True)
    p.add_argument("--alexnet",type=Path,required=True,help="Local alexnet-owt-7be5be79.pth")
    p.add_argument("--cv-root",type=Path,help="Reuse matching CV evidence, e.g. evaluation-output/cv")
    p.add_argument("--method",default=None);p.add_argument("--indices",nargs="+",type=int)
    a=p.parse_args(argv)
    a.method=a.method or a.split or a.generated.name
    tasks=select_tasks(load_tasks(a.benchmark,tasks_file=a.tasks_file),a.indices)
    reference_plan=load_color_reference_plan(a.benchmark,tasks)
    with generation_paths(a.generated,tasks,split=a.split) as paths:
        if a.output.exists():raise FileExistsError(a.output)
        a.output.parent.mkdir(parents=True,exist_ok=True)
        os.environ["DINOV2_MODEL_PATH"]=str(a.dino_model.resolve())
        from .scoring.cv_evidence import ChainEvidenceBuilder
        builder=ChainEvidenceBuilder(a.cv_root or a.output.parent/"cv",device="cpu");lpips=SourceLPIPS(a.alexnet)
        with a.output.open("x") as stream:
            for task in tasks:
                source=a.benchmark/task["image"];images=paths[task["index"]]
                ready=builder.ensure(a.method,task["index"],str(task["index"]),task["context"],source,images,image_references=image_references(a.generated,a.split,task["index"],source,images))
                cvrows=[json.loads(l) for l in ready["path"].read_text().splitlines()]
                for record,current,cv in zip(anchored_delta(task,source,images,reference_plan[str(task["index"])]),images,cvrows):
                    record.update(lpips_source=lpips.evaluate(source,current),dino_sim_source=cv["evidence"]["dino_sim_source"])
                    stream.write(json.dumps(record)+"\n");stream.flush()
if __name__=="__main__":main()
