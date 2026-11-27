"""Auxiliary MSE/LME scoring with user-provided task files and an explicit Judge endpoint."""
from __future__ import annotations
import argparse,base64,io,json
from pathlib import Path
from types import SimpleNamespace
from PIL import Image
from .data import load_tasks,select_tasks,turn_paths
from .transport import LLMClient,add_judge_options
from .scoring import mse,lme

class OfficialResponses:
    def __init__(self,client):
        self.client=client;self.responses=self
    def create(self,*,model,input,**kwargs):
        content=[]
        for part in input[0]["content"]:
            if part["type"]=="input_text":content.append({"type":"text","text":part["text"]})
            elif part["type"]=="input_image":content.append({"type":"image_url","image_url":{"url":part["image_url"]}})
            else:raise ValueError("Unsupported official image/text part")
        response=self.client.chat([{"role":"user","content":content}],temperature=0,max_tokens=2048,
                                  extra_payload={"chat_template_kwargs":{"enable_thinking":False}})
        return SimpleNamespace(output_text=response.content)

def mse_client(client):
    def call(prompt,images):
        parts=[]
        for image in images:
            buffer=io.BytesIO();image.save(buffer,format="PNG")
            parts.append((base64.b64encode(buffer.getvalue()).decode(),"image/png"))
        raw=client.chat([{"role":"user","content":prompt}],images=parts,temperature=0,max_tokens=2048,
                        extra_payload={"chat_template_kwargs":{"enable_thinking":False}}).content
        value=mse.parse_mixed_string(raw)
        if not isinstance(value,dict) or "prompt_following" not in value:
            import re
            for candidate in re.findall(r"\{[^{}]*\}",raw):
                parsed=mse.parse_mixed_string(candidate)
                if isinstance(parsed,dict) and "prompt_following" in parsed:value=parsed
        return value
    return call

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark",type=Path,required=True,help="Official data adapted to tasks.jsonl + images")
    p.add_argument("--kind",choices=("mse","lme"),required=True)
    p.add_argument("--generated",type=Path,required=True);p.add_argument("--api-url",required=True)
    p.add_argument("--judge-model",required=True);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--indices",nargs="+",type=int);add_judge_options(p);a=p.parse_args(argv)
    tasks=select_tasks(load_tasks(a.benchmark),a.indices);expected=5 if a.kind=="mse" else 10
    if any(len(t["context"])!=expected for t in tasks):raise ValueError("Official benchmark horizon differs")
    images={t["index"]:turn_paths(a.generated,t["index"],expected) for t in tasks}
    if a.output.exists():raise FileExistsError(a.output)
    client=LLMClient("openai",a.judge_model,api_url=a.api_url,profile=a.judge_profile,config=a.judge_config);results={};collapse={}
    previous=lme.make_client;lme.make_client=lambda key:OfficialResponses(client)
    try:
        for task in tasks:
            source=a.benchmark/task["image"];current=images[task["index"]]
            if a.kind=="mse":
                with Image.open(source) as opened:src=opened.convert("RGB")
                frames=[]
                for path in current:
                    with Image.open(path) as opened:frames.append(opened.convert("RGB"))
                result=mse.eval_example(mse_client(client),task["context"],frames,src,6,mode="full")
            else:
                info=("explicit-endpoint",a.judge_model)
                result=lme.score_session(info,task["context"],[str(source),*map(str,current)],6,6)
                cells={}
                for k,path in enumerate(current,1):
                    cell=lme.score_collapse_turn(info,str(source),str(path),task["context"][:k])
                    if cell is None:raise ValueError("Technically incomplete LME collapse evaluation")
                    cells[k]=cell
                collapse[task["index"]]=cells
            if "error" in result:raise ValueError(result["error"])
            results[task["index"]]=result
    finally:lme.make_client=previous
    summary=(mse.aggregate(list(results.values()),len(tasks),expected) if a.kind=="mse"
             else lme.lme_report(results,collapse,expected,len(tasks)))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps({"kind":a.kind,"judge_model":a.judge_model,"judge":client.describe(),
                                   "summary":summary,"results":results,"collapse":collapse},ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__":main()
