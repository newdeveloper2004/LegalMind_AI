"""Run locked validation prompts against one OpenAI-compatible model endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import httpx


def outputs(response):
    data=json.loads(response)
    assert set(data)=={"applicable_law","verdict","remedy"}
    assert isinstance(data["verdict"],str) and data["verdict"].strip()
    assert isinstance(data["remedy"],str) and data["remedy"].strip()
    assert isinstance(data["applicable_law"],list) and all(type(i) is int for i in data["applicable_law"])
    return data


def run(input_file, lock_file, endpoint, model, output, workers):
    lock=json.loads(lock_file.read_text(encoding="utf-8"))
    input_sha=sha256(input_file.read_bytes()).hexdigest()
    if input_sha!=lock["sha256"]["validation-inputs.jsonl"]:
        raise ValueError("Validation inputs differ from the lock")
    rows=[json.loads(line) for line in input_file.read_text(encoding="utf-8").splitlines()]
    assert len({r["judgment_id"] for r in rows})==len(rows)==273
    assert output.parent.is_dir()
    key=os.environ["JUDGESIM_LLM_API_KEY"]
    with httpx.Client(base_url=endpoint.rstrip("/"),timeout=160,
                      headers={"Authorization":f"Bearer {key}"}) as client:
        def run_one(row):
            request={"model":model,"messages":row["messages"],**row["settings"]}
            error=""
            raw=""
            for attempt in range(3):
                try:
                    response=client.post("/chat/completions",json=request)
                    response.raise_for_status()
                    raw=response.json()["choices"][0]["message"]["content"]
                    try:
                        ruling=outputs(raw)
                    except (ValueError,AssertionError,TypeError):
                        return {"judgment_id":row["judgment_id"],"invalid_output":True,"raw":raw}
                    return {"judgment_id":row["judgment_id"],"ruling":ruling}
                except (httpx.HTTPError,ValueError,KeyError,IndexError) as exc:
                    error=type(exc).__name__
                    if attempt<2:
                        time.sleep(2**attempt)
            return {"judgment_id":row["judgment_id"],"request_error":error}
        with output.open("x",encoding="utf-8",newline="\n") as fh,ThreadPoolExecutor(max_workers=workers) as pool:
            for row in pool.map(run_one,rows):
                fh.write(json.dumps({"validation_inputs_sha256":input_sha,"model":model,**row},ensure_ascii=False)+"\n")
                fh.flush()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path)
    p.add_argument("lock",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--endpoint",required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args()
    run(a.inputs,a.lock,a.endpoint,a.model,a.output,a.workers)
