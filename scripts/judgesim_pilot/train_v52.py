"""Preflight by default. A fresh, assistant-only QLoRA run requires --train."""
from collections import Counter
from hashlib import sha256
import argparse
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from transformers import AutoTokenizer

from resume import restore_state, unpack_checkpoint, write_checkpoint


def digest(path):
    with path.open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream,"sha256").hexdigest()


def validate_v52(messages, answer, row):
    user = json.loads(messages[1]["content"])
    requests, decisions = user["requests"], answer["decisions"]
    ids = [q["id"] for q in requests]
    if not ids or len(set(ids)) != len(ids) or ids != [d["id"] for d in decisions]:
        raise ValueError(f"Row {row}: missing, duplicate or reordered V4 decision")
    for q, d in zip(requests, decisions, strict=True):
        if any(q[key] != d[key] for key in ("requester", "affected")) or (
            "proceeding" in d and d["proceeding"] != q.get("proceeding")
        ):
            raise ValueError(f"Row {row}: V4 scope mismatch for {q['id']}")
        for value in (q["current_request"], d["reasoning"], d["formal_verdict"], d["remedy"]):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Row {row}: empty V4 field for {q['id']}")
        if d["relief_extent"] not in ("full","partial","none","undetermined") or not d["operative_actions"] or not set(d["operative_actions"]) <= set(['acquit', 'preserve', 'release', 'grant_bail', 'remand', 'set_aside', 'property_relief', 'refuse_bail', 'convert_to_appeal', 'continue_proceedings', 'deny_relief', 'procedural_permission', 'require_security', 'refuse_leave', 'modification', 'restore', 'cancel_bail', 'threshold_dismissal', 'direction', 'reconsider', 'refuse_enhancement', 'financial_relief', 'close_as_infructuous', 'transfer_custody', 'award_costs', 'dismiss', 'decline_death_confirmation', 'return_to_custody', 'discharge_sureties', 'custody_credit', 'interim_protection', 'conditional_payment', 'suspend_sentence']):
            raise ValueError("invalid V5.2 action or extent")
    return {d["formal_verdict"] for d in decisions}


def load_inputs(root):
    lock=json.loads((root/"lock.json").read_text(encoding="utf-8"))
    config=lock["training"]
    files={**lock["training_files"],**{
        f"checkpoint-957/{name}":h for name,h in config["checkpoint_sha256"].items()}}
    for name,expected in files.items():
        if digest(root/name)!=expected:
            raise ValueError(f"Input hash mismatch for {name}")
    checkpoint=root/"checkpoint-957"
    adapter=json.loads((checkpoint/"adapter_config.json").read_text(encoding="utf-8"))
    if adapter["base_model_name_or_path"]!=config["base_model"] or adapter["peft_type"]!="LORA":
        raise ValueError("Checkpoint base or adapter type differs from the lock")
    tok=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    eot=tok.convert_tokens_to_ids("<|eot_id|>")
    if eot is None or eot==tok.unk_token_id:
        raise ValueError("Tokenizer is missing the Llama chat stop token")
    records=[]
    prompts=set()
    labels=Counter()
    tasks=Counter()
    task_weights = config.get("task_weights")
    for line in (root/"train.jsonl").read_text(encoding="utf-8").splitlines():
        example=json.loads(line)
        messages=example["messages"]
        if [x["role"] for x in messages]!=["system","user","assistant"]:
            raise ValueError("Invalid message roles in training data")
        answer = json.loads(messages[-1]["content"])
        task = example.get("task", "legacy")
        row = len(records) + 1
        if task == "simulation_v52":
            verdicts = validate_v52(messages, answer, row)
            labels[next(iter(verdicts)) if len(verdicts) == 1 else "Mixed outcomes"] += 1
        if task_weights:
            if task not in task_weights:
                raise ValueError(f"Unexpected training task: {task}")
            weight = task_weights[task]
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("Training task weights must be finite and positive")
            if task == "simulation":
                if not answer["dispositions"]:
                    raise ValueError("A simulation example needs a disposition")
                verdicts = {item["verdict"] for item in answer["dispositions"]}
                labels[next(iter(verdicts)) if len(verdicts) == 1 else "Mixed outcomes"] += 1
            elif task == "order_extraction" and not all(k in answer for k in ("formal_orders", "operative_actions")):
                raise ValueError("An extraction example needs both target fields")
        else:
            if task != "simulation_v52":
                labels[answer["verdict"]] += 1
            weight = 1.0
        tasks[task] += 1
        prefix=tok.apply_chat_template(messages[:-1],tokenize=True,truncation=False,add_generation_prompt=True)
        full=tok.apply_chat_template(messages,tokenize=True,truncation=False,add_generation_prompt=False)
        prefix,full=as_ids(prefix),as_ids(full)
        if len(full) > config["max_length"]:
            raise ValueError(f"Row {row}: {len(full)} tokens exceed {config['max_length']}. Refusing to truncate.")
        if task == "simulation_v52":
            decoded = tok.decode(full[len(prefix):-1], skip_special_tokens=False,
                                 clean_up_tokenization_spaces=False)
            if decoded != messages[-1]["content"] or full[-1] != eot or full.count(eot) != 3:
                raise ValueError(f"Row {row}: incomplete V4 answer or invalid stop boundary")
        if full[:len(prefix)]!=prefix or len(full)<=len(prefix)+1:
            raise ValueError("Tokenizer boundary or context length is invalid")
        if full[-1] not in {eot,tok.eos_token_id}:
            raise ValueError("Assistant response does not end at the chat stop token")
        prompts.add(tuple(prefix))
        records.append((full,[-100]*len(prefix)+full[len(prefix):],weight,task))
    if len(records)!=config["training_examples"] or not prompts:
        raise ValueError("Training row count differs from the lock")
    if task_weights and dict(tasks) != config.get("task_counts"):
        raise ValueError("Training task counts differ from the lock")
    stats={"training_examples":len(records),"distinct_train_prompts":len(prompts),
           "max_sequence_tokens":max(len(row[0]) for row in records),
           "max_supervised_tokens":max(sum(x!=-100 for x in row[1]) for row in records),
           "optimizer_steps":math.ceil(len(records)/config["gradient_accumulation"]),"verdicts":dict(labels),
           "tasks":dict(tasks)}
    return config,checkpoint,tok,records,stats


def as_ids(value):
    return value["input_ids"] if isinstance(value,dict) or hasattr(value,"keys") else value


def train(config,checkpoint,tok,records,out,checkpoint_dir,run_identity,resume_archive,scratch):
    from peft import PeftModel, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, get_linear_schedule_with_warmup

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU")
    if out.exists():
        raise FileExistsError(f"Choose a fresh local output directory: {out}")
    manifest = None
    history = []
    adapter = checkpoint
    batch = config["gradient_accumulation"]
    total = math.ceil(len(records) / batch)
    if resume_archive:
        manifest, history = unpack_checkpoint(resume_archive, scratch)
        if any(manifest.get(key) != value for key, value in run_identity.items()):
            raise ValueError("Checkpoint belongs to a different training bundle or format")
        completed = manifest["step"]
        if (
            not 1 <= completed <= total
            or (completed % 5 != 0 and completed != total)
            or len(history) != completed
            or any(
                row["step"] != step
                or row["examples"] != min(batch, len(records) - (step - 1) * batch)
                or not math.isfinite(row["loss"])
                for step, row in enumerate(history, 1)
            )
        ):
            raise ValueError("Checkpoint training history does not match the locked schedule")
        adapter = scratch / "adapter"
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    dtype_name = (
        manifest["dtype"] if manifest else
        "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    )
    if dtype_name not in {"float16", "bfloat16"}:
        raise ValueError(f"Invalid saved model dtype: {dtype_name}")
    if dtype_name == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This checkpoint requires a GPU that supports bfloat16")
    revision = manifest["base_revision"] if manifest else None
    if checkpoint_dir and not revision:
        from huggingface_hub import model_info

        revision = model_info(config["base_model"]).sha
        if not revision:
            raise RuntimeError("Could not resolve the exact base model revision for resume")
    model=AutoModelForCausalLM.from_pretrained(config["base_model"],device_map={"":0},
                                             torch_dtype=getattr(torch, dtype_name),
                                             attn_implementation="sdpa", revision=revision)
    identity = {**run_identity, "base_revision": revision, "dtype": dtype_name}
    if not getattr(model,"is_loaded_in_4bit",False):
        raise RuntimeError("The starting base was not loaded in 4-bit")
    model.config.use_cache=False
    model=prepare_model_for_kbit_training(model,gradient_checkpointing_kwargs={"use_reentrant":False})
    model=PeftModel.from_pretrained(model,adapter,is_trainable=True).train()
    trainable={n:p for n,p in model.named_parameters() if p.requires_grad}
    if not trainable or not all("lora_" in n for n in trainable):
        raise RuntimeError("Expected trainable LoRA weights only")

    optimizer=torch.optim.AdamW(trainable.values(),lr=config["learning_rate"])
    shuffled=list(records)
    random.Random(config["seed"]).shuffle(shuffled)
    scheduler=get_linear_schedule_with_warmup(optimizer,math.ceil(total*config["warmup_fraction"]),total)
    if resume_archive:
        restore_state(scratch / "training_state.pt", optimizer, scheduler)
        print(f"Resumed after optimizer step {len(history)} of {total}", flush=True)
    next_step = len(history) + 1
    for step in range(next_step, total + 1):
        start = (step - 1) * batch
        group=shuffled[start:start+batch]
        optimizer.zero_grad(set_to_none=True)
        loss_sum=0.0
        task_losses, task_rows = Counter(), Counter()
        for ids,target,weight,task in group:
            inp=torch.tensor([ids],device="cuda")
            labels=torch.tensor([target],device="cuda")
            loss=model(input_ids=inp,labels=labels,use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            (loss * (weight / len(group))).backward()
            batch_loss = loss.detach().item()
            loss_sum += batch_loss * weight
            task_losses[task] += batch_loss
            task_rows[task] += 1
        torch.nn.utils.clip_grad_norm_(trainable.values(),1.0,error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        row = {"step":step,"loss":loss_sum/len(group),"examples":len(group)}
        if config.get("task_weights"):
            row["task_examples"] = dict(task_rows)
            row["task_mean_losses"] = {task: task_losses[task] / count for task, count in task_rows.items()}
        history.append(row)
        if step%5==0 or step==total:
            print(json.dumps(history[-1]),flush=True)
            if checkpoint_dir:
                saved = write_checkpoint(
                    checkpoint_dir, model, optimizer, scheduler, history, identity, digest
                )
                print(f"Saved and verified: {saved}", flush=True)
    model.save_pretrained(out,safe_serialization=True)
    tok.save_pretrained(out)
    (out/"pilot_run.json").write_text(json.dumps({"config":config,"steps":history},indent=2)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--output",type=Path,default=Path("step957-facts-statutes-pilot"))
    parser.add_argument("--train",action="store_true")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--resume-latest", action="store_true")
    args=parser.parse_args()
    config,checkpoint,tok,records,stats=load_inputs(args.bundle)
    print(json.dumps(stats,indent=2),flush=True)
    if args.train:
        if config["epochs"]!=1:
            raise ValueError("This locked pilot runs exactly one epoch")
        if args.resume_latest and not args.checkpoint_dir:
            parser.error("--resume-latest requires --checkpoint-dir")
        resume_archive = None
        if args.checkpoint_dir:
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            archives = sorted(args.checkpoint_dir.glob("checkpoint-[0-9][0-9][0-9][0-9].zip"))
            if archives and not args.resume_latest:
                raise FileExistsError("Checkpoint directory has saved state. Use --resume-latest.")
            resume_archive = archives[-1] if archives else None
        identity = {
            "format": 1,
            "input_lock_sha256": digest(args.bundle / "lock.json"),
            "config": config,
        }
        with TemporaryDirectory() as scratch:
            train(config, checkpoint, tok, records, args.output, args.checkpoint_dir,
                  identity, resume_archive, Path(scratch))


if __name__=="__main__":
    main()
