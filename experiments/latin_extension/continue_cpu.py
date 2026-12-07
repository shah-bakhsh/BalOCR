"""Continue the pinned BalOCR v2 adapter on the prepared Latin extension."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import traceback

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['TOKENIZERS_PARALLELISM']='false'

import torch
from PIL import Image
from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
from balocr.model import load_model, encode, assistant_labels, predict, BASE_REVISION
from balocr.metrics import score_predictions

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'prepared'
RUN=ROOT/'training'
LEGACY=Path('/home/mukhtar/test/balocr-20261110-run01')
INITIAL=LEGACY/'full_training_v2/adapter'
INITIAL_SHA='b58b7dd121c65fff919ee7a9c7a27e767f1e0a021c7788e404bdd0c750a0b866'
SEED=20261123
ACCUMULATION=4


def write_json(path,value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf8')
    temporary.replace(path)


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]


def image_for(row):
    sources={'ballatn':DATA,'legacy_v2':LEGACY/'full_data_v2'}
    root=sources[row['data_source']].resolve()
    path=(root/row['image']).resolve()
    if not path.is_relative_to(root):raise ValueError('Image outside its declared source root')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=row['png_sha256']:
        raise ValueError('Image bytes changed for '+row['id'])
    with Image.open(path) as image:return image.convert('RGB')


def train_and_evaluate():
    torch.set_num_threads(4)
    os.nice(8)
    report=json.loads((DATA/'training_input_report.json').read_text())
    raw=(DATA/'train.jsonl').read_bytes()
    manifest_sha=hashlib.sha256(raw).hexdigest()
    assert manifest_sha==report['train_manifest_sha256']
    training=rows(DATA/'train.jsonl'); evaluation=rows(DATA/'evaluation.jsonl')
    assert len(training)==report['training_records'] and len(evaluation)==report['evaluation_records']==128
    assert len({row['id'] for row in training})==len(training)
    assert len({row['id'] for row in evaluation})==len(evaluation)
    assert not {row['id'] for row in training}&{row['id'] for row in evaluation}
    for row in training:
        assert row['split']=='train'
        assert row.get('license')=='CC-BY-4.0' or row.get('training_permission')=='user_supplied_authorization'
    assert hashlib.sha256((INITIAL/'adapter_model.safetensors').read_bytes()).hexdigest()==INITIAL_SHA
    random.Random(SEED).shuffle(training)
    cursor=0; step=0; history=[]; elapsed_before=0.0; start=time.monotonic()
    checkpoint=RUN/'resume.pt'
    total_steps=math.ceil(len(training)/ACCUMULATION)

    def status(phase,**extra):
        write_json(RUN/'status.json',{'phase':phase,'pid':os.getpid(),'device':'cpu','threads':4,
            'input_records':len(training),'records_seen':cursor,'optimizer_steps':step,'total_steps':total_steps,
            'manifest_sha256':manifest_sha,'initial_adapter_sha256':INITIAL_SHA,'base_revision':BASE_REVISION,
            'elapsed_seconds':elapsed_before+time.monotonic()-start,'history':history,
            'updated_at_epoch':time.time(),**extra})

    status('loading_model')
    try:
        torch.manual_seed(SEED)
        base,processor=load_model('cpu')
        model=PeftModel.from_pretrained(base,str(INITIAL),is_trainable=True,torch_device='cpu')
        model.config.use_cache=False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.enable_input_require_grads()
        parameters=[weight for weight in model.parameters() if weight.requires_grad]
        assert sum(weight.numel() for weight in parameters)==626688
        optimizer=torch.optim.AdamW(parameters,lr=2e-5,weight_decay=0.01)
        if checkpoint.exists():
            state=torch.load(checkpoint,map_location='cpu',weights_only=True)
            assert state['manifest_sha256']==manifest_sha and state['initial_adapter_sha256']==INITIAL_SHA
            assert set(state['adapter'])==set(get_peft_model_state_dict(model))
            set_peft_model_state_dict(model,state['adapter']); optimizer.load_state_dict(state['optimizer'])
            cursor=state['cursor']; step=state['step']; history=state['history']
            assert cursor==min(step*ACCUMULATION,len(training)) and step==len(history)
            elapsed_before=state['elapsed_seconds']; torch.set_rng_state(state['rng'])
            del state
        model.train(); status('training')
        while cursor<len(training):
            group=training[cursor:cursor+ACCUMULATION]; losses=[]
            for row in group:
                image=image_for(row)
                batch=encode(processor,image,row['text'],401408)
                prompt=encode(processor,image,max_pixels=401408)
                labels=assistant_labels(batch['input_ids'][0].tolist(),prompt['input_ids'][0].tolist(),4096)
                batch['labels']=torch.tensor([labels],dtype=torch.long)
                write_json(RUN/'current_example.json',{'id':row['id'],'tokens':len(labels),'step':step})
                loss=model(**batch,use_cache=False).loss
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss on '+row['id'])
                (loss/len(group)).backward(); losses.append(float(loss.detach()))
                del batch,prompt,image,loss
            torch.nn.utils.clip_grad_norm_(parameters,1.0,error_if_nonfinite=True)
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            cursor+=len(group); step+=1
            event={'step':step,'mean_loss':sum(losses)/len(losses),'seconds':elapsed_before+time.monotonic()-start}
            history.append(event)
            if step==1 or step%5==0 or cursor==len(training):
                temporary=checkpoint.with_suffix('.tmp')
                torch.save({'adapter':get_peft_model_state_dict(model),'optimizer':optimizer.state_dict(),
                    'rng':torch.get_rng_state(),'cursor':cursor,'step':step,'history':history,
                    'elapsed_seconds':event['seconds'],'manifest_sha256':manifest_sha,
                    'initial_adapter_sha256':INITIAL_SHA},temporary)
                temporary.replace(checkpoint)
            status('training'); print(json.dumps(event),flush=True)
        assert cursor==len(training) and step==total_steps
        model.save_pretrained(RUN/'adapter',safe_serialization=True)
        processor.save_pretrained(RUN/'adapter')
        status('training_complete')
        model.load_adapter(str(INITIAL),adapter_name='baseline_v2',is_trainable=False,torch_device='cpu')
        result={}
        for stage,adapter in [('baseline_v2','baseline_v2'),('updated','default')]:
            model.set_adapter(adapter); model.eval()
            folder=RUN/'predictions'/stage; folder.mkdir(parents=True,exist_ok=True)
            predictions=[]
            for index,row in enumerate(evaluation):
                path=folder/f'{index:03}.json'
                if path.exists():
                    prediction=json.loads(path.read_text()); assert prediction['id']==row['id']
                else:
                    cap=4096 if row['benchmark']=='legacy_v2' else 1024
                    prediction={'id':row['id'],**predict(model,processor,image_for(row),cap,401408)}
                    write_json(path,prediction)
                predictions.append(prediction)
                status('evaluating',evaluation_model=stage,evaluation_done=index+1,evaluation_total=len(evaluation))
            result[stage]={}
            for benchmark in sorted({row['benchmark'] for row in evaluation}):
                ids={row['id'] for row in evaluation if row['benchmark']==benchmark}
                result[stage][benchmark]=score_predictions([row for row in evaluation if row['id'] in ids],
                                                          [row for row in predictions if row['id'] in ids])
        result['limitations']='Synthetic new Latin images; source-book independence and real-scan accuracy unverified.'
        write_json(RUN/'evaluation.json',result)
        status('complete',evaluation_records=len(evaluation))
    except BaseException as exc:
        status('failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc()[-5000:])
        raise


if __name__=='__main__':
    RUN.mkdir(exist_ok=True)
    with (RUN/'active.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        existing=RUN/'status.json'
        if existing.exists() and json.loads(existing.read_text()).get('phase')=='complete':
            print('This continuation run has already completed',flush=True)
            raise SystemExit(0)
        train_and_evaluate()
