"""Pair user-supplied Latin text with exact synthetic printed images."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
import hashlib
import inspect
import json
from pathlib import Path

from PIL import Image, __version__ as PIL_VERSION
import freetype
import uharfbuzz
from balocr.data import text_key, write_jsonl
from balocr.render import render_text, text_spans
from balocr.splits import ReferenceIndex


def sha(data):
    return hashlib.sha256(data).hexdigest()


def make_blocks(rows, max_chars=320):
    blocks = []
    pending = None
    for row in rows:
        for span in text_spans(row['text'], max_chars=max_chars):
            part = {'id':row['id'], 'start':span['start'], 'end':span['end'], 'text':span['text']}
            key = (row['split'], row['record_type'])
            can_pack = row['record_type']=='naganj_lexical'
            if (can_pack and pending is not None and pending['key']==key
                    and len(pending['text'])+1+len(span['text'])<=max_chars):
                pending['text'] += '\n'+span['text']
                pending['parts'].append(part)
            else:
                pending = {'key':key, 'split':row['split'], 'record_type':row['record_type'],
                           'text':span['text'], 'parts':[part]}
                blocks.append(pending)
            if not can_pack:
                pending = None
    for block in blocks:
        del block['key']
    return blocks


def render_block(block, font, size):
    lines = [render_text(part['text'], font, size=size) for part in block['parts']]
    if len(lines)==1:
        return lines[0]
    gap = 8
    page = Image.new('L', (max(image.width for image in lines),
                          sum(image.height for image in lines)+gap*(len(lines)-1)), 255)
    top = 0
    for image in lines:
        page.paste(image, (0, top))
        top += image.height+gap
    return page


@lru_cache(maxsize=4)
def font_hash(path):
    return sha(Path(path).read_bytes())


@lru_cache(maxsize=12)
def render_fingerprint(font_path,size):
    settings={'font_sha256':font_hash(font_path),'pixels':size,'row_gap':8,
        'render_text_source':inspect.getsource(render_text),'render_block_source':inspect.getsource(render_block),
        'freetype':freetype.version(),'harfbuzz':uharfbuzz.__version__,'pillow':PIL_VERSION}
    return sha(json.dumps(settings,sort_keys=True).encode())


def render_one(task):
    block, identifier, font_path, size, output, source_hash = task
    font = Path(font_path)
    path = Path(output)/'images'/(identifier+'.png')
    cache_path=path.with_suffix('.render.json')
    fingerprint=render_fingerprint(font_path,size)
    image = None
    if path.exists() and cache_path.exists():
        try:
            cached=json.loads(cache_path.read_text())
            if cached.get('fingerprint')==fingerprint and cached.get('png_sha256')==sha(path.read_bytes()):
                with Image.open(path) as existing:
                    existing.load()
                    if existing.format=='PNG' and existing.mode=='L':image=existing.copy()
        except (OSError,ValueError):
            pass
    if image is None:
        try:
            image=render_block(block,font,size)
        except ValueError as exc:
            return None, {**block,'reason':str(exc)}
        temp=path.with_suffix('.tmp')
        image.save(temp,format='PNG')
        temp.replace(path)
        temp_cache=cache_path.with_suffix('.tmp')
        temp_cache.write_text(json.dumps({'fingerprint':fingerprint,'png_sha256':sha(path.read_bytes())}))
        temp_cache.replace(cache_path)
    row={'id':identifier,'image':'images/'+path.name,'text':block['text'],
        'script':'latin','synthetic':True,'split':block['split'],'data_source':'ballatn',
        'record_type':block['record_type'],'parts':block['parts'],
        'source_csv_sha256':source_hash,'source_id':'user_ballatn_20261123',
        'source_license':'unspecified','training_permission':'user_supplied_authorization',
        'origin':'original Latin-script Balochi, as reported by user',
        'font':font.name,'font_sha256':font_hash(font_path),'font_pixels':size,
        'render_fingerprint':fingerprint,
        'width':image.width,'height':image.height,
        'image_sha256':sha(str(image.size).encode()+image.tobytes()),'png_sha256':sha(path.read_bytes()),
        'normalization_operations':['collapse whitespace within source spans',
                                    'newlines between packed lexical spans']}
    return row, None


def prepare(csv_path, output, legacy_root, fonts):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    source=Path(csv_path); raw=source.read_bytes()
    source_hash=sha(raw)
    if source_hash!='9463dd0f0c58c45e232d719f8996266ef7b2ceae404c4db3092129e42cc6437b':
        raise ValueError('Supplied CSV differs from the audited input')
    with source.open(encoding='utf-8-sig',newline='') as handle:
        rows=list(csv.DictReader(handle))
    assert len(rows)==55229 and len({row['id'] for row in rows})==len(rows)
    assert Counter(row['split'] for row in rows)=={'train':55149,'validation':40,'test':40}
    blocks=make_blocks(rows)
    canonical={row['id']:row for row in rows}
    for block in blocks:
        for part in block['parts']:
            row=canonical[part['id']]
            assert row['split']==block['split']
            assert ' '.join(row['text'][part['start']:part['end']].split())==part['text']
    (output/'source.csv').write_bytes(raw)
    (output/'images').mkdir(exist_ok=True)
    tasks=[]
    for block in blocks:
        identifier='ballatn_'+sha(json.dumps(block,ensure_ascii=False,sort_keys=True).encode())[:24]
        font=fonts[int(identifier[-2:],16)%len(fonts)]
        size=(24,30,36)[int(identifier[-4:-2],16)%3]
        tasks.append((block,identifier,str(font),size,str(output),source_hash))
    prepared=[]; quarantine=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for index,(row,rejected) in enumerate(pool.map(render_one,tasks,chunksize=8)):
            if row is not None:prepared.append(row)
            if rejected is not None:quarantine.append(rejected)
            if (index+1)%500==0:
                (output/'prepare_status.json').write_text(json.dumps({'phase':'rendering',
                    'processed_blocks':index+1,'blocks':len(blocks),'images':len(prepared),'quarantined':len(quarantine)}))

    # Reserve one crop per supplied held-out record, preserving the complete
    # canonical validation/test manifests for later, larger evaluations.
    protected=defaultdict(list)
    for row in prepared:
        if row['split']!='train':
            for part in row['parts']:
                protected[part['id']].append(row)
    expected={row['id'] for row in rows if row['split']!='train'}
    if set(protected)!=expected:
        raise ValueError('A held-out source record has no renderable crop')
    diagnostics=[]
    for source_id in sorted(protected):
        options=sorted(protected[source_id],key=lambda row:row['id'])
        choice=dict(options[len(options)//2])
        choice['benchmark']='ballatn_'+choice['split']
        diagnostics.append(choice)
    index=ReferenceIndex([row for row in prepared if row['split']!='train'])
    protected_texts={text_key(row['text']) for row in prepared if row['split']!='train'}
    selected=[]; excluded=[]
    for row in prepared:
        if row['split']!='train':continue
        if text_key(row['text']) in protected_texts or index.find(row['text']):
            excluded.append({**row,'reason':'protected Latin text overlap'})
        else:selected.append(row)

    legacy_root=Path(legacy_root)
    legacy_manifest=(legacy_root/'train.jsonl').read_bytes()
    assert sha(legacy_manifest)=='11e40f4cf078a4a84bea5cd1482fb69a0095d698a90362e13ad96399b042ae04'
    legacy=[{**json.loads(line),'data_source':'legacy_v2'} for line in legacy_manifest.decode().splitlines()]
    legacy_refs=[{**json.loads(line),'data_source':'legacy_v2','benchmark':'legacy_v2'}
                 for line in (legacy_root/'evaluation.jsonl').read_text(encoding='utf8').splitlines()]
    retained_legacy=[]
    for row in legacy:
        if row['script']=='latin' and index.find(row['text']):
            excluded.append({**row,'reason':'new diagnostic text overlap in legacy replay'})
        else:retained_legacy.append(row)
    legacy=retained_legacy
    legacy_index=ReferenceIndex([row for row in legacy_refs if row['script']=='latin'])
    filtered=[]
    for row in selected:
        if legacy_index.find(row['text']):
            excluded.append({**row,'reason':'legacy diagnostic text overlap'})
        else:filtered.append(row)
    train=legacy+filtered
    evaluation=legacy_refs+diagnostics
    assert len({row['id'] for row in train})==len(train)
    assert not {row['id'] for row in train}&{row['id'] for row in evaluation}
    assert not {row['image_sha256'] for row in train}&{row['image_sha256'] for row in evaluation}
    write_jsonl(output/'latin_canonical.jsonl',prepared)
    write_jsonl(output/'train.jsonl',train)
    write_jsonl(output/'evaluation.jsonl',evaluation)
    write_jsonl(output/'quarantine.jsonl',quarantine)
    write_jsonl(output/'overlap_exclusions.jsonl',excluded)
    represented={part['id'] for row in filtered for part in row['parts']}
    report={'phase':'complete','source_csv_sha256':sha(raw),'source_records':len(rows),
        'source_splits':dict(Counter(row['split'] for row in rows)),
        'canonical_new_images':len(prepared),'new_training_images':len(filtered),
        'training_source_records_represented':len(represented),'quarantined_blocks':len(quarantine),
        'overlap_excluded_blocks':len(excluded),'legacy_replay_images':len(legacy),
        'training_records':len(train),'evaluation_records':len(evaluation),
        'evaluation_by_benchmark':dict(Counter(row['benchmark'] for row in evaluation)),
        'train_manifest_sha256':sha((output/'train.jsonl').read_bytes()),
        'source_terms':'User supplied training authorization. Source licence unspecified.',
        'source_book_independence':'unverified','real_latin_scans':0}
    (output/'training_input_report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    (output/'prepare_status.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--csv',required=True); parser.add_argument('--output',required=True)
    parser.add_argument('--legacy-root',required=True); parser.add_argument('--fonts',required=True)
    args=parser.parse_args()
    fonts=[Path(args.fonts)/name for name in ['NotoSans.ttf','NotoSerif.ttf']]
    print(json.dumps(prepare(args.csv,args.output,args.legacy_root,fonts),indent=2))
