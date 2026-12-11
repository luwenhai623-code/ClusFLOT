"""Local transport/validation fixture; never trains or installs real experiment results."""
import csv,importlib.util,json,sys
from io import BytesIO,StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
sys.path.insert(0,'/private/tmp')
import clusflot_day4_final_collect as c
from clusflot_day4_final_launch import trials
original=Path('artifacts/day4/hotfix/step15/cluster-mean-direction/feature-drift/clusflot/seed-42')
base={f:(original/f).read_bytes() for f in c.FILES}
protocol=c._protocol();checks=[]
def blob(items):
    b=BytesIO()
    with ZipFile(b,'w',ZIP_DEFLATED) as z:
        for n,v in items.items():z.writestr(n,v)
    return b.getvalue()
def encoded(value):return (json.dumps(value)+'\n').encode()
def build(trial):
    out={}
    for scenario in trial['outputs']:
        cfg=json.loads(base['config.json']);cfg.update(method=trial['method'],scenario=scenario,paired_feature_prefix_rounds=20 if len(trial['outputs'])==2 else 0)
        if scenario=='label-static':cfg['partition']['beta']=.3
        m=trial['method']
        if m in ('heterofl','fedrolex'):cfg['method_settings']={'rolling_stride':int(m=='fedrolex'),'aggregation':'sample_weighted_available_positions'}
        elif m=='mscfl':cfg['method_settings']={'clusters':3,'hamming_threshold':1.1,'aggregation':'client_mean_on_available_mask_intersections','pre_epochs':1,'post_epochs':2}
        elif m=='subflot':cfg['method_settings']={'clusters':1,'alpha':.5,'sar_lambda':.01,'transport':'independent_full_otp_and_ota','ot_projection_dtype':'float32','emd_cost_dtype':'float64'}
        rows=list(csv.DictReader(StringIO(base['rounds.csv'].decode())))
        if m!='clusflot':
            for row in rows:row['emd_solves']=240 if m=='subflot' else 0
        output=StringIO();writer=csv.DictWriter(output,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        summary=json.loads(base['summary.json']);summary['total_emd_solves']=sum(int(r['emd_solves']) for r in rows)
        clients=[json.loads(x) for x in base['clients.jsonl'].splitlines()]
        if scenario!='feature-drift':
            for r in clients:
                for i,detail in r['clients'].items():detail.update(shifted=False,label_offset=cfg['initial_label_offsets'][i])
        prefix=c._relative(trial['name'],scenario).as_posix()+'/'
        out.update({prefix+'config.json':encoded(cfg),prefix+'summary.json':encoded(summary),prefix+'rounds.csv':output.getvalue().encode(),prefix+'clients.jsonl':b''.join(encoded(x) for x in clients)})
    execution={'trial':trial['name'],'method':trial['method'],'invocation_scenario':trial['scenario'],'outputs':trial['outputs'],
      'source_sha256':protocol['source_sha256'],'source_commit':protocol['source_commit'],'source_repository':protocol['repository'],'args_template':trial['args'],
      'physical_training_rounds':60 if len(trial['outputs'])==2 else 40,'logical_result_rounds':40*len(trial['outputs']),'shared_prefix_rounds':20 if len(trial['outputs'])==2 else 0,
      'process_exit_code':0,'supervisor_recovered_existing_cell':False}
    out['execution.json']=encoded(execution);return out
with TemporaryDirectory(prefix='clusflot-final-collector-fixture-',dir='/private/tmp') as temp:
    folder=Path(temp);c.TARGET=folder/'results';c.WORK=folder/'work';c.WORK.mkdir();(c.WORK/'protocol.json').write_text(json.dumps(protocol))
    for trial in trials():
        items=build(trial);raw=blob(items);digest=c.sha256(raw).hexdigest()
        c._install_raw(trial['name'],digest,raw);c._verify_installed(trial['name'],digest)
        checks.append('install and idempotent verification: '+trial['name'])
    name='feature-pair-clusflot';items=build(c.TRIALS[name]);member='feature-static/clusflot/seed-42/config.json'
    def reject(label,modified):
        try:
            with ZipFile(BytesIO(blob(modified))) as z:c._validate_archive(z,name)
        except (AssertionError,ValueError,KeyError):checks.append('reject: '+label)
        else:raise AssertionError('Accepted invalid '+label)
    bad=dict(items);bad['../escape']=b'x';reject('unexpected zip member',bad)
    bad=dict(items);cfg=json.loads(bad[member]);cfg['optimizer_options']['momentum']=0;bad[member]=encoded(cfg);reject('wrong optimizer',bad)
    bad=dict(items);execution=json.loads(bad['execution.json']);execution['source_commit']='0'*40;bad['execution.json']=encoded(execution);reject('wrong source commit',bad)
    bad=dict(items);del bad[member];reject('missing raw file',bad)
    bad=dict(items);round_member='feature-drift/clusflot/seed-42/rounds.csv';bad[round_member]=bad[round_member].replace(b'0.7',b'0.8',1);reject('divergent shared prefix',bad)
    installed=c.TARGET/'feature-static/clusflot/seed-42/config.json';installed.write_text('{}')
    raw=blob(items)
    try:c._install_raw(name,c.sha256(raw).hexdigest(),raw)
    except AssertionError:checks.append('reject: changed already-installed raw file')
    else:raise AssertionError('Overwrote installed result')
print(json.dumps({'kind':'synthetic local collector fixture based on archived raw records; no training performed','checks':checks,'count':len(checks),'passed':True},indent=2))
Path('artifacts/day4/final-cifar/reproducibility/collector-validation.json').write_text(json.dumps({'kind':'synthetic local collector fixture; no training performed','checks':checks,'count':len(checks),'passed':True},indent=2)+'\n')
