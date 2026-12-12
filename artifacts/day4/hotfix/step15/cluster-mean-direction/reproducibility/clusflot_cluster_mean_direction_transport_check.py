"""Offline synthetic transport fixtures only: no network calls or training."""
from base64 import b64decode
import copy,csv,gzip,hashlib,io,json,re,runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED

P=Path(__file__).resolve().parent
ROOT=Path.cwd()
ns=runpy.run_path(str(P/'clusflot_cluster_mean_direction_collect.py'))
g=ns['_validate_run'].__globals__
MEAN={
 'cluster_mean_direction':True,
 'direction_reference':'candidate_cluster_minus_current_equal_cluster_mean_on_same_selected_coordinates',
 'direction_cluster_mean_weighting':'equal_per_cluster',
 'direction_cluster_mean_timing':'frozen_at_round_start_before_aggregation',
 'direction_single_cluster_reference':'initial_model',
}

def js(x):return (json.dumps(x)+'\n').encode()
def fixture(name):
 scenario,method,n=g['TRIALS'][name]
 base=ROOT/'artifacts/day4/hotfix/step14/active-direction/feature-drift/clusflot/seed-42'
 data={k:(base/k).read_bytes() for k in g['FILES']}
 cfg=json.loads(data['config.json']);cfg['rounds']=n
 cfg['method_settings'].update(MEAN)
 data['config.json']=js(cfg)
 rows=list(csv.DictReader(io.StringIO(data['rounds.csv'].decode())));rows=rows[:n]
 out=io.StringIO();w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows);data['rounds.csv']=out.getvalue().encode()
 clients=[json.loads(x) for x in data['clients.jsonl'].splitlines()][:n]
 for row in clients:
  for p in row['clients'].values():p['direction_reference_diagnostic']=dict(type='initial_model_fallback' if row['round']==1 else 'cluster_mean',cluster_count=1 if row['round']==1 else 3,frozen_before_aggregation=True)
 data['clients.jsonl']=b''.join(js(x) for x in clients)
 summary=json.loads(data['summary.json']);summary['rounds_completed']=n;summary['total_emd_solves']=sum(int(x['emd_solves']) for x in rows);data['summary.json']=js(summary)
 return data

with TemporaryDirectory(prefix='step15-transport-check-',dir='/private/tmp') as d:
 g['WORK']=Path(d)/'work';g['TARGET']=Path(d)/'installed';g['WORK'].mkdir()
 for name in g['TRIALS']:
  data=fixture(name);g['_validate_run'](data.__getitem__,name)
  malformed=copy.deepcopy(data);cfg=json.loads(malformed['config.json']);cfg['method_settings']['cluster_mean_direction']=False;malformed['config.json']=js(cfg)
  try:g['_validate_run'](malformed.__getitem__,name)
  except ValueError:pass
  else:raise AssertionError('Bad cluster-mean flag accepted')
  malformed=copy.deepcopy(data);records=[json.loads(x) for x in malformed['clients.jsonl'].splitlines()];first=next(iter(records[1]['clients'].values()));first['direction_reference_diagnostic']['type']='initial_model_fallback';malformed['clients.jsonl']=b''.join(js(x) for x in records)
  try:g['_validate_run'](malformed.__getitem__,name)
  except ValueError:pass
  else:raise AssertionError('Wrong multi-cluster reference accepted')
  blob=io.BytesIO()
  with ZipFile(blob,'w',ZIP_DEFLATED) as z:
   for key,value in data.items():z.writestr(key,value)
  raw=blob.getvalue();digest=hashlib.sha256(raw).hexdigest()
  g['_install'](name,digest,len(raw));assert not g['_destination'](name).exists()
  for offset in range(0,len(raw),g['CHUNK_BYTES']):g['_part'](name,digest,offset).write_bytes(raw[offset:offset+g['CHUNK_BYTES']])
  first=g['_part'](name,digest,0);first.write_bytes(b'wrong');g['_install'](name,digest,len(raw));assert not first.exists()
  for offset in range(0,len(raw),g['CHUNK_BYTES']):g['_part'](name,digest,offset).write_bytes(raw[offset:offset+g['CHUNK_BYTES']])
  g['_install'](name,digest,len(raw));g['_verify_installed'](name,digest)
  f=g['_destination'](name)/'rounds.csv';f.write_bytes(f.read_bytes()+b'bad')
  try:g['_verify_installed'](name,digest)
  except ValueError:pass
  else:raise AssertionError('Modified installed file accepted')
  print(name,'config, completeness, hash, resume, atomic install and tamper checks PASS')
 pending={n:'a'*64 for n in g['TRIALS']}
 for name,digest in pending.items():
  for offset in range(0,600*g['CHUNK_BYTES'],g['CHUNK_BYTES']):g['_part'](name,digest,offset).write_bytes(b'x'*g['CHUNK_BYTES'])
 command=g['_stream_command'](pending,1)[-1];assert len(command)<=7600
 compressed=re.search(r"FromBase64String\('([^']+)'\)",command).group(1);ps=gzip.decompress(b64decode(compressed)).decode()
 assert all(f"Name='{name}'" in ps for name in pending)
 print('600 resume offsets gzip command under limit:',len(command),'PASS')
print('ALL OFFLINE SYNTHETIC CHECKS PASSED; network_calls=0 training_calls=0')
