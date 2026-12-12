"""Offline synthetic transport fixtures only: no network calls or training."""
from base64 import b64decode
import copy,csv,gzip,hashlib,io,json,re,runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED

P=Path('/private/tmp')
ROOT=Path.cwd()
ns=runpy.run_path(str(P/'clusflot_active_direction_collect.py'))
g=ns['_validate_run'].__globals__
ACTIVE={
 'active_conv1_direction':True,'anchor_projection_layers':3,
 'direction_layers':['features.0','features.9','classifier'],
 'direction_layer_weighting':'equal_mean_cosine',
 'direction_coordinates':'candidate_cache_selected_output_input_kernel_and_bias',
 'direction_unobserved_coordinates':'excluded_from_update_and_reference_norms',
 'direction_update':'same_cache_sparse_upload_minus_dispatch',
 'direction_reference':'candidate_cluster_minus_initial_model_on_same_selected_coordinates',
 'direction_zero_vector_cosine':0.0,
}
AUX=json.loads((P/'clusflot-day4-diagnosis-active-direction/auxiliary.sha256.json').read_text())

def js(x):return (json.dumps(x)+'\n').encode()
def fixture(name):
 scenario,method,n=g['TRIALS'][name]
 if n==40:base=ROOT/'artifacts/day4/hotfix/step13/groupnorm-drift-head/feature-drift/clusflot/seed-42'
 else:base=ROOT/'artifacts/day4/hotfix/step12/groupnorm-r1-40'/scenario/'clusflot/seed-42'
 data={k:(base/k).read_bytes() for k in g['FILES']}
 cfg=json.loads(data['config.json']);cfg['rounds']=n
 if n==40:cfg['method_settings'].update(ACTIVE)
 data['config.json']=js(cfg)
 rows=list(csv.DictReader(io.StringIO(data['rounds.csv'].decode())));rows=rows[:n]
 out=io.StringIO();w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows(rows);data['rounds.csv']=out.getvalue().encode()
 clients=[json.loads(x) for x in data['clients.jsonl'].splitlines()][:n];data['clients.jsonl']=b''.join(js(x) for x in clients)
 summary=json.loads(data['summary.json']);summary['rounds_completed']=n;summary['total_emd_solves']=sum(int(x['emd_solves']) for x in rows);data['summary.json']=js(summary)
 if n==1:
  # Transport fixture intentionally has opaque bytes. Numerical NPZ validation is a separate audit.
  data['embedding-r1.npz']=b'synthetic transport fixture, not numerical embedding data'
  data['embedding-r1.json']=js(dict(round=1,scenario=scenario,seed=42,captured_calls=1,capture_dtype='float64',conv_shape=[30,224],head_shape=[30,2570],all_30_raw_hashes_match_clients_jsonl=True,training_uses_domain_or_label_truth_for_embedding=False,capture_script_sha256=AUX['clusflot_embedding_weight_capture.py'],input_sha256={i:p['embedding_diagnostic']['input_sha256'] for i,p in clients[0]['clients'].items()},npz_sha256=hashlib.sha256(data['embedding-r1.npz']).hexdigest()))
 return data

with TemporaryDirectory(prefix='step14-transport-check-',dir='/private/tmp') as d:
 g['WORK']=Path(d)/'work';g['TARGET']=Path(d)/'installed';g['WORK'].mkdir()
 (g['WORK']/'auxiliary.sha256.json').write_text(json.dumps(AUX))
 for name in g['TRIALS']:
  data=fixture(name);g['_validate_run'](data.__getitem__,name)
  malformed=copy.deepcopy(data);cfg=json.loads(malformed['config.json']);cfg['method_settings']['active_conv1_direction']=name.endswith('-r1');malformed['config.json']=js(cfg)
  try:g['_validate_run'](malformed.__getitem__,name)
  except ValueError:pass
  else:raise AssertionError('Bad active flag accepted')
  if name.endswith('-r1'):
   malformed=copy.deepcopy(data);malformed['embedding-r1.npz']+=b'bad'
   try:g['_validate_run'](malformed.__getitem__,name)
   except ValueError:pass
   else:raise AssertionError('Bad capture SHA accepted')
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
 print('1800 resume offsets gzip command under limit:',len(command),'PASS')
print('ALL OFFLINE SYNTHETIC CHECKS PASSED; network_calls=0 training_calls=0')
