"""Offline transport checks using modified copies of Step 12 fixture logs, never training results."""
from base64 import b64decode
from copy import deepcopy
from gzip import decompress
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

root = Path.cwd()
def load(name):
    spec = spec_from_file_location(name, Path('/private/tmp') / f'clusflot_groupnorm_drift_head_{name}.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

collector = load('collect')
launcher = load('launch')
source_hash = (launcher.WORK / 'source.sha256').read_text()
real_work = launcher.WORK
launcher.BASE = str(real_work.parent / launcher.BASE)
with TemporaryDirectory(prefix='clusflot-step13-prepare-check-') as temp:
    launcher.WORK = Path(temp) / launcher.JOB
    launcher._prepare_overlay()
    assert source_hash == (launcher.WORK / 'source.sha256').read_text(), 'Repeated preparation changed source archive bytes'
    command, parts = launcher._build_command()
    assert len(command) <= launcher.COMMAND_LIMIT
    for name in collector.TRIALS:
        assert f"Name='{name}'" in (launcher.WORK / 'launch.ps1').read_text()
launcher.WORK = real_work
fixtures = {}
for name, (scenario, method, _) in collector.TRIALS.items():
    prior_scenario = 'feature-static' if scenario == 'feature-drift' else scenario
    folder = root / 'artifacts/day4/hotfix/step12/groupnorm-r1-40' / prior_scenario / method / 'seed-42'
    data = {member: (folder / member).read_bytes() for member in collector.FILES}
    config = json.loads(data['config.json'])
    config['scenario'] = scenario
    rows = [json.loads(line) for line in data['clients.jsonl'].splitlines()]
    if name == 'label-head':
        config['method_settings'].update(embedding_c=False, embedding_classifier_only=True,
            warmup_embedding='round1_embedding_classifier_only',
            warmup_embedding_definition='unit_global_centered_full_ot_classifier',
            warmup_embedding_ablation='remove_only_embedding_c_conv_branch',
            warmup_embedding_selected_dimensions=2570)
        for client in rows[0]['clients'].values():
            client['embedding_diagnostic'].update(embedding='classifier_only',
                embedding_definition='unit_global_centered_full_ot_classifier', selected_dimensions=2570)
    if scenario == 'feature-drift':
        shifted = {str(client) for client in config['shifted_subjects']}
        for row in rows[20:]:
            for client_id, client in row['clients'].items():
                client.update(shifted=client_id in shifted,
                              label_offset=config['post_shift_label_offsets'][client_id])
    data['config.json'] = json.dumps(config).encode()
    data['clients.jsonl'] = b'\n'.join(json.dumps(row).encode() for row in rows) + b'\n'
    collector._validate_run(data.__getitem__, name)
    fixtures[name] = data
    bad = deepcopy(data)
    bad_config = deepcopy(config)
    bad_config['optimizer_options']['momentum'] = 0.0
    bad['config.json'] = json.dumps(bad_config).encode()
    try:
        collector._validate_run(bad.__getitem__, name)
    except ValueError:
        pass
    else:
        raise AssertionError('Invalid momentum was accepted')

with TemporaryDirectory(prefix='clusflot-step13-transport-check-') as temp:
    collector.WORK = Path(temp) / 'work'
    collector.WORK.mkdir()
    collector.TARGET = Path(temp) / 'results'
    resume_digests = {name: '0' * 64 for name in collector.TRIALS}
    for name, fake_digest in resume_digests.items():
        for index in range(200):
            collector._part(name, fake_digest, index * collector.CHUNK_BYTES).write_bytes(b'x' * collector.CHUNK_BYTES)
    resume = collector._stream_command(resume_digests, 1)
    assert len(resume[-1]) <= collector.COMMAND_LIMIT
    encoded_payload = resume[-1].split("FromBase64String('", 1)[1].split("')", 1)[0]
    resume_script = decompress(b64decode(encoded_payload)).decode()
    assert 'Skip=@(0,1024,2048' in resume_script
    assert all(f"Name='{trial}'" in resume_script for trial in collector.TRIALS)
    name = 'label-head'
    buffer = BytesIO()
    with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
        for member, data in fixtures[name].items():
            archive.writestr(member, data)
    raw = buffer.getvalue()
    digest = sha256(raw).hexdigest()
    collector._install(name, digest, len(raw))
    assert not collector._destination(name).exists(), 'Missing blocks were installed'
    for offset in range(0, len(raw), collector.CHUNK_BYTES):
        collector._part(name, digest, offset).write_bytes(raw[offset:offset + collector.CHUNK_BYTES])
    first = collector._part(name, digest, 0)
    first.write_bytes(b'x' * collector.CHUNK_BYTES)
    collector._install(name, digest, len(raw))
    assert not collector._destination(name).exists(), 'Invalid SHA was installed'
    assert not first.exists(), 'Corrupt stream blocks were retained'
    for offset in range(0, len(raw), collector.CHUNK_BYTES):
        collector._part(name, digest, offset).write_bytes(raw[offset:offset + collector.CHUNK_BYTES])
    collector._install(name, digest, len(raw))
    collector._verify_installed(name, digest)
    installed = collector._destination(name) / 'summary.json'
    installed.write_bytes(installed.read_bytes() + b' ')
    try:
        collector._verify_installed(name, digest)
    except ValueError:
        pass
    else:
        raise AssertionError('Installed file tampering was accepted')
print('PASS: three config/phase/diagnostic schemas; stable source hash; 600-block compressed resume command; missing/corrupt/resumed archive handling; installed-file byte verification. No network or training calls.')
