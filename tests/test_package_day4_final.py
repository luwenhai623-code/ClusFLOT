"""Small offline packaging fixtures; never train or claim a complete real run."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

SPEC = spec_from_file_location('day4_package', Path(__file__).resolve().parents[1] / 'scripts/package_day4_final.py')
package = module_from_spec(SPEC)
SPEC.loader.exec_module(package)


class PackagingFixtures(unittest.TestCase):
    def test_member_path_traversal_and_aliases(self):
        for name in ('../outside', '/absolute', 'a/../b', 'a//b', 'a/./b', 'C:/x', 'a\\b', '.', ''):
            with self.subTest(name=name), self.assertRaises(ValueError):
                package.safe_name(name)
        self.assertEqual(str(package.safe_name('tests/test_one.py')), 'tests/test_one.py')

    def test_nested_or_symlinked_output_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'repo';root.mkdir()
            alias = Path(tmp) / 'alias';alias.symlink_to(root, target_is_directory=True)
            for out in (root, root/'artifacts/release', alias/'output'):
                with self.subTest(output=out), self.assertRaises(ValueError):
                    package.validate_output(root, out)
            self.assertEqual(package.validate_output(root, Path(tmp)/'release'), (Path(tmp)/'release').resolve())

    def test_source_symlink_cannot_read_outside_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'repo';root.mkdir()
            private = Path(tmp)/'outside.py';private.write_text('sentinel')
            (root/'leak.py').symlink_to(private)
            with self.assertRaises(ValueError): package.safe_file(root, 'leak.py')

    def test_har_and_caches_excluded_from_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp);base=root/Path(package.RUNS);base.mkdir(parents=True)
            for name in ('report/summary.json','har-retained/secret.json','__pycache__/cache.pyc'):
                p=base/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
            found=dict(package.tree_files(root, Path(package.RUNS)))
            self.assertEqual(set(found), {str(package.RUNS/'report/summary.json')})

    def test_data_credentials_and_environment_are_rejected(self):
        for name in ('artifacts/data/sample.json','tests/.env','tests/credentials.json',
                     'tests/model.pt','tests/.venv/pyvenv.cfg','tests/data.zip'):
            with self.subTest(name=name), self.assertRaises(ValueError):package.content_policy(name)

    def test_incomplete_real_gate_creates_no_final_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'repo';report=root/Path(package.REPORT);report.mkdir(parents=True)
            (report/'integrity.json').write_text(json.dumps({'all_passed':False,'verified_cells':3}))
            output=Path(tmp)/'assets'
            with self.assertRaises(ValueError):package.build(root, output)
            self.assertFalse(output.exists())

    def test_zip_traversal_is_not_extracted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive=root/'malicious.zip'
            with ZipFile(archive,'w') as zipped:zipped.writestr('../outside','no')
            with self.assertRaises(ValueError):package.safe_extract(archive,root/'out')
            self.assertFalse((root/'outside').exists())

    def test_content_manifest_excludes_itself(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'fixture.zip'
            data={'README.md':b'fixture only'}
            manifest={'files':{name:{'sha256':package.digest(value),'bytes':len(value)} for name,value in data.items()}}
            data[package.MANIFEST]=package.encoded(manifest)
            package.write_zip(path,data)
            package.safe_extract(path,root/'out')
            stored=json.loads((root/'out'/package.MANIFEST).read_bytes())
            self.assertNotIn(package.MANIFEST,stored['files'])
            self.assertEqual((root/'out'/'README.md').read_bytes(),b'fixture only')


if __name__ == '__main__':
    unittest.main()
