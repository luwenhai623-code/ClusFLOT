"""Offline screening checks. All test identifiers are synthetic."""
import io
import json
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from check_anonymity import main, scan


class Anonymity24(unittest.TestCase):
    def setUp(self):
        self.scratch=TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root=Path(self.scratch.name)/'submission'
        self.root.mkdir()
        self.term='Synthetic'+'-Alias-23'

    def test_paths_lines_and_neutral_source(self):
        folder=self.root/self.term
        folder.mkdir()
        source=folder/'kernel.py'
        link='https://'+'git'+'hub'+'.com/owner/repo'
        source.write_text('# header\n"""'+link+'"""\n# '+self.term.lower()+'\n',encoding='utf8')
        before=source.read_bytes()
        result=scan(self.root,[self.term])
        self.assertFalse(result['passed'])
        self.assertEqual(before,source.read_bytes())
        self.assertEqual([(h['line'],h['category']) for h in result['hits']
                          if h['path'].endswith('.py')],
                         [(0,'external-term'),(2,'github'),(3,'external-term')])
        self.assertFalse(any(str(self.root) in h['path'] for h in result['hits']))

    def test_readme_logs_and_account_forms(self):
        address='sample'+'@'+'example.invalid'
        host='C:'+'\\'+'Users'+'\\'+self.term+'\\file'
        remote='git'+'@'+'github'+'.com:owner/project.git'
        words={'README.en':'title\n'+address, 'results.json':json.dumps([host]),
               'score.jsonl':json.dumps([remote]), 'table.csv':'h\n'+self.term.lower(),
               'supplement.md':'title\n@'+self.term, 'env.json':json.dumps({'host'+'name':self.term})}
        for filename,text in words.items():
            (self.root/filename).write_text(text,encoding='utf8')
        result=scan(self.root,[self.term])
        self.assertEqual({h['path'] for h in result['hits']},set(words))
        self.assertTrue({'email','personal-directory','github','account-handle',
                         'identity-field','external-term'} <= {h['category'] for h in result['hits']})

    def test_alias_file_and_cli(self):
        secret=self.root.parent/'terms'
        secret.write_text(self.term+'\n',encoding='utf8')
        (self.root/'README').write_text('title\n'+self.term,encoding='utf8')
        output=self.root.parent/'audit.json'
        with redirect_stdout(io.StringIO()):
            code=main([str(self.root),'--terms-file',str(secret),'--term',self.term.lower(),
                       '--output',str(output)])
        self.assertEqual(code,1)
        saved=output.read_text(encoding='utf8')
        self.assertNotIn(self.term,saved)
        self.assertEqual(json.loads(saved)['term_count'],1)
        with self.assertRaises(FileExistsError):
            main([str(self.root),'--output',str(output)])

    def test_zip_replay_no_extraction(self):
        cases={'code.py':'@'+'property\ndef sample(): pass\n',
               'results.json':'{"accuracy":0.5}', 'lock.u8':bytes(range(1,31))*2000}
        archive=self.root.parent/'supplement.zip'
        with zipfile.ZipFile(archive,'w') as z:
            for name,data in cases.items():
                z.writestr('submission/'+name,data)
                (self.root/name).write_bytes(data if isinstance(data,bytes) else data.encode())
        result=scan(self.root)
        self.assertTrue(result['passed'])
        self.assertEqual(scan(archive),result)
        self.assertEqual(result['index_files'],1)
        with zipfile.ZipFile(archive,'a') as z:
            z.writestr('../bad.md','x')
            z.writestr('config.json','{"term":"'+self.term+'"}')
        invalid=scan(archive,[self.term])
        self.assertEqual({h['category'] for h in invalid['hits']},
                         {'unsafe-or-duplicate-member','external-term'})
        self.assertFalse((archive.parent/'bad.md').exists())

    def test_empty_and_unreadable(self):
        self.assertFalse(scan(self.root)['passed'])
        (self.root/'text.py').write_bytes(b'\x00\xff')
        self.assertIn('unsupported-encoding-or-binary',{h['category'] for h in scan(self.root)['hits']})


if __name__=='__main__':
    unittest.main()
