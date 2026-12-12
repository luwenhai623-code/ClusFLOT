"""Read-only screening for a submission tree, a file, or an unextracted ZIP.

Every text line is checked, including Python comments, docstrings and string
literals. Supply authors, affiliations and account aliases via --term or an
external UTF-8 list. A clean screen covers only the stated patterns and terms.
Keep the list outside the submission. Findings contain relative paths and line
numbers, so a failed report should be treated as private.
"""
import argparse
from collections import Counter
import html
import json
from pathlib import Path, PurePosixPath
import re
import stat
import unicodedata
from urllib.parse import unquote
import zipfile

# Cheap guards avoid regex work on large numeric training logs.
RULES = (
    ('github', ('github',), re.compile(
        r'(?<![\w-])(?:[\w-]+\.)*github(?:\.com|\.io|usercontent\.com)(?![\w.-])'
        r'|\bgithub\s*[:=]\s*\S+')),
    ('personal-directory', ('/users/', '/home/', '/documents and settings/', 'file:'),
     re.compile(r'/(?:users|home|documents and settings)/[^/\s"\']+|\bfile:/+[^\s]+')),
    ('email', ('@',), re.compile(r'[\w.!#$%&\'*+/=?^_`{|}~-]+@[\w-]+(?:\.[\w-]+)+')),
    ('account-handle', ('@',), re.compile(r'(?<![\w@])@[a-z\d_][\w-]{0,63}(?![\w.(-])')),
    ('orcid', ('orcid', '-'), re.compile(r'\borcid\.org/|(?<!\d)\d{4}-\d{4}-\d{4}-\d{3}[\dx](?!\w)')),
    ('identity-field', ('author','created by','maintainer','username','user_name',
                        'hostname','host_name','account','affiliation','作者','姓名','邮箱','单位','账号'),
     re.compile(r'(?<![\w])(?:__author__|authors?|created by|maintainer|user_?name|host_?name|account|'
                r'affiliation|作者|姓名|邮箱|单位|账号)["\']?\s*(?:[:=]|\bis\b)\s*["\']?[^\s"\'\[\]{},]')),
)
DECORATOR = re.compile(r'^\s*@[a-z_]\w*\s*(?:#.*)?$')
ESCAPE = re.compile(r'\\(?:u([0-9a-fA-F]{4})|x([0-9a-fA-F]{2}))')
HIDDEN = str.maketrans('', '', '\u200b\u200c\u200d\u2060\ufeff')


def normalized(text):
    if '&' in text:
        text = html.unescape(text)
    if '%' in text:
        text = unquote(text)
    if '\\' in text:
        text = ESCAPE.sub(lambda m: chr(int(m.group(1) or m.group(2),16)), text)
        text = text.replace('\\/', '/').replace('\\\\','/').replace('\\','/')
    if not text.isascii():
        text = unicodedata.normalize('NFKC', text).translate(HIDDEN)
    return text.casefold()


def decode(raw):
    if raw.startswith((b'\xff\xfe', b'\xfe\xff')):
        return raw.decode('utf-16')
    if b'\0' in raw:
        raise ValueError('Non-text bytes')
    return raw.decode('utf-8-sig')


def scan(root, terms=()):
    """Return a JSON-compatible receipt. Line zero denotes a path or file issue."""
    root = Path(root)
    if isinstance(terms,str):
        terms=(terms,)
    needles = sorted({normalized(t.strip()) for t in terms if t.strip()})
    hits = []
    counts = Counter()

    def issue(path, line, category):
        hits.append(dict(path=path, line=line, category=category))

    def inspect(path, line, text):
        value = normalized(text)
        if any(word in value for word in needles):
            issue(path,line,'external-term')
        for category, hints, pattern in RULES:
            if not any(hint in value for hint in hints):
                continue
            if category=='account-handle' and path.lower().endswith('.py') and DECORATOR.fullmatch(value):
                # Ignore a Python decorator. External terms still apply.
                continue
            if category=='orcid' and 'orcid' not in value and value.count('-') < 3:
                continue
            if pattern.search(value):
                issue(path,line,category)

    def examine(name, raw):
        counts['files'] += 1
        inspect(name,0,name)
        if name.endswith('.u8') and len(raw)==60000 and min(raw)>=1 and max(raw)<=30:
            counts['indices']+=1
            return
        try:
            text = decode(raw)
        except (UnicodeError,ValueError):
            issue(name,0,'unsupported-encoding-or-binary')
            return
        counts['text']+=1
        for n,line in enumerate(text.splitlines(),1):
            inspect(name,n,line)
            counts['lines']+=1

    def walk(folder):
        for p in sorted(folder.iterdir()):
            rel = p.relative_to(root).as_posix()
            if p.is_symlink():
                issue(rel,0,'symlink')
            elif p.name in ('.git','.svn','.hg','__pycache__','.DS_Store'):
                issue(rel,0,'local-metadata')
            elif p.is_dir():
                inspect(rel,0,rel)
                walk(p)
            elif p.is_file():
                examine(rel,p.read_bytes())
            else:
                issue(rel,0,'unsupported-file-type')

    if root.is_symlink():
        issue(root.name,0,'symlink')
    elif root.is_dir():
        walk(root)
    elif root.is_file() and zipfile.is_zipfile(root):
        inspect(root.name,0,root.name)
        with zipfile.ZipFile(root) as archive:
            if archive.comment:
                issue(root.name,0,'zip-comment')
            seen=set()
            for member in sorted(archive.infolist(),key=lambda x:x.filename):
                name=member.filename.replace('\\','/')
                p=PurePosixPath(name)
                if p.is_absolute() or '..' in p.parts or name in seen or re.match(r'^\w:',name):
                    issue(name,0,'unsafe-or-duplicate-member')
                seen.add(name)
                if any(part in ('.git','.svn','.hg','__pycache__','.DS_Store') for part in p.parts):
                    issue(name,0,'local-metadata')
                if member.comment:
                    issue(name,0,'zip-comment')
                if stat.S_ISLNK(member.external_attr >> 16):
                    issue(name,0,'symlink')
                elif member.is_dir():
                    inspect(name,0,name)
                elif member.flag_bits & 1:
                    issue(name,0,'encrypted-member')
                else:
                    examine(name,archive.read(member))
    elif root.is_file():
        examine(root.name,root.read_bytes())
    else:
        raise FileNotFoundError('No scan target')
    if counts['text']==0:
        issue('.',0,'no-text-files')
    return dict(passed=not hits,hit_count=len(hits),hits=hits,files_scanned=counts['files'],
                text_files=counts['text'],index_files=counts['indices'],lines=counts['lines'],
                term_count=len(needles),rules=[k for k,_,_ in RULES],
                scope='Relative paths and all text, including Python comments and docstrings. '
                      'External terms and identifying context require author review.')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',nargs='?',type=Path,default=Path('.'))
    parser.add_argument('--term',action='append',default=[],help='One private alias. Repeat as needed.')
    parser.add_argument('--terms-file',action='append',type=Path,default=[],
                        help='External UTF-8 file with one author, alias or institution per line.')
    parser.add_argument('--output',type=Path,help='Write a new JSON receipt. Existing files are never overwritten.')
    args=parser.parse_args(argv)
    for p in args.terms_file:
        if p.resolve().is_relative_to(args.root.resolve()):
            parser.error('The private terms file must be outside the submission.')
        args.term.extend(p.read_text(encoding='utf-8-sig').splitlines())
    result=scan(args.root,args.term)
    text=json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)
    if args.output:
        with args.output.open('x',encoding='utf-8',newline='\n') as out:
            out.write(text+'\n')
    print(text)
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
