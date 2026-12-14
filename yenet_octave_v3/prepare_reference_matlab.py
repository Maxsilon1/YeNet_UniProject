"""Prepare auditable working copies of supplied research MATLAB files."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
import zipfile


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def once(text, pattern, replacement, label):
    text, n = re.subn(pattern, replacement, text)
    if n != 1:
        raise ValueError(f'{label}: expected exactly one matching source block, found {n}')
    return text


def prepare(a):
    root = Path(a.out).resolve()
    if root.exists():
        raise FileExistsError(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    report = {}
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp)/'reference'; stage.mkdir(); (stage/'original').mkdir()
        for name, path in [('WOW', a.wow), ('S_UNIWARD', a.uniward), ('HILL', a.hill)]:
            if name == 'HILL':
                raw = Path(path).read_bytes()
            else:
                with zipfile.ZipFile(path) as z:
                    entries = [n for n in z.namelist() if n.endswith('/matlab/'+name+'.m')]
                    if len(entries) != 1:
                        raise ValueError(entries)
                    raw = z.read(entries[0])
            text = raw.decode('utf-8-sig').replace('\r\n', '\n')
            (stage/'original'/f'{name}.m').write_bytes(raw)
            if name == 'HILL':
                text = once(text, r"(?m)^[ \t]*rand\('state',\s*sum\(100\*clock\)\);[ \t]*$", '    % RNG supplied by caller.', name+' RNG')
            else:
                text = once(text, r'(?ms)^    if fixEmbeddingChanges == 1[ \t]*\n.*?^    end[ \t]*$', '    % RNG supplied by caller.', name+' RNG')
            changes = ['caller-controlled RNG', 'record and check entropy before sampling']
            if a.mode == 'checked':
                # Explicit numerical variant: retain the original distortion maps and
                # probability equations; impossible transitions have zero probability.
                text = once(text, r'(?m)(rhoP1\(cover==255\)\s*=\s*)wetCost;', r'\1Inf;', name+' upper boundary')
                text = once(text, r'(?m)(rhoM1\(cover==0\)\s*=\s*)wetCost;', r'\1Inf;', name+' lower boundary')
                text = once(text, r'if\s*\(iterations\s*>\s*10\)\s*\n\s*lambda\s*=\s*l3;\s*\n\s*return;\s*\n\s*end', "if (iterations > 60)\n                error('Reference:Bracket', 'Cannot bracket requested entropy');\n            end", name+' bracket')
                text = once(text, r'iterations\s*<\s*(?:30|300)\b', 'iterations<300', name+' iteration cap')
                changes += ['hard boundary constraints (Inf instead of finite wetCost)', 'upper bracket cap 60; explicit failure', 'binary search cap 300']
            text = once(text, r'(?m)^[ \t]*randChange = rand\(size\(x\)\);[ \t]*$', '''    actual = ternary_entropyf(pChangeP1, pChangeM1);
    if ~isfinite(actual) || abs(actual-m) > m/1000
        error('Reference:Payload', 'Entropy mismatch: target %.9g, actual %.9g', m, actual);
    end
    global YENET_REFERENCE_ENTROPY;
    YENET_REFERENCE_ENTROPY = actual / n;
    randChange = rand(size(x));''', name+' entropy')
            dest = stage/f'{name}.m'; dest.write_text(text, encoding='utf-8')
            report[name] = dict(original_sha256=sha(raw), working_sha256=sha(dest.read_bytes()), changes=changes, origin=('HILL text supplied by user; whitespace normalized in bundled copy' if name == 'HILL' else 'DDE Lab supplied ZIP, matlab subfolder'))
        (stage/'provenance.json').write_text(json.dumps(dict(mode=a.mode, sources=report), indent=2), encoding='utf-8')
        stage.rename(root)
    print(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wow', default='WOW_matlab.zip')
    p.add_argument('--uniward', default='S-UNIWARD_matlab.zip')
    p.add_argument('--hill', default='HILL.m')
    p.add_argument('--out', default='reference_octave_checked')
    p.add_argument('--mode', choices=['strict','checked'], default='checked', help='strict: original numerical solver; checked: explicitly modified numerical guards')
    prepare(p.parse_args())


if __name__ == '__main__':
    main()
