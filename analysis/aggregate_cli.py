"""Reproduce one sparse-pair aggregate attack with permitted original inputs."""
from pathlib import Path
from fractions import Fraction
import argparse,gzip,json
from invert_and_locate import analyze,preflight

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--record',required=True,type=Path)
    p.add_argument('--predictions',required=True,type=Path)
    p.add_argument('--format',required=True,choices=['OKS','sensitivity'])
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Refusing to overwrite an analysis')
    preflight()
    record=json.loads(gzip.decompress(a.record.read_bytes()))
    raw=a.predictions.read_text()
    predictions=json.loads(raw) if raw.lstrip().startswith('[') else [json.loads(l) for l in raw.splitlines() if l.strip()]
    constants=json.loads((Path(__file__).parent/'VARS_HEX.json').read_text())
    result=analyze(record,predictions,[Fraction(float.fromhex(x)) for x in constants],a.format)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('PASS: inverse errors and finite candidate unions contain truth; no coordinates exported')

if __name__=='__main__':main()
