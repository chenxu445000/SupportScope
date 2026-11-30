"""H computation provenance is separate from target evaluator F applicability."""
import hashlib,importlib,importlib.metadata,json,math,platform,struct,sys
from pathlib import Path

def collect_modules(names):
    files={};versions={}
    for name in names:
        module=importlib.import_module(name);root=Path(module.__file__).parent
        versions[name]=importlib.metadata.version(name)
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.suffix in ('.so','.dylib','.py'):
                files[name+'/'+str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(python=sys.version,platform=platform.platform(),machine=platform.machine(),versions=versions,files=files)

def collect():
    h=collect_modules(['numpy','mpmath'])
    if struct.calcsize('d')!=8 or sys.float_info.mant_dig!=53 or sys.float_info.max_exp!=1024:
        raise ValueError('H must provide binary64 Python float')
    if (1.+2**-53)!=1. or math.nextafter(0.,1.)!=2**-1074 or 2**-1074*2!=2**-1073:
        raise ValueError('H fails rounding/gradual-underflow probes')
    h['contract']='trusted exact Fraction, mpmath interval, binary64 RN ties-even, gradual underflow'
    h['mpmath_interval_precision_bits']=192
    return h

def legacy_evaluator_record():
    # Used only by trusted source/F capture; never called by H certification.
    r=collect_modules(['numpy','pycocotools'])
    r['versions']['mpmath']=importlib.metadata.version('mpmath')
    return r

RUNTIME_RECORD=collect()
RUNTIME_SHA256=hashlib.sha256(json.dumps(RUNTIME_RECORD,sort_keys=True).encode()).hexdigest()
