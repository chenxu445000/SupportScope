"""Formal applicability contract for the TARGET official evaluator F."""
import copy
from semantic_contract import digest
from fixed_evaluator_arithmetic import MEAN_SEMANTICS

def fingerprint_F(descriptor):
    return digest({k:v for k,v in descriptor.items() if k!='F_sha256'})

def validate_F(f):
    if f.get('schema')!='supportscope-evaluator-F-v1' or f.get('F_sha256')!=fingerprint_F(f):
        raise ValueError('invalid target evaluator F fingerprint')
    required=dict(evaluator='pycocotools==2.0.10 keypoints',rounding='binary64 RN ties-even',
        gradual_underflow=True,square='ndarray-int-power-2 -> square -> one binary64 multiplication',
        mean=MEAN_SEMANTICS,matching='zero sentinel; truthy dtm; gtm>0 occupancy',
        no_unreviewed_reassociation_or_FMA=True)
    if f.get('semantics')!=required:raise ValueError('unsupported target F numerical/evaluation semantics')
    import hashlib,json
    legacy=hashlib.sha256(json.dumps(f['runtime_record'],sort_keys=True).encode()).hexdigest()
    if legacy!=f['legacy_runtime_sha256']:raise ValueError('target F runtime binding differs')
    return f

def bind_target_F(contract,target=None):
    production=validate_F(contract['source_evaluator_F'])
    target=validate_F(target if target is not None else production)
    if target['F_sha256']!=production['F_sha256']:
        raise ValueError('target F differs from trusted source official production F')
    if contract['runtime_sha256']!=production['legacy_runtime_sha256']:
        raise ValueError('source legacy runtime attestation differs from F')
    return copy.deepcopy(target)

def assert_certificate_applies(certificate,observed_target_F):
    f=validate_F(observed_target_F)
    if certificate['target_evaluator_F']['F_sha256']!=f['F_sha256']:
        raise ValueError('certificate unavailable for this target evaluator F')
    return True
