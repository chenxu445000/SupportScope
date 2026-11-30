"""Versioned coordinate domain for the isolated visible-kernel review candidate.

The c504 bound is derived from finite binary64 operation envelopes. It changes
neither target supports nor delta. Original v2 records remain in the 2048 domain.
"""
import math
LEGACY_SCHEMA = 'supportscope-mode-b-source-v2'
EXTENDED_SCHEMA = 'supportscope-mode-b-source-v3-visible-c504'
EXTENDED_PROFILE = 'visible-binary64-c504-v1'
LEGACY_LIMIT = 2048.0
EXTENDED_LIMIT = float(2**504)

def coordinate_limit(bundle):
    schema=bundle.get('schema')
    if schema==LEGACY_SCHEMA:
        if 'numerical_domain_profile' in bundle:
            raise ValueError('legacy schema cannot claim an extended profile')
        bound=LEGACY_LIMIT
    elif schema==EXTENDED_SCHEMA:
        if bundle.get('numerical_domain_profile')!=EXTENDED_PROFILE:
            raise ValueError('missing or unsupported numerical domain profile')
        bound=EXTENDED_LIMIT
    else:
        raise ValueError('expected a supported versioned source-only schema')
    value=bundle['source_contract'].get('coordinate_limit')
    if type(value) not in (int,float) or not math.isfinite(value) or value!=bound:
        raise ValueError('source coordinate attestation does not match schema/profile')
    return bound

def check_declared_limit(bound):
    if type(bound) not in (int,float) or not math.isfinite(bound) or bound not in (LEGACY_LIMIT,EXTENDED_LIMIT):
        raise ValueError('unproved coordinate limit')
    return float(bound)


def validate_raw_GT_array(keypoints):
    """Check original F promotion without modifying any input value or array.

    float64 DT arrays minus float64 GT arrays or exactly representable int64 GT
    arrays produce ordinary float64 differences. Other types are unreviewed.
    """
    import numpy as np
    arr=np.array(keypoints)
    if arr.shape != (51,):
        raise ValueError('expected 51 raw GT keypoint entries')
    if arr.dtype == np.dtype('float64'):
        if not np.all(np.isfinite(arr)):
            raise ValueError('nonfinite raw GT keypoints')
    elif arr.dtype == np.dtype('int64'):
        if any(int(float(arr[j])) != int(arr[j]) for j in range(51) if j%3!=2):
            raise ValueError('integer GT coordinate changes on float64 conversion')
    else:
        raise ValueError('unsupported raw GT array dtype')
    if np.result_type(np.dtype('float64'),arr.dtype) != np.dtype('float64'):
        raise ValueError('subtraction would not use ordinary float64')
    return str(arr.dtype)
