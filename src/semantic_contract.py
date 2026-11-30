"""Input domain shared by export, wrapper, interval construction and replay."""
import hashlib, json, math, numbers, struct

MAX_SAFE_ID = 2**53-1
ID_POLICY = 'positive-unique-builtin-integer-exact-binary64-v1'

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def safe_id(value, label):
    if type(value) is not int or not 1<=value<=MAX_SAFE_ID:
        raise ValueError(f'{label}: ID must be a positive builtin integer <=2^53-1')
    if int(float(value))!=value:
        raise ValueError(f'{label}: ID not exactly represented in official binary64 matching array')
    return value

def id_inventory(payload, metadata=None):
    """Validate ALL stored records, including ignored/crowd and beyond maxDets."""
    gs=[];ds=[];seen_g=set();seen_d=set();seen_images=set()
    for c in payload['categories']:
        for im in c['images']:
            ik=(c['category_id'],im['image_id'])
            if ik in seen_images:raise ValueError('duplicate category/image record')
            seen_images.add(ik)
            for kind,records,seen,rows in [('GT',im['gts'],seen_g,gs),('Detection',im['dts'],seen_d,ds)]:
                for r in records:
                    k=safe_id(r['id'],kind)
                    if k in seen:raise ValueError(f'duplicate {kind} ID {k}')
                    seen.add(k);rows.append([c['category_id'],im['image_id'],k])
                    if kind=='GT' and metadata is not None:
                        a=metadata.get(str(k))
                        if a is None or type(a['id']) is not int or a['id']!=k:
                            raise ValueError('GT metadata key/ID mismatch')
    if metadata is not None:
        for key,a in metadata.items():
            safe_id(a['id'],'GT metadata')
            if key!=str(a['id']):raise ValueError('GT metadata key mismatch')
        if set(metadata)!={str(k) for k in seen_g}:raise ValueError('unbound GT metadata')
    return dict(policy=ID_POLICY,GT_count=len(gs),Detection_count=len(ds),
                GT_records_sha256=digest(gs),Detection_records_sha256=digest(ds),
                scan_scope='all stored records, including ignored/crowd and beyond maxDets',
                max_safe_id=MAX_SAFE_ID,official_matching_storage='binary64 exact, positive nonzero')

def binary64_support(value, label='support'):
    # JSON Python int/float, or a real NumPy scalar <=64 bits; normalize explicitly
    # to the binary64 scalar actually supplied to the declared F evaluator.
    if isinstance(value,bool) or not isinstance(value,numbers.Real):
        raise ValueError(f'{label}: expected a binary64-compatible real scalar')
    dtype=getattr(value,'dtype',None)
    if dtype is not None and getattr(dtype,'itemsize',0)>8:
        raise ValueError(f'{label}: extended precision support requires explicit normalization')
    try:x=float(value)
    except (OverflowError,TypeError,ValueError) as e:raise ValueError(f'{label}: invalid support') from e
    if not math.isfinite(x) or x<0 or (x==0 and math.copysign(1.,x)<0):
        raise ValueError(f'{label}: support must be finite, nonnegative and not negative zero')
    return x

def support_bits(value):
    return struct.pack('>d',binary64_support(value))

def same_support_bits(source,target):
    return support_bits(source)==support_bits(target)
