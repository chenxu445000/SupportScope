"""Two explicit interfaces. Mode B takes only the source-only schema below.

No file I/O, oracle, prediction-loader or target-error import is used here.
GT keypoints are public metadata, never detection keypoints.
"""
import copy
import math
import struct
import importlib.metadata
import numpy as np
from apriori_float_bound import visible_kernel_bound, validate_visible_gt, VARS
from supportscope_cert import certify_dataset
from runtime_contract import RUNTIME_RECORD, RUNTIME_SHA256
from semantic_contract import id_inventory, same_support_bits, binary64_support
from environment_contract import bind_target_F
from numerical_domain import coordinate_limit, EXTENDED_SCHEMA, EXTENDED_PROFILE

RUNTIME_VERSIONS = {}  # H package versions are provenance, never equality conditions on F.

def keys(obj, allowed):
    if set(obj)-set(allowed):
        raise ValueError(f'forbidden or unknown source-only fields: {set(obj)-set(allowed)}')

def validate_source_schema(bundle):
    keys(bundle, ['schema','model','source_certificate','gt_metadata','source_contract','numerical_domain_profile'])
    limit = coordinate_limit(bundle)
    p = bundle['source_certificate']
    keys(p, ['area_ranges','cache_provenance','cached_oks_abs_error','categories',
             'iou_thresholds','max_dets','outward_steps','recall_thresholds','state_cap'])
    prov = p['cache_provenance']
    keys(prov, ['oks_source','pycocotools_version','float_error_bound_method',
                'environment','source_support','source_float_error_provenance'])
    if prov['source_support'] != 'area':
        raise ValueError('only annotation area source supported')
    if not math.isfinite(float(p['cached_oks_abs_error'])) or p['cached_oks_abs_error']<0:
        raise ValueError('invalid certified source error')
    contract = bundle['source_contract']
    keys(contract, ['coordinate_limit','all_detection_coordinates_finite','max_abs_detection_coordinate',
                    'prediction_sha256','gt_sha256','vars_hex','runtime_sha256','official_source_replay',
                    'source_evaluator_F','id_validation','source_v1_bundle_sha256','source_export_provenance']
         + (['float64_subtraction_exact_inputs'] if bundle['schema'] == EXTENDED_SCHEMA else []))
    if bundle['schema'] == EXTENDED_SCHEMA and contract.get('float64_subtraction_exact_inputs') is not True:
        raise ValueError('extended profile requires float64 subtraction and exact-input attestation')
    if contract['all_detection_coordinates_finite'] is not True:
        raise ValueError('missing source coordinate compliance attestation')
    m = float(contract['max_abs_detection_coordinate'])
    if not math.isfinite(m) or not 0 <= m <= limit:
        raise ValueError('source prediction domain failed')
    keys(contract['official_source_replay'],['bitwise_equal','edges'])
    bind_target_F(contract)
    actual_ids=id_inventory(p,bundle['gt_metadata'])
    if actual_ids != contract['id_validation']:
        raise ValueError('ID validation provenance differs from source records')
    e=contract['source_export_provenance']
    reachable_edges=sum(min(20,len(im['dts']))*len(im['gts']) for c in p['categories'] for im in c['images'])
    if (e['production_F_sha256']!=contract['source_evaluator_F']['F_sha256'] or
        e['original_GT_sha256']!=contract['gt_sha256'] or
        e['frozen_predictions_sha256']!=contract['prediction_sha256'] or
        e['source_Q_replay_edges']!=contract['official_source_replay']['edges'] or
        reachable_edges!=e['source_Q_replay_edges'] or
        any(e[k] is not True for k in ['raw_explicit_DT_IDs_checked','original_cached_IDs_checked',
                                      'official_effective_IDs_checked','no_original_data_changed'])):
        raise ValueError('source export ID/F/hash provenance differs')
    if contract['official_source_replay']['bitwise_equal'] is not True:
        raise ValueError('identity requires bitwise official source replay under declared target F')
    if contract['vars_hex'] != [float(v).hex() for v in VARS]:
        raise ValueError('COCO vars mismatch')
    for a in bundle['gt_metadata'].values():
        keys(a, ['id','image_id','category_id','keypoints','bbox','area','num_keypoints','iscrowd'])
    for c in p['categories']:
        keys(c,['category_id','images'])
        for im in c['images']:
            keys(im,['image_id','gts','dts','cached_oks','sketch_s1_d'])
            for d in im['dts']:
                keys(d,['id','score','area'])
            for g in im['gts']:
                keys(g,['id','iscrowd','num_keypoints','source_support','term_count'])

def prepare_mode_b(bundle, K=4, target_rule='bbox053/scored/target-support', *, target_supports=None, target_eligibility=None, target_evaluator_F=None):
    visible_kernel_bound(1,K)  # validate K even for identity-only inputs
    validate_source_schema(bundle)
    bind_target_F(bundle["source_contract"],target_evaluator_F)
    if target_rule not in ('bbox053/scored/target-support','explicit'):
        raise ValueError('unsupported target rule')
    if target_rule == 'explicit':
        if target_supports is None or set(target_supports) != set(bundle['gt_metadata']):
            raise ValueError('explicit target supports must cover every GT ID')
        if target_eligibility is not None and set(target_eligibility) != set(target_supports):
            raise ValueError('target eligibility must cover every GT ID')
    elif target_supports is not None or target_eligibility is not None:
        raise ValueError('explicit supports require explicit target rule')
    p = copy.deepcopy(bundle['source_certificate'])
    p['exact_identity_edges'] = True
    p['target_oks_abs_error'] = 0.0  # NEVER a Mode A-derived value; each changed GT gets its theorem bound.
    p['sketch_mode'] = 's1'
    report = {'changed_visible':0,'identity':0,'changed_zero_visible':0,'bounds_by_n':{}}
    for c in p['categories']:
        for im in c['images']:
            for g in im['gts']:
                a = bundle['gt_metadata'][str(g['id'])]
                if a['image_id'] != im['image_id'] or a['category_id'] != c['category_id']:
                    raise ValueError('GT identity mismatch')
                n = sum(float(v)>0 for v in a['keypoints'][2::3])
                if (not same_support_bits(g['source_support'], a['area']) or
                    g['num_keypoints'] != a['num_keypoints'] or
                    bool(g['iscrowd']) != bool(a.get('iscrowd',0)) or
                    g['term_count'] != (n or 17)):
                    raise ValueError(f'GT {g["id"]}: metadata inconsistent with source')
                bb = a['bbox']
                if len(bb)!=4 or any(not math.isfinite(float(x)) for x in bb) or min(bb[2:])<0:
                    raise ValueError('invalid bbox')
                scored = a['num_keypoints']>0 and not a.get('iscrowd',0)
                # Reproduce the original convention's multiplication ordering.
                target = 0.53*(float(bb[2])*float(bb[3])) if scored else float(a['area'])
                if target_rule == 'explicit':
                    target = binary64_support(target_supports[str(g['id'])], 'target support')
                target = binary64_support(target, 'target support')
                eligibility = binary64_support(target_eligibility[str(g['id'])], 'target eligibility') if target_eligibility is not None else target
                if not math.isfinite(target) or target < 0 or not math.isfinite(eligibility) or eligibility < 0:
                    raise ValueError(f'GT {g["id"]}: invalid target support/eligibility')
                g['target_support'], g['target_eval_area'] = target, eligibility
                if same_support_bits(g['source_support'], target):
                    # All kernel inputs, vars and operation sequence are unchanged;
                    # eligibility/sorting metadata are handled separately by COCO state machine.
                    report['identity'] += 1
                    g['_mode_b_target_error'] = 0.0
                else:
                    n = validate_visible_gt(a,target,coordinate_limit=coordinate_limit(bundle))  # rejects changed zero-visible, including inconsistent num_keypoints
                    report['changed_visible'] += 1
                    bound = visible_kernel_bound(n,K)
                    report['bounds_by_n'][str(n)] = bound
                    g['_mode_b_target_error'] = bound
    return p, report

def mode_b_source_only(bundle, K=4, target_rule='bbox053/scored/target-support', *, target_supports=None, target_eligibility=None, target_evaluator_F=None):
    p, report = prepare_mode_b(bundle,K,target_rule,target_supports=target_supports,target_eligibility=target_eligibility,target_evaluator_F=target_evaluator_F)
    result = certify_dataset(p,strict=True)
    result['target_evaluator_F'] = bind_target_F(bundle['source_contract'],target_evaluator_F)
    result['applicability'] = 'Valid only for the declared F and numerical assumptions; verify observed F before use'
    result['certifier_environment_H'] = {'sha256':RUNTIME_SHA256,'python':RUNTIME_RECORD['python'],'platform':RUNTIME_RECORD['platform'],'machine':RUNTIME_RECORD['machine'],'versions':RUNTIME_RECORD['versions'],'contract':RUNTIME_RECORD['contract']}
    result['source_ID_validation'] = bundle['source_contract']['id_validation']
    result['certificate_mode'] = 'mode_b_source_only'
    result['numerical_assumptions'] = {'numpy_float64_exp_K_ulp':K,'range_preserving_exp':True,
       'rounding':'binary64 RN ties-even, gradual underflow, no reassociation/FMA',
       'theorem':'MODE_B_SOUNDNESS_THEOREM.md'}
    result['target_error_provenance'] = 'prediction-independent visible-kernel theorem; exact identity otherwise'
    result['domain_checks'] = report
    if bundle['schema'] == EXTENDED_SCHEMA:
        result['numerical_domain_profile'] = EXTENDED_PROFILE
        result['numerical_assumptions']['coordinate_limit_hex'] = coordinate_limit(bundle).hex()
        result['numerical_assumptions']['theorem'] = 'NUMERICAL_DOMAIN_EXTENSION_PROOF.tex'
        result['numerical_assumptions']['exp_reachable_argument_range'] = '[-2^1022,0]; conditional accuracy assumption explicitly extended'
    return result

def mode_a_target_aware(payload):
    if 'target_oks_abs_error' not in payload:
        raise ValueError('Mode A requires an explicitly supplied target-derived margin')
    if any('_mode_b_target_error' in g for c in payload['categories'] for im in c['images'] for g in im['gts']):
        raise ValueError('Mode B target-error provenance cannot enter Mode A')
    p=copy.deepcopy(payload);p['sketch_mode']='s1'
    result = certify_dataset(p,strict=True)
    result['certificate_mode'] = 'mode_a_target_aware'
    result['target_error_provenance'] = 'prediction-derived per-edge target floating-point audit'
    return result
