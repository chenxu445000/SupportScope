"""SupportScope: the reviewed certification core with an installation wrapper."""
from mode_b import mode_b_source_only, prepare_mode_b
from environment_contract import assert_certificate_applies
__version__ = "0.2.0"
__all__ = ["mode_b_source_only", "prepare_mode_b", "assert_certificate_applies"]
