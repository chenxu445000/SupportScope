"""Bound resource use before converting arbitrary mpmath endpoints to Fraction."""
from fractions import Fraction
from mpmath.libmp import to_rational

ETA = Fraction(1,2**1074)
MAX_BITS = 16384

def check_fraction(q):
    try:
        q = Fraction(q)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("expected a finite exact rational scalar") from error
    if max(q.numerator.bit_length(), q.denominator.bit_length()) > MAX_BITS:
        raise ValueError('rational input exceeds certified resource domain')
    return q

def fraction_bounds(value):
    def endpoint(raw, lower):
        sign, man, exponent, bc = raw
        if bc < 0:
            raise ValueError('nonfinite interval endpoint')
        if not man:
            return Fraction(0)
        if exponent + bc <= -1074:
            return (-ETA if lower else Fraction(0)) if sign else (Fraction(0) if lower else ETA)
        if abs(exponent) + bc > MAX_BITS:
            raise ValueError('interval endpoint exceeds certified resource domain')
        return Fraction(*to_rational(raw))
    a,b = value._mpi_
    return endpoint(a,True),endpoint(b,False)
