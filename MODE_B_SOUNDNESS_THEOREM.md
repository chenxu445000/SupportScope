# Mode B conditional visible-kernel theorem — submitted for independent audit

Status: P1/A–D revision candidate. Final independent soundness acceptance remains pending. The requested historical `apriori_float_bound.py` was absent from the searched task directories, attachments and recovered source ZIP. No audit of that missing file is claimed.

## 1. Exact objects and domain

Every real input denotes the exact value of the binary64 input consumed by COCOeval. Let u=2^-53, η=2^-1074, ε=2^-52 and γ_j=ju/(1-ju). For a visible joint set

    e = ((p_x-g_x)^2+(p_y-g_y)^2)/(v (A+ε) 2).

The standard COCO v values are the **already computed binary64** `(sigmas*2)**2`, not decimal ideal sigma values. The real mean is Q=Σ exp(-e_i)/n. The official result follows the installed pycocotools 2.0.10 `computeOks` operation sequence, including `np.sum(np.exp(-e))/n`.

Domain: 1≤n≤17 visible joints, finite binary64 coordinates |p|,|g|≤2048, standard v with 2^-12≤v≤1, finite binary64 support 1≤A≤2^40. Source support need not satisfy this target domain: source Q has its separately certified source error. GT coordinates and visibility are checked; prediction-domain compliance is attested at source export and hash-bound to the frozen predictions. Domain membership is an assumption about a trusted source cache, just as Q/D validity is; arbitrary forged caches are outside scope.

## 2. Numerical assumptions

Basic operations are binary64 round-to-nearest-ties-to-even, correctly rounded with gradual underflow; no FTZ/DAZ, FMA substitution or reassociation changes the recorded operation sequence. Reductions add nonnegative binary64 terms using a binary addition tree with at most n-1 additions. An n=1 reduction can copy its input. The final divisor n is exact.

The **NumPy float64 exp contract** is an explicit conditional assumption: for every finite nonpositive binary64 argument t reachable under the domain, the actual array ufunc returns a finite value in [0,1], and |np.exp(t)-exp(t)|≤K·ulp(exp(t)). Here ulp(x)=max(η,2^(floor(log2(x))-52)) for x>0. This defines the error relative to the exact real exp value, including a subnormal absolute-error contract. This is stronger and more precise than merely naming a libm. K is an integer in [1,2^20]. We evaluate K=1,4,16. The NumPy documentation does **not** supply an unconditional platform-independent guarantee of this contract. Tests do not establish it universally.

The certifier environment H uses trusted mpmath 1.3.0 interval arithmetic at 192 bits, plus exact Fraction arithmetic and outward binary64 serialization. This is a software numerical assumption, not a machine-checked formal proof of mpmath.

## 3. Subtraction, squares and exponent

For a finite exact operation z with no overflow, the mixed model is |RN(z)-z|≤u|z|+η/2. Relative-only bounds will not be applied to underflowed squares or divisions.

For subtraction of two binary64 inputs in the stated coordinate domain, a stronger relative model holds: RN(p-g)=(p-g)(1+δ), |δ|≤u. If the exact difference is subnormal, it is a representable integer multiple of η and subtraction is exact. For normal differences use correct rounding. Sterbenz gives exact subtraction for same-sign operands within a factor two, but that condition is **not** assumed for all coordinates. Opposite signs, widely separated magnitudes, signed zero and p=g are covered. Differences have magnitude at most 4096, hence cannot overflow.

Write S=dx²+dy². The two rounded squares have multiplicative coefficients in [(1-u)^3,(1+u)^3], plus an additive error of at most η/2 each. Their nonnegative sum, with one additional rounding, has coefficients [(1-u)^4,(1+u)^4] and additive error at most (1+u)η+η/2<2η. This statement remains valid when either square underflows to zero.

Division by exact binary64 v adds one rounding: coefficients [(1-u)^5,(1+u)^5], additive bound <2^14η because v≥2^-12. The official support addition T_f=RN(A+ε)=T(1+δ_A), |δ_A|≤u, is normal and positive. Division by T_f adds one numerator rounding and one inverse denominator factor; additive bound <2^16η because T≥1. The final division by two adds at most one further rounding and η/2; additive bound <2^17η. Counting the coordinate-square coefficient, sum, vars division, support division, division by two and inverse support-add factor gives

    a_min=(1-u)^7/(1+u), a_max=(1+u)^7/(1-u).

The elementary product lemma for eight factors (including reciprocal factors) gives [a_min,a_max]⊆[1-γ_8,1+γ_8]. Thus, with r=γ_8 and b=2^17η,

    e_f≥0, |e_f-e|≤r e+b.

No overflow is possible: squares are at most 2^24, sum below 2^26, vars division below 2^39, and support division below 2^40. These loose bounds include rounding. A+ε≤2^41. The final exponent is finite. NaN/Inf coordinates, unbounded coordinates, support<1 or >2^40, and alternative vars are rejected. No assertion of all-normal intermediate arithmetic is needed. Underflow and subnormals have the explicit b budget above; exponent extremes and exp underflow are covered by the exp contract.

### 3.1 NumPy array squaring operation contract

In the reviewed F (NumPy 2.5.4, ordinary float64 ndarrays, literal Python integer exponent 2), `array_power -> fast_scalar_power` dispatches `dx**2` to `n_ops.square`. The scalar double square loop computes `a*a`; SIMD square is the equivalent per-element product. Each element is modeled as ONE correctly rounded binary64 multiplication with gradual underflow, not a generic transcendental power call. The submitted (1±u)^3 square coefficient counts two copies of the subtraction factor and this one multiplication; gamma8 and the additive subnormal budget are unchanged.

The version-pinned `number.c` and unary-loop sources, actual installed `_array_power`/`_DOUBLE_square` symbols and disassembly, and 10008 exact-product/bit-level probes are retained. These support the declared execution contract; finite probes alone are not a universal hardware proof. Object arrays, ndarray subclasses overriding power, another power exponent/type, changed dispatch semantics, reassociation, FMA substitution or extended precision are not automatically covered. A new F must be reviewed rather than inheriting this bound silently.

## 4. From exponent to a complete OKS mean

For e_f≥0 and |e_f-e|≤r e+b, clamp e_f to the interval [(1-r)e,(1+r)e], calling the result z. Then |e_f-z|≤b. On nonnegative arguments exp(-x) is 1-Lipschitz. The mean-value theorem on the other segment gives

    |exp(-z)-exp(-e)| ≤ r e exp(-(1-r)e) ≤ r/(1-r).

The last step uses sup_{x≥0} x exp(-c x)=1/(c exp(1))≤1/c. This intentionally loose bound needs no floating approximation to exp(1). Hence the argument error is at most r/(1-r)+b. Because exp(-e_f)≤1, its ulp is at most 2u+η, so the ufunc error is at most K(2u+η). The average of n term errors is no greater than this same per-term bound.

Nonnegative float terms in [0,1] have sum≤n. An arbitrary addition tree with at most n-1 additions has relative summation error at most γ_(n-1), plus an additive underflow error whose mean contribution is <nη. The final correctly rounded division by n contributes at most u(1+γ_(n-1)) plus another underflow term. Since γ_(n-1)+u(1+γ_(n-1))≤γ_n, the complete reduction/division error is at most γ_n+2nη. Therefore

    δ_visible(n,K) = r/(1-r)+2^17η+K(2u+η)+γ_n+2nη

satisfies |OKS_float-Q_real|≤δ_visible for **all hidden predictions in the domain**. `visible_kernel_bound_exact` constructs this rational exactly; `visible_kernel_bound` rounds it upward. It has no prediction argument and no oracle-derived parameter. A larger K only increases the bound.

## 5. Source-only transformation

The released source package contains official cached Q, a separately proved source Q error, outward D intervals, term counts, GT metadata and COCO sorting/matching metadata. Full-term arrays, M2/M3, target OKS and target error are physically excluded. No source coordinate estimate is used to tighten δ_visible; the recorded maximum only checks membership of the fixed coordinate domain.

For exact binary64 source and target supports define the **exact rational** α=(A_s+ε)/(A_t+ε), h=α-1. The real exponents satisfy e_target=αe_source. With Q(α)=mean(exp(-αe_i)) and D=mean(e_i exp(-e_i)), convexity gives Q(α)≥Q(1)-hD. The second derivative is bounded by 4/(exp(2) min(1,α)^2), so the upper Taylor remainder is 2h²/(exp(2)min(1,α)^2). The implementation selects D endpoints according to the sign of h, evaluates exp(-2) by outward interval arithmetic, and adds the theorem's target float error. It intersects with B1's finite-m moment bound. Empty intersections fail closed. There is no widening tolerance in AP containment checks.

If legal support binary64 bits are identical and trusted source production F matches the explicitly declared target evaluator F, the wrapper establishes that coordinates, visibility, bbox, vars, ε, operation sequence and cached-source evaluator semantics are unchanged; it then reuses official cached Q exactly. Changing area eligibility does not alter a kernel and is independently passed to the COCO state machine. The exporter replays every reachable source edge with the designated F official evaluator and requires binary64 equality. The target F descriptor fixes evaluator code, NumPy/Python/native-library hashes, numerical operation contracts, CPU/runtime context and supporting behavior probes. Identity binds SOURCE production F to TARGET F, not to the certifier environment H. H may differ in architecture, Python and NumPy version, provided its exact Fraction, trusted interval, outward rounding and binary64 basic-arithmetic preconditions hold. The certificate formally states F; deployment must verify actual target F via `assert_certificate_applies`. H=F is neither a proof nor a prerequisite.

All support inputs are explicitly normalized to the binary64 scalar supplied to F, then validated. Booleans, non-real inputs, NaN, infinities, negative values, negative zero and unsupported extended precision are rejected before identity. Positive zero may be used only where otherwise allowed (e.g. exact unchanged support). Identity requires identical 64-bit patterns everywhere: exporter, metadata binding, wrapper, interval construction and replay; ordinary numerical equality or approximate equality is not sufficient. A differing legal pattern takes the changed-support proof path, or fails closed if that path's domain does not apply.

All GT annotation IDs and effective Detection IDs must be builtin integers, non-bool, in [1,2^53-1], unique in their respective complete record collections. They are then represented exactly and positively in F's binary64 dtm/gtm arrays. Every stored record is checked, including ignored, crowd and beyond-maxDets records. Raw explicit detection IDs are also checked at trusted source export, before the standard official `COCO.loadRes` assignment. Effective IDs assigned by that unmodified official loader are recorded explicitly; original frozen inputs are never renumbered or repaired. The v2 cache binds the ID inventory, mapping provenance, source-cache hash and production F; certification reads only the published source cache and F descriptor. Nonpositive/duplicate/unsafe IDs are unavailable, rather than interpreted with idealized index matching.

For AP arithmetic in H, the existing matching and envelope algorithm is unchanged. Its basic binary64 precision/recall operations and final F mean reduction are replayed explicitly. The latter uses F's reviewed contiguous NumPy pairwise tree (block size 128), preventing H's different native reduction order from silently changing a single-point AP certificate. H is not permitted to substitute an arbitrary native mean.

Changed zero-visible kernels are unavailable, including scored GT with positive num_keypoints but no v>0. Their expanded-bbox construction is outside this theorem; the historical >10^-13 counterexample is retained. Merely being ignored does not authorize dropping such edges from matching. Unchanged zero-visible/crowd kernels use exact identity.

## 6. AP and limits of this proof

The existing independently audited COCO abstract matching and accumulation code is reused, with only the per-GT target-error hook. It retains stable score ordering, GT tie order, ignored/crowd rules, area eligibility, maxDets=20, official thresholds and 101-point accumulation. Conditional on its previously audited soundness and the source cache attestations, the resulting intervals contain target official AP. This document is a mathematical proof submitted for independent review, not a claim of reviewer acceptance or paper-level soundness.

References: [COCO evaluator source](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py), [NumPy exp documentation](https://numpy.org/doc/stable/reference/generated/numpy.exp.html), [Goldberg's floating-point analysis](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html). The locally installed evaluator's SHA-256 is recorded in the environment manifest; the mutable upstream link is explanatory, not the experiment's version pin.
