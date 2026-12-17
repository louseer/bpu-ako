# Stage-D phase rules (op -> segment) for a Qwen3.6-MoE-like model on starry-p / nash-p. A row is
# (mod, op, hop, code) from the decoded hwperf rows (mod without a leading 'layer.'; code =
# file:line:function of the PyTorch source the row came from). kind_of(group) gives the model kind;
# RULES[kind] lists the segments in compute order, each with the predicate that puts a row there
# (first match in list order wins, fallback 'other').
#
# This file is a template: for a different model or export script, edit RULES, SHORT and GSHORT.
# The rest of the pipeline only calls kind_of(), classify(), order(), short() and gshort().
import re

def kind_of(g):
    g = g[3:] if g.startswith("nm_") else g
    for p, k in (("prefill_linear_layer0", "prefill linear_layer0"), ("prefill_linear_layer", "prefill linear_layer"),
                 ("prefill_full_prev", "prefill full_pre"), ("prefill_full_fa", "prefill full_fa"), ("prefill_full_post", "prefill full_post"),
                 ("prefill_expert", "prefill expert"), ("prefill_lmhead", "prefill lmhead"), ("decode_linear", "decode linear"),
                 ("decode_full", "decode full"), ("decode_lmhead", "decode lmhead")):
        if g.startswith(p): return k
    return "?"

def C(r):  # (file, line, function)
    c = r["code"].split(":")
    return (c[0], int(c[1]), c[2]) if len(c) == 3 and c[1].isdigit() else ("", -1, "")
def _m(t, mods): t.mods = mods; return t
def S(*p): return _m(lambda r: r["mod"].startswith(p), [("prefix", x) for x in p])
def EQ(*p): return _m(lambda r: r["mod"] in p, [("eq", x) for x in p])
def FN(fn, lines=None, file=None):
    def t(r):
        f, l, n = C(r)
        return n == fn and (lines is None or l in lines) and (file is None or f == file)
    return t
def OP(*p): return lambda r: r["op"].split(".")[-1] in p or r["hop"].split(".")[-1] in p
def ANY(*ts): return _m(lambda r: any(t(r) for t in ts), [m for t in ts for m in getattr(t, "mods", [])])
def ALL(*ts): return _m(lambda r: all(t(r) for t in ts), [m for t in ts for m in getattr(t, "mods", [])])
def generic(x):
    """A module clause that names only a top-level container ('', 'linear_attn', 'self_attn', 'expert', ...): a fallback, not a specific module."""
    return x == "" or "." not in x
def mod_spec_specific(t, r):
    m = r["mod"]; best = 0
    for kind, x in getattr(t, "mods", []):
        if generic(x): continue
        if (kind == "eq" and m == x) or (kind == "prefix" and m.startswith(x)): best = max(best, len(x) + (1000 if kind == "eq" else 0))
    return best
def is_fallback(t):
    ms = getattr(t, "mods", [])
    return bool(ms) and all(generic(x) for _, x in ms)
def mod_spec(t, r):
    """Specificity of t's module clauses for row r: length of the longest named module that matches r's module (eq or prefix), 0 if none."""
    m = r["mod"]; best = 0
    for kind, x in getattr(t, "mods", []):
        if (kind == "eq" and m == x) or (kind == "prefix" and m.startswith(x)): best = max(best, len(x) + (1000 if kind == "eq" else 0))
    return best
NOMOD = lambda r: r["mod"] == "" and r["op"] == ""

LIN_ATTN = [  # linear attention core in compute order (decode: recurrent rule; prefill: chunked rule)
    ("in_proj_qkv", ANY(S("linear_attn.in_proj_qkv"), FN("forward", {553}, "linear_attention.py"))),
    ("in_proj_z/b/a, beta=sigmoid(b)", ANY(S("linear_attn.in_proj_z", "linear_attn.in_proj_b", "linear_attn.in_proj_a", "linear_attn._generated_sigmoid_0"),
                                          FN("forward", {554, 555, 556}, "linear_attention.py"))),
    ("conv1d (cat state, conv, silu)", ANY(FN("_decode_conv"), FN("_prefill_conv"), S("linear_attn.conv1d", "linear_attn._generated_cat_0", "linear_attn._generated_silu_0"))),
    ("q/k split, l2norm", ANY(FN("l2norm"), FN("forward", {567, 568, 569, 570, 571}, "linear_attention.py"))),
    ("gating g, beta mask", FN("forward", {581, 582, 583, 584, 585}, "linear_attention.py")),
    ("chunk prep (k_beta, decay mask, k_beta*K^T)", FN("torch_chunk_gated_delta_rule", set(range(203, 290)))),
    ("triangular solve (I+A)^-1", ANY(FN("_tile_inverse"), FN("block_forward_substitution"), FN("blk"), FN("block_merge_substitution"))),
    ("chunk QK^T * decay", FN("torch_chunk_gated_delta_rule", set(range(290, 310)))),
    ("state read k*S, q*S", FN("torch_chunk_gated_delta_rule", {310, 311, 312})),
    ("A*V_new + output", FN("torch_chunk_gated_delta_rule", {313})),
    ("state update S*decay + K^T V", FN("torch_chunk_gated_delta_rule", set(range(314, 331)))),
    ("recurrent state update (decay, k^T v)", ALL(FN("torch_recurrent_gated_delta_rule"), lambda r: C(r)[1] != 373)),
    ("readout q*S", FN("torch_recurrent_gated_delta_rule", {373})),
    ("gated RMSNorm", ANY(S("linear_attn.norm"), FN("forward", {388, 389, 390, 391}, "linear_attention.py"))),
    ("out_proj", ANY(S("linear_attn.out_proj"), FN("forward", {667}, "linear_attention.py"))),
    ("state write-back", ANY(S("linear_attn.quant_conv_state"), FN("forward", set(range(640, 662)), "linear_attention.py"))),
]
ROPE = ANY(FN("apply_rotary_pos_emb"), FN("rotate_half"))
MOE_DEC = [
    ("residual 1", ANY(FN("forward", {68}, "transformer_block.py"), EQ("_generated_add_0"))),
    ("post_attention_layernorm", S("post_attention_layernorm")),
    ("shared expert (gate/up/down)", S("mlp.shared_expert.")),
    ("router (gate, softmax, topk, normalise)", S("mlp.gate")),
    ("routed experts (HPC, 8 of 256)", ANY(NOMOD, ALL(S("mlp.experts"), FN("forward", {31}, "decode_export.py")), EQ("mlp.experts"))),
    ("expert weighted sum + shared gate", ANY(S("mlp.experts._generated", "mlp.shared_expert_gate", "mlp._generated"), FN("forward", {32}, "decode_export.py"),
                                             FN("forward", {177, 178}, "moe.py"))),
    ("residual 2", ANY(FN("forward", {72}, "transformer_block.py"), EQ("_generated_add_1"))),
]
ROUTE = [  # prefill_export.py _route (full_post and prefill linear) and _format_outputs
    ("post_attention_layernorm", ANY(S("post_attention_layernorm"), FN("_route", {31}))),
    ("shared expert (gate/up/down)", ANY(S("shared_expert.", "mlp.shared_expert."), FN("_route", {32}))),
    ("shared expert gate (sigmoid x shared)", ANY(S("shared_expert_gate", "mlp.shared_expert_gate"), FN("_route", {33}))),
    ("router (linear, softmax, topk, normalise)", ANY(S("router", "mlp.router", "mlp.gate"), FN("forward", set(range(148, 162)), "moe.py"), FN("_route", {34}))),
    ("expert index shift / clamp", FN("_route", {36, 37})),
    ("moe_sort (tokens by expert)", ANY(OP("moe_sort"), FN("_route", {38}))),
    ("residual 2 (+ shared expert)", FN("_route", {39})),
    ("output_linear + outputs", ANY(S("output_linear"), FN("_format_outputs"))),
]
RULES = {
    "decode linear": [("input_layernorm", S("input_layernorm"))] + LIN_ATTN + MOE_DEC + [("layout (linear_attn)", S("linear_attn"))],
    "prefill linear_layer0": [("layer input (embedding + prev base)", FN("_prepare_layer0_hidden_states")),
                              ("prev-layer MoE combine (base + sum experts)", FN("_prepare_layer1_hidden_states")),
                              ("input_layernorm", S("input_layernorm"))] + LIN_ATTN + [
        ("residual 1", FN("forward_linear", {57}, "prefill_export.py"))] + ROUTE + [("layout (linear_attn)", S("linear_attn"))],
    "prefill full_pre": [
        ("prev-layer MoE combine (residual + sum experts)", FN("forward", {40}, "prefill_full_split.py")),
        ("input_layernorm", S("input_layernorm")),
        ("q_proj (+ gate chunk)", ANY(S("self_attn.q_proj"), FN("forward", {43, 44, 45, 46, 47}, "prefill_full_split.py"))),
        ("k_proj", S("self_attn.k_proj")), ("v_proj", S("self_attn.v_proj")),
        ("q_norm / k_norm", S("self_attn.q_norm", "self_attn.k_norm")),
        ("RoPE", ROPE),
        ("outputs (fake-quant, layout)", ANY(FN("forward", set(range(54, 62)), "prefill_full_split.py"), S("self_attn.cache", "quant", "dequant"), EQ(""))),
    ],
    "prefill full_fa": [
        ("QK^T", S("self_attn.attention.qk_matmul")), ("scale + mask", S("self_attn.attention.score_scale_mul", "self_attn.attention.score_mask_add")),
        ("online softmax (max, exp, sum)", S("self_attn.attention.flash_softmax")), ("SV", S("self_attn.attention.sv_matmul")),
        ("flash correction (rescale, accumulate)", OP("flash_correction")), ("layout", EQ("")),
    ],
    "prefill full_post": [
        ("attn output layout", FN("forward", {145, 146, 147}, "prefill_full_split.py")),
        ("attention output gate (x sigmoid(gate))", ANY(EQ("_generated_sigmoid_0.func", "_generated_sigmoid_0"), ALL(EQ("_generated_mul_0"), FN("forward", {149}, "prefill_full_split.py")))),
        ("o_proj", S("self_attn.o_proj")),
        ("residual 1", FN("forward", {150}, "prefill_full_split.py")),
    ] + ROUTE + [("layout", EQ(""))],
    "prefill expert": [("gate_up_proj", S("expert.gate_up_proj")), ("silu(gate) x up", ANY(S("expert.act_fn"), EQ("expert._generated_mul_0", "expert"))),
                       ("down_proj", S("expert.down_proj")), ("token weight", EQ("_generated_mul_0"))],
    "prefill lmhead": [("prev-layer MoE combine (base + sum experts)", FN("forward", {256}, "prefill_export.py")),
                       ("final RMSNorm", S("norm")), ("lm_head", S("lm_head"))],
    "decode lmhead": [("final RMSNorm", S("norm")), ("lm_head", S("lm_head")), ("output squeeze", OP("squeeze"))],
    "decode full": [
        ("input_layernorm", S("input_layernorm")), ("q_proj (+ gate)", S("self_attn.q_proj", "self_attn._generated_sigmoid_0")),
        ("k_proj", S("self_attn.k_proj")), ("v_proj", S("self_attn.v_proj")), ("q_norm / k_norm", S("self_attn.q_norm", "self_attn.k_norm")),
        ("RoPE", ANY(ROPE, ALL(EQ("self_attn"), OP("neg")))),
        ("QK^T + scale/mask", S("self_attn.attention.qk_matmul", "self_attn.attention.score_scale_mul", "self_attn.attention.score_mask_add")),
        ("softmax", S("self_attn.attention.flash_softmax")), ("SV", S("self_attn.attention.sv_matmul")),
        ("flash correction", ALL(EQ("self_attn"), OP("flash_correction"))),
        ("KV cache / layout", EQ("self_attn")),
        ("output gate", EQ("self_attn._generated_mul_4")), ("o_proj", S("self_attn.o_proj")),
    ] + MOE_DEC,
}
MOVE_PHASES = {"layout (linear_attn)", "layout", "attn output layout", "KV cache / layout", "output squeeze", "outputs (fake-quant, layout)"}
RULES["prefill linear_layer"] = RULES["prefill linear_layer0"]

def classify(kind, r):
    for name, t in RULES[kind]:
        if t(r): return name
    return "other: " + (r["mod"].split(".")[0] or r["op"].split(".")[-1] or r["hop"] or "(no name)")

def order(kind):
    return [n for n, _ in RULES[kind]]

SHORT = {"in_proj_z/b/a, beta=sigmoid(b)": "in_proj z/b/a", "conv1d (cat state, conv, silu)": "conv1d", "q/k split, l2norm": "q/k l2norm",
         "gating g, beta mask": "gating g", "chunk prep (k_beta, decay mask, k_beta*K^T)": "chunk prep", "triangular solve (I+A)^-1": "tri solve",
         "chunk QK^T * decay": "chunk QK^T", "state read k*S, q*S": "state read", "A*V_new + output": "A*V_new", "state update S*decay + K^T V": "state update",
         "recurrent state update (decay, k^T v)": "recurrent upd", "post_attention_layernorm": "post_attn_ln", "shared expert (gate/up/down)": "shared expert",
         "router (gate, softmax, topk, normalise)": "router", "routed experts (HPC, 8 of 256)": "routed experts", "expert weighted sum + shared gate": "expert sum+gate",
         "layout (linear_attn)": "layout", "layer input (embedding + prev base)": "layer input", "prev-layer MoE combine (base + sum experts)": "prev MoE combine",
         "prev-layer MoE combine (residual + sum experts)": "prev MoE combine", "shared expert gate (sigmoid x shared)": "shared gate",
         "router (linear, softmax, topk, normalise)": "router", "expert index shift / clamp": "expert idx shift", "moe_sort (tokens by expert)": "moe_sort",
         "residual 2 (+ shared expert)": "residual 2", "output_linear + outputs": "output_linear", "q_proj (+ gate chunk)": "q_proj", "outputs (fake-quant, layout)": "outputs",
         "online softmax (max, exp, sum)": "softmax", "flash correction (rescale, accumulate)": "flash correction", "attention output gate (x sigmoid(gate))": "attn out gate",
         "QK^T + scale/mask": "QK^T+mask", "q_proj (+ gate)": "q_proj", "input_layernorm": "input_ln", "final RMSNorm": "final RMSNorm",
         "silu(gate) x up": "silu x up", "q_norm / k_norm": "q/k norm", "attn output layout": "attn out layout", "output squeeze": "out squeeze"}
def short(name):
    return SHORT.get(name, name if len(name) <= 16 else name[:15] + ".")
GSHORT = (("decode_linear_layer_group_", "decode_linear_"), ("decode_full_layer_cache2048_group_", "decode_full_2K_"), ("prefill_full_fa_H_mask_cache2048", "prefill_fa_H_2K"),
          ("prefill_full_fa_N_mask_cache2048", "prefill_fa_N_2K"), ("prefill_full_prev_group_", "prefill_full_pre_"), ("prefill_expert_w4_", "expert_"),
          ("prefill_linear_layer0_", "prefill_linear_"), ("prefill_linear_layer_", "prefill_linear_"))
def gshort(g):
    for a, b in GSHORT: g = g.replace(a, b)
    return g
