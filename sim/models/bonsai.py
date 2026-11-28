"""Ternary Bonsai (GGUF architecture `qwen35`) described from a tensor manifest.

Every count here is arithmetic on the header of a published GGUF file (data/<model>/*.tensors.csv
and *.meta.json, written by tools/fetch_gguf_manifest.py). Nothing is typed in from a model card.

The model is a stack of blocks. Most are "linear attention" blocks (Gated DeltaNet: a recurrent
state of fixed size per layer). Every `full_attention_interval`-th block is a full-attention block
with a KV cache. A file with a draft head carries one more block, marked by `nextn` tensors.
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import re
from dataclasses import dataclass, field

ROOT = pathlib.Path(__file__).resolve().parents[2]

TERNARY_TYPES = {"PTQ1_0", "PQ2_0", "Q2_0", "TQ1_0", "TQ2_0"}
GROUP = {"PTQ1_0": 128, "PQ2_0": 128, "Q2_0": 64, "TQ1_0": 256, "TQ2_0": 256}  # weights per FP16 scale
ACT_BLOCK = 32  # activations per Q8_0 block, each with its own scale (QK8_0 in the runtime)
FLOAT_BYTES = {"F32": 4, "F16": 2, "BF16": 2}
KV_BYTES_PER_VALUE = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}  # llama.cpp cache types, with block scales

# Which activation each rotated weight reads. Weights that read the same activation can share one
# Hadamard transform. Keys are tensor-name suffixes.
INPUT_SITE = {
    "attn_qkv.weight": "attn_in", "attn_gate.weight": "attn_in", "ssm_out.weight": "ssm_mix",
    "attn_q.weight": "attn_in", "attn_k.weight": "attn_in", "attn_v.weight": "attn_in",
    "attn_output.weight": "attn_mix",
    "ffn_gate.weight": "ffn_in", "ffn_up.weight": "ffn_in", "ffn_down.weight": "ffn_mid",
}


@dataclass
class Tensor:
    name: str
    type_name: str
    dims: list[int]
    n: int
    nbytes: int
    block: int  # block index, or -1 for tensors outside the blocks
    leaf: str  # name without the "blk.N." prefix
    role: str = ""  # embed | head | final_norm | block | draft
    kind: str = ""  # ternary | q4 | q8 | float

    @property
    def in_dim(self) -> int:
        return self.dims[0]


@dataclass
class BonsaiSpec:
    name: str
    packing: str  # type name of the ternary tensors in this file
    hidden: int
    inter: int
    vocab: int
    context: int
    n_blocks: int  # blocks of the model itself, without the draft block
    full_interval: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    lin_k_heads: int
    lin_v_heads: int
    lin_head_dim: int
    conv_kernel: int
    hadamard_block: int
    rotated: set = field(default_factory=set)
    inverse_rotated: set = field(default_factory=set)
    tensors: list = field(default_factory=list)
    source: dict = field(default_factory=dict)

    @classmethod
    def load(cls, model_dir: str | pathlib.Path, stem: str) -> "BonsaiSpec":
        d = pathlib.Path(model_dir)
        if not d.is_absolute():
            d = ROOT / d
        meta = json.loads((d / f"{stem}.meta.json").read_text())
        source = json.loads((d / f"{stem}.source.json").read_text())
        tensors = []
        with open(d / f"{stem}.tensors.csv") as f:
            for r in csv.DictReader(f):
                m = re.match(r"blk\.(\d+)\.(.+)", r["name"])
                tensors.append(Tensor(r["name"], r["type_name"], [int(x) for x in r["dims"].split("x")], int(r["n_elements"]),
                                      int(r["span_bytes"]), int(m.group(1)) if m else -1, m.group(2) if m else r["name"]))
        g = lambda k, default=None: meta.get(f"qwen35.{k}", default)  # noqa: E731
        draft_blocks = {t.block for t in tensors if t.leaf.startswith("nextn.")}
        n_blocks = 1 + max(t.block for t in tensors) - len(draft_blocks)
        for t in tensors:
            t.kind = ("ternary" if t.type_name in TERNARY_TYPES else "q4" if t.type_name == "Q4_0"
                      else "q8" if t.type_name == "Q8_0" else "float")
            t.role = ("draft" if t.block in draft_blocks else "block" if t.block >= 0
                      else {"token_embd.weight": "embed", "output.weight": "head"}.get(t.name, "final_norm"))
        packings = {t.type_name for t in tensors if t.kind == "ternary"}
        assert len(packings) == 1, f"{stem}: mixed ternary packings {packings}"
        return cls(
            name=meta["general.name"], packing=packings.pop(), hidden=g("embedding_length"), inter=g("feed_forward_length"),
            vocab=next(t.dims[1] for t in tensors if t.name == "token_embd.weight"), context=g("context_length"),
            n_blocks=n_blocks, full_interval=g("full_attention_interval"),
            n_heads=g("attention.head_count"), n_kv_heads=g("attention.head_count_kv"), head_dim=g("attention.key_length"),
            lin_k_heads=g("ssm.group_count"), lin_v_heads=g("ssm.time_step_rank"), lin_head_dim=g("ssm.state_size"),
            conv_kernel=g("ssm.conv_kernel"), hadamard_block=meta.get("prism.hadamard.block_size", 0),
            rotated=set(meta.get("prism.hadamard.weight_names", [])),
            inverse_rotated=set(meta.get("prism.hadamard.inverse_weight_names", [])),
            tensors=tensors, source=source)

    # ---- structure

    def block_tensors(self, b: int) -> list[Tensor]:
        return [t for t in self.tensors if t.block == b]

    def block_type(self, b: int) -> str:
        leaves = {t.leaf for t in self.block_tensors(b)}
        return "full" if "attn_q.weight" in leaves else "linear"

    @property
    def full_blocks(self) -> list[int]:
        return [b for b in range(self.n_blocks) if self.block_type(b) == "full"]

    @property
    def linear_blocks(self) -> list[int]:
        return [b for b in range(self.n_blocks) if self.block_type(b) == "linear"]

    @property
    def has_draft(self) -> bool:
        return any(t.role == "draft" for t in self.tensors)

    @property
    def tied_head(self) -> bool:
        """True when the file has no separate output matrix: the head reads the embedding matrix."""
        return not any(t.role == "head" for t in self.tensors)

    # ---- parameters and bytes

    def select(self, roles=None, kinds=None) -> list[Tensor]:
        return [t for t in self.tensors if (roles is None or t.role in roles) and (kinds is None or t.kind in kinds)]

    def params(self, roles=None, kinds=None) -> int:
        return sum(t.n for t in self.select(roles, kinds))

    def stored_bytes(self, roles=None, kinds=None) -> int:
        return sum(t.nbytes for t in self.select(roles, kinds))

    @property
    def language_params(self) -> int:
        """Every parameter of the language model: blocks, both vocabulary matrices, final norm."""
        return self.params(roles=("block", "embed", "head", "final_norm"))

    @property
    def group(self) -> int:
        return GROUP[self.packing]

    # ---- one decoded token, one request, no draft

    def decode_ternary(self) -> list[Tensor]:
        """Ternary tensors a decode step reads in full. The embedding is a row lookup, so it is not
        here, unless the head is tied to it."""
        roles = ("block", "embed") if self.tied_head else ("block", "head")
        return self.select(roles=roles, kinds=("ternary",))

    def decode_weight_ops(self) -> int:
        """Weight-times-activation terms per token: an upper bound on add/subtract operations,
        because a zero weight needs none."""
        return sum(t.n for t in self.decode_ternary())

    # The scale multiplies follow the runtime's dot product, ggml_vec_dot_ptq1_0_q8_0_generic in
    # ggml/src/ggml-cpu/quants.c of github.com/PrismML-Eng/llama.cpp at tag prism-b12178-03ec600
    # (commit 03ec600). For each 128-weight group it sums each Q8_0 block of 32 activations in integers
    # and multiplies that sum by the block's activation scale (`sumi += d1 * sumi_block`, four times),
    # then multiplies the group's sum by the weight scale once (`sumf += d0 * sumi`): 4 + 1 = 5.

    def decode_scale_multiplies_activation_block(self) -> int:
        """One multiply by the activation scale `d1` per Q8_0 block of 32 activations: 4 per 128-weight group."""
        return sum(t.n // ACT_BLOCK for t in self.decode_ternary())

    def decode_scale_multiplies_group(self) -> int:
        """One multiply by the FP16 weight scale `d0` per group of weights."""
        return sum(t.n // GROUP[t.type_name] for t in self.decode_ternary())

    def decode_scale_multiplies(self) -> int:
        """All scale multiplies of the dot products: 5 per 128-weight group (4 activation-block + 1 group)."""
        return self.decode_scale_multiplies_activation_block() + self.decode_scale_multiplies_group()

    def decode_weight_bytes(self) -> int:
        return sum(t.nbytes for t in self.decode_ternary())

    def decode_float_bytes(self) -> int:
        """Full-precision tensors of the model itself; a decode step reads all of them."""
        return self.stored_bytes(roles=("block", "final_norm"), kinds=("float",))

    def embedding_row_bytes(self) -> int:
        emb = next(t for t in self.tensors if t.role == "embed")
        return emb.nbytes // emb.dims[1]

    def hadamard_blocks_per_token(self, shared: bool) -> int:
        """Blocks of `hadamard_block` activations transformed per token. `shared`: weights that
        read the same activation use one transform; otherwise one transform per rotated weight."""
        if not self.hadamard_block:
            return 0
        n, seen = 0, set()
        for t in self.select(roles=("block", "head")):
            if t.name not in self.rotated:
                continue
            site = (t.block, INPUT_SITE.get(t.leaf, t.leaf))
            if shared and site in seen:
                continue
            seen.add(site)
            n += t.in_dim // self.hadamard_block
        return n + self.hidden // self.hadamard_block * len(self.inverse_rotated)  # the embedding row

    def hadamard_addsub_per_token(self, shared: bool) -> int:
        n = self.hadamard_block
        return self.hadamard_blocks_per_token(shared) * n * int(math.log2(n)) if n else 0

    # ---- per-request state

    def kv_values_per_token(self) -> int:
        return len(self.full_blocks) * 2 * self.n_kv_heads * self.head_dim

    def kv_bytes_per_token(self, cache_type: str = "f16") -> float:
        return self.kv_values_per_token() * KV_BYTES_PER_VALUE[cache_type]

    def attention_macs_per_context_token(self) -> int:
        """Multiply-accumulates per token of context for one decoded token: scores, then the weighted sum of values."""
        return len(self.full_blocks) * 2 * self.n_heads * self.head_dim

    def state_values(self) -> int:
        """Recurrent state of the linear-attention blocks: one [key dim x value dim] matrix per value head."""
        return len(self.linear_blocks) * self.lin_v_heads * self.lin_head_dim * self.lin_head_dim

    def conv_state_values(self) -> int:
        conv = [t for t in self.select(roles=("block",)) if t.leaf == "ssm_conv1d.weight"]
        return sum((t.dims[0] - 1) * t.dims[1] for t in conv)

    # ---- draft head

    def draft_params(self) -> int:
        return self.params(roles=("draft",))

    def draft_bytes(self) -> int:
        return self.stored_bytes(roles=("draft",))
