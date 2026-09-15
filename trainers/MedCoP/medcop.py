import os.path as osp
import json
import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler
from dassl.metrics import compute_accuracy
from trainers.prompt_templates import BIOMEDCOOP_TEMPLATES
from open_clip.src.open_clip import create_model_from_pretrained, get_tokenizer
import numpy as np

class CrossAttnBlock(nn.Module):
    """Pre-LN cross-attention + FFN residual block, batch_first."""

    def __init__(self, dim, n_heads=8, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.ln_q = nn.LayerNorm(dim)
        self.ln_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.ln_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, kv):
        q_n = self.ln_q(q)
        kv_n = self.ln_kv(kv)
        attn_out, _ = self.attn(q_n, kv_n, kv_n)
        q = q + self.dropout(attn_out)
        q = q + self.dropout(self.ffn(self.ln_ffn(q)))
        return q

# Visual Context Generator -> Visual Evidence
class VisualContextGenerator(nn.Module):
    def __init__(self, vis_dim, ctx_dim, n_visual_ctx=4, n_heads=8, cfg=None):
        super().__init__()
        self.cfg = cfg
        self.n_visual_ctx = n_visual_ctx
        self.query = nn.Parameter(torch.randn(n_visual_ctx, ctx_dim) * 0.02)
        self.proj = nn.Linear(vis_dim, ctx_dim)
        self.block = CrossAttnBlock(ctx_dim, n_heads=n_heads, dropout=cfg.TRAINER.MEDCOP.CROSS_ATTN_DROPOUT)

    def forward(self, image_feature):
        # image_feature: (B, vis_dim) -- pooled global feature only
        B = image_feature.shape[0]
        kv = self.proj(image_feature.to(self.proj.weight.dtype)).unsqueeze(1)  # (B, 1, ctx_dim)
        q = self.query.unsqueeze(0).expand(B, -1, -1)  # (B, n_visual_ctx, ctx_dim)
        v = self.block(q, kv)
        return v  # (B, n_visual_ctx, ctx_dim)

# Semantic Context Generator -> Semantic Context
class SemanticContextGenerator(nn.Module):
    def __init__(self, n_ctx, ctx_dim):
        super().__init__()
        self.class_name_embed = nn.Parameter(torch.randn(n_ctx, ctx_dim) * 0.02)  # learnable, (N_s, D)
        self.fusion = nn.Sequential(
            nn.Linear(ctx_dim * 2, ctx_dim * 2),
            nn.GELU(),
            nn.Linear(ctx_dim * 2, ctx_dim),
        )
        self.norm = nn.LayerNorm(ctx_dim)

    def forward(self, prior_ctx):
        # prior_ctx: (n_cls, ctx_dim) -- projected S_c^LLM
        n_cls = prior_ctx.shape[0]
        ctx = self.class_name_embed.unsqueeze(0).expand(n_cls, -1, -1)
        prior_expand = prior_ctx.unsqueeze(1).expand(-1, ctx.shape[1], -1)
        x = torch.cat([ctx, prior_expand], dim=-1)
        s_c = self.norm(ctx + self.fusion(x))
        return s_c  # Semantic Context S_c, (n_cls, N_s, ctx_dim)

# Interaction (Visual Evidence <-> Semantic Context) -> Joint Context
class ContextInteraction(nn.Module):
    def __init__(self, ctx_dim, n_heads=8, dropout=0.5):
        super().__init__()
        self.ln_v = nn.LayerNorm(ctx_dim)
        self.ln_s = nn.LayerNorm(ctx_dim)
        self.v2s_attn = nn.MultiheadAttention(ctx_dim, n_heads, batch_first=True)
        self.s2v_attn = nn.MultiheadAttention(ctx_dim, n_heads, batch_first=True)

        self.ln_ffn = nn.LayerNorm(ctx_dim)
        self.ffn = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim * 4),
            nn.GELU(),
            nn.Linear(ctx_dim * 4, ctx_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def _update(self, q, kv, attn, q_is_visual):
        q_n = self.ln_v(q) if q_is_visual else self.ln_s(q)
        kv_n = self.ln_s(kv) if q_is_visual else self.ln_v(kv)
        out, _ = attn(q_n, kv_n, kv_n)
        q = q + self.dropout(out)
        q = q + self.dropout(self.ffn(self.ln_ffn(q)))
        return q

    def forward(self, v, s):
        # v: (N, N_v, D) Visual Context V_i', s: (N, N_s, D) Semantic Context S_c
        new_v = self._update(v, s, self.s2v_attn, q_is_visual=True)
        new_s = self._update(s, v, self.v2s_attn, q_is_visual=False)
        joint = torch.cat([new_v, new_s], dim=1)  # Joint Context J_{i,c}
        return joint

# Shared Medical Concept Learning (Joint => Medical Concept)
class SharedMedicalConceptLearning(nn.Module):
    def __init__(self, ctx_dim):
        super().__init__()
        self.score = nn.Linear(ctx_dim, 1)
        self.mlp = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim),
            nn.GELU(),
            nn.Linear(ctx_dim, ctx_dim),
        )

    def forward(self, joint):
        attn_score = torch.softmax(self.score(joint), dim=1)
        pooled = (attn_score * joint).sum(dim=1)
        concept = self.mlp(pooled)
        return concept  # Raw Medical Concept R_{i,c}

# Shared Concept Bank (Medical Concept => Grounded concept)
class SharedConceptBank(nn.Module):
    def __init__(self, n_concepts, ctx_dim, momentum=0.995,
                 momentum_start=0.8, momentum_warmup_steps=200,
                 init_seed=12345, gate_warmup_steps=200,
                 init_logit_scale=20.0, max_logit_scale=100.0):
        super().__init__()
        self.momentum_final = momentum
        self.momentum_start = momentum_start
        self.momentum_warmup_steps = max(momentum_warmup_steps, 1)
        self.gate_warmup_steps = max(gate_warmup_steps, 1)
        self.max_logit_scale = max_logit_scale
        self.register_buffer("_step", torch.zeros(1, dtype=torch.long))

        gen = torch.Generator().manual_seed(init_seed)
        bank_init = torch.randn(n_concepts, ctx_dim, generator=gen) * 0.02
        bank_init = F.normalize(bank_init, dim=-1)
        self.register_buffer("bank", bank_init)

        self.ln = nn.LayerNorm(ctx_dim)

        self.gate = nn.Sequential(
            nn.Linear(ctx_dim * 2, ctx_dim),
            nn.GELU(),
            nn.Linear(ctx_dim, ctx_dim),
            nn.Sigmoid()
        )
        self.bank_proj = nn.Sequential(
            nn.Linear(ctx_dim, ctx_dim),
            nn.GELU(),
            nn.Linear(ctx_dim, ctx_dim)
        )

        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(init_logit_scale))))
        self.query_proj = nn.Linear(ctx_dim, ctx_dim)

    def _current_momentum(self):
        t = min(self._step.item() / self.momentum_warmup_steps, 1.0)
        return self.momentum_start + t * (self.momentum_final - self.momentum_start)

    def _gate_ramp(self):
        t = min(self._step.item() / self.gate_warmup_steps, 1.0)
        return 0.5 * (1.0 - math.cos(math.pi * t))

    @torch.no_grad()
    def update_bank(self, concept, attn):
        concept = F.normalize(concept, dim=-1)
        weight_sum = attn.sum(dim=0, keepdim=True).t()  # (K,1)
        weighted_concept = attn.t() @ concept  # (K,D)
        mean_concept = weighted_concept / (weight_sum + 1e-6)
        used = (weight_sum.squeeze(-1) > 1e-6)

        m = self._current_momentum()
        self.bank[used] = m * self.bank[used] + (1 - m) * mean_concept[used]
        self.bank[:] = F.normalize(self.bank, dim=-1)
        self._step += 1

    def forward(self, concept):
        concept = F.normalize(concept, dim=-1)
        bank = self.bank.clone()  # already unit-norm, both at init and after every update
        query = F.normalize(self.query_proj(concept), dim=-1)
        logit_scale = self.logit_scale.exp().clamp(max=self.max_logit_scale)
        score = logit_scale * query @ bank.t()
        attn = score.softmax(dim=-1)
        retrieve = attn @ bank
        retrieve = self.bank_proj(retrieve)
        retrieve = F.normalize(retrieve, dim=-1)

        learned_gate = self.gate(torch.cat([concept, retrieve], dim=-1))  # (N, dim), in [0,1]
        ramp = self._gate_ramp()  # scalar in [0,1], identical across seeds at a given step
        gate = ramp * learned_gate

        grounded = concept + gate * (retrieve - concept)
        grounded = self.ln(grounded)
        grounded = F.normalize(grounded, dim=-1)
        return grounded, retrieve, attn, gate  # Grounded Medical Concept C_{i,c}, + gate for diagnostics

# Dynamic Prompt: Grounded => Dynamic
class DynamicPromptGenerator(nn.Module):
    def __init__(self, ctx_dim, n_ctx, n_heads=8, cfg=None):
        super().__init__()
        self.query = nn.Parameter(torch.randn(n_ctx, ctx_dim) * 0.02)
        self.decoder = nn.TransformerDecoderLayer(d_model=ctx_dim, nhead=n_heads, batch_first=True, dropout=cfg.TRAINER.MEDCOP.DECODER_DROPOUT)
    def forward(self, concept):
        # concept: (N, dim) -- Grounded Medical Concept C_{i,c}
        B = concept.shape[0]
        q = self.query.unsqueeze(0).expand(B, -1, -1)
        memory = concept.unsqueeze(1)
        prompt = q + self.decoder(q, memory)
        return prompt


class TextEncoder(nn.Module):
    def __init__(self, biomedclip_model):
        super().__init__()
        self.model = biomedclip_model
        self.dtype = biomedclip_model.text.transformer.dtype

    def forward(self, prompts, tokenized_prompts):
        return self.model.encode_text(prompts, True, tokenized_prompts)

# Construct dynamic prompt for Text Encoder
class PromptAssembler(nn.Module):
    def __init__(self, cfg, classnames, biomedclip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.TRAINER.MEDCOP.N_CTX
        dtype = biomedclip_model.text.transformer.dtype
        ctx_dim = 768
        self.tokenizer = get_tokenizer('hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')

        raw_classnames = list(classnames)
        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(self.tokenizer(name)) for name in classnames]
        prompt_prefix = " ".join(["X"] * n_ctx)
        prompts = [prompt_prefix + " " + name + "." for name in classnames]
        tokenized_prompts = torch.cat([self.tokenizer(p) for p in prompts])

        with torch.no_grad():
            embedding = biomedclip_model.text.transformer.embeddings.word_embeddings(tokenized_prompts).type(dtype)

        self.register_buffer("token_prefix", embedding[:, :1, :])
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])
        self.register_buffer("tokenized_prompts_buf", tokenized_prompts)

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.ctx_dim = ctx_dim
        self.tokenized_prompts = tokenized_prompts
        self.name_lens = name_lens
        self.class_token_position = cfg.TRAINER.MEDCOP.CLASS_TOKEN_POSITION

        semantic_prior_feat = self._build_llm_prior(cfg, raw_classnames, classnames, biomedclip_model)
        self.register_buffer("semantic_prior_feat", semantic_prior_feat)  # S_c^LLM, frozen

    def _build_llm_prior(self, cfg, raw_classnames, classnames, biomedclip_model):
        templates = dict(BIOMEDCOOP_TEMPLATES)

        def n_avail(name):
            return len(templates[name]) if name in templates else 0

        per_class_avail = [max(n_avail(r), n_avail(c)) for r, c in zip(raw_classnames, classnames)]
        n_prompts = cfg.TRAINER.MEDCOP.N_PROMPTS
        all_feats = []
        with torch.no_grad():
            for i in range(n_prompts):
                texts = []
                for raw_name, clean_name in zip(raw_classnames, classnames):
                    key = raw_name if raw_name in templates else clean_name
                    texts.append(templates[key][i])
                x_tok = torch.cat([self.tokenizer(t) for t in texts])
                x_tok = x_tok.to(next(biomedclip_model.parameters()).device)
                feat = biomedclip_model.encode_text(x_tok)
                all_feats.append(F.normalize(feat, dim=-1))

        stacked = torch.stack(all_feats, dim=1)
        semantic_prior_feat = F.normalize(stacked.mean(dim=1), dim=-1)
        return semantic_prior_feat

    def construct_prompts_batched(self, prompt_ctx, B):
        n_cls = self.n_cls
        tok_rep = self.tokenized_prompts_buf.unsqueeze(0).expand(B, -1, -1).reshape(B * n_cls, -1)

        if self.class_token_position == "end":
            prefix_rep = self.token_prefix.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * n_cls, 1, -1)
            suffix_rep = self.token_suffix.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * n_cls, self.token_suffix.shape[1], -1)
            prompts = torch.cat([prefix_rep, prompt_ctx, suffix_rep], dim=1)
            return prompts, tok_rep

        half_n_ctx = self.n_ctx // 2
        prompt_ctx_r = prompt_ctx.view(B, n_cls, self.n_ctx, -1)
        out_per_class = []
        for i in range(n_cls):
            name_len = self.name_lens[i]
            prefix_i = self.token_prefix[i : i + 1].expand(B, -1, -1)
            class_i = self.token_suffix[i : i + 1, :name_len, :].expand(B, -1, -1)
            suffix_i = self.token_suffix[i : i + 1, name_len:, :].expand(B, -1, -1)
            ctx_i = prompt_ctx_r[:, i]
            if self.class_token_position == "middle":
                ctx_i_half1 = ctx_i[:, :half_n_ctx, :]
                ctx_i_half2 = ctx_i[:, half_n_ctx:, :]
                p = torch.cat([prefix_i, ctx_i_half1, class_i, ctx_i_half2, suffix_i], dim=1)
            else:
                p = torch.cat([prefix_i, class_i, ctx_i, suffix_i], dim=1)
            out_per_class.append(p.unsqueeze(1))
        prompts = torch.cat(out_per_class, dim=1).reshape(B * n_cls, out_per_class[0].shape[-2], -1)
        return prompts, tok_rep


def _infer_vision_output_dim(biomedclip_model, cfg, dtype):
    for attr in ("output_dim", "embed_dim", "width"):
        val = getattr(biomedclip_model.visual, attr, None)
        if isinstance(val, int):
            return val

    h, w = 224, 224
    input_size = getattr(getattr(cfg, "INPUT", None), "SIZE", None)
    if input_size is not None:
        if isinstance(input_size, (list, tuple)):
            h = w = input_size[0] if len(input_size) == 1 else input_size[0]
            w = input_size[-1]
        elif isinstance(input_size, int):
            h = w = input_size

    device_ = next(biomedclip_model.visual.parameters()).device
    with torch.no_grad():
        dummy = torch.zeros(1, 3, h, w, device=device_, dtype=dtype)
        out = biomedclip_model.visual(dummy)
    return out.shape[-1]

# Custom CLIP model
class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, biomedclip_model):
        super().__init__()
        self.cfg = cfg
        M = cfg.TRAINER.MEDCOP
        ctx_dim = 768
        n_cls = len(classnames)

        self.image_encoder = biomedclip_model.visual
        self.text_encoder = TextEncoder(biomedclip_model)
        self.logit_scale = biomedclip_model.logit_scale
        self.dtype = biomedclip_model.text.transformer.dtype
        self.n_cls = n_cls
        self.n_heads = M.N_HEADS
        self.n_visual_ctx = M.N_VISUAL_CTX

        # Optional ablation-only regularizers, OFF by default (lambda=0.0).
        self.concept_sparsity_lambda = getattr(M, "CONCEPT_SPARSITY_LAMBDA", 0.0)
        self.semantic_anchor_lambda = getattr(M, "SEMANTIC_ANCHOR_LAMBDA", 0.0)

        self.prompt_assembler = PromptAssembler(cfg, classnames, biomedclip_model)
        self.tokenized_prompts = self.prompt_assembler.tokenized_prompts
        self.semantic_prior_feat = self.prompt_assembler.semantic_prior_feat  # S_c^LLM, frozen
        prior_dim = self.semantic_prior_feat.shape[-1]
        self.prior_proj = nn.Sequential(
            nn.Linear(prior_dim, ctx_dim),
            nn.GELU(),
            nn.Linear(ctx_dim, ctx_dim),
        )

        self.semantic_ctx_gen = SemanticContextGenerator(n_ctx=M.N_CTX, ctx_dim=ctx_dim)

        vis_dim = _infer_vision_output_dim(biomedclip_model, cfg, self.dtype)
        self.visual_ctx_gen = VisualContextGenerator(
            vis_dim=vis_dim, ctx_dim=ctx_dim, n_visual_ctx=self.n_visual_ctx, n_heads=self.n_heads, cfg=self.cfg
        )

        self.context_interaction = ContextInteraction(ctx_dim=ctx_dim, n_heads=M.N_HEADS, dropout=cfg.TRAINER.MEDCOP.CTX_INTERACTION_DROPOUT)
        self.concept_learning = SharedMedicalConceptLearning(ctx_dim=ctx_dim)
        self.concept_bank = SharedConceptBank(
            n_concepts=M.N_CONCEPTS,
            ctx_dim=ctx_dim,
            momentum=getattr(M, "BANK_MOMENTUM", 0.995),
            momentum_start=getattr(M, "BANK_MOMENTUM_START", 0.8),
            momentum_warmup_steps=getattr(M, "BANK_MOMENTUM_WARMUP_STEPS", 200),
            init_seed=getattr(M, "BANK_INIT_SEED", 12345),
            gate_warmup_steps=getattr(M, "BANK_GATE_WARMUP_STEPS", 200),
            init_logit_scale=getattr(M, "BANK_INIT_LOGIT_SCALE", 20.0),
            max_logit_scale=getattr(M, "BANK_MAX_LOGIT_SCALE", 100.0),
        )
        self.prompt_generator = DynamicPromptGenerator(ctx_dim=ctx_dim, n_ctx=M.N_CTX, n_heads=M.N_HEADS, cfg=self.cfg)

        # (8) CoOp Base Prompt P_base
        base_prompt = torch.empty(M.N_CTX, ctx_dim)
        nn.init.normal_(base_prompt, std=0.02)
        self.base_prompt = nn.Parameter(base_prompt)

        self.residual_scale = nn.Parameter(torch.tensor(0.0))

        self.semantic_ctx_gen.to(self.dtype)
        self.visual_ctx_gen.to(self.dtype)
        self.context_interaction.to(self.dtype)
        self.concept_learning.to(self.dtype)
        self.concept_bank.to(self.dtype)
        self.prompt_generator.to(self.dtype)
        self.prior_proj.to(self.dtype)
        self.base_prompt.data = self.base_prompt.data.to(self.dtype)
        self.residual_scale.data = self.residual_scale.data.to(self.dtype)

    def forward(self, image, label=None):
        logit_scale = self.logit_scale.exp()

        image_feature = self.image_encoder(image.type(self.dtype))
        image_feature_n = image_feature / image_feature.norm(dim=-1, keepdim=True)

        B = image.shape[0]
        n_cls = self.n_cls

        prior_ctx = self.prior_proj(self.semantic_prior_feat.to(image_feature.device, image_feature.dtype))
        s = self.semantic_ctx_gen(prior_ctx)  # Semantic Context S_c

        v = self.visual_ctx_gen(image_feature)  # Visual Context V_i'

        v_exp = v.unsqueeze(1).expand(-1, n_cls, -1, -1).reshape(B * n_cls, v.shape[1], -1)
        s_exp = s.unsqueeze(0).expand(B, -1, -1, -1).reshape(B * n_cls, s.shape[1], -1)

        joint = self.context_interaction(v_exp, s_exp)  # Joint Context J_{i,c}

        raw_concept = self.concept_learning(joint)  # Raw Medical Concept R_{i,c}

        concept, retrieve, bank_attn, bank_gate = self.concept_bank(raw_concept)  # Grounded Medical Concept C_{i,c}

        dynamic_prompt = self.prompt_generator(concept)  # ΔP_{i,c} (raw, pre-scale)

        base_prompt_exp = self.base_prompt.unsqueeze(0).expand(B * n_cls, -1, -1)
        prompt = (base_prompt_exp + self.residual_scale * dynamic_prompt).type(self.dtype)  # P_i,c

        prompts_full, tok_rep = self.prompt_assembler.construct_prompts_batched(prompt, B)
        text_features = self.text_encoder(prompts_full, tok_rep)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        text_features_r = text_features.view(B, n_cls, -1).type(image_feature_n.dtype)  # T_{i,c}
        logits = logit_scale * torch.einsum('bd,bcd->bc', image_feature_n, text_features_r)

        if self.training:
            loss = F.cross_entropy(logits, label)

            if self.concept_sparsity_lambda > 0:
                eps = 1e-8
                entropy = -(bank_attn * torch.log(bank_attn + eps)).sum(dim=-1)
                entropy = entropy / np.log(bank_attn.size(-1))
                loss = loss + self.concept_sparsity_lambda * entropy.mean()

            raw_concepts_for_update = raw_concept.detach()
            return logits, loss, raw_concepts_for_update, bank_attn.detach(), bank_gate.detach()
        else:
            return logits


@TRAINER_REGISTRY.register()
class MedCoP(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.MEDCOP.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        print(f"Loading BiomedCLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        biomedclip_model, preprocess = create_model_from_pretrained(
            'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
            cache_dir='clip/checkpoints/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224',
        )
        if cfg.TRAINER.MEDCOP.PREC in ("fp32", "amp"):
            biomedclip_model.float()

        print("Building MedCoP CustomCLIP")
        self.model = CustomCLIP(cfg, classnames, biomedclip_model.eval())

        print("Turning off gradients in the frozen image/text backbones")
        names_to_keep_trainable_substrings = [
            "semantic_ctx_gen",       # (2) Semantic Context Generator
            "visual_ctx_gen",         # (3) Visual Context Generator
            "context_interaction",    # (4) Cross-Modal Grounding
            "concept_learning",       # (5) Shared Medical Concept Learning
            "concept_bank",           # (6) Shared Medical Concept Bank
            "prompt_generator",       # (7) Dynamic Prompt Generator
            "prior_proj",             # projects S_c^LLM -> ctx_dim
            "base_prompt",            # (8) CoOp Base Prompt P_base
            "residual_scale",         # ReZero scale on ΔP_i,c
        ]
        for name, param in self.model.named_parameters():
            trainable = any(s in name for s in names_to_keep_trainable_substrings)
            param.requires_grad_(trainable)

        enabled = {n for n, p in self.model.named_parameters() if p.requires_grad}
        print(f"Parameters to be updated: {len(enabled)} tensors")

        assert any(n.startswith("visual_ctx_gen") for n in enabled), \
            "visual_ctx_gen has no trainable parameters registered with the optimizer!"

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("medcop_model", self.model, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.MEDCOP.PREC == "amp" else None

        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)
        model = self.model
        optim = self.optim
        scaler = self.scaler

        max_grad_norm = getattr(self.cfg.TRAINER.MEDCOP, "MAX_GRAD_NORM", 5.0)

        prec = self.cfg.TRAINER.MEDCOP.PREC
        if prec == "amp":
            with autocast():
                logits, loss, raw_concepts, bank_attn, bank_gate = model(image, label)
            optim.zero_grad()
            scaler.scale(loss).backward()
            if max_grad_norm is not None and max_grad_norm > 0:
                scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optim)
            scaler.update()
        else:
            logits, loss, raw_concepts, bank_attn, bank_gate = model(image, label)
            optim.zero_grad()
            loss.backward()
            if max_grad_norm is not None and max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optim.step()

        concept_bank = model.module.concept_bank if isinstance(model, nn.DataParallel) else model.concept_bank

        concept_bank.update_bank(raw_concepts.detach(), bank_attn.detach())

        # model_ref = model.module if isinstance(model, nn.DataParallel) else model
        # n_cls = model_ref.n_cls
        # B = label.shape[0]


        # Chỉ update bank bằng đúng cặp (ảnh, lớp=nhãn thật) — trước đây dùng
        # cả B*n_cls cặp, tức nhiễm concept từ các lớp sai vào prototype.

        # idx = torch.arange(B, device=label.device) * n_cls + label
        # concept_bank.update_bank(raw_concepts.detach()[idx], bank_attn.detach()[idx])

        with torch.no_grad():
            eps = 1e-8
            attn_entropy = -(bank_attn * (bank_attn + eps).log()).sum(dim=-1).mean()
            attn_entropy_ratio = (attn_entropy / np.log(bank_attn.size(-1))).item()
            bank_gate_mean = bank_gate.mean().item()

        loss_summary = {
            "loss": loss.item(),
            "acc": compute_accuracy(logits, label)[0].item(),
            "bg_mean": bank_gate_mean,
            "entropy_ratio": attn_entropy_ratio,
        }

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def parse_batch_train(self, batch):
        input = batch["img"].to(self.device)
        label = batch["label"].to(self.device)
        return input, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()
        model_file = "model-best.pth.tar"
        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)
            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]

            for buf_name in [
                "prompt_assembler.token_prefix",
                "prompt_assembler.token_suffix",
                "prompt_assembler.semantic_prior_feat",
                "prompt_assembler.tokenized_prompts_buf",
                "semantic_prior_feat",
            ]:
                if buf_name in state_dict:
                    del state_dict[buf_name]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            self._models[name].load_state_dict(state_dict, strict=False)