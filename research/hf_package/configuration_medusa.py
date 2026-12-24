"""HuggingFace configuration for Medusa Sem-Fusion (dual-backbone single-safetensors package)."""
from transformers import PretrainedConfig


class MedusaSemFusionConfig(PretrainedConfig):
    model_type = "medusa_sem_fusion"

    def __init__(
        self,
        gemma_config=None,
        qwen_config=None,
        router_layer="l_out-14",
        router_bias=0.0,
        g_ent_mean=0.636,
        g_ent_std=0.666,
        q_ent_mean=1.354,
        q_ent_std=1.025,
        max_beta=0.55,
        max_fuse_steps=32,
        donor_max_bytes=4096,
        eps=0.005,
        verify_disagreement=True,
        verify_max_tokens=48,
        length_penalty=0.5,
        **kwargs,
    ):
        self.gemma_config = gemma_config or {}
        self.qwen_config = qwen_config or {}
        self.router_layer = router_layer
        self.router_bias = float(router_bias)
        self.g_ent_mean = float(g_ent_mean)
        self.g_ent_std = float(g_ent_std)
        self.q_ent_mean = float(q_ent_mean)
        self.q_ent_std = float(q_ent_std)
        self.max_beta = float(max_beta)
        self.max_fuse_steps = int(max_fuse_steps)
        self.donor_max_bytes = int(donor_max_bytes)
        self.eps = float(eps)
        self.verify_disagreement = bool(verify_disagreement)
        self.verify_max_tokens = int(verify_max_tokens)
        self.length_penalty = float(length_penalty)

        g_vocab = int(self.gemma_config.get("vocab_size", 256000))
        q_vocab = int(self.qwen_config.get("vocab_size", 248320))
        kwargs.setdefault("vocab_size", g_vocab + q_vocab)
        kwargs.setdefault("hidden_size", int(self.gemma_config.get("hidden_size", 2304)))
        kwargs.setdefault("tie_word_embeddings", True)
        super().__init__(**kwargs)

    @property
    def router_layer_index(self) -> int:
        if isinstance(self.router_layer, str) and self.router_layer.startswith("l_out-"):
            return int(self.router_layer.split("-", 1)[1])
        return int(self.router_layer)
