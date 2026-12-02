import torch
import torch.nn.functional as F

from oat.model.autoregressive.transformer_cache import AutoregressiveModel
from oat.policy.base_policy import BasePolicy
from oat.policy.oatpolicy import OATPolicy
from oat.tokenizer.oat.tokenizer import pad_token_seq


class PrefixAutoregressiveModel(AutoregressiveModel):
    """Expose the OAT decoder's KV cache to the differentiable training loop."""

    def encode_condition(self, condition):
        position = self.cond_pos_emb[:, :condition.shape[1]]
        memory = self.encoder(self.drop(self.cond_emb(condition) + position))
        batch_size, count = memory.shape[:2]
        cache = []
        for block in self.blocks:
            keys, values = block.cross_attn.kv_proj(memory).split(self.n_emb, dim=-1)
            shape = (batch_size, count, self.n_head, self.n_emb // self.n_head)
            cache.append((keys.reshape(shape).transpose(1, 2), values.reshape(shape).transpose(1, 2)))
        return memory, cache

    def decode_step(self, token, position, memory, memory_cache, past):
        x = self.drop(self.tok_emb(token) + self.tok_pos_emb[:, position:position + 1])
        present = []
        for block, past_kv, memory_kv in zip(self.blocks, past, memory_cache):
            x, kv = block(x, memory, layer_past=past_kv, memory_kv_cache=memory_kv)
            present.append(kv)
        return self.head(self.ln_f(x))[:, -1], present


class RFSQPairOATPolicy(OATPolicy):
    """Generate base and residual IDs consecutively at each latent position."""

    self_probability = 0.25

    def __init__(
        self,
        shape_meta,
        obs_encoder,
        action_tokenizer,
        n_action_steps,
        n_obs_steps,
        embed_dim=512,
        n_layers=8,
        n_heads=8,
        dropout=0.1,
        temperature=1.0,
        topk=10,
    ):
        # Keep the OAT policy interface and build its decoder with two IDs per position.
        BasePolicy.__init__(self)
        self.obs_encoder = obs_encoder
        self.action_tokenizer = action_tokenizer.requires_grad_(False).eval()
        self.modalities = obs_encoder.modalities()
        self.obs_key_shapes = {key: list(spec["shape"]) for key, spec in shape_meta["obs"].items()}
        self.obs_ports = [
            key for key, spec in shape_meta["obs"].items() if spec["type"] in self.modalities
        ]
        self.obs_feature_dim = obs_encoder.output_feature_dim()
        self.action_dim = shape_meta["action"]["shape"][0]
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.temperature = temperature
        self.topk = topk
        self.pair_horizon = action_tokenizer.latent_horizon
        self.max_seq_len = action_tokenizer.token_seq_len
        self.bos_id = action_tokenizer.quantizer.codebook_size
        self.model = PrefixAutoregressiveModel(
            vocab_size=self.bos_id + 1,
            max_seq_len=self.max_seq_len + 1,
            max_cond_len=n_obs_steps,
            cond_dim=self.obs_feature_dim,
            n_layer=n_layers,
            n_head=n_heads,
            n_emb=embed_dim,
            p_drop_emb=dropout,
            p_drop_attn=dropout,
        )

    def _bos(self, batch_size):
        return torch.full((batch_size, 1), self.bos_id, dtype=torch.long, device=self.device)

    def _paired_targets(self, actions):
        with torch.inference_mode():
            stage_major = self.action_tokenizer.tokenize(actions)
            base, residual = stage_major.split(self.pair_horizon, dim=1)
        return torch.stack((base, residual), dim=-1).flatten(start_dim=1)

    def forward(self, batch):
        targets = self._paired_targets(batch["action"])
        features = self.obs_encoder(batch["obs"])
        bos = self._bos(targets.shape[0])
        if self.training:
            return self._self_conditioned_loss(bos, targets, features)

        inputs = torch.cat((bos, targets[:, :-1]), dim=1)
        logits = self.model(inputs, cond=features)
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten())

    def _self_conditioned_loss(self, step_token, targets, features):
        """Use one self/ground-truth decision per pair, with clean CE targets."""
        batch_size, token_count = targets.shape
        memory, memory_cache = self.model.encode_condition(features)
        past = [None] * len(self.model.blocks)
        losses = []
        for position in range(token_count):
            logits, past = self.model.decode_step(step_token, position, memory, memory_cache, past)
            losses.append(F.cross_entropy(logits, targets[:, position], reduction="none"))

            if position % 2 == 0:
                use_prediction = torch.rand(batch_size, device=targets.device) < self.self_probability
            if position < token_count - 1:
                prediction = logits[:, :self.bos_id].detach().argmax(dim=-1)
                step_token = torch.where(use_prediction, prediction, targets[:, position]).unsqueeze(1)
        return torch.stack(losses, dim=1).mean()

    @torch.inference_mode()
    def predict_action(self, obs_dict, use_k_tokens=None, temperature=None, topk=None):
        keep_k = self.pair_horizon if use_k_tokens is None else min(int(use_k_tokens), self.pair_horizon)
        if keep_k < 1:
            raise ValueError("use_k_tokens must specify at least one complete RFSQ pair")

        features = self.obs_encoder(obs_dict)
        tokens = self.model.generate(
            self._bos(features.shape[0]),
            cond=features,
            max_new_tokens=2 * keep_k,
            temperature=self.temperature if temperature is None else temperature,
            top_k=self.topk if topk is None else topk,
        )[:, 1:]
        quantizer = self.action_tokenizer.quantizer
        base = quantizer.stage1.indices_to_embedding(tokens[:, 0::2])
        residual = quantizer.residual_from_ids(tokens[:, 1::2])
        latents = base + residual
        latents = F.pad(latents, (0, 0, 0, self.pair_horizon - keep_k))
        actions = self.action_tokenizer.decode(latents, eval_keep_k=[keep_k] * features.shape[0])
        return {"action": actions[:, :self.n_action_steps], "action_pred": actions}
