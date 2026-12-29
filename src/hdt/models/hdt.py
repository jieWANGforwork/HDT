from dataclasses import dataclass
from math import isfinite, sqrt
from typing import Dict, NamedTuple, Optional

import torch
import torch.nn as nn

from hdt.models.attention import (
    CausalBlock, MultiHeadAttention, MultiHeadAttentionCross, PositionwiseFeedForward, SelfAttention,
)
from hdt.models.decision_transformer import DecisionTransformer, IntraDT
from hdt.utils import extract_axis_1


@dataclass
class TransformerVariant:
    embed_dim: int = 100
    n_layer: int = 1
    n_head: int = 1
    activation_function: str = "relu"
    dropout: float = 0.1

    def as_kwargs(self) -> Dict[str, object]:
        return {
            "embed_dim": self.embed_dim,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "activation_function": self.activation_function,
            "dropout": self.dropout,
        }


class HDTOutput(NamedTuple):
    goal_logits: torch.Tensor
    seq_logits: torch.Tensor
    scores: Optional[torch.Tensor]
    action_logits: torch.Tensor
    targets: torch.Tensor
    last: torch.Tensor
    return_preds: torch.Tensor
    return_targets: torch.Tensor


class HDT(nn.Module):
    """Hierarchical Transformer for multi-objective sequential recommendation.

    Modes map to the original project entry points:
    - inter_only: DUTST.py / DUTST_div.py
    - single_objective: DUTDT.py / DUTDT_div_return.py
    - multi_objective: DUTDT_ND.py
    """

    def __init__(
        self,
        hidden_size: int,
        item_num: int,
        state_size: int,
        dropout: float,
        discount: float,
        device: torch.device,
        mode: str = "multi_objective",
        variant: Optional[TransformerVariant] = None,
        num_heads: int = 1,
        action_embedding_source: str = "actions",
        *,
        goal_weight: float = 1.0,
        input_gain: float = 1.0,
        init_std: float = 0.01,
        inter_scale: float = 1.0,
        novelty_scale: float = 1.0,
        unexpected_scale: float = 1.0,
    ):
        super().__init__()
        if mode not in {"inter_only", "single_objective", "multi_objective"}:
            raise ValueError(f"Unsupported HDT mode: {mode}")
        if action_embedding_source not in {"states", "actions"}:
            raise ValueError("action_embedding_source must be 'states' or 'actions'")

        self.mode = mode
        self.state_size = state_size
        self.hidden_size = hidden_size
        self.item_num = int(item_num)
        self.discount = discount
        self.device = device
        # The source switch only applies to ablations. Eq. 9 always uses a_t.
        self.action_embedding_source = "actions" if mode == "multi_objective" else action_embedding_source
        variant = variant or TransformerVariant(embed_dim=hidden_size, n_head=num_heads, dropout=dropout)
        if mode != "multi_objective":
            self._init_ablation(variant, num_heads, dropout)
            return

        if not all(isfinite(x) and x > 0 for x in (
            input_gain, init_std, inter_scale, novelty_scale, unexpected_scale, goal_weight
        )):
            raise ValueError("HDT input, return and ranking scales must be finite and positive")
        self.goal_weight = goal_weight
        self.input_gain = input_gain
        self.inter_scale = inter_scale
        self.novelty_scale = novelty_scale
        self.unexpected_scale = unexpected_scale
        d = hidden_size
        self.item = nn.Embedding(item_num + 1, d, padding_idx=item_num)
        self.position = nn.Embedding(state_size, d)
        self.encode_return = nn.Linear(1, d)
        self.inter = SelfAttention(d, num_heads, dropout, causal=False)
        self.inter_norm = nn.LayerNorm(d)
        self.fuse = nn.Linear(2 * d, d)
        self.drop = nn.Dropout(dropout)
        self.sas = CausalBlock(d, num_heads, dropout, gpt=False)
        self.novelty = nn.Linear(1, d)
        self.time = nn.Embedding(state_size, d)
        self.input_norm = nn.LayerNorm(d)
        self.gpt = IntraDT(d, variant.n_head, variant.n_layer, dropout)
        self.return_head = nn.Linear(d, 1)
        self.action_head = nn.Linear(d, item_num)
        self.goal_head = nn.Linear(d, item_num)
        self.seq_head = nn.Linear(d, item_num)
        for table in (self.item, self.position, self.time):
            nn.init.normal_(table.weight, std=init_std)
        with torch.no_grad():
            self.item.weight[item_num].zero_()
        self.register_buffer("steps", torch.arange(state_size), persistent=False)

    def encode(self, states, previous, inter_return):
        """Eqs. 3–6. Only completed sessions and the observed prefix enter the encoder."""
        if states.ndim != 2 or not 0 < states.size(1) <= self.state_size:
            raise ValueError("Expected a non-empty batch of right-padded session prefixes")
        inter_return = inter_return.reshape(-1, 1) * self.inter_scale
        pair = torch.stack((self.encode_return(inter_return), previous), dim=1)
        r_goal, goal = self.inter_norm(pair + self.drop(self.inter(pair))).unbind(1)
        items = self.item(states) * sqrt(self.hidden_size) * self.input_gain
        combined = self.fuse(torch.cat((items, goal[:, None].expand_as(items)), dim=-1))
        valid = states.ne(self.item_num)
        x = self.drop(combined + self.position(self.steps[:states.size(1)]))
        hidden = self.sas(x * valid.unsqueeze(-1), valid)
        last = hidden[torch.arange(len(states), device=states.device), valid.sum(1) - 1]
        return r_goal, goal, hidden, last

    def intra(self, encoded, actions, novel, valid):
        """Eqs. 9–13. The action token is the observed next item during training."""
        r_goal, _, hidden, _ = encoded
        tokens = torch.stack((
            r_goal[:, None].expand_as(hidden),
            self.novelty((novel * self.novelty_scale).unsqueeze(-1)),
            hidden,
            self.item(actions),
        ), dim=2)
        tokens = tokens + self.time(self.steps[:hidden.size(1)])[None, :, None]
        return_state, action_state = self.gpt(self.drop(self.input_norm(tokens)), valid)
        return self.return_head(return_state).squeeze(-1), action_state

    def _fuse_scores(self, sequential, goal, rows=None):
        """Section 2.5.1. Combine full-catalog probabilities after each softmax."""
        goal_probs = goal.float().softmax(-1)
        if rows is not None:
            goal_probs = goal_probs[rows]
        return sequential.float().softmax(-1) + self.goal_weight * goal_probs

    def scores(self, states, previous, inter_return):
        """Rank from the last real state and the inter-session goal, without IntraDT."""
        _, goal, _, last = self.encode(states, previous, inter_return)
        return self._fuse_scores(self.seq_head(last), self.goal_head(goal))

    def _multi_forward(self, states, actions, previous, inter_return, unexpected, novel):
        if unexpected is None or novel is None:
            raise ValueError("Training requires intra-session return targets and novelty returns")
        valid = states.ne(self.item_num)
        encoded = self.encode(states, previous, inter_return)
        _, goal, hidden, last = encoded
        pred, action_state = self.intra(encoded, actions, novel, valid)
        # Avoid projecting padding into the full item catalog. Ranking has no
        # dependence on the auxiliary head, even in the batched forward API.
        goal_logits = self.goal_head(goal)
        seq_logits = self.seq_head(hidden[valid])
        action_logits = self.action_head(action_state[valid])
        scores = None
        if not self.training:
            rows = valid.nonzero(as_tuple=True)[0]
            scores = self._fuse_scores(seq_logits, goal_logits, rows)
        return HDTOutput(
            goal_logits, seq_logits, scores, action_logits, actions[valid], last,
            pred[valid], unexpected[valid] * self.unexpected_scale,
        )

    def _init_ablation(self, variant, num_heads, dropout):
        """Keep the inter-only and single-objective variants separate from HDT."""
        hidden_size, item_num, state_size = self.hidden_size, self.item_num, self.state_size
        self.item_embeddings = nn.Embedding(item_num + 1, hidden_size)
        nn.init.normal_(self.item_embeddings.weight, 0, 0.01)
        self.positional_embeddings = nn.Embedding(state_size, hidden_size)
        nn.init.normal_(self.positional_embeddings.weight, 0, 0.01)

        self.in_ff = nn.Linear(hidden_size * 2, hidden_size)
        self.emb_dropout = nn.Dropout(dropout)
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.ln_2 = nn.LayerNorm(hidden_size)
        self.ln_3 = nn.LayerNorm(hidden_size)
        self.mh_attn = MultiHeadAttention(hidden_size, hidden_size, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(hidden_size, hidden_size, dropout)
        self.s_fc = nn.Linear(hidden_size, item_num)
        self.s_fc_user = nn.Linear(hidden_size, item_num)

        self.embed_user_reward = nn.Linear(1, hidden_size)
        self.predict_user_reward = nn.Linear(hidden_size, 1)
        self.embed_ln = nn.LayerNorm(hidden_size)
        self.user_dt = MultiHeadAttentionCross(hidden_size, hidden_size, num_heads, 0)
        self.return_embeddings = nn.Embedding(state_size, hidden_size)

        variant_kwargs = variant.as_kwargs()

        if self.mode == "single_objective":
            self.session_dt = DecisionTransformer(
                state_dim=1,
                act_dim=item_num,
                max_length=state_size,
                max_ep_len=state_size,
                hidden_size=hidden_size,
                n_inner=4 * int(variant_kwargs["embed_dim"]),
                predict_action=self.s_fc,
                **variant_kwargs,
            )
        else:
            self.session_dt = None

    def init_hidden(self, batch_size: int) -> torch.Tensor:
        return next(self.parameters()).new_zeros(batch_size, self.hidden_size)

    def mask_zeros(self, repr_tensor: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(repr_tensor)

    def _user_state(
        self,
        user_reward: torch.Tensor,
        action_state: torch.Tensor,
    ) -> torch.Tensor:
        user_reward = self.embed_user_reward(user_reward).unsqueeze(1)
        user_stacked_inputs = torch.cat((user_reward, action_state), dim=1)
        user_stacked_inputs = self.embed_ln(user_stacked_inputs)
        return self.user_dt(user_stacked_inputs, user_stacked_inputs)

    def _sequence_state(self, states: torch.Tensor, user_state: torch.Tensor, res_q: Optional[torch.Tensor] = None):
        mask = torch.ne(states, self.item_num).float().unsqueeze(-1).to(self.device)
        inputs_emb = self.item_embeddings(states) * self.item_embeddings.embedding_dim ** 0.5
        repeated_user_state = user_state.unsqueeze(1).repeat(1, self.state_size, 1)
        inputs_emb += self.positional_embeddings(torch.arange(self.state_size, device=self.device))
        seq = self.emb_dropout(inputs_emb)
        seq *= mask
        seq_normalized = self.ln_1(seq)
        mh_attn_out = self.mh_attn(
            repeated_user_state,
            seq - 0.1 * repeated_user_state,
            seq_normalized,
            res_q=res_q,
        )
        ff_out = self.feed_forward(self.ln_2(mh_attn_out))
        ff_out *= mask
        ff_out = self.ln_3(ff_out)
        action_preds0 = self.s_fc(ff_out)
        len_states = mask.sum(dim=1).squeeze(1).long()
        state_hidden = extract_axis_1(ff_out, len_states - 1).squeeze(1)
        attention_mask = mask.squeeze(-1)
        return ff_out, action_preds0, state_hidden, attention_mask

    def _align_to_states(self, values: Optional[torch.Tensor], states: torch.Tensor) -> Optional[torch.Tensor]:
        if values is None or values.dim() < 2:
            return values
        state_len = states.size(1)
        if values.size(1) == state_len + 1:
            return values[:, 1:]
        if values.size(1) > state_len:
            return values[:, :state_len]
        return values

    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        user_state: torch.Tensor,
        action_state: torch.Tensor,
        user_mask: torch.Tensor,
        user_reward: torch.Tensor,
        poss_reward: Optional[torch.Tensor] = None,
        user_reward_nov: Optional[torch.Tensor] = None,
        poss_reward_nov: Optional[torch.Tensor] = None,
    ):
        actions = self._align_to_states(actions, states)
        poss_reward = self._align_to_states(poss_reward, states)
        poss_reward_nov = self._align_to_states(poss_reward_nov, states)
        if self.mode == "multi_objective":
            previous = action_state.squeeze(1) if action_state.ndim == 3 else action_state
            previous = previous.detach().masked_fill(user_mask.reshape(-1, 1).bool(), 0)
            return self._multi_forward(states, actions, previous, user_reward, poss_reward, poss_reward_nov)

        user_state_tokens = self._user_state(user_reward, action_state)
        user_state_vec = user_state_tokens[:, -1]
        user_preds = self.s_fc(user_state_vec)

        ff_out, action_preds0, state_hidden, attention_mask = self._sequence_state(states, user_state_vec)
        action_target = torch.clone(actions)
        action_preds0 = action_preds0.reshape(-1, self.item_num)[attention_mask.reshape(-1) > 0]
        action_target_masked = action_target.reshape(-1)[attention_mask.reshape(-1) > 0]

        if self.mode == "inter_only":
            user_reward_preds = self.predict_user_reward(user_state_tokens[:, -1])
            return action_preds0, action_target_masked, user_state_tokens[:, -1], state_hidden, user_reward_preds, user_preds

        timesteps = torch.arange(self.state_size, device=self.device)
        if self.action_embedding_source == "actions":
            action_embeddings = self.item_embeddings(actions.long())
        else:
            action_embeddings = self.item_embeddings(states.long())

        if self.mode == "single_objective":
            if poss_reward is None:
                raise ValueError("single_objective mode requires poss_reward")
            poss_reward = poss_reward.unsqueeze(2)
            state_preds, action_preds, reward_preds = self.session_dt.forward(
                ff_out,
                action_embeddings,
                poss_reward,
                timesteps,
                attention_mask=attention_mask,
            )
            action_preds = action_preds.reshape(-1, self.item_num)[attention_mask.reshape(-1) > 0]
            poss_reward_preds = reward_preds.reshape(-1)[attention_mask.reshape(-1) > 0]
            poss_reward_target = poss_reward.reshape(-1)[attention_mask.reshape(-1) > 0]
            return (
                user_preds,
                action_preds0,
                action_preds,
                action_target_masked,
                state_hidden,
                poss_reward_preds,
                poss_reward_target,
            )
