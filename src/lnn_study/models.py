"""Official dense cells and explicitly labeled masked NCP-template extensions."""
from __future__ import annotations

import numpy as np
import torch
from ncps.torch import CfC, LTC
from ncps.torch.cfc_cell import CfCCell
from ncps.torch.ltc_cell import LTCCell
from ncps.wirings import AutoNCP
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy


def map_state(function, state):
    return tuple(map_state(function, s) for s in state) if isinstance(state, tuple) else function(state)


def reset_state(state, starts):
    return map_state(lambda s: s * (~starts).to(s.dtype).unsqueeze(-1), state)


class WeightMask(nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.register_buffer("mask", mask.clone())

    def forward(self, weight):
        return weight * self.mask


class MaskedCell(nn.Module):
    """Native PyTorch cells with persistent weight parametrizations."""
    def __init__(self, family, inputs, hidden, input_mask, recurrent_mask):
        super().__init__()
        self.family = family
        self.cell = {"rnn": nn.RNNCell, "gru": nn.GRUCell, "lstm": nn.LSTMCell}[family](inputs, hidden)
        gates = {"rnn": 1, "gru": 3, "lstm": 4}[family]
        self.register_buffer("mask_ih", torch.as_tensor(input_mask, dtype=torch.float32).repeat(gates, 1))
        self.register_buffer("mask_hh", torch.as_tensor(recurrent_mask, dtype=torch.float32).repeat(gates, 1))
        parametrize.register_parametrization(self.cell, "weight_ih", WeightMask(self.mask_ih))
        parametrize.register_parametrization(self.cell, "weight_hh", WeightMask(self.mask_hh))

    def forward(self, x, state):
        return self.cell(x, state)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Read legacy masked-cell checkpoints without changing their predictions.
        for name in ("weight_ih", "weight_hh"):
            old = prefix + "cell." + name
            if old in state_dict:
                state_dict[prefix + "cell.parametrizations." + name + ".original"] = state_dict.pop(old)
                state_dict[prefix + "cell.parametrizations." + name + ".0.mask"] = state_dict[prefix + "mask_" + name[-2:]].clone()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class MaskedLinear(nn.Linear):
    def __init__(self, mask):
        super().__init__(mask.shape[1], mask.shape[0])
        self.register_buffer("mask", torch.as_tensor(mask, dtype=torch.float32))

    def forward(self, x):
        return F.linear(x, self.weight*self.mask, self.bias)


class Actor(nn.Module):
    def __init__(self, spec, model_config, dt=.02):
        super().__init__()
        self.spec, self.dt = spec, dt
        self.action_transform = "tanh"  # Legacy checkpoints; SB3 policies set "clip".
        self.family, self.size = spec["family"], spec["size"]
        self.inputs = 4 if spec["task"] == "balance" else 5
        self.register_buffer("observation_scale", torch.tensor([2.4, 3., .21, 3.] if self.inputs == 4 else [2.4, 3., 1., 1., 3.]))
        self.wiring = None
        self.groups = [list(range(self.size))]
        if spec["wiring"] == "ncp":
            self.wiring = AutoNCP(self.size, model_config["motor_neurons"], sparsity_level=spec["sparsity"], seed=spec["topology_seed"])
            self.wiring.build(self.inputs)
            self.groups = [list(self.wiring.get_neurons_of_layer(i)) for i in range(self.wiring.num_layers)]
        if self.family in ("cfc", "ltc"):
            units = self.wiring if self.wiring is not None else self.size
            args = {"backbone_units": 0, "backbone_layers": 0} if self.family == "cfc" and self.wiring is None else {}
            if self.family == "ltc":
                args.update(ode_unfolds=model_config["ode_unfolds"], implicit_param_constraints=True)
            self.core = {"cfc": CfC, "ltc": LTC}[self.family](self.inputs, units, mixed_memory=False, **args)
            outputs = self.core.output_size
        elif self.wiring is None:
            self.core = nn.Linear(self.inputs, self.size) if self.family == "mlp" else {"gru": nn.GRUCell, "lstm": nn.LSTMCell, "rnn": nn.RNNCell}[self.family](self.inputs, self.size)
            outputs = self.size
        else:
            layers = []
            previous = None
            for group in self.groups:
                incoming = self.wiring.sensory_adjacency_matrix[:, group] if previous is None else self.wiring.adjacency_matrix[np.ix_(previous, group)]
                input_mask = np.abs(incoming.T)
                if self.family == "mlp":
                    layers.append(MaskedLinear(input_mask))
                else:
                    recurrent = np.abs(self.wiring.adjacency_matrix[np.ix_(group, group)].T)
                    np.fill_diagonal(recurrent, 1)  # explicit learned self edges, beyond intrinsic gate memory
                    layers.append(MaskedCell(self.family, input_mask.shape[1], len(group), input_mask, recurrent))
                previous = group
            self.core = nn.ModuleList(layers)
            outputs = len(self.groups[-1])
        self.head = nn.Linear(outputs, 1)
        nn.init.orthogonal_(self.head.weight, gain=.01)
        nn.init.zeros_(self.head.bias)
        self.log_std = nn.Parameter(torch.full((1,), -.5))

    def initial_state(self, batch):
        width = 0 if self.family == "mlp" else self.size
        h = torch.zeros(batch, width, device=self.observation_scale.device)
        return (h, h.clone()) if self.family == "lstm" else h

    def step(self, observations, state, starts=None):
        if starts is not None:
            state = reset_state(state, starts)
        x = (observations/self.observation_scale).clamp(-10, 10)
        if self.family in ("cfc", "ltc"):
            out, state = self.core.rnn_cell(x, state, self.dt)
            activations = state
        elif self.wiring is None:
            if self.family == "mlp":
                out = activations = torch.tanh(self.core(x))
            else:
                state = self.core(x, state)
                out = activations = state[0] if isinstance(state, tuple) else state
        else:
            hs, cs, activations = [], [], []
            offset = 0
            for layer, group in zip(self.core, self.groups):
                width = len(group)
                if self.family == "mlp":
                    x = torch.tanh(layer(x))
                elif self.family == "lstm":
                    x, cell = layer(x, (state[0][:, offset:offset+width], state[1][:, offset:offset+width]))
                    hs.append(x)
                    cs.append(cell)
                else:
                    x = layer(x, state[:, offset:offset+width])
                    hs.append(x)
                activations.append(x)
                offset += width
            out, activations = x, torch.cat(activations, -1)
            if hs:
                state = (torch.cat(hs, -1), torch.cat(cs, -1)) if cs else torch.cat(hs, -1)
        return self.head(out), state, activations

    def sequence(self, observations, state, starts):
        means, responses = [], []
        for x, reset in zip(observations, starts):
            mean, state, activation = self.step(x, state, reset)
            means.append(mean)
            responses.append(activation)
        return torch.stack(means), state, torch.stack(responses)

    def deterministic_action(self, means):
        return means.clamp(-1, 1) if self.action_transform == "clip" else means.tanh()


class Agent(nn.Module):
    def __init__(self, spec, config):
        super().__init__()
        self.actor = Actor(spec, config["model"], config["env"]["dt"])
        width = config["model"]["critic_width"]
        self.critic = nn.Sequential(nn.Linear(self.actor.inputs, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))

    def value(self, observations):
        return self.critic((observations/self.actor.observation_scale).clamp(-10, 10)).squeeze(-1)

    @classmethod
    def from_policy(cls, policy):
        agent = cls.__new__(cls)
        nn.Module.__init__(agent)
        agent.actor = policy.study_actor
        agent.critic = nn.Sequential(policy.mlp_extractor.network.value_net, policy.value_net)
        return agent


class StudyExtractor(nn.Module):
    """SB3 critic network and the study's actor, without a shared recurrent critic."""
    def __init__(self, spec, model_config, dt, recurrent):
        super().__init__()
        inputs = 4 if spec["task"] == "balance" else 5
        width = model_config["critic_width"]
        self.network = MlpExtractor(inputs, dict(pi=[], vf=[width, width]), nn.Tanh)
        self.register_buffer("scale", torch.tensor([2.4, 3., .21, 3.] if inputs == 4 else [2.4, 3., 1., 1., 3.]))
        self.actor = None if recurrent else Actor(spec, model_config, dt)
        self.latent_dim_pi, self.latent_dim_vf = 1, width

    def forward_actor(self, features):
        if self.actor is None:
            return features  # recurrent adapter already returns action means
        return self.actor.step(features, self.actor.initial_state(len(features)))[0]

    def forward_critic(self, features):
        return self.network.forward_critic((features/self.scale).clamp(-10, 10))

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)


class RecurrentAdapter(nn.Module):
    """Expose study cells through SB3-contrib's (h, c) sequence interface.

    Only LSTM uses c; all other recurrent families carry their state in h.
    Episode resets, sequence padding, minibatches and losses belong to SB3.
    """
    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        self.input_size, self.hidden_size, self.num_layers = actor.inputs, actor.size, 1

    def forward(self, observations, states):
        h, c = states
        state = (h[0], c[0]) if self.actor.family == "lstm" else h[0]
        starts = torch.zeros(observations.shape[:2], dtype=torch.bool, device=observations.device)
        means, state, _ = self.actor.sequence(observations, state, starts)
        h, c = state if isinstance(state, tuple) else (state, torch.zeros_like(state))
        return means, (h.unsqueeze(0), c.unsqueeze(0))


class StudyPolicyMixin:
    def _get_constructor_parameters(self):
        return {**super()._get_constructor_parameters(), "spec": self.study_spec,
                "model_config": self.study_model_config, "dt": self.study_dt}

    def _build_mlp_extractor(self):
        self.mlp_extractor = StudyExtractor(self.study_spec, self.study_model_config, self.study_dt,
                                           recurrent=self.study_spec["family"] != "mlp")

    def _finish_study_policy(self, lr_schedule):
        self.study_actor.action_transform = "clip"
        nn.init.constant_(self.study_actor.log_std, self.log_std_init)
        nn.init.orthogonal_(self.study_actor.head.weight, gain=.01)
        nn.init.zeros_(self.study_actor.head.bias)
        self.action_net = nn.Identity()  # The actor includes its action head.
        self.log_std = self.study_actor.log_std
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


class StudyPolicy(StudyPolicyMixin, ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, *, spec, model_config, dt, **kwargs):
        self.study_spec, self.study_model_config, self.study_dt = spec, model_config, dt
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)
        self._finish_study_policy(lr_schedule)

    @property
    def study_actor(self):
        return self.mlp_extractor.actor


class StudyRecurrentPolicy(StudyPolicyMixin, RecurrentActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, *, spec, model_config, dt, **kwargs):
        self.study_spec, self.study_model_config, self.study_dt = spec, model_config, dt
        super().__init__(observation_space, action_space, lr_schedule, lstm_hidden_size=spec["size"],
                         enable_critic_lstm=False, shared_lstm=False, **kwargs)
        self.lstm_actor = RecurrentAdapter(Actor(spec, model_config, dt))
        self.critic = nn.Identity()
        self._finish_study_policy(lr_schedule)

    @property
    def study_actor(self):
        return self.lstm_actor.actor


def architecture(actor, critic=None):
    """Audit each native/custom pathway, including unmasked CfC time gates."""
    masks = {}
    for prefix, module in actor.named_modules():
        if isinstance(module, MaskedCell):
            masks[prefix+".cell.parametrizations.weight_ih.original"] = module.mask_ih
            masks[prefix+".cell.parametrizations.weight_hh.original"] = module.mask_hh
        elif isinstance(module, MaskedLinear):
            masks[prefix+".weight"] = module.mask
        elif isinstance(module, CfCCell) and module.sparsity_mask is not None:
            masks[prefix+".ff1.weight"] = module.sparsity_mask
            masks[prefix+".ff2.weight"] = module.sparsity_mask
        elif isinstance(module, LTCCell):
            for name in ("w", "sigma", "mu", "erev"):
                masks[prefix+"."+name] = module._params["sparsity_mask"]
                masks[prefix+".sensory_"+name] = module._params["sensory_sparsity_mask"]
    audit = []
    for name, parameter in actor.named_parameters():
        effective = int(torch.count_nonzero(masks[name])) if name in masks else parameter.numel()
        audit.append({"name": name, "shape": list(parameter.shape), "stored": parameter.numel(),
                      "trainable": parameter.requires_grad, "effective": effective if parameter.requires_grad else 0,
                      "mask": masks[name].detach().cpu().tolist() if name in masks else None})
    core = [p for p in audit if p["name"].startswith("core.")]
    # Unique directed neuron pairs are distinct from per-gate parameter multiplicity.
    if actor.family == "cfc":
        if actor.wiring is None:
            edges = actor.size*(actor.inputs+actor.size)
        else:
            previous, edges = actor.inputs, 0
            for group in actor.groups:
                edges += len(group)*(previous+len(group))  # dense time gates
                previous = len(group)
    elif actor.family == "ltc":
        cell = actor.core.rnn_cell
        edges = int(torch.count_nonzero(cell._params["sparsity_mask"]) + torch.count_nonzero(cell._params["sensory_sparsity_mask"]))
    elif actor.wiring is None:
        edges = actor.inputs*actor.size + (0 if actor.family == "mlp" else actor.size**2)
    else:
        edges = 0
        for layer in actor.core:
            edges += int(torch.count_nonzero(layer.mask)) if isinstance(layer, MaskedLinear) else int(torch.count_nonzero(layer.mask_ih[:layer.cell.hidden_size]) + torch.count_nonzero(layer.mask_hh[:layer.cell.hidden_size]))
    order = [i for group in actor.groups for i in group]
    if actor.family == "ltc":
        order = list(range(actor.size))
    return {"implementation": "native_ncps" if actor.family in ("cfc", "ltc") else ("native_pytorch" if actor.wiring is None else ("ncp_feedforward_projection" if actor.family == "mlp" else "ncp_template_extension")),
            "neurons": actor.size, "state_scalars": 0 if actor.family == "mlp" else actor.size*(2 if actor.family == "lstm" else 1),
            "core_effective": sum(p["effective"] for p in core), "actor_effective": sum(p["effective"] for p in audit),
            "actor_stored": sum(p["stored"] for p in audit), "actor_trainable": sum(p["stored"] for p in audit if p["trainable"]),
            "actor_buffer_scalars": sum(b.numel() for b in actor.buffers()),
            "actor_state_bytes": sum(t.numel()*t.element_size() for t in actor.state_dict().values()),
            "critic_parameters": sum(p.numel() for p in critic.parameters()) if critic is not None else None,
            "core_unique_edges": edges, "head_edges": actor.head.weight.numel(), "activation_neuron_ids": order,
            "groups": actor.groups, "pathways": audit,
            "wiring": None if actor.wiring is None else {"sensory": actor.wiring.sensory_adjacency_matrix.tolist(), "recurrent": actor.wiring.adjacency_matrix.tolist()},
            "notes": "Unique edges exclude intrinsic carry memory. CfC time gates remain dense. GRU/LSTM extensions use topology without polarity constraints."}
