# ABOUTME: Tests joint painter + thinker training on p16 Sudoku (wcss_mmdit.sh `_joint`): the painter trains from scratch
# ABOUTME: under the thinker's loss, with its own gradient clip; the thinker still gets gradient through it.
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from datasets.data_sample import collate_data_samples  # noqa: E402
from factory import build_model  # noqa: E402


DEV = torch.device("cuda")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
# mnist_thinker_p16_cond_act_joint as wcss_mmdit.sh builds it (eval settings dropped)
JOINT = [
    "experiment=mnist_thinker_mmdit_cnn",
    "painter.net.patch_size=16",
    "mode=thinker_act",
    "thinker.with_halt_head=true",
    "painter.steer_from_block=1",
    "painter.steer_to_block=null",
    "translator.num_blocks=7",
    "translator.painter_grid=9",
    "translator.hidden_dim=384",
    "translator.with_timestep_emb=true",
    "painter.freeze=false",
    "painter.checkpoint=null",
    "painter.label_drop_rate=0.1",
    "+train.painter_grad_clip=1.0",
    "train.compile=false",
    "run.wandb_project=null",
]


def test_joint_painter_trains_with_its_own_clip():
    with initialize_config_dir(config_dir=str(Path("configs").resolve()), version_base=None):
        # no LR warmup: the steering path has zero-initialized links, so the thinker's gradient only appears once
        # an optimizer step has moved them (step 2 here; under warmup it starts ~1e-9)
        cfg = compose(
            config_name="config",
            overrides=JOINT + ["painter.optim_cfg.warmup_steps=0", "thinker.optim_cfg.warmup_steps=0"],
        )
    cfg.eval_callbacks = None
    model = build_model(cfg, instantiate(cfg.diffusion)).to(DEV)
    painter_params = model.get_painter_params()
    assert not model.painter.frozen and len(painter_params) == len(list(model.painter.parameters()))
    opts = model.build_optimizers(1, 100)
    opt_ids = {id(p) for o in opts for g in o.optimizer.param_groups for p in g["params"]}
    assert all(id(p) in opt_ids for p in painter_params)

    clips = []  # (number of tensors, max_norm, pre-clip norm) per clip_grad_norm_ call

    def clip(params, max_norm):
        params = list(params)
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm)
        clips.append((len(params), max_norm, float(norm)))
        return norm

    acc = SimpleNamespace(device=DEV, backward=lambda l: l.backward(), clip_grad_norm_=clip)
    batch = collate_data_samples([instantiate(cfg.data.train_dataset)[i] for i in range(8)])
    before = {k: v.clone() for k, v in model.painter.state_dict().items()}
    model.train()
    torch.manual_seed(0)
    for step in range(3):
        clips.clear()
        grads = {}
        hooks = [
            p.register_hook(lambda g, n=n: grads.__setitem__(n, g.norm().item()))
            for n, p in model.thinker.named_parameters()
            if p.requires_grad
        ]
        model.train_step([batch], acc, opts, None, step)
        for h in hooks:
            h.remove()
    painter_clip = [c for c in clips if c[0] == len(painter_params)]
    assert len(painter_clip) == 1 and painter_clip[0][1] == 1.0 and painter_clip[0][2] > 0, clips
    assert any(c[1] == cfg.train.grad_clip for c in clips)  # the thinker's / encoder's clip, unchanged
    assert grads and all(v > 0 for v in grads.values())  # the thinker still gets gradient
    changed = [k for k, v in model.painter.state_dict().items() if not torch.equal(v, before[k])]
    assert len(changed) > 0.9 * len(before), f"{len(changed)} of {len(before)} painter tensors changed"
