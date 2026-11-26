"""Unit & Integration Tests for `DQNAgent`, TD Target Math, Trainers & Plotting."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from src.agent import DQNAgent
from src.config import ExperimentConfig
from src.plotting import (
    build_ablation_table,
    build_dqn_vs_ddqn_table,
    build_stability_table,
    plot_dqn_vs_ddqn,
    plot_env_preview_grid,
    plot_hyperparameter_ablations,
    plot_test_stability,
)
from src.trainer import (
    evaluate_agent,
    record_agent_video,
    run_dqn_vs_ddqn,
    run_hyperparameter_ablations,
    train_agent,
)


def _force_constant_q_outputs(net: torch.nn.Module, q_vec: list[float]) -> None:
    """Zero weights and set final bias to `q_vec` so network outputs `q_vec` for any state."""
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.layer3.bias.copy_(torch.tensor(q_vec, dtype=torch.float32))


def test_dqn_vs_ddqn_exact_bellman_targets_and_terminal_masking() -> None:
    """Verify Slide 31 DQN vs Slides 44-48 DDQN decoupled action selection & evaluation."""
    gamma = 0.9

    # 1. Single-network DQN: policy_net outputs [10.0, 2.0] -> max is 10.0
    dqn_agent = DQNAgent(n_observations=4, n_actions=2, algo="dqn", gamma=gamma)
    assert dqn_agent.target_net is None
    _force_constant_q_outputs(dqn_agent.policy_net, [10.0, 2.0])

    rewards = torch.tensor([1.0, 5.0], dtype=torch.float32)
    # Item 0 is non-terminal (or truncated!), Item 1 is terminated=True
    mask = torch.tensor([True, False], dtype=torch.bool)
    next_states = torch.zeros((1, 4), dtype=torch.float32)

    dqn_targets = dqn_agent.compute_td_targets(rewards, mask, next_states)
    assert not dqn_targets.requires_grad
    assert torch.allclose(dqn_targets, torch.tensor([1.0 + 0.9 * 10.0, 5.0]))

    # 2. Double DQN:
    #    policy_net outputs [10.0, 2.0] -> selects greedy action a* = 0
    #    target_net outputs [-5.0, 8.0] -> evaluates Q_target(s', a*=0) = -5.0 (NOT max=8.0!)
    ddqn_agent = DQNAgent(n_observations=4, n_actions=2, algo="ddqn", gamma=gamma)
    assert ddqn_agent.target_net is not None
    _force_constant_q_outputs(ddqn_agent.policy_net, [10.0, 2.0])
    _force_constant_q_outputs(ddqn_agent.target_net, [-5.0, 8.0])

    ddqn_targets = ddqn_agent.compute_td_targets(rewards, mask, next_states)
    assert not ddqn_targets.requires_grad
    assert torch.allclose(ddqn_targets, torch.tensor([1.0 + 0.9 * (-5.0), 5.0]))


def test_truncated_vs_terminated_push_transition() -> None:
    """Ensure truncated=True (terminated=False) keeps next_state for bootstrapping."""
    agent = DQNAgent(n_observations=2, n_actions=3, algo="ddqn", batch_size=2)
    # Simulated step 200 cutoff in MountainCar: terminated=False, truncated=True
    agent.push_transition(
        state=np.array([-0.5, 0.0]),
        action=2,
        next_state=np.array([-0.48, 0.01]),
        reward=-1.0,
        terminated=False,
    )
    # Simulated goal reached: terminated=True
    agent.push_transition(
        state=np.array([0.49, 0.02]),
        action=2,
        next_state=np.array([0.51, 0.02]),
        reward=-1.0,
        terminated=True,
    )

    assert agent.memory.memory[0].next_state is not None
    assert agent.memory.memory[1].next_state is None

    stats = agent.optimize_model()
    assert stats is not None
    assert np.isfinite(stats["loss"])


def test_epsilon_decay_and_eval_mode_do_not_conflict() -> None:
    agent = DQNAgent(
        n_observations=4,
        n_actions=2,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=100.0,
    )
    _force_constant_q_outputs(agent.policy_net, [-1.0, 3.0])

    # Eval mode must pick greedy action 1 and NOT increment steps_done
    act = agent.select_action(np.zeros(4, dtype=np.float32), eval_mode=True)
    assert act == 1
    assert agent.steps_done == 0

    # Training mode increments steps_done and follows Slide 29 formula
    for _ in range(50):
        agent.select_action(np.zeros(4, dtype=np.float32), eval_mode=False)
    assert agent.steps_done == 50
    expected_eps = 0.05 + (1.0 - 0.05) * math.exp(-50.0 / 100.0)
    assert math.isclose(agent.current_epsilon, expected_eps, rel_tol=1e-6)


def test_polyak_soft_update_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    agent = DQNAgent(
        n_observations=4,
        n_actions=2,
        algo="ddqn",
        tau=0.25,
        target_update_mode="soft",
    )
    _force_constant_q_outputs(agent.policy_net, [4.0, 8.0])
    _force_constant_q_outputs(agent.target_net, [0.0, 0.0])

    agent.update_target_network()
    assert torch.allclose(agent.target_net.layer3.bias, torch.tensor([1.0, 2.0]))

    ckpt_file = tmp_path / "ddqn_test.pt"
    agent.save(ckpt_file, metadata={"env_id": "CartPole-v1"})

    reloaded, meta = DQNAgent.from_checkpoint(ckpt_file)
    assert meta["env_id"] == "CartPole-v1"
    x = torch.randn(5, 4)
    assert torch.allclose(agent.policy_net(x), reloaded.policy_net(x))
    assert reloaded.target_net is not None
    assert torch.allclose(agent.target_net(x), reloaded.target_net(x))


def test_end_to_end_pipeline_and_plotting_smoke(tmp_path: Path) -> None:
    """Smoke-test training, 100-style evaluation, RecordVideo, ablations, and all plots."""
    ckpts = tmp_path / "checkpoints"
    res_dir = tmp_path / "results"
    charts_dir = tmp_path / "charts"
    videos_dir = tmp_path / "videos"

    # 1. Head-to-head DQN vs DDQN (3 tiny episodes)
    comp = run_dqn_vs_ddqn(
        env_id="CartPole-v1",
        hyperparam_overrides={"num_episodes": 3, "batch_size": 8, "memory_size": 200},
        wandb_mode="disabled",
        checkpoints_dir=str(ckpts),
        results_dir=str(res_dir),
        progress_bar=False,
    )
    fig_comp = plot_dqn_vs_ddqn(comp, save_dir=charts_dir)
    plt.close(fig_comp)
    assert (charts_dir / "CartPole-v1_dqn_vs_ddqn.png").exists()

    df_comp = build_dqn_vs_ddqn_table([comp])
    assert len(df_comp) == 2

    # 2. Greedy evaluation + stability plot
    eval_dqn = evaluate_agent(
        comp["dqn"]["best_checkpoint_path"],
        num_episodes=5,
        results_dir=res_dir,
        progress_bar=False,
    )
    eval_ddqn = evaluate_agent(
        comp["ddqn"]["best_checkpoint_path"],
        num_episodes=5,
        results_dir=res_dir,
        progress_bar=False,
    )
    fig_stab = plot_test_stability([eval_dqn, eval_ddqn], save_dir=charts_dir)
    plt.close(fig_stab)
    assert (charts_dir / "CartPole-v1_stability_dqn_ddqn.png").exists()

    df_stab = build_stability_table([eval_dqn, eval_ddqn])
    assert len(df_stab) == 2

    # 3. RecordVideo capture (verify DQN and DDQN videos coexist without overwriting)
    vid_dqn = record_agent_video(
        comp["dqn"]["best_checkpoint_path"],
        video_dir=videos_dir,
        num_episodes=1,
    )
    vid_ddqn = record_agent_video(
        comp["ddqn"]["best_checkpoint_path"],
        video_dir=videos_dir,
        num_episodes=1,
    )
    assert len(vid_dqn["video_paths"]) == 1
    assert len(vid_ddqn["video_paths"]) == 1
    assert Path(vid_dqn["video_paths"][0]).exists()
    assert Path(vid_ddqn["video_paths"][0]).exists()

    # 4. Tiny OFAT ablation smoke check (2 episodes per run)
    ablation = run_hyperparameter_ablations(
        env_id="CartPole-v1",
        algo="ddqn",
        wandb_mode="disabled",
        checkpoints_dir=str(ckpts),
        results_dir=str(res_dir),
        num_episodes_override=2,
        progress_bar=False,
    )
    assert set(ablation["best_hyperparams"].keys()) == {
        "gamma",
        "eps_decay",
        "lr",
        "memory_size",
        "batch_size",
    }
    fig_ab = plot_hyperparameter_ablations(ablation, save_dir=charts_dir)
    plt.close(fig_ab)
    assert (charts_dir / "CartPole-v1_ddqn_ablations.png").exists()

    df_ab = build_ablation_table(ablation)
    assert len(df_ab) == 15  # 5 hyperparameters x 3 values tabulated

    # 5. Environment preview grid
    fig_env = plot_env_preview_grid(save_path=charts_dir / "env_previews.png")
    plt.close(fig_env)
    assert (charts_dir / "env_previews.png").exists()
