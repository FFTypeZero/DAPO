"""
This implementation is based on Stable Baselines 3
Repository: https://github.com/DLR-RM/stable-baselines3
Authors: Raffin, A., Hill, A., Gleave, A., et al.
License: MIT
"""


import os
import argparse
import gymnasium as gym
from customized_losses.customized_loss import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor


def main_test(env_name, 
              learning_rate, 
              l2_learning_rate, 
              l2_pi_k_action, 
              l2_pi_k_target, 
              ampo_variant, 
              nn_depth, 
              inner_gradient_steps, 
              seed, 
              device, 
              with_entropy, 
              log_path):
    eval_env = Monitor(gym.make(env_name))
    time_steps = 1000000

    sac_kwargs = dict(
        env=env_name,
        policy='MlpPolicy',
        batch_size=256,
        verbose=False,
        policy_kwargs=dict(net_arch=[256] * nn_depth),
        seed=seed,
        learning_starts=10000,
        device=device,
        new_actor_loss=False,
        l2_actor_loss=True,
        learning_rate=learning_rate,
        with_entropy=with_entropy,
        l2_learning_rate=l2_learning_rate,
        l2_pi_k_action=l2_pi_k_action,
        l2_pi_k_target=l2_pi_k_target,
        ampo_variant=ampo_variant,
        inner_gradient_steps=inner_gradient_steps,
    )

    eval_call_kwargs = dict(
        eval_env=eval_env,
        eval_freq=10000,
        deterministic=False,
        log_path=log_path,
        n_eval_episodes=10,
    )

    print(f"running {log_path}")

    callback = EvalCallback(**eval_call_kwargs)
    model = SAC(**sac_kwargs)
    model.learn(time_steps, callback=callback)

    return callback.best_mean_reward


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run MuJoCo benchmark.')
    parser.add_argument('--env_name', type=str, default='HalfCheetah-v4')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--with_entropy', type=int, default=0)
    parser.add_argument('--learning_rate', type=float, default=3e-4)
    parser.add_argument('--l2_learning_rate', type=float, default=1.0)
    parser.add_argument('--l2_pi_k_action', type=int, default=0)
    parser.add_argument('--l2_pi_k_target', type=int, default=0)
    parser.add_argument('--nn_depth', type=int, default=2)
    parser.add_argument('--inner_gradient_steps', type=int, default=1)
    parser.add_argument('--ampo_variant', type=int, default=0)
    parser.add_argument('--hyper_search', type=int, default=1)

    args = parser.parse_args()
    env_name = args.env_name
    seed = args.seed
    device = args.device
    with_entropy = bool(args.with_entropy)
    learning_rate = args.learning_rate
    l2_learning_rate = args.l2_learning_rate
    l2_pi_k_action = bool(args.l2_pi_k_action)
    l2_pi_k_target = bool(args.l2_pi_k_target)
    nn_depth = args.nn_depth
    inner_gradient_steps = args.inner_gradient_steps
    ampo_variant = args.ampo_variant
    hyper_search = bool(args.hyper_search)

    settings_string = f'env_name: {env_name}, seed: {seed}, device: {device}, with_entropy: {with_entropy}, \n' +\
          f'learning_rate: {learning_rate}, l2_learning_rate: {l2_learning_rate}, nn_depth: {nn_depth}, l2_pi_k_action: {l2_pi_k_action},\n' +\
          f'l2_pi_k_target: {l2_pi_k_target}, ampo_variant: {ampo_variant}, inner_gradient_steps: {inner_gradient_steps}.\n'

    print(settings_string)

    if not hyper_search:
        exp_name = 'DAPO-L2'
        if l2_pi_k_target:
            test_name = f'modified_ampo_m={inner_gradient_steps}'
        else:
            test_name = f'ampo_var-{ampo_variant}_m={inner_gradient_steps}'
        log_path =  'logging/' + env_name + '/' + exp_name + '/seed_' + str(seed) + '/' + test_name + '/'
    else:
        exp_name = f'DAPO-L2-Var-{ampo_variant}'
        test_name = f'lr_{learning_rate}+l2lr_{l2_learning_rate}+we_{with_entropy}'
        log_path = 'ablation_logging/' + env_name + '/' + exp_name + '/' + test_name + '/seed_' + str(seed) + '/'
    if not os.path.exists(log_path):
        os.makedirs(log_path)

    with open(log_path + 'settings.txt', 'w') as f:
        f.write(settings_string)

    best_mean_reward = main_test(env_name=env_name, 
                                 learning_rate=learning_rate, 
                                 l2_learning_rate=l2_learning_rate, 
                                 l2_pi_k_action=l2_pi_k_action, 
                                 l2_pi_k_target=l2_pi_k_target, 
                                 ampo_variant=ampo_variant,
                                 nn_depth=nn_depth, 
                                 inner_gradient_steps=inner_gradient_steps, 
                                 seed=seed, 
                                 device=device, 
                                 with_entropy=with_entropy, 
                                 log_path=log_path)
    with open(log_path + 'settings.txt', 'a') as f:
        f.write(f'best_mean_reward: {best_mean_reward}.\n')
