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


def main_test(env_name, new_actor_loss, beta_coef, time_steps, seed, device, with_entropy, inner_gradient_steps):
    eval_env = Monitor(gym.make(env_name))
    learning_rate = 3e-4
    if new_actor_loss:
        exp_name = 'DAPO-KL'
    else:
        exp_name = 'SAC'

    log_path = 'temp_logging/' + env_name + '/' + exp_name + '/seed_' + str(seed) + '/' + f'm={inner_gradient_steps}' + '/'
    if not os.path.exists(log_path):
        os.makedirs(log_path)

    sac_kwargs = dict(
        env=env_name,
        policy='MlpPolicy',
        batch_size=256,
        verbose=False,
        policy_kwargs=dict(net_arch=[256, 256]),
        seed=seed,
        learning_starts=10000,
        device=device,
        new_actor_loss=new_actor_loss,
        l2_actor_loss=False,
        beta_coef=beta_coef,
        learning_rate=learning_rate,
        with_entropy=with_entropy,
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run MuJoCo benchmark.')
    parser.add_argument('--env_name', type=str, default='HalfCheetah-v4')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--new_actor_loss', type=int, default=0)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--with_entropy', type=int, default=1)
    parser.add_argument('--beta_coef', type=float, default=0.7)
    parser.add_argument('--inner_gradient_steps', type=int, default=1)

    args = parser.parse_args()
    env_name = args.env_name
    seed = args.seed
    new_actor_loss = bool(args.new_actor_loss)
    device = args.device
    with_entropy = bool(args.with_entropy)
    beta_coef = args.beta_coef
    inner_gradient_steps = args.inner_gradient_steps

    print(f'env_name: {env_name}, seed: {seed}, new_actor_loss: {new_actor_loss}, ' \
          f'beta_coef: {beta_coef}, device: {device}, with_entropy: {with_entropy}, '\
          f'inner_gradient_steps: {inner_gradient_steps}')

    time_steps = 1000000
    main_test(env_name=env_name, 
              new_actor_loss=new_actor_loss, 
              beta_coef=beta_coef, 
              time_steps=time_steps, 
              seed=seed, 
              device=device, 
              with_entropy=with_entropy,
              inner_gradient_steps=inner_gradient_steps)
