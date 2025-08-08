# DAPO: Dual Approximation Policy Optimization

**[DAPO](https://arxiv.org/abs/2410.01249)** is a general framework that incorporates general function approximation into policy mirror descent methods by using the dual Bregman divergence as the similarity metric. This repo implements its variants under the Euclidean distance and KL divergence. This implementation is based on [Stable Baselines 3](https://github.com/DLR-RM/stable-baselines3).

---

## Installation

Library requirements: `NumPy`, `Gymnasium`, `Stable-Baselines3` and `PyTorch`

To install them, execute:
```
pip install numpy
pip install gymnasium
pip install torch
pip install stable-baselines3[extra]
```

## Project Structure

```
DAPO/
├── dapo_kl_SB3.py                          # Evaluation experiments for DAPO-KL and SAC
├── dapo_l2_SB3.py                          # Evaluation experiments for DAPO-L2 (MAMPO) and AMPO
├── customized_losses/                      # Customized loss functions for policy learning
│   ├── customized_loss.py                  # Core implementation of customized loss functions including DAPO-KL, DAPO-L2 (MAMPO) and AMPO
```

## Example Evaluation Command

DAPO-KL
```bash
python dapo_kl_SB3.py --env_name 'HalfCheetah-v4' --device 'cuda:0' --new_actor_loss 1 --seed $seed --beta_coef 0.7 --inner_gradient_steps 1
```

SAC
```bash
python dapo_kl_SB3.py --env_name 'HalfCheetah-v4' --device 'cuda:1' --new_actor_loss 0 --seed $seed --beta_coef 0.7 --inner_gradient_steps 1
```

DAPO-L2 (MAMPO)
```bash
python dapo_l2_SB3.py --env_name 'HalfCheetah-v4' --device 'cuda:0' --l2_pi_k_target 1 --learning_rate 3e-4 --seed $seed --hyper_search 0 --with_entropy 0 --inner_gradient_steps 1
```

AMPO
```bash
python dapo_l2_SB3.py --env_name 'HalfCheetah-v4' --device 'cuda:1' --l2_pi_k_target 0 --learning_rate 2e-5 --seed $seed --hyper_search 0 --with_entropy 0 --inner_gradient_steps 1
```