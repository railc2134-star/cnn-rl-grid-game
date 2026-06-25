# GridHunter-DQN

A Deep Q-Learning (DQN) agent that learns to navigate a visual grid-world environment using raw pixel input and a Convolutional Neural Network.

The agent learns to reach a target in a 10x10 grid while avoiding inefficient exploration using reinforcement learning.

---

## 🎮 Environment

Custom grid-world environment:

- Grid size: 10 × 10
- Observation: RGB image (40 × 40 × 3)
- Agent: Green square
- Target: Red square

### Actions
- 0 → Up
- 1 → Down
- 2 → Right
- 3 → Left

### Rewards
- +1 → Reach target
- -0.01 → Every step (time penalty)

---

## 🧠 Model

A Convolutional Neural Network (CNN) is used as the Q-function approximator:
