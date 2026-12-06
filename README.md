**Overview**

This repository contains the simulation framework, Deep Q-Network (DQN) training pipeline, and Dynamic Programming policy analyser developed for the BSc Honours research project investigating multi-agent strategic behaviour in competitive nuel (N-player generalization of duels) environments.The framework evaluates how rational agents balance aggressive elimination with long-term survival across three distinct network topologies:

    Square Topology ($N=4$): A structured 2D grid with wrap-around neighbour connectivity.
    Tessellated Square Topology ($N=7$): A dense, coordinate-based spatial layout where neighbours are dynamically resolved using Euclidean distance.
    Wheel Topology ($N=5$): An asymmetric central hub-and-spoke layout where a central hub node (agent_0) faces multi-directional pressure from surrounding outer-ring agents.


**Key Features**

PettingZoo AECEnv Integration: Custom Agent-Environment Cycle (NuelEnv) supporting sequential turn-based execution, dynamic observation spaces, probabilistic marksmanship mechanics, and automatic terminal/truncation handling.
Deep Q-Network (DQN) Architecture: Multi-layer perceptron (MLP) built with PyTorch, utilizing experience replay (ReplayBuffer) and Bellman optimality error minimization (MSE loss with Adam optimizer) to approximate survival-maximizing action-value functions.
Dynamic Programming Policy Analyser: Non-intrusive evaluation module that queries state-action value tensors ($V(s)$) via argmax to extract optimal/dominant strategies (Abstain, Target Left, Target Right) across all non-terminal game states.
Analytical Visualization Suite: Automated generation of multi-panel empirical figures using Matplotlib and Pandas, including:Dominant Action Profile Heat-mapsStrategy Profile Evolution Stacked Bar ChartsMarksmanship Probability ($p_i$) Trajectory Plots

**Project Architecture**

Agent Class: Encapsulates agent state (agent_id, marksmanship $p_i \in [0.1, 1.0]$, survival status, action history) and opponent-filtering logic.

Environment Classes (SquareEnvironment, TesselatedSquare, WheelEnv): Defines spatial layouts, adjacency rules, and dynamic neighbour reassignment upon agent elimination.

NuelEnv(AECEnv) Class: Core PettingZoo environment governing step execution, stochastic shooting mechanics ($p_i \times 0.90$ hit probability), reward structures, and live Matplotlib rendering.
ReplayBuffer Class: Bounded transition memory queue (capacity: 20,000, batch size: 32) to break sample correlation during training.

DeepQNetwork & DynamicProgramming Classes: Neural network function approximator mapping 4D state vectors to 3 discrete actions, paired with a value-based strategy extractor.

Simulation Class: Main execution controller orchestrating episodes (5, 10, and 20 episode runs), $\epsilon$-greedy exploration ($\epsilon = 0.1$, $\gamma = 1.0$), metrics logging, and visualization output.


**Installation & Setup**

Prerequisites

Python 3.9+

PyTorch

PettingZoo

Gymnasium

NumPy, Pandas, Matplotlib
