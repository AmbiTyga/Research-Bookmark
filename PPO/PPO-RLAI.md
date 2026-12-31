# PPO for LLMs — Complete walkthrough

Suppose a pretrained language model receives two prompts. The first asks it to add two numbers. The second asks it to explain gradient descent. Assume the model generates the answers below, one token at a time, and each completed answer earns a reward of 1.0. How does that final score affect the model’s next training update?

| | Example 1 | Example 2 |
|---|---|---|
| Question | What is 2 + 3? | What is gradient descent? |
| Generated answer | 2 + 3 = 5 | It updates parameters using the negative gradient. |
| Response tokens | 5 | 8 |
| Reward | 1.0 | 1.0 |

Each word, number, arithmetic symbol, and punctuation mark counts as one token in these examples. The steps below follow both responses from token selection to the parameter update. The probabilities and value predictions are illustrative. Step 4 shows how a KL penalty would change a token’s reward. The remaining calculations use only the terminal reward.

---

# 1. Architecture of PPO-based RLHF

PPO stands for **Proximal Policy Optimization**. It belongs to the family of policy gradient algorithms and is commonly implemented using an Actor-Critic architecture.

There are four primary models involved in traditional PPO-based RLHF.

| Model | Mathematical representation | Responsibility | Trainable |
|---|---|---|---|
| 🔵 Actor | \(\pi_\theta(a_t\mid s_t)\) | Generate tokens | Yes |
| 🟡 Critic | \(V_\phi(s_t)\) | Predict expected future reward | Yes |
| 🟢 Reward model | \(R_\psi(x,y)\) | Evaluate completed responses | Usually frozen |
| ⚪ Reference model | \(\pi_{\mathrm{ref}}(a_t\mid s_t)\) | Measure deviation from the original policy | No |

Puppet-legend.png

### Complete architecture

```mermaid
flowchart TD
    Q[Input question] --> A[Actor]
    Q --> C[Critic]
    A --> D[Token distribution]
    D --> S[Sampler]
    S --> T[Generated response]
    T --> C
    T --> R[Reward model]
    T --> REF[Reference model]
    REF --> KL[KL penalty]
    A --> KL
    R --> RW[Token rewards]
    KL --> RW
    C --> V[State values]
    V --> G[GAE]
    RW --> G
    G --> AD[Advantages]
    G --> RT[Return targets]
    AD --> PL[PPO policy loss]
    A --> PL
    RT --> CL[Critic loss]
    V --> CL
    PL --> BP[Backpropagation]
    CL --> BP
    BP --> OPT[Optimizer step]
    OPT --> A
    OPT --> C

    style A fill:#2563eb,color:#fff
    style C fill:#eab308,color:#111
    style R fill:#16a34a,color:#fff
    style G fill:#7c3aed,color:#fff
    style BP fill:#db2777,color:#fff
```

---

# 2. Actor and Critic architecture

At each token position, the actor outputs one score per vocabulary token. The critic outputs a single estimate of the remaining return.

## 🔵 Actor

A regular causal language model with an LM head.

```python
self.lm_head = nn.Linear(
    hidden_size,
    vocab_size,
    bias=False
)
```

## 🟡 Critic

A transformer with a scalar regression head.

```python
self.value_head = nn.Linear(
    hidden_size,
    1
)
```

They can share a transformer backbone or have independent transformer backbones.

```mermaid
flowchart TD
    I[Input tokens] --> E[Token embeddings]
    E --> T[Transformer backbone]
    T --> H[Hidden states]
    H --> LM[LM head]
    H --> VH[Value head]
    LM --> P[Vocabulary logits]
    VH --> V[Scalar values]
    P --> PL[Policy loss]
    V --> CL[Critic loss]

    style LM fill:#2563eb,color:#fff
    style VH fill:#eab308,color:#111
```

Assuming:

```python
batch_size = 1
sequence_length = 18
hidden_size = 2048
vocab_size = 152064
```

| Tensor | Shape |
|---|---|
| Input IDs | `[1, 18]` |
| Hidden states | `[1, 18, 2048]` |
| Actor logits | `[1, 18, 152064]` |
| Critic values | `[1, 18, 1]` |
| Squeezed critic values | `[1, 18]` |

The **policy function** is implemented by the actor.

The **value function** is approximated by the critic.

These are mathematical functions represented by neural networks.

---

# 3. RL terminology in the context of LLMs

| RL terminology | LLM equivalent |
|---|---|
| Agent | Language model |
| State \(s_t\) | Prompt + previously generated tokens |
| Action \(a_t\) | Sampled next token |
| Policy \(\pi_\theta\) | Next-token probability distribution |
| Environment transition | Appending a token to the sequence |
| Episode | One complete response generation |
| Trajectory \(\tau\) | Sequence of states, actions and rewards |
| Reward \(r_t\) | Feedback received at a timestep |
| Return \(G_t\) | Cumulative future reward |
| Value \(V(s_t)\) | Expected future return |
| Advantage \(A(s_t,a_t)\) | Relative performance of an action |
| Rollout | Data collected through generation |

---

# 4. Step 1 — Policy generates a distribution

The actor receives the current state.

\[
h_t=\operatorname{Transformer}_\theta(s_t)
\]

It projects the hidden representation into vocabulary logits.

\[
z_t=W_{\mathrm{LM}}h_t+b
\]

Softmax converts these logits into probabilities.

\[
\boxed{
\pi_\theta(a_i\mid s_t)
=
\frac{e^{z_i}}
{\sum_{j=1}^{|\mathcal V|}e^{z_j}}
}
\]

Expanding the denominator:

\[
\pi_\theta(a_i\mid s_t)
=
\frac{e^{z_i}}
{e^{z_1}+e^{z_2}+\cdots+e^{z_{|\mathcal V|}}}
\]

The sampler selects an action.

\[
a_t\sim\pi_\theta(\cdot\mid s_t)
\]

```python
logits = actor(input_ids).logits

next_logits = logits[:, -1, :]

probs = torch.softmax(next_logits, dim=-1)

action = torch.multinomial(probs, 1)
```

## Example 1 — Arithmetic

Suppose the model has already generated the prefix below in response to “What is 2 + 3?” It now assigns probabilities to the next token.

> 2 + 3 =

| Candidate token | Probability |
|---|---:|
| `4` | 0.20 |
| `5` | 0.40 |
| `6` | 0.30 |
| `7` | 0.10 |

In this rollout, the sampler draws `5`, completing the answer. Its log probability is

\[
\log\pi_\theta(5\mid s_t)=\log(0.40)
\]

\[
=-0.9163
\]

## Example 2 — Gradient descent

For “What is gradient descent?”, suppose the model has reached the following prefix. Several words could come next.

> It updates parameters using the

| Candidate token | Probability |
|---|---:|
| `negative` | 0.35 |
| `positive` | 0.15 |
| `computed` | 0.20 |
| `current` | 0.10 |
| Others | 0.20 |

Here the sampler draws `negative`. Generation continues with `gradient` and then a period. The log probability recorded for `negative` is

\[
\log\pi_\theta(\text{negative}\mid s_t)
=\log(0.35)
\]

\[
=-1.0498
\]

The selected token probabilities are stored for PPO optimization.

---

# 5. Step 2 — Critic predicts expected future reward

The critic implements the state-value function.

\[
\boxed{
V^\pi(s_t)=
\mathbb{E}_\pi
\left[
\sum_{k=0}^{T-t}
\gamma^k r_{t+k}
\mid s_t
\right]
}
\]

Expanding:

\[
V^\pi(s_t)=
\mathbb{E}_\pi[
r_t+\gamma r_{t+1}
+\gamma^2r_{t+2}
+\cdots
\mid s_t]
\]

The neural network approximation is:

\[
V_\phi(s_t)=W_vh_t+b_v
\]

```python
hidden_states = critic_backbone(
    input_ids
).last_hidden_state

values = value_head(hidden_states).squeeze(-1)
```

## When does the critic execute?

The actor and critic can evaluate the same state independently.

```mermaid
flowchart TD
    S["It updates parameters using the"]
    S --> A[Actor]
    S --> C["Critic V = 0.55"]
    A --> D[Probability distribution]
    D --> SM["Sample negative"]
    SM --> NS["It updates parameters using the negative"]
    NS --> A2[Actor]
    NS --> C2["Critic V = 0.85"]

    style A fill:#2563eb,color:#fff
    style A2 fill:#2563eb,color:#fff
    style C fill:#eab308,color:#111
    style C2 fill:#eab308,color:#111
```

An efficient implementation can generate the complete response first and compute all state values through a single subsequent causal forward pass.

In the tables below, `Q` stands for the question in that example. Each row shows the context just before the model samples the listed token.

## Example 1 — Arithmetic

| Context before action | Action | Actor probability | Critic value |
|---|---|---:|---:|
| Q | `2` | 0.60 | 0.20 |
| Q + 2 | `+` | 0.70 | 0.30 |
| Q + 2 + | `3` | 0.80 | 0.50 |
| Q + 2 + 3 | `=` | 0.90 | 0.70 |
| Q + 2 + 3 = | `5` | 0.40 | 0.40 |

## Example 2 — Gradient descent

| Context before action | Action | Actor probability | Critic value |
|---|---|---:|---:|
| Q | `It` | 0.60 | 0.40 |
| Q + It | `updates` | 0.45 | 0.45 |
| Q + It updates | `parameters` | 0.70 | 0.50 |
| Q + … parameters | `using` | 0.55 | 0.55 |
| Q + … using | `the` | 0.80 | 0.50 |
| Q + … using the | `negative` | 0.35 | 0.55 |
| Q + … negative | `gradient` | 0.95 | 0.85 |
| Q + … gradient | `.` | 0.85 | 0.95 |

**Every generated token position has a corresponding critic prediction.**

The prediction represents the expected outcome of the entire prefix before that token is sampled.

---

# 6. Step 3 — Reward model evaluates the response

Once generation finishes, the complete question-answer pair is evaluated.

\[
\boxed{R_\psi(x,y)}
\]

The reward can come from:

- Human feedback.
- A learned preference reward model.
- An LLM judge.
- A deterministic verifier.
- An executable test case.

Traditional RLHF often trains a reward model using preference pairs.

Given a preferred answer \(y_w\) and rejected answer \(y_l\):

\[
P(y_w\succ y_l\mid x)
=
\sigma(R_\psi(x,y_w)-R_\psi(x,y_l))
\]

Reward model training loss:

\[
L_{\mathrm{RM}}=
-\log\sigma(R_\psi(x,y_w)-R_\psi(x,y_l))
\]

Once trained, the reward model is generally frozen during PPO.

## Example 1 — Arithmetic

```python
def verifier(answer):
    return 1.0 if answer == 5 else 0.0
```

```python
rewards = [0, 0, 0, 0, 1]
```

## Example 2 — Gradient descent

```python
reward = reward_model(
    question="What is gradient descent?",
    answer="It updates parameters using the negative gradient."
)
```

Suppose:

```python
reward = 1.0

rewards = [
    0,  # It
    0,  # updates
    0,  # parameters
    0,  # using
    0,  # the
    0,  # negative
    0,  # gradient
    1,  # .
]
```

This is a **sparse terminal reward**.

---

# 7. Step 4 — Reference model and KL divergence

The reference model is generally a frozen copy of the initial supervised fine-tuned model.

It helps prevent the actor from deviating excessively from its original behavior while optimizing reward.

The KL divergence is:

\[
\boxed{
D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})
=
\sum_a
\pi_\theta(a\mid s)
\log
\frac{\pi_\theta(a\mid s)}
{\pi_{\mathrm{ref}}(a\mid s)}
}
\]

Expanding:

\[
D_{\mathrm{KL}}=
p_1\log\frac{p_1}{q_1}
+p_2\log\frac{p_2}{q_2}
+\cdots+
p_n\log\frac{p_n}{q_n}
\]

A commonly used sampled KL reward penalty is:

\[
r_t^{\mathrm{KL}}=
-\beta
\left(
\log\pi_{\mathrm{old}}(a_t\mid s_t)
-
\log\pi_{\mathrm{ref}}(a_t\mid s_t)
\right)
\]

Final shaped reward:

\[
\boxed{
r_t=r_t^{\mathrm{KL}}
+\mathbb{1}_{t=T}R_\psi(x,y)
}
\]

For example, for `negative`:

\[
\pi_{\mathrm{old}}=0.35
\]

\[
\pi_{\mathrm{ref}}=0.20
\]

\[
\beta=0.1
\]

\[
r_t^{\mathrm{KL}}
=-0.1\log\frac{0.35}{0.20}
\]

\[
=-0.05596
\]

```python
kl = old_log_probs - reference_log_probs

rewards = -beta * kl

rewards[:, -1] += reward_score
```

### Reference policy vs old policy

| | Reference policy | Old policy |
|---|---|---|
| Purpose | Regularization against original behavior | PPO probability ratio |
| Updated | Usually frozen throughout training | Refreshed with each rollout batch |
| Used in | KL penalty | PPO clipping |
| Requires separate model | Usually | Stored log probabilities are sufficient |

For the remaining numerical calculations, we set \(\beta=0\) to keep the examples simple.

---

# 8. Step 5 — Return, Q function and Advantage

## Return

The observed cumulative future reward.

\[
\boxed{
G_t=\sum_{k=0}^{T-t}\gamma^k r_{t+k}
}
\]

For Example 1:

\[
G_1=
0+\gamma(0)+\gamma^2(0)
+\gamma^3(0)+\gamma^4(1)
\]

With \(\gamma=1\):

\[
G_1=1
\]

For Example 2:

\[
G_1=
0+0+0+0+0+0+0+1=1
\]

## Q function

The expected cumulative reward after choosing a particular action.

\[
\boxed{
Q^\pi(s_t,a_t)
=
\mathbb{E}_\pi[G_t\mid s_t,a_t]
}
\]

## Value function

The expected cumulative reward before choosing an action.

\[
\boxed{
V^\pi(s_t)=
\mathbb{E}_\pi[G_t\mid s_t]
}
\]

Their relationship is:

\[
V^\pi(s_t)=
\sum_a\pi(a\mid s_t)Q^\pi(s_t,a)
\]

After the prefix `2 + 3 =`, only the token `5` earns a reward of 1. Weighting each possible reward by its sampling probability gives

\[
V^\pi(s_t)=
0.2(0)+0.4(1)+0.3(0)+0.1(0)
\]

\[
=0.4
\]

## Advantage function

\[
\boxed{
A^\pi(s_t,a_t)
=
Q^\pi(s_t,a_t)-V^\pi(s_t)
}
\]

Using Monte Carlo estimation:

\[
\hat A_t=G_t-V_\phi(s_t)
\]

```python
advantages = returns - values
```

### Example 1 — Arithmetic

| Token | Return | Value | Advantage |
|---|---:|---:|---:|
| `2` | 1 | 0.20 | +0.80 |
| `+` | 1 | 0.30 | +0.70 |
| `3` | 1 | 0.50 | +0.50 |
| `=` | 1 | 0.70 | +0.30 |
| `5` | 1 | 0.40 | +0.60 |

### Example 2 — Gradient descent

| Token | Return | Value | Advantage |
|---|---:|---:|---:|
| `It` | 1 | 0.40 | +0.60 |
| `updates` | 1 | 0.45 | +0.55 |
| `parameters` | 1 | 0.50 | +0.50 |
| `using` | 1 | 0.55 | +0.45 |
| `the` | 1 | 0.50 | +0.50 |
| `negative` | 1 | 0.55 | +0.45 |
| `gradient` | 1 | 0.85 | +0.15 |
| `.` | 1 | 0.95 | +0.05 |

### Why subtract the value function?

Consider two questions.

| | Easy question | Difficult question |
|---|---:|---:|
| Expected reward | 0.95 | 0.20 |
| Received reward | 1.00 | 1.00 |
| Advantage | +0.05 | +0.80 |

Both answers received the same reward, but the second outcome exceeded expectations by considerably more.

A good critic provides a learned baseline that reduces policy gradient variance.

---

# 9. Step 6 — Temporal Difference error

Monte Carlo estimation uses the entire future return.

We can alternatively use consecutive critic predictions.

The Bellman relationship is:

\[
Q^\pi(s_t,a_t)=
\mathbb{E}
[r_t+\gamma V^\pi(s_{t+1})\mid s_t,a_t]
\]

A one-step estimate is:

\[
\hat Q_t=r_t+\gamma V_\phi(s_{t+1})
\]

Subtracting the current value gives the TD error.

\[
\boxed{
\delta_t=
r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t)
}
\]

Assuming \(\gamma=1\):

## Example 1 — Arithmetic

| Token | Current value | Next value | Reward | TD error |
|---|---:|---:|---:|---:|
| `2` | 0.20 | 0.30 | 0 | +0.10 |
| `+` | 0.30 | 0.50 | 0 | +0.20 |
| `3` | 0.50 | 0.70 | 0 | +0.20 |
| `=` | 0.70 | 0.40 | 0 | -0.30 |
| `5` | 0.40 | 0.00 | 1 | +0.60 |

## Example 2 — Gradient descent

| Token | Current value | Next value | Reward | TD error |
|---|---:|---:|---:|---:|
| `It` | 0.40 | 0.45 | 0 | +0.05 |
| `updates` | 0.45 | 0.50 | 0 | +0.05 |
| `parameters` | 0.50 | 0.55 | 0 | +0.05 |
| `using` | 0.55 | 0.50 | 0 | -0.05 |
| `the` | 0.50 | 0.55 | 0 | +0.05 |
| **`negative`** | **0.55** | **0.85** | **0** | **+0.30** |
| `gradient` | 0.85 | 0.95 | 0 | +0.10 |
| `.` | 0.95 | 0 | 1 | +0.05 |

Consider the transition involving `negative`.

\[
\delta_6=0+0.85-0.55
\]

\[
=+0.30
\]

The critic predicts a significant improvement in the expected outcome after observing this token.

---

# 10. Step 7 — Generalized Advantage Estimation (GAE)

GAE combines multiple future TD errors to balance bias and variance.

\[
\boxed{
\hat A_t^{GAE}
=
\sum_{l=0}^{T-t}
(\gamma\lambda)^l\delta_{t+l}
}
\]

Expanding:

\[
\hat A_t=
\delta_t+
(\gamma\lambda)\delta_{t+1}
+(\gamma\lambda)^2\delta_{t+2}
+\cdots
\]

The computationally efficient recursive formulation is:

\[
\boxed{
\hat A_t=
\delta_t+\gamma\lambda\hat A_{t+1}
}
\]

For both examples:

\[
\gamma=1,\qquad\lambda=0.8
\]

## Example 1 — Backward calculation

| Token | Calculation | GAE |
|---|---|---:|
| `5` | \(0.60+0.8(0)\) | 0.6000 |
| `=` | \(-0.30+0.8(0.60)\) | 0.1800 |
| `3` | \(0.20+0.8(0.18)\) | 0.3440 |
| `+` | \(0.20+0.8(0.344)\) | 0.4752 |
| `2` | \(0.10+0.8(0.4752)\) | 0.4802 |

Fully expanding for `2`:

\[
\begin{aligned}
A_1={}&0.10\\
&+0.8(0.20)\\
&+0.8^2(0.20)\\
&+0.8^3(-0.30)\\
&+0.8^4(0.60)
\end{aligned}
\]

\[
\boxed{A_1=0.48016}
\]

## Example 2 — Backward calculation

| Token | Calculation | GAE |
|---|---|---:|
| `.` | \(0.05+0.8(0)\) | 0.0500 |
| `gradient` | \(0.10+0.8(0.05)\) | 0.1400 |
| `negative` | \(0.30+0.8(0.14)\) | 0.4120 |
| `the` | \(0.05+0.8(0.412)\) | 0.3796 |
| `using` | \(-0.05+0.8(0.3796)\) | 0.2537 |
| `parameters` | \(0.05+0.8(0.25368)\) | 0.2529 |
| `updates` | \(0.05+0.8(0.252944)\) | 0.2524 |
| `It` | \(0.05+0.8(0.2523552)\) | 0.2519 |

Fully expanding for `It`:

\[
\begin{aligned}
A_1={}&0.05\\
&+0.8(0.05)\\
&+0.8^2(0.05)\\
&+0.8^3(-0.05)\\
&+0.8^4(0.05)\\
&+0.8^5(0.30)\\
&+0.8^6(0.10)\\
&+0.8^7(0.05)
\end{aligned}
\]

\[
\boxed{A_1=0.25188416}
\]

### Implementation

```python
@torch.no_grad()
def compute_gae(rewards, values, gamma=1.0, lam=0.8):

    advantages = torch.zeros_like(rewards)
    gae = 0.0

    for t in reversed(range(len(rewards))):

        next_value = (
            values[t + 1]
            if t + 1 < len(values)
            else 0.0
        )

        delta = (
            rewards[t]
            + gamma * next_value
            - values[t]
        )

        gae = delta + gamma * lam * gae

        advantages[t] = gae

    returns = advantages + values

    return advantages, returns
```

**Important:** GAE calculates values backwards through the sequence. This is a numerical recurrence. Neural network backpropagation happens later.

### Understanding \(\lambda\)

| Lambda | Behavior |
|---|---|
| 0 | One-step TD estimation |
| 0.5 | Greater reliance on nearby TD errors |
| 0.8 | Moderate contribution from future TD errors |
| 0.95 | Common practical choice |
| 1 | Monte Carlo advantage for complete episodes |

---

# 11. Step 8 — Policy Gradient

This is the mathematical foundation behind training the actor.

Our objective is to maximize expected cumulative reward.

\[
J(\theta)=
\mathbb{E}_{\tau\sim\pi_\theta}[R(\tau)]
\]

Expanding:

\[
J(\theta)=
\sum_\tau P_\theta(\tau)R(\tau)
\]

Differentiating:

\[
\nabla_\theta J(\theta)=
\sum_\tau R(\tau)\nabla_\theta P_\theta(\tau)
\]

Using the log-derivative trick:

\[
\nabla_\theta P_\theta(\tau)=
P_\theta(\tau)\nabla_\theta\log P_\theta(\tau)
\]

Therefore:

\[
\nabla_\theta J(\theta)=
\mathbb{E}_\tau[
R(\tau)\nabla_\theta\log P_\theta(\tau)]
\]

For an autoregressive LLM:

\[
P_\theta(\tau)=
\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t)
\]

Taking logarithms:

\[
\log P_\theta(\tau)=
\sum_{t=1}^{T}\log\pi_\theta(a_t\mid s_t)
\]

For the undiscounted episodic objective, using reward-to-go:

\[
\boxed{
\nabla_\theta J(\theta)=
\mathbb{E}_\tau
\left[
\sum_{t=1}^{T}
G_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\right]
}
\]

Introducing the advantage estimator:

\[
\boxed{
\hat g=
\sum_{t=1}^{T}
\hat A_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)
}
\]

The corresponding surrogate loss for gradient descent is:

\[
\boxed{
L_{\mathrm{PG}}=
-\frac{1}{T}\sum_{t=1}^{T}
\hat A_t\log\pi_\theta(a_t\mid s_t)
}
\]

```python
policy_loss = -(
    advantages.detach() * selected_log_probs
).mean()
```

The advantage is detached because we want the policy gradient to flow through the actor's log probabilities.

## Example 1 — Arithmetic

| Token | Probability | GAE | \(-A_t\log p_t\) |
|---|---:|---:|---:|
| `2` | 0.60 | 0.4802 | 0.2453 |
| `+` | 0.70 | 0.4752 | 0.1695 |
| `3` | 0.80 | 0.3440 | 0.0768 |
| `=` | 0.90 | 0.1800 | 0.0190 |
| `5` | 0.40 | 0.6000 | 0.5498 |

\[
L_{\mathrm{PG}}\approx0.2121
\]

## Example 2 — Gradient descent

| Token | Probability | GAE | \(-A_t\log p_t\) |
|---|---:|---:|---:|
| `It` | 0.60 | 0.2519 | 0.1287 |
| `updates` | 0.45 | 0.2524 | 0.2015 |
| `parameters` | 0.70 | 0.2529 | 0.0902 |
| `using` | 0.55 | 0.2537 | 0.1517 |
| `the` | 0.80 | 0.3796 | 0.0847 |
| **`negative`** | **0.35** | **0.4120** | **0.4325** |
| `gradient` | 0.95 | 0.1400 | 0.0072 |
| `.` | 0.85 | 0.0500 | 0.0081 |

\[
L_{\mathrm{PG}}\approx0.1381
\]

---

# 12. Step 9 — PPO clipping

Vanilla policy gradient updates can change the policy excessively, especially when reusing the same rollout for multiple optimization epochs.

PPO introduces a probability ratio.

\[
\boxed{
\rho_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}
}
\]

Using log probabilities:

\[
\rho_t=
\exp(
\log\pi_\theta-
\log\pi_{\mathrm{old}})
\]

```python
ratio = torch.exp(
    new_log_probs - old_log_probs
)
```

The unclipped objective is:

\[
L_1=\rho_t\hat A_t
\]

The clipped objective is:

\[
L_2=
\operatorname{clip}
(\rho_t,1-\epsilon,1+\epsilon)\hat A_t
\]

Final PPO policy loss:

\[
\boxed{
L_{\mathrm{PPO}}=
-\frac{1}{T}\sum_{t=1}^{T}
\min\left(
\rho_t\hat A_t,
\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)
\hat A_t
\right)
}
\]

## Example 1 — Token `5`

Suppose after some optimization steps:

\[
p_{\mathrm{old}}=0.40
\]

\[
p_{\mathrm{new}}=0.60
\]

\[
A_t=0.60,\qquad\epsilon=0.2
\]

Therefore:

\[
\rho_t=\frac{0.60}{0.40}=1.5
\]

\[
L_1=1.5(0.60)=0.90
\]

\[
L_2=1.2(0.60)=0.72
\]

\[
L_t=-\min(0.90,0.72)
\]

\[
\boxed{L_t=-0.72}
\]

## Example 2 — Token `negative`

Suppose:

\[
p_{\mathrm{old}}=0.35
\]

\[
p_{\mathrm{new}}=0.49
\]

\[
A_t=0.412
\]

\[
\rho_t=\frac{0.49}{0.35}=1.4
\]

\[
L_1=1.4(0.412)=0.5768
\]

\[
L_2=1.2(0.412)=0.4944
\]

\[
\boxed{L_t=-0.4944}
\]

Both examples are clipped. These individual samples no longer contribute further policy gradient in that direction.

Clipping limits the optimization incentive. It does not impose a hard constraint on the actual model probabilities.

```python
advantages = advantages.detach()

ratio = torch.exp(
    new_log_probs - old_log_probs.detach()
)

unclipped = ratio * advantages

clipped = torch.clamp(
    ratio,
    1 - epsilon,
    1 + epsilon
) * advantages

policy_loss = -torch.minimum(
    unclipped,
    clipped
).mean()
```

### First PPO optimization pass

Initially:

\[
\pi_\theta=\pi_{\mathrm{old}}
\]

Therefore:

\[
\rho_t=1
\]

The PPO loss becomes:

\[
L_{\mathrm{PPO}}=
-\frac{1}{T}\sum_t\hat A_t
\]

At the start of the update, the two responses give the following mean losses.

| Example | Initial PPO loss |
|---|---:|
| Arithmetic | -0.415872 |
| Gradient descent | -0.249058 |

Although the ratio equals 1, its gradient is nonzero because the numerator is differentiable and the denominator is frozen.

The initial PPO gradient matches the vanilla advantage-weighted policy gradient, even though their numerical loss values differ.

---

# 13. Step 10 — Critic loss

The critic has a separate supervised regression objective.

Using GAE, we construct the target:

\[
\boxed{
\hat G_t^\lambda=
\hat A_t+V_{\mathrm{old}}(s_t)
}
\]

The critic predicts:

\[
V_\phi(s_t)
\]

Mean squared error:

\[
\boxed{
L_V=
\frac{1}{T}
\sum_{t=1}^{T}
(V_\phi(s_t)-\hat G_t^\lambda)^2
}
\]

## Example 1 — Arithmetic

| Token | Old value | GAE | Target |
|---|---:|---:|---:|
| `2` | 0.20 | 0.4802 | 0.6802 |
| `+` | 0.30 | 0.4752 | 0.7752 |
| `3` | 0.50 | 0.3440 | 0.8440 |
| `=` | 0.70 | 0.1800 | 0.8800 |
| `5` | 0.40 | 0.6000 | 1.0000 |

## Example 2 — Gradient descent

| Token | Old value | GAE | Target |
|---|---:|---:|---:|
| `It` | 0.40 | 0.2519 | 0.6519 |
| `updates` | 0.45 | 0.2524 | 0.7024 |
| `parameters` | 0.50 | 0.2529 | 0.7529 |
| `using` | 0.55 | 0.2537 | 0.8037 |
| `the` | 0.50 | 0.3796 | 0.8796 |
| `negative` | 0.55 | 0.4120 | 0.9620 |
| `gradient` | 0.85 | 0.1400 | 0.9900 |
| `.` | 0.95 | 0.0500 | 1.0000 |

Expanding the critic loss for Example 2:

\[
\begin{aligned}
L_V=\frac18[&
(0.40-0.6519)^2\\
&+(0.45-0.7024)^2\\
&+(0.50-0.7529)^2\\
&+(0.55-0.8037)^2\\
&+(0.50-0.8796)^2\\
&+(0.55-0.9620)^2\\
&+(0.85-0.9900)^2\\
&+(0.95-1.0000)^2]
\end{aligned}
\]

\[
\boxed{L_V\approx0.0739}
\]

```python
critic_targets = (
    advantages + old_values
).detach()

critic_loss = F.mse_loss(
    new_values,
    critic_targets
)
```

---

# 14. Step 11 — Backpropagation

**This is where the neural network parameters finally receive gradients from their respective losses.**

Until this point, we have collected rollout data, computed rewards, calculated advantages, and constructed training objectives.

## Actor gradient

For an unclipped first PPO pass, the gradient with respect to the logits is:

\[
\boxed{
\frac{\partial L}{\partial z_{t,j}}
=
\frac{\hat A_t}{T}
\left(
p_{t,j}-\mathbb{1}(j=a_t)
\right)
}
\]

This resembles the gradient of cross-entropy, weighted by the advantage.

### Example 1 — Token `5`

\[
P=[0.2,0.4,0.3,0.1]
\]

\[
A_t=0.60
\]

Before averaging across the sequence:

| Token | Probability | One-hot | Gradient |
|---|---:|---:|---:|
| `4` | 0.20 | 0 | +0.12 |
| `5` | 0.40 | 1 | **-0.36** |
| `6` | 0.30 | 0 | +0.18 |
| `7` | 0.10 | 0 | +0.06 |

After averaging over five tokens:

\[
\frac{\partial L}{\partial z_5}
=
\frac{-0.36}{5}
\]

\[
\boxed{-0.072}
\]

### Example 2 — Token `negative`

\[
P=[0.35,0.15,0.20,0.10,0.20]
\]

\[
A_t=0.412
\]

Before averaging:

| Candidate | Probability | Gradient |
|---|---:|---:|
| `negative` | 0.35 | **-0.2678** |
| `positive` | 0.15 | +0.0618 |
| `computed` | 0.20 | +0.0824 |
| `current` | 0.10 | +0.0412 |
| Others combined | 0.20 | +0.0824 |

After averaging over eight tokens:

\[
\frac{\partial L}{\partial z_{\mathrm{negative}}}
=
\frac{0.412(0.35-1)}{8}
\]

\[
\boxed{-0.033475}
\]

Gradient descent pushes the selected token's logit upward.

## Critic gradient

\[
\boxed{
\nabla_\phi L_V=
\frac{2}{T}
\sum_t
(V_\phi(s_t)-\hat G_t^\lambda)
\nabla_\phi V_\phi(s_t)
}
\]

For `negative`:

\[
V_\phi(s_t)=0.55
\]

\[
\hat G_t^\lambda=0.962
\]

\[
\frac{\partial L_V}{\partial V_t}
=
\frac{2}{8}(0.55-0.962)
\]

\[
\boxed{-0.103}
\]

The critic receives an upward correction for its prediction.

## Gradient flow through the transformer

```mermaid
flowchart BT
    PL[Policy loss] --> LP[Selected log probabilities]
    LP --> LS[Log Softmax]
    LS --> LM[LM head]
    LM --> T[Transformer layers]
    CL[Critic loss] --> VH[Value head]
    VH --> T
    T --> AT[Attention and MLP weights]
    AT --> E[Embedding weights]

    style PL fill:#2563eb,color:#fff
    style CL fill:#eab308,color:#111
    style T fill:#7c3aed,color:#fff
```

For a shared backbone, both losses contribute to transformer parameter updates.

For separate backbones, each model receives its own gradients independently.

No backpropagation through the discrete sampling operation, frozen reward model, reference model or detached advantage calculation is required.

---

# 15. Step 12 — Combined loss and optimizer update

An optional entropy bonus encourages exploration.

\[
H(\pi_\theta)=
-\sum_a\pi_\theta(a\mid s)
\log\pi_\theta(a\mid s)
\]

The combined PPO objective for minimization is:

\[
\boxed{
L_{\mathrm{total}}
=
L_{\mathrm{PPO}}
+c_vL_V
-c_eH(\pi_\theta)
}
\]

Where:

- \(c_v\) controls the critic loss contribution.
- \(c_e\) controls the entropy bonus.

### Shared backbone

```python
loss = (
    policy_loss
    + 0.5 * critic_loss
    - 0.01 * entropy
)

optimizer.zero_grad()

loss.backward()

torch.nn.utils.clip_grad_norm_(
    model.parameters(),
    max_norm=1.0
)

optimizer.step()
```

### Separate backbones

```python
actor_optimizer.zero_grad()

policy_loss.backward()

actor_optimizer.step()


critic_optimizer.zero_grad()

critic_loss.backward()

critic_optimizer.step()
```

The conceptual gradient descent updates are:

\[
\boxed{
\theta\leftarrow
\theta-\eta_\theta\nabla_\theta L_{\mathrm{PPO}}
}
\]

\[
\boxed{
\phi\leftarrow
\phi-\eta_\phi\nabla_\phi L_V
}
\]

In practice, an optimizer such as AdamW typically performs these updates using adaptive learning rates and moment estimates.

---

# 16. Complete PPO training loop

Putting everything together, the core training structure looks like this.

```python
for batch in dataloader:

    # ----------------------------------
    # PHASE 1 — Collect rollout
    # ----------------------------------

    with torch.no_grad():

        responses = actor.generate(
            batch["input_ids"],
            do_sample=True
        )

        old_log_probs = get_log_probs(
            actor, responses
        )

        reference_log_probs = get_log_probs(
            reference_model, responses
        )

        old_values = get_values(
            critic, responses
        )

        reward_scores = reward_model(
            responses
        )

        # KL reward shaping
        kl = old_log_probs - reference_log_probs

        rewards = -beta * kl

        rewards[:, -1] += reward_scores

        # Advantage estimation
        advantages, returns = compute_batch_gae(
            rewards,
            old_values,
            gamma=1.0,
            lam=0.95
        )

    # ----------------------------------
    # PHASE 2 — PPO optimization
    # ----------------------------------

    for epoch in range(ppo_epochs):

        # Recompute using current actor
        new_log_probs = get_log_probs(
            actor, responses
        )

        # Recompute using current critic
        new_values = get_values(
            critic, responses
        )

        ratio = torch.exp(
            new_log_probs - old_log_probs
        )

        objective_1 = ratio * advantages

        objective_2 = torch.clamp(
            ratio,
            1 - epsilon,
            1 + epsilon
        ) * advantages

        policy_loss = -torch.minimum(
            objective_1,
            objective_2
        ).mean()

        critic_loss = F.mse_loss(
            new_values,
            returns
        )

        # Update actor
        actor_optimizer.zero_grad()

        policy_loss.backward()

        actor_optimizer.step()

        # Update critic
        critic_optimizer.zero_grad()

        critic_loss.backward()

        critic_optimizer.step()
```

This is conceptual PyTorch code assuming separate backbones, equal-length responses, correctly aligned response tensors and helper functions. A production implementation also handles padding, response masks, EOS positions, minibatches, gradient clipping and other numerical stability measures.

### Execution order

```mermaid
flowchart TD
    A[Sample prompts] --> B[Generate responses]
    B --> C[Collect old log probabilities]
    B --> D[Calculate critic values]
    B --> E[Calculate reference probabilities]
    B --> F[Evaluate rewards]
    C --> G[KL reward shaping]
    E --> G
    F --> G
    G --> H[Compute GAE]
    D --> H
    H --> I[Freeze rollout data]
    I --> J[Current actor and critic forward pass]
    J --> K[Calculate PPO and critic losses]
    K --> L[Backpropagation]
    L --> M[Optimizer step]
    M --> N{More PPO epochs?}
    N -->|Yes| J
    N -->|No| A

    style H fill:#7c3aed,color:#fff
    style L fill:#db2777,color:#fff
    style M fill:#15803d,color:#fff
```

One rollout can therefore produce multiple gradient updates before collecting another rollout.

---

# 17. What if the generated answer is incorrect?

Suppose the model receives the same two prompts again, but this time samples `7` for the sum and `positive` in the explanation. Each completed answer now earns a reward of 0.

## Example 1 — Arithmetic

> 2 + 3 = **7**

| | Correct `5` | Incorrect `7` |
|---|---:|---:|
| Critic value before sampling | 0.40 | 0.40 |
| Reward | 1 | 0 |
| Advantage | +0.60 | -0.40 |
| Policy direction | Increase | Decrease |

## Example 2 — Gradient descent

> It updates parameters using the **positive** gradient.

```mermaid
flowchart TD
    S["It updates parameters using the<br/>V = 0.55"]
    S --> N["negative<br/>Next V = 0.85"]
    S --> P["positive<br/>Next V = 0.15"]
    N --> NG["gradient<br/>Next V = 0.95"]
    P --> PG["gradient<br/>Next V = 0.05"]
    NG --> NR["Reward = 1"]
    PG --> PR["Reward = 0"]
    NR --> NA["Advantage for negative = +0.412"]
    PR --> PA["Advantage for positive = −0.512"]

    style N fill:#bbf7d0,color:#111
    style P fill:#fecaca,color:#111
    style NA fill:#15803d,color:#fff
    style PA fill:#dc2626,color:#fff
```

| Component | `negative` | `positive` |
|---|---:|---:|
| Current value | 0.55 | 0.55 |
| Next value | 0.85 | 0.15 |
| TD error | +0.30 | -0.40 |
| Final reward | 1 | 0 |
| GAE advantage | +0.412 | -0.512 |

The same prefix can therefore generate two different training signals depending on which action was selected and what followed.

---

# 18. All important PPO hyperparameters

| Hyperparameter | Symbol | Illustrative value | Responsibility |
|---|---|---:|---|
| Actor learning rate | \(\eta_\theta\) | 1e-6 | Actor parameter updates |
| Critic learning rate | \(\eta_\phi\) | 1e-5 | Critic parameter updates |
| Discount factor | \(\gamma\) | 1.0 | Future reward weighting |
| GAE lambda | \(\lambda\) | 0.95 | Bias-variance trade-off |
| PPO clip range | \(\epsilon\) | 0.2 | Policy update incentive |
| KL coefficient | \(\beta\) | 0.05 | Reference policy regularization |
| Value loss coefficient | \(c_v\) | 0.5 | Critic loss weighting |
| Entropy coefficient | \(c_e\) | 0.01 | Exploration |
| PPO epochs | \(K\) | 4 | Rollout reuse |
| Gradient clipping | — | 1.0 | Gradient stability |
| Rollout batch size | — | 64 | Responses collected |
| Minibatch size | — | 8 | Samples per optimizer update |
| Temperature | \(\tau\) | 1.0 | Sampling randomness |
| Maximum response length | — | 256 | Generation limit |
| Advantage normalization | — | Enabled | Advantage scaling |

These are illustrative starting values, not universal optimal settings.

---

# 19. Evolution from supervised learning to PPO

Supervised learning and PPO both update parameters by gradient descent. The difference lies in how each method assigns credit to a generated token.

### Supervised Fine-Tuning

```python
loss = -log_prob_of_ground_truth
```

\[
L=-\log\pi_\theta(y_{\mathrm{true}}\mid x)
\]

### REINFORCE

```python
loss = -return_ * log_prob_of_sampled_action
```

\[
L=-G_t\log\pi_\theta(a_t\mid s_t)
\]

### Actor-Critic

```python
advantage = return_ - value

loss = -advantage.detach() * log_prob
```

\[
L=-\hat A_t\log\pi_\theta(a_t\mid s_t)
\]

### Actor-Critic with GAE

```python
delta = reward + gamma * next_value - value

advantage = delta + gamma * lam * next_advantage

loss = -advantage.detach() * log_prob
```

### PPO

```python
ratio = torch.exp(new_log_prob - old_log_prob)

loss = -torch.minimum(
    ratio * advantage,
    ratio.clamp(0.8, 1.2) * advantage
)
```

| Algorithm | Training signal | Main contribution |
|---|---|---|
| SFT | Ground truth | Learn from demonstrations |
| REINFORCE | Sampled returns | Learn from consequences |
| Actor-Critic | Advantages | Reduce gradient variance |
| GAE | Weighted TD errors | Balance bias and variance |
| PPO | Clipped probability ratio | Stabilize repeated policy updates |

---

# 20. Final formula cheat sheet

| Component | Equation |
|---|---|
| Policy | \(\pi_\theta(a\mid s)=\operatorname{softmax}(z)_a\) |
| Return | \(G_t=r_t+\gamma G_{t+1}\) |
| State value | \(V^\pi(s)=\mathbb E_\pi[G_t\mid s]\) |
| Action value | \(Q^\pi(s,a)=\mathbb E_\pi[G_t\mid s,a]\) |
| Advantage | \(A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s)\) |
| Monte Carlo advantage | \(\hat A_t=G_t-V_\phi(s_t)\) |
| TD error | \(\delta_t=r_t+\gamma V_{t+1}-V_t\) |
| GAE | \(\hat A_t=\delta_t+\gamma\lambda\hat A_{t+1}\) |
| Critic target | \(\hat G_t^\lambda=\hat A_t+V_{\mathrm{old},t}\) |
| Policy ratio | \(\rho_t=\exp(\log\pi_\theta-\log\pi_{\mathrm{old}})\) |
| Policy gradient | \(\hat g=\sum_t\hat A_t\nabla_\theta\log\pi_\theta\) |
| PPO loss | \(-\operatorname{mean}[\min(\rho_t\hat A_t,\operatorname{clip}(\rho_t)\hat A_t)]\) |
| Critic loss | \(\operatorname{mean}[(V_\phi-\hat G^\lambda)^2]\) |
| Total loss | \(L_{\mathrm{PPO}}+c_vL_V-c_eH\) |
| Gradient descent | \(\theta\leftarrow\theta-\eta\nabla_\theta L\) |

---

## Final intuition

Each component answers a question about the generated response or the training update.

| Entity | Question it answers |
|---|---|
| 🔵 Actor | What token should I generate? |
| Policy | With what probability should I generate each token? |
| 🟡 Critic | Given the current prefix, what reward should I expect? |
| Value function | What is the mathematical expectation of future return? |
| 🟢 Reward model | How good was my completed response? |
| Reference model | How far have I deviated from my original behavior? |
| Q function | What return should I expect after choosing this action? |
| Advantage | How much better or worse was this action than expected? |
| TD error | How did the latest transition change my reward estimate? |
| GAE | How should I combine current and future prediction errors? |
| Policy gradient | In which direction should I change my policy parameters? |
| PPO clipping | When should I stop encouraging further probability changes? |
| Critic loss | How should I improve my future reward predictions? |
| Backpropagation | How does each parameter contribute to the loss? |
| Optimizer | How should I update those parameters? |

**At its core, PPO-based RLHF is still deep learning through gradient descent.** The major innovation lies in constructing a differentiable training objective from sampled actions, potentially non-differentiable external rewards, learned value estimates and relative performance.

Once the loss is available, the optimizer update takes three lines.

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

In both examples, the evaluator scored a whole answer. PPO used that score and the critic’s prefix values to estimate an advantage for each sampled token. Those advantages supplied the actor’s training signal.

---

