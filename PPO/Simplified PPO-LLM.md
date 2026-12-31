# PPO for LLMs — Complete walkthrough

Imagine a pretrained large language model (LLM) that receives two prompts. The first prompt asks the model to add two numbers. The second prompt asks the model to explain gradient descent.

Assume the model generates each answer one token at a time. Each complete answer earns a reward of 1.0. How does this final reward affect the next update?

| | Example 1 | Example 2 |
|---|---|---|
| Question | What is 2 + 3? | What is gradient descent? |
| Generated answer | 2 + 3 = 5 | It updates parameters using the negative gradient. |
| Response tokens | 5 | 8 |
| Reward | 1.0 | 1.0 |

In these examples, each word, number, arithmetic symbol, and punctuation mark counts as one token. The steps follow both responses from token selection to the update of the model parameters.

The probabilities and critic values are illustrative. Step 4 shows how a KL penalty can change the reward for one token. The other calculations use only the reward for the complete response.

---

# 1. Architecture of PPO-based RLHF

PPO stands for **Proximal Policy Optimization**. PPO is a policy gradient algorithm. A common implementation uses two trainable components called the actor and the critic.

Traditional PPO for reinforcement learning from human feedback (RLHF) uses four main models.

| Model | Mathematical representation | Responsibility | Trainable |
|---|---|---|---|
| 🔵 Actor | \(\pi_\theta(a_t\mid s_t)\) | Generate tokens | Yes |
| 🟡 Critic | \(V_\phi(s_t)\) | Predict expected future reward | Yes |
| 🟢 Reward model | \(R_\psi(x,y)\) | Evaluate completed responses | Usually frozen |
| ⚪ Reference model | \(\pi_{\mathrm{ref}}(a_t\mid s_t)\) | Measure deviation from the original policy | No |

### How the four models interact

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

# 2. Architecture of the actor and critic

At each token position, the actor gives one score, or logit, for each token in its vocabulary. The critic gives one estimate of the remaining return.

## 🔵 Actor

The actor is a causal language model. Its language model head converts a hidden state into logits for the vocabulary.

```python
self.lm_head = nn.Linear(
    hidden_size,
    vocab_size,
    bias=False
)
```

## 🟡 Critic

The critic uses a transformer with a value head. The value head predicts one number for each state.

```python
self.value_head = nn.Linear(
    hidden_size,
    1
)
```

The actor and critic can share one transformer backbone. They can also use separate backbones.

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

The values below define the tensor dimensions in this example.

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

The actor implements the **policy function**.

The critic approximates the **value function**.

Neural networks represent both functions.

---

# 3. Reinforcement learning terms for LLMs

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

# 4. Step 1 — Use the policy to predict the next token

The actor receives the current state. The current state contains the prompt and the tokens that the actor already generated.

\[
h_t=\operatorname{Transformer}_\theta(s_t)
\]

The language model head converts the hidden state into a logit for each token in the vocabulary.

\[
z_t=W_{\mathrm{LM}}h_t+b
\]

Softmax converts the logits into a probability distribution.

\[
\boxed{
\pi_\theta(a_i\mid s_t)
=
\frac{e^{z_i}}
{\sum_{j=1}^{|\mathcal V|}e^{z_j}}
}
\]

The softmax denominator sums the exponential of each logit.

\[
\pi_\theta(a_i\mid s_t)
=
\frac{e^{z_i}}
{e^{z_1}+e^{z_2}+\cdots+e^{z_{|\mathcal V|}}}
\]

The sampler draws one token from this distribution. This token is the action.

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

The question is “What is 2 + 3?” Assume the model generates the prefix below. The table gives the probability of each candidate for the next token.

> 2 + 3 =

| Candidate token | Probability |
|---|---:|
| `4` | 0.20 |
| `5` | 0.40 |
| `6` | 0.30 |
| `7` | 0.10 |

The sampler draws `5` to complete the answer. The calculation below gives the log probability of this token.

\[
\log\pi_\theta(5\mid s_t)=\log(0.40)
\]

\[
=-0.9163
\]

## Example 2 — Gradient descent

The question is “What is gradient descent?” Assume the model generates the prefix below. The table gives the probabilities for the next token.

> It updates parameters using the

| Candidate token | Probability |
|---|---:|
| `negative` | 0.35 |
| `positive` | 0.15 |
| `computed` | 0.20 |
| `current` | 0.10 |
| Others | 0.20 |

The sampler draws `negative`. The model then generates `gradient` and a period. The calculation below gives the log probability of `negative`.

\[
\log\pi_\theta(\text{negative}\mid s_t)
=\log(0.35)
\]

\[
=-1.0498
\]

The rollout stores the probabilities of the sampled tokens for the PPO update.

---

# 5. Step 2 — Use the critic to estimate the return

The critic approximates the state-value function. This function gives the expected return from the current state under the policy.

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

The next equation shows the discounted rewards inside the expectation.

\[
V^\pi(s_t)=
\mathbb{E}_\pi[
r_t+\gamma r_{t+1}
+\gamma^2r_{t+2}
+\cdots
\mid s_t]
\]

The value head uses the hidden state to estimate the state value.

\[
V_\phi(s_t)=W_vh_t+b_v
\]

```python
hidden_states = critic_backbone(
    input_ids
).last_hidden_state

values = value_head(hidden_states).squeeze(-1)
```

## When does the critic calculate values?

The actor and the critic can process the same state independently.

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

The actor can first generate the complete response. The critic can then calculate all state values in one causal forward pass.

In each table, `Q` means the question for that example. Each row shows the context before the sampler draws the token in that row.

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

**The critic gives one prediction for each generated token position.**

Each prediction estimates the return from the full prefix before the sampler draws the next token.

---

# 6. Step 3 — Score the complete response

After the actor generates the full response, the evaluator scores the question and answer together.

\[
\boxed{R_\psi(x,y)}
\]

A reward can come from any of these sources.

- Human feedback.
- A learned preference reward model.
- An LLM judge.
- A deterministic verifier.
- An executable test case.

Traditional RLHF often uses pairs of answers to train a reward model. Each pair identifies which answer a reviewer prefers.

In the next equation, \(y_w\) is the preferred answer and \(y_l\) is the rejected answer.

\[
P(y_w\succ y_l\mid x)
=
\sigma(R_\psi(x,y_w)-R_\psi(x,y_l))
\]

The following equation gives the loss for training the reward model.

\[
L_{\mathrm{RM}}=
-\log\sigma(R_\psi(x,y_w)-R_\psi(x,y_l))
\]

During PPO, training usually keeps the reward model’s parameters fixed.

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

Assume the reward model gives the response a score of 1.0.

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

Only the final token receives a nonzero immediate reward. This reward is a **sparse terminal reward**.

---

# 7. Step 4 — Reference model and KL divergence

The reference model is usually a copy of the initial model that received supervised fine-tuning. Its parameters usually stay fixed during PPO.

The reference model helps limit changes to the actor’s policy while the actor learns to increase the reward.

Kullback–Leibler (KL) divergence measures how much one probability distribution differs from another. The following equation compares the actor policy with the reference policy.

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

The sum below expands the KL divergence over the actions.

\[
D_{\mathrm{KL}}=
p_1\log\frac{p_1}{q_1}
+p_2\log\frac{p_2}{q_2}
+\cdots+
p_n\log\frac{p_n}{q_n}
\]

A common method estimates the KL penalty from the log probabilities of the sampled token.

\[
r_t^{\mathrm{KL}}=
-\beta
\left(
\log\pi_{\mathrm{old}}(a_t\mid s_t)
-
\log\pi_{\mathrm{ref}}(a_t\mid s_t)
\right)
\]

The reward for each token includes the KL penalty. The reward score for the complete response contributes only at the final token.

\[
\boxed{
r_t=r_t^{\mathrm{KL}}
+\mathbb{1}_{t=T}R_\psi(x,y)
}
\]

Use the following probabilities and coefficient to calculate the penalty for `negative`.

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

### Reference policy and old policy

| | Reference policy | Old policy |
|---|---|---|
| Purpose | Regularization against original behavior | PPO probability ratio |
| During training | Usually stays fixed | Uses the actor policy from the start of each rollout batch |
| Used in | KL penalty | PPO clipping |
| What PPO needs | Usually a separate model | The log probabilities from the rollout |

The remaining numerical examples use \(\beta=0\). This value removes the KL penalty from those calculations.

---

# 8. Step 5 — Calculate return, action value, and advantage

## Return

The return is the sum of the observed rewards from the current step onward. The discount factor sets the weight of each future reward.

\[
\boxed{
G_t=\sum_{k=0}^{T-t}\gamma^k r_{t+k}
}
\]

The following equations give the token rewards and returns for Example 1.

\[
G_1=
0+\gamma(0)+\gamma^2(0)
+\gamma^3(0)+\gamma^4(1)
\]

Use \(\gamma=1\) to give each future reward its full weight.

\[
G_1=1
\]

The following equation gives the return for Example 2.

\[
G_1=
0+0+0+0+0+0+0+1=1
\]

## Action value (Q function)

The Q function gives the expected return from a state when the policy selects a specified action first.

\[
\boxed{
Q^\pi(s_t,a_t)
=
\mathbb{E}_\pi[G_t\mid s_t,a_t]
}
\]

## Value function

The value function gives the expected return from a state before the policy selects an action.

\[
\boxed{
V^\pi(s_t)=
\mathbb{E}_\pi[G_t\mid s_t]
}
\]

The value function weights each action value by the probability of that action.

\[
V^\pi(s_t)=
\sum_a\pi(a\mid s_t)Q^\pi(s_t,a)
\]

After the prefix `2 + 3 =`, only the token `5` earns a reward of 1. Multiply each possible reward by the probability of its token. Add the results.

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

A Monte Carlo estimate uses the observed return for the sampled action. Subtract the critic value from this return to estimate the advantage.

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

### Why use the critic value as a baseline?

Consider two questions.

| | Easy question | Difficult question |
|---|---:|---:|
| Expected reward | 0.95 | 0.20 |
| Received reward | 1.00 | 1.00 |
| Advantage | +0.05 | +0.80 |

Both answers earn the same reward. The answer to the difficult question exceeds its expected reward by more.

A critic that gives accurate value estimates provides a baseline. This baseline reduces variance in the policy gradient.

---

# 9. Step 6 — Calculate the temporal difference error

Monte Carlo estimation uses the full observed return after the action.

Temporal difference (TD) estimation can use critic values for two consecutive states.

The Bellman equation relates the action value to the immediate reward and the value of the next state.

\[
Q^\pi(s_t,a_t)=
\mathbb{E}
[r_t+\gamma V^\pi(s_{t+1})\mid s_t,a_t]
\]

Use the critic value of the next state to estimate the action value in one step.

\[
\hat Q_t=r_t+\gamma V_\phi(s_{t+1})
\]

Subtract the critic value of the current state from the one-step estimate. The result is the TD error.

\[
\boxed{
\delta_t=
r_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t)
}
\]

Both examples use \(\gamma=1\).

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

The next calculation uses the state before `negative` and the state after `negative`.

\[
\delta_6=0+0.85-0.55
\]

\[
=+0.30
\]

After the sampler draws `negative`, the critic value increases from 0.55 to 0.85.

---

# 10. Step 7 — Generalized Advantage Estimation (GAE)

GAE combines TD errors from the current step and later steps. The weights control the trade-off between bias and variance.

\[
\boxed{
\hat A_t^{GAE}
=
\sum_{l=0}^{T-t}
(\gamma\lambda)^l\delta_{t+l}
}
\]

The next equation expands the sum of weighted TD errors.

\[
\hat A_t=
\delta_t+
(\gamma\lambda)\delta_{t+1}
+(\gamma\lambda)^2\delta_{t+2}
+\cdots
\]

The recurrence below uses the advantage at the next position to calculate the current advantage.

\[
\boxed{
\hat A_t=
\delta_t+\gamma\lambda\hat A_{t+1}
}
\]

Both worked examples use the following settings.

\[
\gamma=1,\qquad\lambda=0.8
\]

## Example 1 — Calculate from the last token to the first

| Token | Calculation | GAE |
|---|---|---:|
| `5` | \(0.60+0.8(0)\) | 0.6000 |
| `=` | \(-0.30+0.8(0.60)\) | 0.1800 |
| `3` | \(0.20+0.8(0.18)\) | 0.3440 |
| `+` | \(0.20+0.8(0.344)\) | 0.4752 |
| `2` | \(0.10+0.8(0.4752)\) | 0.4802 |

The next equation shows every term for token `2`.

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

## Example 2 — Calculate from the last token to the first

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

The next equation shows every term for token `It`.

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

GAE calculates the advantage for the last token first. It then moves one token at a time toward the first token. Each calculation uses the next advantage. Neural network backpropagation occurs later.

### Understanding \(\lambda\)

| Lambda | Behavior |
|---|---|
| 0 | One-step TD estimation |
| 0.5 | Greater reliance on nearby TD errors |
| 0.8 | Moderate contribution from future TD errors |
| 0.95 | Common practical choice |
| 1 | Monte Carlo advantage for complete episodes |

---

# 11. Step 8 — Calculate the policy gradient

The policy gradient gives the actor a direction for its parameter update.

The objective is to maximize the expected return.

\[
J(\theta)=
\mathbb{E}_{\tau\sim\pi_\theta}[R(\tau)]
\]

The next equation writes the expectation as a sum over trajectories.

\[
J(\theta)=
\sum_\tau P_\theta(\tau)R(\tau)
\]

Differentiate the objective with respect to the actor parameters.

\[
\nabla_\theta J(\theta)=
\sum_\tau R(\tau)\nabla_\theta P_\theta(\tau)
\]

The log-derivative identity expresses the probability gradient in terms of its log gradient.

\[
\nabla_\theta P_\theta(\tau)=
P_\theta(\tau)\nabla_\theta\log P_\theta(\tau)
\]

Apply the log-derivative identity to express the policy gradient as an expectation.

\[
\nabla_\theta J(\theta)=
\mathbb{E}_\tau[
R(\tau)\nabla_\theta\log P_\theta(\tau)]
\]

An autoregressive LLM assigns a trajectory probability through the probabilities of the individual tokens.

\[
P_\theta(\tau)=
\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t)
\]

The logarithm converts the product of probabilities into a sum.

\[
\log P_\theta(\tau)=
\sum_{t=1}^{T}\log\pi_\theta(a_t\mid s_t)
\]

For the objective without discounting, use the return from each token position.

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

Use the estimated advantage to weight the gradient for each sampled token.

\[
\boxed{
\hat g=
\sum_{t=1}^{T}
\hat A_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)
}
\]

Gradient descent minimizes the following surrogate loss.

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

The training code detaches the advantage from the computation graph. The policy gradient then passes through the actor’s log probabilities.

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

A vanilla policy gradient update can change the policy by too much. This risk increases when several optimization passes use the same rollout.

PPO uses the ratio of the current policy probability to the old policy probability for each sampled token.

\[
\boxed{
\rho_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}
}
\]

Calculate the ratio from the difference between the log probabilities.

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

The objective without clipping multiplies the ratio by the advantage.

\[
L_1=\rho_t\hat A_t
\]

The clipped objective limits the ratio to the clip range before multiplication by the advantage.

\[
L_2=
\operatorname{clip}
(\rho_t,1-\epsilon,1+\epsilon)\hat A_t
\]

The PPO policy loss uses the smaller of the two objective terms.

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

Assume the following probabilities after some optimizer steps.

\[
p_{\mathrm{old}}=0.40
\]

\[
p_{\mathrm{new}}=0.60
\]

\[
A_t=0.60,\qquad\epsilon=0.2
\]

Use the ratio and the advantage to compare the two objective terms.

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

Assume the following probabilities for `negative`.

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

In both examples, the PPO objective selects the clipped term. Each sample stops contributing a policy gradient in the direction that caused clipping.

Clipping limits the incentive to continue the update in that direction. The actual probability ratio can still move outside the clip range.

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

At the start of the first pass, the current and old policies match.

\[
\pi_\theta=\pi_{\mathrm{old}}
\]

The probability ratio is 1.

\[
\rho_t=1
\]

At this point, the loss equals the negative mean of the advantages.

\[
L_{\mathrm{PPO}}=
-\frac{1}{T}\sum_t\hat A_t
\]

The table gives the mean PPO loss for each response before the first update.

| Example | Initial PPO loss |
|---|---:|
| Arithmetic | -0.415872 |
| Gradient descent | -0.249058 |

The ratio equals 1 at this point. Its gradient is nonzero because the numerator depends on the current parameters and the denominator stays fixed.

The initial PPO gradient matches the vanilla policy gradient that uses advantages as weights. The two losses have different numerical values.

---

# 13. Step 10 — Calculate the critic loss

The critic has its own objective. It learns to predict a numerical target.

Add the GAE advantage to the old critic value to calculate the target.

\[
\boxed{
\hat G_t^\lambda=
\hat A_t+V_{\mathrm{old}}(s_t)
}
\]

The critic estimates the current value of each state.

\[
V_\phi(s_t)
\]

The mean squared error measures the difference between the critic predictions and the targets.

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

The following equations show the terms in the critic loss for Example 2.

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

Backpropagation computes the gradients of the losses with respect to the neural network parameters.

Before this step, PPO collects rollout data, calculates rewards and advantages, and defines the training objectives.

## Actor gradient

The following equation gives the logit gradient on the first PPO pass without clipping.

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

The gradient has the form of a cross-entropy gradient with the advantage as its weight.

### Example 1 — Token `5`

\[
P=[0.2,0.4,0.3,0.1]
\]

\[
A_t=0.60
\]

The table shows the gradients before the mean over the sequence.

| Token | Probability | One-hot | Gradient |
|---|---:|---:|---:|
| `4` | 0.20 | 0 | +0.12 |
| `5` | 0.40 | 1 | **-0.36** |
| `6` | 0.30 | 0 | +0.18 |
| `7` | 0.10 | 0 | +0.06 |

Divide the gradient by five to average over the response.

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

The table shows the gradients before the mean over the sequence.

| Candidate | Probability | Gradient |
|---|---:|---:|
| `negative` | 0.35 | **-0.2678** |
| `positive` | 0.15 | +0.0618 |
| `computed` | 0.20 | +0.0824 |
| `current` | 0.10 | +0.0412 |
| Others combined | 0.20 | +0.0824 |

Divide the gradient by eight to average over the response.

\[
\frac{\partial L}{\partial z_{\mathrm{negative}}}
=
\frac{0.412(0.35-1)}{8}
\]

\[
\boxed{-0.033475}
\]

Gradient descent increases the logit of the sampled token in this example.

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

The next calculation gives the critic gradient for `negative`.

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

Gradient descent increases the critic prediction for this state.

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

If both models share a backbone, both losses contribute gradients to the parameters of that backbone.

If the actor and the critic use separate backbones, each loss contributes gradients to its own model.

Backpropagation can skip token sampling, the frozen reward model, the reference model, and the detached advantage calculation.

---

# 15. Step 12 — Combine the losses and update the parameters

An optional entropy bonus encourages the policy to explore other actions.

\[
H(\pi_\theta)=
-\sum_a\pi_\theta(a\mid s)
\log\pi_\theta(a\mid s)
\]

The optimizer minimizes the following combination of the policy loss, the critic loss, and the entropy bonus.

\[
\boxed{
L_{\mathrm{total}}
=
L_{\mathrm{PPO}}
+c_vL_V
-c_eH(\pi_\theta)
}
\]

The coefficients set the weight of each term.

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

The equations below show the basic updates for the actor and critic parameters.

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

In practice, an optimizer such as AdamW typically uses adaptive learning rates and estimates of gradient moments to update the parameters.

---

# 16. Complete PPO training loop

The example below shows the core PPO training loop.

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

This conceptual PyTorch example uses separate backbones and responses of equal length. It assumes the response tensors align and the helper functions are available.

A production implementation also handles padding, response masks, end-of-sequence (EOS) positions, and minibatches. It clips gradients and uses other measures to maintain numerical stability.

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

PPO can use the same rollout for several gradient updates before it collects the next rollout.

---

# 17. Training signals for incorrect answers

Assume the model receives the same two prompts. The sampler draws `7` for the sum and `positive` for the explanation. Each complete answer earns a reward of 0.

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

The same prefix can produce different training signals. The signal depends on the sampled action and the part of the trajectory that follows it.

---

# 18. PPO hyperparameters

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

The table gives example starting values. The best settings can vary with the task.

---

# 19. From supervised learning to PPO

Both methods use gradient descent to update parameters. Each method uses a different signal to assign credit to a token.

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

# 20. Formula reference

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

## Questions about the response and update

| Entity | Question it answers |
|---|---|
| 🔵 Actor | Which tokens can the model generate next? |
| Policy | What is the probability of each next token? |
| 🟡 Critic | What return does the critic expect from this prefix? |
| Value function | What is the expected return from this state? |
| 🟢 Reward model | What score does the complete response earn? |
| Reference model | How much does the current policy differ from the original policy? |
| Q function | What return can the model expect if it selects this action first? |
| Advantage | How much better or worse was this action than expected? |
| TD error | How does one transition change the estimate of the return? |
| GAE | How does PPO combine current and future TD errors? |
| Policy gradient | In which direction should training change the policy parameters? |
| PPO clipping | When does PPO stop rewarding a further change in a token probability? |
| Critic loss | How close are the critic values to their targets? |
| Backpropagation | How does each parameter contribute to the loss? |
| Optimizer | How does training update the parameters? |

PPO for RLHF uses gradient descent to update neural networks. It builds a differentiable objective from sampled actions, external rewards, and the critic’s value estimates.

External rewards can come from a function without a gradient. The advantage compares the result for the sampled action with the expected result.

After the code calculates the loss, three lines can apply the optimizer update.

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

In both examples, the evaluator gives one score to the complete answer. PPO uses that score and the critic values for the prefixes to estimate the advantage of each sampled token. The actor uses those advantages to calculate its policy gradient.

---
