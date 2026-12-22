import random
import numpy as np

N = 5
GAMMA = 0.95
ACTIONS = ["Up", "Down", "Left", "Right"]
DELTA = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}
ARROW = {"Up": "↑", "Down": "↓", "Left": "←", "Right": "→"}

def outcome_probs(action):
    return {a: (0.7 if a == action else 0.1) for a in ACTIONS}

R1_POS, R2_POS = (0, 0), (0, 4)
TERMINALS = {R1_POS, R2_POS}

def build_rewards(r1, r2):
    rew = np.zeros((N, N))
    rew[:, 0] = 2
    rew[:, 1] = 1
    rew[:, 2] = 0
    rew[:, 3] = -1
    rew[:, 4] = -2
    rew[R1_POS] = r1
    rew[R2_POS] = r2
    return rew

def move(state, direction):
    r, c = state
    dr, dc = DELTA[direction]
    nr, nc = r + dr, c + dc
    if 0 <= nr < N and 0 <= nc < N:
        return (nr, nc)
    return state

def transitions(state, action):
    return [(p, move(state, d)) for d, p in outcome_probs(action).items()]

STATES = [(r, c) for r in range(N) for c in range(N)]

def q_value(state, action, V, rew):
    return sum(p * (rew[state] + GAMMA * V[ns]) for p, ns in transitions(state, action))

def extract_policy(V, rew):
    policy = {}
    for s in STATES:
        if s in TERMINALS:
            policy[s] = "Exit"
        else:
            qs = {a: q_value(s, a, V, rew) for a in ACTIONS}
            best = max(qs.values())
            # tolerance so that numerically tied actions resolve consistently
            policy[s] = next(a for a in ACTIONS if qs[a] >= best - 1e-9)
    return policy

def value_iteration(rew, theta=1e-10):
    V = np.zeros((N, N))
    for t in TERMINALS:
        V[t] = rew[t]            # fixed terminal values
    iterations = 0
    while True:
        delta = 0.0
        newV = V.copy()
        for s in STATES:
            if s in TERMINALS:
                continue
            newV[s] = max(q_value(s, a, V, rew) for a in ACTIONS)
            delta = max(delta, abs(newV[s] - V[s]))
        V = newV
        iterations += 1
        if delta < theta:
            break
    return V, extract_policy(V, rew), iterations

def policy_evaluation(policy, rew):
    """Solve the linear system V = R + gamma * P_pi V exactly."""
    idx = {s: i for i, s in enumerate(STATES)}
    n = len(STATES)
    A = np.eye(n)
    b = np.zeros(n)
    for s in STATES:
        i = idx[s]
        if s in TERMINALS:
            b[i] = rew[s]                      # V(terminal) = reward
            continue
        b[i] = rew[s]
        for p, ns in transitions(s, policy[s]):
            A[i, idx[ns]] -= GAMMA * p
    v = np.linalg.solve(A, b)
    V = np.zeros((N, N))
    for s in STATES:
        V[s] = v[idx[s]]
    return V

def policy_iteration(rew, seed=None):
    rng = random.Random(seed)
    # random initial policy
    policy = {s: ("Exit" if s in TERMINALS else rng.choice(ACTIONS)) for s in STATES}
    initial = dict(policy)
    iterations = 0
    while True:
        V = policy_evaluation(policy, rew)
        stable = True
        for s in STATES:
            if s in TERMINALS:
                continue
            qs = {a: q_value(s, a, V, rew) for a in ACTIONS}
            best = max(qs.values())
            # keep current action if it is still (near-)optimal -> guarantees termination
            if qs[policy[s]] >= best - 1e-9:
                continue
            policy[s] = next(a for a in ACTIONS if qs[a] >= best - 1e-9)
            stable = False
        iterations += 1
        if stable:
            break
    return V, policy, iterations, initial

def print_values(V):
    for r in range(N):
        print("  " + " ".join(f"{V[r, c]:8.2f}" for c in range(N)))

def print_policy(policy):
    for r in range(N):
        row = []
        for c in range(N):
            a = policy[(r, c)]
            row.append("  EXIT " if a == "Exit" else f"   {ARROW[a]}   ")
        print("  " + " ".join(row))

def main():
    cases = [(100, 110), (10, 100), (1, 10), (10, 15)]
    for r1, r2 in cases:
        rew = build_rewards(r1, r2)
        print("=" * 62)
        print(f"R1 = {r1}, R2 = {r2}   (gamma = {GAMMA})")
        print("=" * 62)

        V, pol, it = value_iteration(rew)
        print(f"\n[Value Iteration] converged in {it} iterations")
        print("Optimal values:")
        print_values(V)
        print("Optimal policy:")
        print_policy(pol)

        Vp, polp, itp, init = policy_iteration(rew)
        print(f"\n[Policy Iteration - bonus] converged in {itp} iterations "
              f"(random initial policy)")
        print("Initial random policy:")
        print_policy(init)
        print("Final policy:")
        print_policy(polp)
        same = all(pol[s] == polp[s] for s in STATES)
        print(f"Same policy as value iteration: {same}")
        print(f"Max |V_VI - V_PI| = {np.abs(V - Vp).max():.2e}\n")

if __name__ == "__main__":
    main()
