"""v2 self-review: why does nearest neighbour succeed more often WITH keypoint noise?

Hypothesis: the nearest-neighbour policy is deterministic, so in a state it has seen before it returns the
same chunk and can lock into a loop where the pusher stops moving; noise varies the lookup and breaks
the loop. Measured on the first 60 dev starts at k = 1: an episode is "stuck" if it fails and the pusher
moves less than 5 px in total over its last 50 steps.

  python -m replan.nn_noise_check     # writes results/v2/nn_noise_check.json
"""
import numpy as np

from replan import load_config, run_metadata, write_json
from replan.evaluate import policy_factory
from replan.rollout import make_env, run_episode


class PusherTrace:
    """Wraps the environment and records the pusher position after every step."""

    def __init__(self, env):
        self.env, self.pos = env, []

    def reset(self, **kw):
        self.pos = []
        return self.env.reset(**kw)

    def step(self, a):
        out = self.env.step(a)
        self.pos.append(np.array(out[0]["agent_pos"]))
        return out

    def render(self):
        return self.env.render()


def main(n_starts=60, k=1):
    cfg = load_config()
    env = PusherTrace(make_env())
    out = {}
    for policy in ["nn", "flow"]:
        for noise in [0, 5]:
            policy_for_seed = policy_factory(policy, 0, cfg)
            stuck = success = 0
            for s in range(n_starts):
                row = run_episode(env, policy_for_seed(s), s, k, noise, cfg["eval"]["max_steps"])
                success += row["success"]
                if not row["success"]:
                    p = np.array(env.pos[-50:])
                    stuck += np.linalg.norm(np.diff(p, axis=0), axis=1).sum() < 5
            out[f"{policy}_noise{noise}"] = {"starts": n_starts, "successes": int(success), "stuck_failures": int(stuck)}
            print(policy, noise, out[f"{policy}_noise{noise}"], flush=True)
    write_json("results/v2/nn_noise_check.json", {"k": k, "training_seed": 0, "results": out, "meta": run_metadata(cfg)})


if __name__ == "__main__":
    main()
