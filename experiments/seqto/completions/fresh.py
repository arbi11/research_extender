"""One new PPO stream for s2 at each excitation, with ordinary request accounting."""
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'prospective'))
import generate

FRESH = 20261223


def main():
    args = generate.parser().parse_args()
    generate.setup(args)
    # The earlier generator terminates a play at 180 iron and counts at most
    # K full masks. With K = budget, every distinct full request is charged.
    # Full labels are unnecessary for later actions and can be evaluated later.
    generate.K = generate.BUDGET
    with mp.get_context('fork').Pool(min(args.workers, 3)) as pool:
        jobs = [(args, 2, at, FRESH) for at in generate.LEVELS]
        for result in pool.imap_unordered(generate.generate, jobs):
            print(result, flush=True)


if __name__ == '__main__':
    main()
