"""Use the frozen Experiment 10 draw and original FEMM 5 procedure."""
from plan10 import args, validate
from solver8 import measure

if __name__ == '__main__':
    a = args(measure=True)
    rows = validate(a, paths=True)
    tasks = [(int(r['call']), int(r['group']), r['key']) for r in rows]
    measure(a.inputs, a.prior, a.work, 'paired', tasks, workers=a.workers, port=50900)
