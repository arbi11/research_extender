"""Refit all JEPA encoders. A worker trains one family, three seeds."""
import argparse
from pathlib import Path
from folds import checked, masks, FAMILIES, SEEDS
from learn import learn


def train(data,fits,family):
    fold=checked(data,family)
    out=fits/family
    out.mkdir(parents=True)
    X=masks(fold['pool'])
    for seed in SEEDS:
        learn(X,fold['moves'],seed,out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--fits',type=Path,required=True)
    p.add_argument('--family',choices=FAMILIES,required=True)
    train(**vars(p.parse_args()))
