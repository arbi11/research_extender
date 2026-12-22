"""Replay all paths and regenerate the private shortlists with the offline kit."""
from validate import audit_kit
from study import setup

if __name__=='__main__':
    audit_kit(setup())
