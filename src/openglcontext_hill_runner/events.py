"""What happens during a run that something else may want to hear or show."""
import enum


class Event(enum.Enum):
    """What happens during a run."""

    HOP = 'hop'
    #: A hop was asked for and a hedge was in the way.
    BLOCKED = 'blocked'
    JUMP = 'jump'
    LAND = 'land'
    #: A foot of the runner's model landed.
    STEP = 'step'
    SLIDE = 'slide'
    COIN = 'coin'
    JEWEL = 'jewel'
    #: The runner hit an obstacle, and the coins of a continue begin to count down.
    HIT = 'hit'
    #: The runner is back on its feet after a hit and runs on.
    RISE = 'rise'
    #: The continue is paid for: the coins have counted down and the red clears.
    PAID = 'paid'
    #: A hit with fewer coins than a continue costs: the run is over, and the coins are kept.
    CRASH = 'crash'
