"""Keep the pinned Python 3.8 worker and the modern training runtime isolated."""


def prepare(*args, **kwargs):
    from .preparation import prepare as run

    return run(*args, **kwargs)


def train(*args, **kwargs):
    from .fit import train as run

    return run(*args, **kwargs)


def export(*args, **kwargs):
    from .exporter import export as run

    return run(*args, **kwargs)


def example(*args, **kwargs):
    from .synthetic import example as run

    return run(*args, **kwargs)


def cross_validate(*args, **kwargs):
    from .cpcv import cross_validate as run

    return run(*args, **kwargs)
