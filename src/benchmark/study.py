# -*- coding: utf-8 -*-
"""A performance study: the benchmarks it measures and the series it compares.

A verification run asks what a method converges to. A performance study asks
what it costs: the same benchmarks, run once per compared series, with the
error read over compute time rather than over resolution. The series are the
only thing a study adds, and a series is a variant of the discretization, so a
study is a selection of registered benchmarks and a handful of variants.

Stated here rather than in the script that runs it, a study is something a
workflow can name, and listing one needs no CADET installation, which is what
lets a workflow enumerate its jobs before it has built anything.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Mapping, Optional, Sequence


_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')


@dataclass(frozen=True)
class Study:
    """One performance study, selectable by name from a workflow.

    Parameters
    ----------
    name : str
        Identifies the study in a workflow input and names its output
        directory, so it is restricted to the characters a file name and a
        GitHub artifact name both accept.
    select : callable
        Takes ``small_test`` and returns the registered benchmark names the
        study measures, in the order they are to be reported.
    variants : Mapping
        The compared series, by name, each a
        :data:`~src.benchmark.definition.Variant`. A study that compares
        nothing leaves this empty and measures every benchmark once.
    use_reference : bool
        Whether the series are compared against the reference solution their
        benchmarks name. A stored reference is a solution of one model, so a
        study whose series are the same model discretized differently keeps it
        and measures all of them against the one solution, which is the
        default. A study whose series change the model itself cannot: compared
        against a solution of the other model, a series would report the
        difference between the two models rather than its own discretization
        error. Such a study sets this to False, upon which every series takes
        its own finest level as its reference and so reports its own
        discretization error, at the cost of that level.
    references : Mapping
        The reference of a series, for the series that have one. A study whose
        series vary the model is a study of several models, and a stored
        solution solves one of them, so a reference belongs to a series rather
        than to all of them. Stated as ``True``, taking the reference the
        benchmark names, as a path under the data directory, or as a callable
        of the benchmark and that directory, which is what a selection needs
        whose settings do not all hand their reference to the same series. A
        series that states none, and a callable that resolves to None, have
        theirs computed from the run itself, which is the default: a reference
        is something a study may have, not something it needs.
    reference_series : str or None
        The series that makes the reference, where one has to be made: a
        benchmark that names none, or a study whose series the one it names
        does not solve. That series runs one level beyond the ones it reports
        and every series of the benchmark is measured against that level, so
        that a figure has one reference rather than one per series, each
        converging somewhere else. None takes the first series of the run,
        which is what a study whose series are one model discretized
        differently wants, since all of them converge to the same solution. A
        study whose series are models of one another has to name the one its
        figure is about, and that one then leads every run of it.
    description : str
        What the study measures, reported where it is listed.
    """

    name: str
    select: Callable[..., Sequence[str]]
    variants: Mapping[str, Any] = field(default_factory=dict)
    use_reference: bool = True
    references: Mapping[str, Any] = field(default_factory=dict)
    reference_series: Optional[str] = None
    description: str = ''

    def __post_init__(self):

        if not _NAME.match(self.name or ''):
            raise ValueError(
                "A study name must be alphanumeric, with dots, dashes and "
                "underscores, and must not start with a separator, got "
                + repr(self.name)
            )

        if not callable(self.select):
            raise ValueError(
                "Study " + self.name + " needs a callable benchmark selection"
            )

        for variant_name, variant in self.variants.items():
            if not _NAME.match(variant_name or ''):
                raise ValueError(
                    "Study " + self.name + " has a series named "
                    + repr(variant_name) + ", which a file name cannot carry"
                )
            if not callable(variant):
                raise ValueError(
                    "Series " + variant_name + " of study " + self.name
                    + " is not a function of the discretization"
                )

        for variant_name, stated in self.references.items():

            if variant_name not in self.variants:
                raise ValueError(
                    "Study " + self.name + " states a reference for "
                    + repr(variant_name) + ", which is not one of its series; "
                    "available: " + ", ".join(self.variants)
                )

            if not (stated is True or callable(stated)
                    or isinstance(stated, str)):
                raise ValueError(
                    "The reference of series " + variant_name + " of study "
                    + self.name + " is neither a path, a callable, nor True "
                    "for the one the benchmark names, got " + repr(stated)
                )

        if self.reference_series is not None:

            if self.reference_series not in self.variants:
                raise ValueError(
                    "Study " + self.name + " makes its reference with "
                    + repr(self.reference_series) + ", which is not one of its "
                    "series; available: " + ", ".join(self.variants)
                )

            if self.reference_series in self.references:
                raise ValueError(
                    "Study " + self.name + " states a reference for "
                    + repr(self.reference_series) + " and has it make one; a "
                    "series cannot be both"
                )

    def benchmark_names(self, small_test=False):
        """The benchmarks this study measures, in reporting order.

        Takes ``small_test`` because a reduced run is a different selection
        for a setting that states one, not only fewer levels of the same one.
        """

        return list(self.select(small_test))

    def reference_of(self, variant_name):
        """What a series states it is measured against, None where it is computed."""

        return self.references.get(variant_name)

    def producing_series(self, series):
        """Which of @p series makes the reference, where one has to be made.

        The series the study names, or else the first of the run that does not
        state a reference of its own, since a series that has one does not make
        another. A run of one series makes its own reference, which is what it
        did before any of this and still the only thing it can do.
        """

        if self.reference_series is not None:
            return self.reference_series

        return next((name for name in series
                     if name and name not in self.references), None)

    def variant_names(self):
        """Every compared series of this study."""

        return list(self.variants)

    def series(self, selection=None):
        """The compared series to run, optionally restricted to a selection.

        A study that compares nothing yields one nameless series, so that a
        run measuring one configuration and a run comparing several take the
        same path.

        A named reference series comes first and comes along whatever the
        selection says: it is what the others are measured against, so a run
        that left it out would have nothing to compare them to.
        """

        if not self.variants:
            return {'': None}

        selected = ([name.strip() for name in selection.split(',')
                     if name.strip()]
                    if isinstance(selection, str) else list(selection or []))

        if not selected:
            selected = list(self.variants)

        unknown = [name for name in selected if name not in self.variants]

        if unknown:
            raise KeyError(
                "Unknown series " + ", ".join(unknown) + " of study "
                + self.name + "; available: " + ", ".join(self.variants)
            )

        if self.reference_series is not None:
            selected = ([self.reference_series]
                        + [name for name in selected
                           if name != self.reference_series])

        return {name: self.variants[name] for name in selected}


_STUDIES = {}


def register(study):
    """Announces a study. Returns it, so a definition can register inline."""

    if not isinstance(study, Study):
        raise TypeError("Only a Study can be registered, got " + repr(study))

    if study.name in _STUDIES:
        raise ValueError(
            "A study named " + study.name + " is already registered; a name "
            "identifies a study in a workflow input and names its output "
            "directory, so it has to be unique"
        )

    _STUDIES[study.name] = study

    return study


def get(name):
    """The study of that name."""

    if name not in _STUDIES:
        raise KeyError(
            "No study named " + str(name) + "; available: " + ", ".join(names())
        )

    return _STUDIES[name]


def names():
    """Every registered study, in registration order."""

    return list(_STUDIES)
