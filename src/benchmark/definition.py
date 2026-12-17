# -*- coding: utf-8 -*-
"""What a benchmark is, independently of how it is run.

A benchmark of this repository is four things: a model, a discretization, a rule
for refining that discretization, and what the result is compared against. They
have so far been carried together in one dictionary per group of settings, with
one list per discretization axis (``ax_methods``, ``ax_discs``, ``par_methods``,
``par_discs``, ``rad_methods``, ``rad_discs``) held in parallel to the list of
models. A benchmark is therefore tied to the discretization axes that happened
to exist when it was written, and adding an axis means touching every runner
that passes the lists along.

Here the four are separate:

- the model carries no discretization at all,
- the baseline carries *every* discretization value, not only the refined one,
  so that a changed default in CADET-Core cannot silently move a published
  convergence curve,
- the refinement is a function of the level, so an axis is a dictionary key
  rather than a parameter of every signature in the call chain,
- the reference is stated, with ``None`` meaning the finest level.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Mapping, Optional


Discretization = dict
"""A complete discretization, addressed the way CADET's input tree is.

Keys are the groups and fields of one unit, nested as in the h5 file, for
instance ``{'unit_001': {'discretization': {'NELEM': 8, ...}}}``. Nothing here
knows what any of them mean, which is what keeps a new axis from reaching the
runner.
"""

Refinement = Callable[[Discretization, int], Discretization]
"""Maps a baseline and a level index to the discretization of that level.

Pure: it returns a new discretization and leaves the baseline untouched.
"""

Variant = Callable[[Discretization], Discretization]
"""Maps a discretization to the one of a compared series.

The same shape as a refinement step, so that comparing two linear solvers and
comparing two particle discretizations are the same mechanism.
"""


_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')


@dataclass(frozen=True)
class Benchmark:
    """One benchmark, selectable by name from a workflow.

    Parameters
    ----------
    name : str
        Identifies the benchmark in a workflow input, so it has to be unique
        and is restricted to the characters a file name and a GitHub artifact
        name both accept.
    setting_name : str or None
        Names the physical model: the prefix of the simulation files and the
        convergence json they are collected in. Several benchmarks share one,
        which is how the numerical methods of one model stay in one json, each
        as its own group. Defaults to @p name.
    file_prefix : str or None
        Prefix of the simulation files, where it has to differ from the
        setting. A file name carries the resolution and the operator, so two
        benchmarks of one setting that differ in neither, such as two
        reconstruction schemes of one finite volume operator, would otherwise
        write the same files. Defaults to the setting.
    model : Any
        Provides ``build(discretization, **model_kwargs)``, returning a CADET
        configuration. A model whose structure depends on the refinement, such
        as a nodal initial condition or a connections matrix that follows the
        radial discretization, implements this itself; every other model uses
        the default implementation.
    baseline : Discretization
        Every discretization value of the coarsest level.
    refine : Refinement
        How the discretization changes from level to level.
    n_levels : int
        Number of refinement levels of a full run.
    n_levels_full : int or None
        Number of levels of the study a benchmark is taken from, where a
        verification run cannot afford all of them. ``None``, the default, is a
        benchmark whose full run is the study. The levels a run leaves out come
        off its fine end, where its cost sits.
    extra_level_without_reference : bool
        Run one level more when no reference solution is available, since the
        finest level then serves as the reference and leaves the convergence
        table. A benchmark that measures what a method costs to reach an error
        sets this: the levels it reports are the point of it, and one of them
        going to the reference would shorten the comparison.
    reference : str, callable or None
        The reference solution: a path relative to the data directory, or a
        callable taking that directory and returning a loaded solution or
        ``None``. It is one of those rather than a loaded solution so that a
        benchmark can be defined and listed without a CADET installation, which
        is what lets a workflow enumerate its jobs before it builds anything.
        A callable covers a setting whose reference is looked up rather than
        named, such as one analytical solution serving every method of a
        geometry. ``None``, and a callable that resolves to ``None``, take the
        finest level as the reference and drop it from the convergence table,
        which is why that case costs one level.
    transport_model : str
        Which transport model the error is computed for. Stated rather than
        read out of the name: post-processing recovers it with a regular
        expression over the model name otherwise, which silently makes every
        benchmark name carry it.
    n_comp : int
        Number of components, stated for the same reason.
    n_bound : int or None
        Number of bound states, defaulting to one per component.
    model_kwargs : Mapping
        Passed to ``model.build``.
    n_levels_small : int
        Number of levels of a ``small_test`` run. A level count is not something
        anyone should have to remember per benchmark, so the run picks between
        the two with one flag rather than taking a count.
    which : str
        Solution the error is computed on: ``'outlet'``, ``'bulk'``,
        ``'radial_outlet'``, ``'outlet_port_000'``, a sensitivity and so on.
        Interpreted by the error computation, which is why it is not a closed
        set here.
    unit_id : str
        Unit the refinement applies to.
    solution_unit_id : str or None
        Unit the solution is read from, defaulting to the refined one. A 2D
        column is refined in the column unit and read at one of the outlet
        units its radial resolution brings along, so the two part ways there.
    include_sens : bool
        Whether the sensitivities of the configuration are run and compared.
    skip_failed : bool
        Leave a level whose simulation fails out of the results instead of
        failing the run. For a study that goes to the limits of the time
        integration; a verification has to fail, which is the default.
    """

    name: str
    model: Any
    baseline: Discretization
    refine: Refinement
    n_levels: int
    reference: Optional[str]
    transport_model: str
    n_comp: int
    n_bound: Optional[int] = None
    setting_name: Optional[str] = None
    file_prefix: Optional[str] = None
    model_kwargs: Mapping[str, Any] = field(default_factory=dict)
    n_levels_small: int = 3
    n_levels_full: Optional[int] = None
    extra_level_without_reference: bool = False
    which: str = 'outlet'
    unit_id: str = '001'
    solution_unit_id: Optional[str] = None
    include_sens: bool = False
    skip_failed: bool = False

    def __post_init__(self):

        if not _NAME.match(self.name or ''):
            raise ValueError(
                "A benchmark name must be alphanumeric, with dots, dashes and "
                "underscores, and must not start with a separator, got "
                + repr(self.name)
            )

        if self.setting_name is not None and not _NAME.match(self.setting_name):
            raise ValueError(
                "A setting name must be alphanumeric, with dots, dashes and "
                "underscores, and must not start with a separator, got "
                + repr(self.setting_name)
            )

        if self.file_prefix is not None and not _NAME.match(self.file_prefix):
            raise ValueError(
                "A file prefix must be alphanumeric, with dots, dashes and "
                "underscores, and must not start with a separator, got "
                + repr(self.file_prefix)
            )

        if not isinstance(self.baseline, dict) or not self.baseline:
            raise ValueError(
                "Benchmark " + self.name + " needs a baseline discretization"
            )

        if not callable(self.refine):
            raise ValueError(
                "Benchmark " + self.name + " needs a callable refinement"
            )

        if not isinstance(self.transport_model, str) or not self.transport_model:
            raise ValueError(
                "Benchmark " + self.name + " has to state its transport model"
            )

        for attribute in ('n_comp', 'n_bound'):
            count = getattr(self, attribute)
            if attribute == 'n_bound' and count is None:
                continue
            if not isinstance(count, int) or count < 0:
                raise ValueError(
                    "Benchmark " + self.name + " needs a non negative "
                    + attribute + ", got " + repr(count)
                )

        if self.n_comp < 1:
            raise ValueError(
                "Benchmark " + self.name + " needs at least one component"
            )

        if not isinstance(self.which, str) or not self.which:
            raise ValueError(
                "Benchmark " + self.name + " has to name the solution the "
                "error is computed on, got " + repr(self.which)
            )

        minimum = 3 if self.uses_finest_as_reference else 2

        for attribute in ('n_levels', 'n_levels_small', 'n_levels_full'):
            levels = getattr(self, attribute)
            if levels is None and attribute == 'n_levels_full':
                continue
            if not isinstance(levels, int) or levels < minimum:
                raise ValueError(
                    "Benchmark " + self.name + " needs at least "
                    + str(minimum) + " levels in " + attribute
                    + (" to compute an order of convergence against its own "
                       "finest level" if self.uses_finest_as_reference
                       else " to compute an order of convergence")
                    + ", got " + repr(levels)
                )

        if self.n_levels_small > self.n_levels:
            raise ValueError(
                "Benchmark " + self.name + " has a small run of "
                + str(self.n_levels_small) + " levels, which is longer than its "
                "full run of " + str(self.n_levels)
            )

        if self.n_levels_full is not None and self.n_levels_full < self.n_levels:
            raise ValueError(
                "Benchmark " + self.name + " runs " + str(self.n_levels)
                + " levels of a study of " + str(self.n_levels_full)
            )

    @property
    def solution_unit(self) -> str:
        """The unit the solution is read from."""

        return (self.unit_id if self.solution_unit_id is None
                else self.solution_unit_id)

    @property
    def setting(self) -> str:
        """The physical model's name, which several benchmarks can share."""

        return self.name if self.setting_name is None else self.setting_name

    @property
    def files(self) -> str:
        """The prefix the simulation files are written under."""

        return self.setting if self.file_prefix is None else self.file_prefix

    @property
    def uses_finest_as_reference(self) -> bool:
        """Whether the finest level may serve as the reference and leave the EOC.

        A looked up reference is only known once the data directory is at hand,
        so a benchmark that looks one up has to be able to afford the level.
        """

        return self.reference is None or callable(self.reference)

    @property
    def bound_states(self) -> int:
        """Number of bound states, one per component unless stated."""

        return self.n_comp if self.n_bound is None else self.n_bound

    def levels(self, small_test: bool = False, full_refinement: bool = False,
               has_reference: bool = True) -> int:
        """Number of refinement levels of a full or a reduced run."""

        if small_test:
            count = self.n_levels_small
        elif full_refinement and self.n_levels_full is not None:
            count = self.n_levels_full
        else:
            count = self.n_levels

        if self.extra_level_without_reference and not has_reference:
            count += 1

        return count
