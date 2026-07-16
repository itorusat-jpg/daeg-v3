"""K1 contract: --no-task-signal (the oracle test) exists and is wired.

A real data stream has no task boundaries. If the retention number needs
notify_new_task() to survive, it is a lab number, not a product number.
This test pins the contract without downloading CIFAR: the flag exists,
run_one accepts task_signal, and the default keeps v4 behavior (signal ON).
"""
import inspect
import sys

sys.path.insert(0, "benchmarks")

import split_cifar_continual as bench  # noqa: E402


def test_run_one_accepts_task_signal_default_on():
    sig = inspect.signature(bench.run_one)
    assert "task_signal" in sig.parameters
    assert sig.parameters["task_signal"].default is True


def test_flag_is_wired_into_the_signal_gate():
    src = inspect.getsource(bench.run_one)
    # the ONLY boundary oracle hybrid_synaptic gets is this snap; the gate
    # must sit on the same line that fires it.
    assert "if task_signal and _sm is not None" in src
    main_src = inspect.getsource(bench.main)
    assert "task_signal=not args.no_task_signal" in main_src


def test_ewc_lambda_reaches_fisher_memory():
    # K3: without this, FisherMemory() ran at lambda_r_base=1.0 -- EWC's main
    # hyperparameter left at an arbitrary value = strawman baseline.
    sig = inspect.signature(bench.run_one)
    assert "ewc_lambda" in sig.parameters
    assert sig.parameters["ewc_lambda"].default == 1.0
    src = inspect.getsource(bench.run_one)
    assert "FisherMemory(lambda_r_base=ewc_lambda)" in src
    main_src = inspect.getsource(bench.main)
    assert "ewc_lambda=args.ewc_lambda" in main_src
