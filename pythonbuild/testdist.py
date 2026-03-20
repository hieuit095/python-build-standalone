# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

import argparse
import concurrent.futures
import dataclasses
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import junitparser

from .cpython import (
    TEST_ANNOTATION_HARNESS_SKIP,
    TEST_ANNOTATION_MODULE_EXCLUDE,
    TEST_ANNOTATION_TEST_FAILURE,
    TEST_ANNOTATION_PROFILING_EXCLUDE,
    TEST_ANNOTATION_PROFILING_SKIP,
    TestAnnotation,
    meets_python_minimum_version,
)
from .utils import extract_python_archive

# Tests in the standard library that are slow.
#
# Roughly in order from slowest to fastest.
STDLIB_SLOW_TESTS = [
    "test_subprocess",
    "test_signal",
    "test_socket",
    "test.test_multiprocessing_spawn.test_processes",
    "test.test_multiprocessing_forkserver.test_processes",
    "test_regrtest",
    "test.test_concurrent_futures.test_process_pool",
    "test_tarfile",
    "test_socket",
    "test_remote_pdb",
    "test_threading",
    "test.test_concurrent_futures.test_as_completed",
    "test.test_multiprocessing_spawn.test_misc",
    "test.test_asyncio.test_tasks",
    "test_zipfile",
    "test_pickle",
]

# Maximum wall run time of a single test before timing it out.
TIMEOUT_SECONDS = 300


def run_dist_python(
    dist_root: Path,
    python_info,
    args: list[str],
    extra_env: Optional[dict[str, str]] = None,
    log_exec=False,
    **runargs,
) -> subprocess.CompletedProcess[str]:
    """Runs a `python` process from an extracted PBS distribution.

    This function attempts to isolate the spawned interpreter from any
    external interference (PYTHON* environment variables), etc.
    """
    env = dict(os.environ)

    # Wipe PYTHON environment variables.
    for k in env:
        if k.startswith("PYTHON"):
            del env[k]

    if extra_env:
        env.update(extra_env)

    all_args = [str(dist_root / python_info["python_exe"])] + args

    if log_exec:
        print(f"executing: {shlex.join(all_args)}")

    return subprocess.run(
        all_args,
        cwd=dist_root,
        env=env,
        **runargs,
    )


def run_custom_unittests(pbs_source_dir: Path, dist_root: Path, python_info) -> int:
    """Runs custom PBS unittests against a distribution."""

    args = [
        "-m",
        "unittest",
        "pythonbuild.disttests",
    ]

    env = {
        "PYTHONPATH": str(pbs_source_dir),
        "TARGET_TRIPLE": python_info["target_triple"],
        "BUILD_OPTIONS": python_info["build_options"],
    }

    res = run_dist_python(dist_root, python_info, args, env, stderr=subprocess.STDOUT)

    return res.returncode


def run_stdlib_tests(
    dist_root: Path,
    python_info,
    skip_main=False,
    verbose_expected_failures=False,
    raw_harness_args: Optional[list[str]] = None,
) -> int:
    """Run Python stdlib tests for a PBS distribution.

    The passed path is the `python` directory from the extracted distribution
    archive.
    """

    dist_name = f"cpython-{python_info['python_version']}-{python_info['build_options']}-{python_info['target_triple']}"

    stdlib_test_annotations_path = dist_root / "build" / "stdlib-test-annotations.json"

    with stdlib_test_annotations_path.open("r", encoding="utf-8") as fh:
        annotations = json.load(fh)

    expect_failures = set()
    module_excludes = set()
    intermittent = set()
    dont_verify = set()

    for raw_annotation in annotations:
        annotation = TestAnnotation(**raw_annotation)

        name = annotation.name
        flavor = annotation.flavor
        reason = annotation.reason

        if flavor == TEST_ANNOTATION_HARNESS_SKIP:
            print(f"not running the stdlib test harness: {reason}")

            # Add a GitHub Actions annotation to improve observability of this scenario.

            if "CI" in os.environ:
                print(
                    f"::notice title={dist_name} stdlib test harness skipped::{reason}"
                )

            return 0

        elif flavor == TEST_ANNOTATION_MODULE_EXCLUDE:
            print(f"excluding module {name}: {reason}")
            module_excludes.add(name)
            continue

        elif flavor == TEST_ANNOTATION_TEST_FAILURE:
            print(f"expected test failure {name}: {reason}")
            expect_failures.add(name)

            if annotation.intermittent_test_failure:
                intermittent.add(name)
            if annotation.dont_verify:
                dont_verify.add(name)

        elif flavor == "profiling-exclude":
            print(f"profiling exclude module ignored {name}")
            continue

        elif flavor == "profiling-skip":
            print(f"profiling skip test ignored {name}")

            continue

        else:
            raise Exception(f"unhandled test annotation flavor: {flavor}")

    base_args = [
        "-u",
        "-W",
        "default",
        "-bb",
        "-E",
        "-m",
        "test",
    ]

    args = list(base_args)

    if raw_harness_args:
        args.extend(raw_harness_args)
    else:
        args.extend(
            [
                # Display test output on failure. Makes it easier to debug failures.
                "-W",
                # Re-run failed tests in verbose mode to aid debugging.
                "-w",
                # Make order non-deterministic to help flush out failures.
                "--randomize",
                # Run tests in parallel using all available CPUs.
                "-j",
                "0",
                # Force abort tests taking too long to execute. This can prevent
                # some runaway tests in CI.
                "--timeout",
                str(TIMEOUT_SECONDS),
                # Print slowest tests to make it easier to audit our slow tests list.
                "-o",
            ]
        )

        # 3.14 added a test harness feature to prioritize running tests. Prioritize
        # running slow tests first to mitigate long poles slowing down harness execution.
        if meets_python_minimum_version(python_info["python_version"], "3.14"):
            args.extend(["--prioritize", ",".join(STDLIB_SLOW_TESTS)])

        for test_name in sorted(expect_failures):
            args.extend(["--ignore", test_name])

        if module_excludes:
            # --exclude is a boolean argument that changes positional arguments to
            # denotes excludes. As of at least 3.15 there doesn't appear to be a
            # way to select tests to run via positional arguments while also
            # excluding certain modules from being loaded.
            args.append("--exclude")
            args.extend(sorted(module_excludes))

    codes = []

    if not skip_main:
        codes.append(
            run_dist_python(dist_root, python_info, args, log_exec=True).returncode
        )
        if codes[-1] != 0:
            print(f"main test harness failed ({codes[-1]})")
        else:
            print("main test harness passed")
    else:
        print("main test harness skipped")

    if not raw_harness_args:
        codes.extend(
            _run_stdlib_expected_failures(
                dist_root,
                python_info,
                base_args,
                expect_failures,
                intermittent,
                dont_verify,
                verbose_expected_failures=verbose_expected_failures,
            )
        )

    if any(code != 0 for code in codes):
        return 1
    else:
        return 0


def _run_stdlib_expected_failures(
    dist_root: Path,
    python_info,
    base_args: list[str],
    expect_failures: set[str],
    intermittent: set[str],
    dont_verify: set[str],
    verbose_expected_failures: bool,
) -> list[int]:
    # Run ignored / expected failures tests and verify they actually fail.
    unexpected_tests: set[str] = set()
    codes = []

    with concurrent.futures.ThreadPoolExecutor() as executor:
        fs = []

        for test_name in sorted(expect_failures):
            fs.append(
                executor.submit(
                    _check_stdlib_expected_failure,
                    dist_root,
                    python_info,
                    base_args,
                    test_name,
                    test_name in intermittent,
                    test_name in dont_verify,
                )
            )

        for i, f in enumerate(concurrent.futures.as_completed(fs)):
            res: ExpectedFailureResult = f.result()

            if res.unexpected:
                unexpected_tests.add(res.test_name)
                codes.append(1)
            else:
                codes.append(0)

            unexpected_suffix = ""
            if len(unexpected_tests) > 0:
                unexpected_suffix = f"/{len(unexpected_tests)}"

            print(
                f"[{i + 1}/{len(expect_failures)}{unexpected_suffix}] verifying {res.test_name} fails... {res.status}"
            )

            print_output = False

            # Show output if we opted into verbose failures.
            if verbose_expected_failures and res.code != 0:
                print_output = True

            # Show output if test failed and this is a dont-verify test (helps
            # with debugging).
            if res.code != 0 and res.dont_verify:
                print_output = True

            if print_output:
                print(res.output.decode("utf-8", errors="ignore"))

    if unexpected_tests:
        print("unexpected test results:")
        for t in sorted(unexpected_tests):
            print(t)

    return codes


@dataclasses.dataclass
class ExpectedFailureResult:
    test_name: str
    code: int
    output: bytes
    status: str
    unexpected: bool
    intermittent: bool
    dont_verify: bool
    junit: Optional[junitparser.JUnitXml]


def _check_stdlib_expected_failure(
    dist_root: Path,
    python_info,
    base_args: list[str],
    test_name: str,
    intermittent: bool,
    dont_verify: bool,
) -> ExpectedFailureResult:
    args = list(base_args)

    args.extend(
        [
            "-v",
            "--timeout",
            str(TIMEOUT_SECONDS),
        ]
    )

    # Always provide the test_* name as a positional argument to limit
    # which tests are loaded. Otherwise we load all test files and incur
    # substantial overhead.
    parts = test_name.split(".")
    if parts[0] == "test":
        args.extend(["-m", test_name, parts[1]])
    else:
        args.append(test_name)

    with tempfile.TemporaryDirectory() as td:
        junit_path = Path(td) / "junit.xml"
        args.extend(["--junit-xml", str(junit_path)])

        res = run_dist_python(dist_root, python_info, args, capture_output=True)

        try:
            junit = junitparser.JUnitXml.fromfile(str(junit_path))
        except FileNotFoundError:
            junit = None

    unexpected = False
    if res.returncode != 0:
        status = "yes"
        # If we print failing output here, GitHub Actions can sniff the
        # output and convert to a failing test annotation, which is semantically
        # incorrect. While it can be useful to print failing test details to aid
        # debugging, we don't do it here because of the undesirable CI effects.
    elif intermittent:
        status = "no (intermittent pass allowed)"
    elif dont_verify:
        status = "no (ignoring pass per dont-verify annotation)"
    else:
        status = "no (unexpected pass)"
        unexpected = True

    return ExpectedFailureResult(
        test_name,
        res.returncode,
        res.stdout,  # type: ignore
        status,
        unexpected,
        intermittent,
        dont_verify,
        junit=junit,
    )


def main(pbs_source_dir: Path, raw_args: list[str]) -> int:
    """test-distribution.py functionality."""

    parser = argparse.ArgumentParser(
        description="""
        Runs unit tests against a Python distribution.
        
        By default, this executes custom PBS unit tests. The unittests from
        the distribution's Python standard library can be ran by adding --stdlib.
        
        By default, the stdlib test harness is run with opinionated behavior
        where we automatically exclude running tests annotated as failing followed
        by running each of these annotated tests in isolation to validate their
        test annotations. e.g. we validate that failures actually fail.
        
        If arguments are passed after a `--` separator argument, the execution
        behavior changes to a proxy to the stdlib test harness and arguments passed
        after `--` are passed directly to `python -m test`, allowing you to invoke
        the stdlib test harness with arbitrary arguments.
        
        The --stdlib-no-main (implies --stdlib) can be used to just run annotated
        test failures. This can be useful for debugging these tests.
        """
    )

    parser.add_argument(
        "--stdlib",
        action="store_true",
        help="Run the stdlib test harness",
    )
    parser.add_argument(
        "--stdlib-no-main",
        action="store_true",
        help="Skip running the main invocation of the stdlib test harness - only failures will be processed",
    )
    parser.add_argument(
        "--verbose-expected-failures",
        action="store_true",
        help="Print details of tests that failed expectedly (helps with debugging failures)",
    )
    parser.add_argument(
        "dist",
        nargs=1,
        help="Path to distribution to test",
    )
    parser.add_argument(
        "stdlib_harness_args",
        nargs=argparse.REMAINDER,
        help="Raw arguments to pass to the stdlib test harness",
    )

    args = parser.parse_args(raw_args)

    if args.stdlib_no_main:
        args.stdlib = True

    dist_path_raw = Path(args.dist[0])

    td = None
    try:
        if dist_path_raw.is_file():
            td = tempfile.TemporaryDirectory()
            dist_path = extract_python_archive(dist_path_raw, Path(td.name))
        else:
            dist_path = dist_path_raw

        python_json = dist_path / "PYTHON.json"

        with python_json.open("r", encoding="utf-8") as fh:
            python_info = json.load(fh)

        codes = []

        codes.append(run_custom_unittests(pbs_source_dir, dist_path, python_info))

        if args.stdlib:
            codes.append(
                run_stdlib_tests(
                    dist_path,
                    python_info,
                    skip_main=args.stdlib_no_main,
                    verbose_expected_failures=args.verbose_expected_failures,
                    raw_harness_args=args.stdlib_harness_args,
                )
            )

        if len(codes) == 0:
            print("no tests run")
            return 1

        if any(code != 0 for code in codes):
            return 1

        return 0

    finally:
        if td:
            td.cleanup()
