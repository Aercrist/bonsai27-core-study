"""Place and route one design with OpenROAD-flow-scripts (ASAP7) inside Docker.

    python flow/orfs.py <tag> <top> <clock_ps> <source.sv> [<source.sv> ...]

Needs a running Docker daemon and the image `openroad/orfs` (tools/bootstrap.sh starts and pulls
both). Work files go to $BONSAI_SCRATCH/orfs_work/<tag> (default ~/scratch/bonsai), never
into the repo. A finished run is reused while its sources and constraints are unchanged.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

SCRATCH = pathlib.Path(os.environ.get("BONSAI_SCRATCH", pathlib.Path.home() / "scratch" / "bonsai"))
WORK = SCRATCH / "orfs_work"
IMAGE = os.environ.get("BONSAI_ORFS_IMAGE", "openroad/orfs:latest")
PLATFORM = "asap7"
PLATFORM_DIR = f"/OpenROAD-flow-scripts/flow/platforms/{PLATFORM}"
CORNER = "TC"  # the platform's typical corner: RVT cells, TT libraries

CONFIG = """export PLATFORM = {platform}
export DESIGN_NAME = {top}
export DESIGN_NICKNAME = {tag}
export VERILOG_FILES = {files}
export SDC_FILE = /work/constraint.sdc
export CORNER = {corner}
export CORE_UTILIZATION = {util}
export CORE_ASPECT_RATIO = 1
export CORE_MARGIN = 1
export PLACE_DENSITY = {density}
"""

# Inputs and outputs get a fifth of the period outside the block, as in the Inkling 2 study.
SDC = """current_design {top}
set clk_period {period}
create_clock -name clk -period $clk_period [get_ports clk]
set_input_delay  [expr {{0.2 * $clk_period}}] -clock clk [all_inputs -no_clocks]
set_output_delay [expr {{0.2 * $clk_period}}] -clock clk [all_outputs]
"""


def docker_ok() -> bool:
    """True if the Docker daemon answers and holds the ORFS image."""
    try:
        return subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


def in_container(work: pathlib.Path, script: str, timeout: int = 14400, name: str | None = None) -> subprocess.CompletedProcess:
    """Run a shell script in the ORFS image with `work` mounted at /work. A container with a `name`
    is killed when the timeout passes; without a name only the wait for it ends."""
    try:
        return subprocess.run(
            ["docker", "run", "--rm", *(["--name", name] if name else []), "-v", f"{work}:/work", IMAGE, "bash", "-lc",
             "cd /OpenROAD-flow-scripts && source ./env.sh >/dev/null 2>&1; " + script],
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        if name:
            subprocess.run(["docker", "kill", name], capture_output=True)
        raise


def stage_dir(tag: str, kind: str) -> pathlib.Path:
    """The directory ORFS writes `kind` (results, logs, reports, objects) of a run to."""
    return WORK / tag / "out" / kind / PLATFORM / tag / "base"


def run_flow(tag: str, top: str, sources: list, period_ps: float, cores: int = 2, util: int = 50,
             density: float = 0.60, extra: str = "", timeout: int | None = None) -> pathlib.Path:
    """Synthesis, floorplan, placement, clock tree, routing and the final report of one design.
    Returns the work directory; raises if the flow did not finish. `extra` is appended to config.mk
    (nothing by default). With a `timeout` in seconds the flow is stopped when it runs longer; the
    work directory then holds the logs up to that point and flow_stopped.txt."""
    work = WORK / tag
    done = stage_dir(tag, "results") / "6_final.v"
    sources = [pathlib.Path(f) for f in sources]
    inputs = {work / "rtl" / f.name: f.read_bytes() for f in sources}
    inputs[work / "config.mk"] = CONFIG.format(
        platform=PLATFORM, top=top, tag=tag, files=" ".join(f"/work/rtl/{f.name}" for f in sources), corner=CORNER,
        util=util, density=density).encode() + extra.encode()
    inputs[work / "constraint.sdc"] = SDC.format(top=top, period=float(period_ps)).encode()
    same = all(path.exists() and path.read_bytes() == data for path, data in inputs.items())
    if done.exists() and same:      # a finished run of exactly these sources and constraints
        return work
    if same and (work / "flow_stopped.txt").exists():   # stopped by its time limit before: not started again
        raise RuntimeError(f"ORFS flow for {tag} was stopped by its time limit in an earlier call: "
                           f"{(work / 'flow_stopped.txt').read_text().strip()}; see {work}/flow.log")
    if not docker_ok():
        raise RuntimeError(f"Docker daemon or image {IMAGE} not available (tools/bootstrap.sh)")
    if work.exists():
        shutil.rmtree(work)
    (work / "rtl").mkdir(parents=True)
    for path, data in inputs.items():
        path.write_bytes(data)
    t0 = time.time()
    script = (f"cd flow && make DESIGN_CONFIG=/work/config.mk WORK_HOME=/work/out NUM_CORES={cores} "
              f"> /work/flow.log 2>&1; echo exit=$? >> /work/flow.log; chmod -R a+rwX /work")
    if timeout is None:
        r = in_container(work, script)
    else:
        try:
            r = in_container(work, script, timeout=timeout, name=f"flow_{tag}")
        except subprocess.TimeoutExpired:
            in_container(work, "chmod -R a+rwX /work")
            (work / "flow_stopped.txt").write_text(f"stopped after {time.time() - t0:.0f} s (limit {timeout} s)\n")
            raise RuntimeError(f"ORFS flow for {tag} stopped after {timeout} s: see {work}/flow.log") from None
    (work / "flow_seconds.txt").write_text(f"{time.time() - t0:.0f}\n")
    if not done.exists():
        raise RuntimeError(f"ORFS flow failed for {tag}: see {work}/flow.log\n{r.stderr[-2000:]}")
    return work


def versions() -> dict:
    """The image and the tools inside it, as they report themselves."""
    def inspect(fmt: str) -> str:
        return subprocess.run(["docker", "image", "inspect", IMAGE, "--format", fmt], capture_output=True, text=True).stdout.strip()
    r = subprocess.run(
        ["docker", "run", "--rm", IMAGE, "bash", "-lc",
         "cd /OpenROAD-flow-scripts && source ./env.sh >/dev/null 2>&1; yosys -V; echo \"openroad $(openroad -version)\"; "
         "echo 'puts \"opensta [sta::version]\"' > /tmp/v.tcl; openroad -no_init -exit /tmp/v.tcl 2>&1 | grep '^opensta'"],
        capture_output=True, text=True).stdout.splitlines()
    pick = lambda prefix: next((x.strip() for x in r if x.startswith(prefix)), "not found")  # noqa: E731
    return {"orfs_image": IMAGE, "orfs_image_digest": inspect("{{if .RepoDigests}}{{index .RepoDigests 0}}{{else}}{{.Id}}{{end}}"),
            "orfs_image_created": inspect("{{.Created}}"), "yosys": pick("Yosys"),
            "openroad_version_reported": pick("openroad").removeprefix("openroad").strip(),
            "opensta": pick("opensta").removeprefix("opensta").strip(), "platform": PLATFORM, "corner": CORNER}


if __name__ == "__main__":
    tag, top, period, sources = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4:]
    run_flow(tag, top, sources, period)
    rep = json.loads((stage_dir(tag, "logs") / "6_report.json").read_text())
    for k in sorted(rep):
        if any(s in k for s in ("instance__area", "instance__count", "timing__setup__ws", "power__total", "timing__fmax")):
            print(k, rep[k])
