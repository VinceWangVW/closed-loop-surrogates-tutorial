"""Install and activate the pinned tutorial dependencies in a Colab kernel."""

import atexit
import hashlib
import importlib
from importlib import metadata
import os
from pathlib import Path
import site
import subprocess
import sys
import tempfile
import venv


# These scientific libraries can be imported by Colab or by previously run cells.
# Keep Colab's IPython and kernel infrastructure in the original environment.
SCIENTIFIC_MODULES = (
    "numpy", "scipy", "torch", "pandas", "matplotlib", "numba", "neuromancer", "cvxpy",
)


def _check_imports(env_site):
    installed = {
        dist.metadata["Name"].lower(): dist.version
        for dist in metadata.distributions(path=[str(env_site)])
    }
    missing = [name for name in SCIENTIFIC_MODULES if name not in installed]
    if missing:
        raise RuntimeError(f"The locked tutorial environment at {env_site} is missing: {', '.join(missing)}.")

    conflicts = []
    for name in SCIENTIFIC_MODULES:
        module = sys.modules.get(name)
        if module is None:
            continue
        version = vars(module).get("__version__")
        if version is None:
            try:
                version = metadata.version(name)
            except metadata.PackageNotFoundError:
                version = "unknown version"
        if str(version) != installed[name]:
            conflicts.append(f"{name} ({version} → {installed[name]})")
    return conflicts


def _use_locked_kernel(python, checkout):
    """Run subsequent Colab cells in one kernel that can import the locked packages."""
    from IPython import get_ipython
    from IPython.display import clear_output, display
    from jupyter_client import KernelManager

    shell = get_ipython()
    manager = KernelManager()
    # Colab has system-wide IPython configuration for its host kernel and extensions.
    launch = """\
from ipykernel.kernelapp import IPKernelApp

class TutorialKernelApp(IPKernelApp):
    def load_config_file(self, *args, **kwargs):
        pass

TutorialKernelApp.launch_instance()
"""
    manager.kernel_spec.argv = [str(python), "-I", "-c", launch, "-f", "{connection_file}"]
    profile = tempfile.TemporaryDirectory(prefix="cls-tutorial-kernel-")
    child_env = {
        **os.environ,
        "IPYTHONDIR": profile.name,
        "JUPYTER_NO_CONFIG": "1",
        "MPLBACKEND": "module://matplotlib_inline.backend_inline",
    }
    try:
        manager.start_kernel(cwd=str(checkout), env=child_env)
    except BaseException:
        profile.cleanup()
        raise
    client = manager.client()

    def close():
        try:
            client.stop_channels()
            manager.shutdown_kernel(now=True)
        finally:
            profile.cleanup()

    try:
        client.start_channels()
        client.wait_for_ready(timeout=60)
    except BaseException:
        close()
        raise
    atexit.register(close)

    def relay(message):
        kind, content = message["header"]["msg_type"], message["content"]
        if kind == "stream":
            stream = sys.stderr if content["name"] == "stderr" else sys.stdout
            stream.write(content["text"])
            stream.flush()
        elif kind in {"display_data", "execute_result"}:
            display(content["data"], raw=True, metadata=content.get("metadata", {}))
        elif kind == "clear_output":
            clear_output(wait=content["wait"])

    def run(source):
        try:
            reply = client.execute_interactive(source, allow_stdin=False, output_hook=relay)
        except KeyboardInterrupt:
            manager.interrupt_kernel()
            raise
        result = reply["content"]
        if result["status"] != "ok":
            raise RuntimeError("\n".join(result.get("traceback", [f"Locked kernel: {result['status']}"])))

    def forward(lines):
        return [f"_closed_loop_surrogates_run({''.join(lines)!r})\n"]

    shell.user_ns["_closed_loop_surrogates_run"] = run
    shell.input_transformers_cleanup.insert(0, forward)


def setup(checkout):
    """Activate an isolated environment in the current notebook kernel."""
    if sys.version_info[:2] != (3, 13):
        raise RuntimeError("Select a standard Python 3.13 runtime, such as Colab 2026.10, and run all.")

    checkout = Path(checkout).resolve()
    selector = checkout / "tools" / "colab_requirements.py"
    with tempfile.TemporaryDirectory() as temporary:
        lock = Path(temporary) / "requirements.txt"
        device = subprocess.check_output([sys.executable, str(selector), "--output", str(lock)], text=True).strip()
        digest = hashlib.sha256(lock.read_bytes()).hexdigest()
        env = checkout.parent / ".closed-loop-surrogates-envs" / digest
        ready = env / "ready"
        python = env / "bin" / "python"
        if not (ready.is_file() and python.is_file()):
            print(f"Installing pinned tutorial dependencies for {device}.", flush=True)
            # Colab's Python may provide pip without the ensurepip module.
            venv.EnvBuilder(with_pip=False).create(env)
            subprocess.run([sys.executable, "-m", "pip", "--python", str(python), "install", "pip"], check=True)
            subprocess.run([str(python), "-m", "pip", "install", "-r", str(lock)], check=True)
            subprocess.run([str(python), "-m", "pip", "check"], check=True)
            subprocess.run([str(python), str(selector), "--device", device, "--check"], check=True)
            ready.write_text(device + "\n")

    env_site = subprocess.check_output(
        [str(python), "-c", 'import sysconfig; print(sysconfig.get_paths()["purelib"])'],
        text=True,
    ).strip()
    conflicts = _check_imports(env_site)
    if conflicts:
        print(f"Starting an isolated tutorial kernel for: {', '.join(conflicts)}.", flush=True)
        _use_locked_kernel(python, checkout)
    else:
        site.addsitedir(env_site)
        sys.path.remove(env_site)
        sys.path.insert(0, env_site)
        importlib.invalidate_caches()
    os.chdir(checkout)
    print(f"Tutorial dependencies ready on {device}.", flush=True)
    return env
