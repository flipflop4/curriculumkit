"""Tool-use adapters: synthetic calculator, sandboxed shell, and HTTP API.

Each adapter exposes an environment-like interaction surface (observation,
action, reward) but presents it through the curriculum ``Sample`` contract
so the default classification trainer can drive learning end-to-end.

Framing
-------
All three adapters use *classification framing*: the agent picks one
discrete action index per sample, and the supervised target is the
oracle's correct action index. The ``tool_use_reward`` metric reruns the
predicted action against the live tool to score real behaviour. This
keeps training cheap and parallelisable while preserving an honest
end-to-end execution check at evaluation time.

Networking
----------
The HTTP adapter binds an ``http.server`` to ``127.0.0.1`` on an
ephemeral port. No off-host networking is performed.
"""
from __future__ import annotations

import http.server
import json
import os
import shutil
import socketserver
import subprocess
import tempfile
import threading
import urllib.parse
import urllib.request
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate

from adapters.base import BaseAdapter, Sample


def _collate_tooluse_samples(batch: list[dict]) -> dict:
    """Stack tooluse observations/targets; keep metadata as a list of dicts.

    ``Sample.as_dict()`` includes ``next_observation=None`` which the
    default collate can't stack; metadata is a heterogeneous dict that
    must not be collated either.
    """
    return {
        "observation": default_collate([sample["observation"] for sample in batch]),
        "target": default_collate([sample["target"] for sample in batch]),
        "metadata": [sample["metadata"] for sample in batch],
        "reward": default_collate([sample.get("reward", 0.0) for sample in batch]),
        "done": default_collate([sample.get("done", False) for sample in batch]),
        "next_observation": None,
    }


# ---------------------------------------------------------------------------
# Tokenizer (shared, tiny built-in vocab)
# ---------------------------------------------------------------------------

_VOCAB_CHARS = (
    list("0123456789")
    + list(" +-*/=?,.;:")
    + list("abcdefghijklmnopqrstuvwxyz")
    + list("/_-")
)


def _build_vocab() -> dict[str, int]:
    vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1}
    for char in _VOCAB_CHARS:
        if char not in vocab:
            vocab[char] = len(vocab)
    return vocab


TOOLUSE_VOCAB: dict[str, int] = _build_vocab()
TOOLUSE_VOCAB_SIZE: int = len(TOOLUSE_VOCAB)


def tokenize(text: str, length: int) -> torch.Tensor:
    """Lower-case, char-tokenize ``text`` to a fixed ``length`` long tensor."""
    text = text.lower()
    ids = [TOOLUSE_VOCAB.get(ch, TOOLUSE_VOCAB["<unk>"]) for ch in text[:length]]
    if len(ids) < length:
        ids.extend([TOOLUSE_VOCAB["<pad>"]] * (length - len(ids)))
    return torch.tensor(ids, dtype=torch.long)


# ---------------------------------------------------------------------------
# 1. Calculator adapter
# ---------------------------------------------------------------------------


_CALCULATOR_OBS_LEN = 16
_CALCULATOR_NUM_CLASSES = 100  # answers in 0..99 (a+b with a,b in 0..9 for `+` already fits)


def _calculator_eval(a: int, op: str, b: int) -> int:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    raise ValueError(f"Unsupported op: {op}")


def _calculator_problem(rng: torch.Generator) -> tuple[str, int, str, int, int]:
    """Produce a random arithmetic problem and its answer.

    Returns ``(prompt, a, op, b, answer)`` with ``answer`` clamped into the
    classification range (0..99) so the synthetic dataset is fully covered
    by the model's softmax head.
    """
    while True:
        a = int(torch.randint(0, 10, (1,), generator=rng).item())
        b = int(torch.randint(0, 10, (1,), generator=rng).item())
        op_idx = int(torch.randint(0, 3, (1,), generator=rng).item())
        op = ["+", "-", "*"][op_idx]
        answer = _calculator_eval(a, op, b)
        if 0 <= answer < _CALCULATOR_NUM_CLASSES:
            return f"{a} {op} {b} =", a, op, b, answer


class _CalculatorDataset(Dataset):
    def __init__(self, size: int, seed: int):
        rng = torch.Generator().manual_seed(seed)
        self.rows: list[tuple[str, int]] = []
        for _ in range(size):
            prompt, _, _, _, answer = _calculator_problem(rng)
            self.rows.append((prompt, answer))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[str, int]:
        return self.rows[index]


class _CalculatorWrapper(Dataset):
    def __init__(self, adapter: "CalculatorToolAdapter", base: _CalculatorDataset, split: str):
        self.adapter = adapter
        self.base = base
        self.split = split

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict:
        prompt, answer = self.base[index]
        observation = tokenize(prompt, _CALCULATOR_OBS_LEN)
        sample = Sample(
            observation=observation,
            target=int(answer),
            reward=1.0,
            metadata={
                "node_id": self.adapter.node_spec["id"],
                "node_version": self.adapter.node_spec["version"],
                "split": self.split,
                "index": index,
                "prompt": prompt,
            },
        )
        return sample.as_dict()


class CalculatorToolAdapter(BaseAdapter):
    """Synthetic calculator tool-use environment.

    Observation: a fixed-length token id tensor of a prompt like ``"23 + 4 ="``.
    Target: the integer answer (0..99) — predict the answer token.
    Reward: 1.0 on correct answer, 0.0 otherwise.
    """

    OBS_LEN = _CALCULATOR_OBS_LEN
    NUM_CLASSES = _CALCULATOR_NUM_CLASSES
    VOCAB_SIZE = TOOLUSE_VOCAB_SIZE

    def __init__(
        self,
        node_spec: dict,
        data_root: str = "~/.curriculum/data",
        cache_data_root: str | None = None,
        seed: int | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
        **kwargs,
    ):
        super().__init__(node_spec, data_root, cache_data_root=cache_data_root)
        self.seed = 42 if seed is None else seed
        self._split_cache: dict[str, _CalculatorDataset] = {}
        self._dataloader_kwargs = {
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "persistent_workers": persistent_workers if num_workers > 0 else False,
        }
        if prefetch_factor is not None and num_workers > 0:
            self._dataloader_kwargs["prefetch_factor"] = prefetch_factor

    def _build_splits(self) -> None:
        size = int(self.node_spec.get("generator", {}).get("samples", 512))
        train_ratio = float(self.node_spec.get("train_ratio", 0.8))
        train_size = max(1, int(size * train_ratio))
        val_size = max(1, size - train_size)
        self._split_cache = {
            "train": _CalculatorDataset(train_size, seed=self.seed),
            "val": _CalculatorDataset(val_size, seed=self.seed + 1),
            "test": _CalculatorDataset(val_size, seed=self.seed + 2),
        }

    def get_dataset(self, split: str) -> Dataset:
        self._validate_split(split)
        if not self._split_cache:
            self._build_splits()
        return _CalculatorWrapper(self, self._split_cache[split], split)

    def get_dataloader(self, split: str, batch_size: int = 32, shuffle: bool = True) -> DataLoader:
        if split != "train":
            shuffle = False
        return DataLoader(
            self.get_dataset(split),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=_collate_tooluse_samples,
            **self._dataloader_kwargs,
        )

    def get_sample(self, split: str, index: int) -> Sample:
        self.get_dataset(split)
        prompt, answer = self._split_cache[split][index]
        return Sample(
            observation=tokenize(prompt, _CALCULATOR_OBS_LEN),
            target=int(answer),
            reward=1.0,
            metadata={
                "node_id": self.node_spec["id"],
                "node_version": self.node_spec["version"],
                "split": split,
                "index": index,
                "prompt": prompt,
            },
        )

    @staticmethod
    def _validate_split(split: str) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")


# ---------------------------------------------------------------------------
# 2. Shell sandbox adapter
# ---------------------------------------------------------------------------


_SHELL_ALLOWED = ["ls", "cat", "mkdir", "touch", "echo", "rm", "mv"]
_SHELL_BINARIES: dict[str, Optional[str]] = {
    name: shutil.which(name) for name in _SHELL_ALLOWED
}


# Twenty canned shell-command templates. Each entry is
# ``(name, template, goal_check)`` where ``template`` is rendered with the
# per-episode parameters and ``goal_check`` runs against the sandbox after
# execution to determine reward.
_SHELL_TEMPLATES: list[tuple[str, str]] = [
    ("touch_a", "touch a.txt"),
    ("touch_b", "touch b.txt"),
    ("touch_c", "touch c.txt"),
    ("mkdir_data", "mkdir data"),
    ("mkdir_logs", "mkdir logs"),
    ("mkdir_tmp", "mkdir tmp"),
    ("echo_hello", "echo hello > hello.txt"),
    ("echo_world", "echo world > world.txt"),
    ("echo_ok", "echo ok > ok.txt"),
    ("ls_root", "ls"),
    ("ls_data", "ls data"),
    ("cat_hello", "cat hello.txt"),
    ("rm_a", "rm a.txt"),
    ("rm_b", "rm b.txt"),
    ("mv_a_to_b", "mv a.txt b.txt"),
    ("mv_hello_to_world", "mv hello.txt world.txt"),
    ("touch_data_x", "touch data/x.txt"),
    ("touch_data_y", "touch data/y.txt"),
    ("touch_logs_x", "touch logs/x.txt"),
    ("touch_logs_y", "touch logs/y.txt"),
]

SHELL_NUM_ACTIONS = len(_SHELL_TEMPLATES)
_SHELL_OBS_LEN = 32


def _shell_goal_for_action(action_index: int) -> dict:
    """Encode the per-action success condition for the sandbox metric.

    Returns a dict describing the post-execution check. The condition is
    a simple file/directory existence rule that mirrors the command.
    """
    name, _ = _SHELL_TEMPLATES[action_index]
    if name.startswith("touch_"):
        # touch_a -> a.txt; touch_data_x -> data/x.txt
        suffix = name[len("touch_"):]
        if suffix.startswith("data_"):
            path = f"data/{suffix[len('data_'):]}.txt"
        elif suffix.startswith("logs_"):
            path = f"logs/{suffix[len('logs_'):]}.txt"
        else:
            path = f"{suffix}.txt"
        return {"kind": "file_exists", "path": path}
    if name.startswith("mkdir_"):
        return {"kind": "dir_exists", "path": name[len("mkdir_"):]}
    if name.startswith("echo_"):
        return {"kind": "file_exists", "path": f"{name[len('echo_'):]}.txt"}
    if name == "ls_root" or name == "ls_data" or name == "cat_hello":
        return {"kind": "exit_ok"}
    if name.startswith("rm_"):
        return {"kind": "file_absent", "path": f"{name[len('rm_'):]}.txt"}
    if name == "mv_a_to_b":
        return {"kind": "file_exists", "path": "b.txt"}
    if name == "mv_hello_to_world":
        return {"kind": "file_exists", "path": "world.txt"}
    return {"kind": "exit_ok"}


class _ShellSandbox:
    """A sandboxed shell evaluator shared by the dataset and the metric.

    Each call to :meth:`run_action` performs:
      1. Pre-execution staging — create any files/directories the goal
         needs to depend on (e.g. ``rm_a`` requires ``a.txt`` to exist
         beforehand). This makes per-episode reward well-defined.
      2. Resolve the command template's binary against the import-time
         allowlist (``shutil.which``).
      3. Run with ``subprocess.run(..., env={"PATH": ""}, timeout=2,
         check=False)`` inside a fresh ``tempfile.TemporaryDirectory``.
      4. Apply the goal check and return ``(reward, info)``.

    Forbidden commands return a penalty of ``-0.1`` and never spawn a
    subprocess. Allowed commands that succeed return ``1.0``. Commands
    that exceed ``timeout_seconds`` also return ``-0.1``.
    """

    SUCCESS_REWARD = 1.0
    PENALTY_REWARD = -0.1

    def __init__(self, timeout_seconds: float = 2.0):
        self.timeout_seconds = timeout_seconds

    # ------------------------------------------------------------------
    # Pre-execution staging
    # ------------------------------------------------------------------

    @staticmethod
    def _stage(cwd: str, action_index: int) -> None:
        name, _ = _SHELL_TEMPLATES[action_index]
        # Provide the prerequisites each action implicitly needs.
        if name == "ls_data" or name in {"touch_data_x", "touch_data_y"}:
            os.makedirs(os.path.join(cwd, "data"), exist_ok=True)
        if name in {"touch_logs_x", "touch_logs_y"}:
            os.makedirs(os.path.join(cwd, "logs"), exist_ok=True)
        if name in {"rm_a", "mv_a_to_b"}:
            open(os.path.join(cwd, "a.txt"), "w").close()
        if name == "rm_b":
            open(os.path.join(cwd, "b.txt"), "w").close()
        if name in {"cat_hello", "mv_hello_to_world"}:
            with open(os.path.join(cwd, "hello.txt"), "w") as f:
                f.write("hi\n")

    # ------------------------------------------------------------------
    # Command parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _parse(command: str) -> tuple[list[str], Optional[str]]:
        """Split a template into argv + optional stdout redirection target."""
        if ">" in command:
            left, right = command.split(">", 1)
            argv = left.strip().split()
            redirect = right.strip()
        else:
            argv = command.strip().split()
            redirect = None
        return argv, redirect

    # ------------------------------------------------------------------
    # Goal check
    # ------------------------------------------------------------------

    @staticmethod
    def _check_goal(cwd: str, goal: dict, returncode: int, timed_out: bool) -> bool:
        if timed_out:
            return False
        kind = goal["kind"]
        if kind == "exit_ok":
            return returncode == 0
        if kind == "file_exists":
            return os.path.isfile(os.path.join(cwd, goal["path"]))
        if kind == "dir_exists":
            return os.path.isdir(os.path.join(cwd, goal["path"]))
        if kind == "file_absent":
            return not os.path.exists(os.path.join(cwd, goal["path"]))
        return False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_action(self, action_index: int) -> tuple[float, dict]:
        if not (0 <= action_index < SHELL_NUM_ACTIONS):
            return self.PENALTY_REWARD, {"error": "out_of_range", "action": action_index}
        name, template = _SHELL_TEMPLATES[action_index]
        argv, redirect = self._parse(template)
        if not argv:
            return self.PENALTY_REWARD, {"error": "empty_command"}
        binary_name = argv[0]
        resolved = _SHELL_BINARIES.get(binary_name)
        if resolved is None:
            return self.PENALTY_REWARD, {"error": "forbidden", "binary": binary_name}

        goal = _shell_goal_for_action(action_index)
        with tempfile.TemporaryDirectory() as cwd:
            self._stage(cwd, action_index)
            cmd = [resolved] + argv[1:]
            stdout: Optional[int] = subprocess.PIPE
            stdout_file = None
            timed_out = False
            returncode = -1
            try:
                if redirect is not None:
                    stdout_file = open(os.path.join(cwd, redirect), "w")
                    completed = subprocess.run(
                        cmd,
                        cwd=cwd,
                        env={"PATH": ""},
                        stdout=stdout_file,
                        stderr=subprocess.PIPE,
                        timeout=self.timeout_seconds,
                        check=False,
                    )
                else:
                    completed = subprocess.run(
                        cmd,
                        cwd=cwd,
                        env={"PATH": ""},
                        stdout=stdout,
                        stderr=subprocess.PIPE,
                        timeout=self.timeout_seconds,
                        check=False,
                    )
                returncode = int(completed.returncode)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                if stdout_file is not None:
                    stdout_file.close()

            success = self._check_goal(cwd, goal, returncode, timed_out)
            reward = self.SUCCESS_REWARD if success else self.PENALTY_REWARD
            return reward, {
                "binary": binary_name,
                "returncode": returncode,
                "timed_out": timed_out,
                "goal": goal,
                "success": success,
            }

    def evaluate_predictions(self, predictions, targets) -> list[float]:
        rewards: list[float] = []
        for pred, _ in zip(predictions, targets):
            try:
                action = int(pred)
            except (TypeError, ValueError):
                rewards.append(self.PENALTY_REWARD)
                continue
            reward, _ = self.run_action(action)
            rewards.append(reward)
        return rewards


_SHELL_SANDBOX = _ShellSandbox()


class _ShellDataset(Dataset):
    def __init__(self, size: int, seed: int):
        rng = torch.Generator().manual_seed(seed)
        self.rows: list[tuple[str, int]] = []
        for _ in range(size):
            action = int(torch.randint(0, SHELL_NUM_ACTIONS, (1,), generator=rng).item())
            name, template = _SHELL_TEMPLATES[action]
            prompt = f"goal {name} run {template}"
            self.rows.append((prompt, action))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[str, int]:
        return self.rows[index]


class _ShellWrapper(Dataset):
    def __init__(self, adapter: "ShellSandboxToolAdapter", base: _ShellDataset, split: str):
        self.adapter = adapter
        self.base = base
        self.split = split

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict:
        prompt, action = self.base[index]
        observation = tokenize(prompt, _SHELL_OBS_LEN)
        sample = Sample(
            observation=observation,
            target=int(action),
            metadata={
                "node_id": self.adapter.node_spec["id"],
                "node_version": self.adapter.node_spec["version"],
                "split": self.split,
                "index": index,
                "prompt": prompt,
            },
        )
        return sample.as_dict()


class ShellSandboxToolAdapter(BaseAdapter):
    """Sandboxed shell tool-use environment.

    Observation: tokenized goal/template prompt (length 32).
    Target: discrete action index over ``SHELL_NUM_ACTIONS`` canned shell
    templates (oracle).
    Reward (via ``tool_use_reward`` metric): the predicted action is run
    inside a fresh tempdir with ``env={"PATH": ""}``, allowlisted binaries
    resolved via ``shutil.which`` at import, and ``timeout=2``.
    Success = 1.0, penalty / forbidden / timeout = -0.1.
    """

    OBS_LEN = _SHELL_OBS_LEN
    NUM_ACTIONS = SHELL_NUM_ACTIONS
    VOCAB_SIZE = TOOLUSE_VOCAB_SIZE

    def __init__(
        self,
        node_spec: dict,
        data_root: str = "~/.curriculum/data",
        cache_data_root: str | None = None,
        seed: int | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
        **kwargs,
    ):
        super().__init__(node_spec, data_root, cache_data_root=cache_data_root)
        self.seed = 42 if seed is None else seed
        self.sandbox = _SHELL_SANDBOX
        self._split_cache: dict[str, _ShellDataset] = {}
        self._dataloader_kwargs = {
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "persistent_workers": persistent_workers if num_workers > 0 else False,
        }
        if prefetch_factor is not None and num_workers > 0:
            self._dataloader_kwargs["prefetch_factor"] = prefetch_factor

    def _build_splits(self) -> None:
        size = int(self.node_spec.get("generator", {}).get("samples", 256))
        train_ratio = float(self.node_spec.get("train_ratio", 0.8))
        train_size = max(1, int(size * train_ratio))
        val_size = max(1, size - train_size)
        self._split_cache = {
            "train": _ShellDataset(train_size, seed=self.seed),
            "val": _ShellDataset(val_size, seed=self.seed + 1),
            "test": _ShellDataset(val_size, seed=self.seed + 2),
        }

    def get_dataset(self, split: str) -> Dataset:
        self._validate_split(split)
        if not self._split_cache:
            self._build_splits()
        return _ShellWrapper(self, self._split_cache[split], split)

    def get_dataloader(self, split: str, batch_size: int = 32, shuffle: bool = True) -> DataLoader:
        if split != "train":
            shuffle = False
        return DataLoader(
            self.get_dataset(split),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=_collate_tooluse_samples,
            **self._dataloader_kwargs,
        )

    def get_sample(self, split: str, index: int) -> Sample:
        self.get_dataset(split)
        prompt, action = self._split_cache[split][index]
        return Sample(
            observation=tokenize(prompt, _SHELL_OBS_LEN),
            target=int(action),
            metadata={
                "node_id": self.node_spec["id"],
                "node_version": self.node_spec["version"],
                "split": split,
                "index": index,
                "prompt": prompt,
            },
        )

    @staticmethod
    def _validate_split(split: str) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")


# ---------------------------------------------------------------------------
# 3. HTTP API adapter
# ---------------------------------------------------------------------------


_HTTP_OBS_LEN = 32


class _HttpFixtureHandler(http.server.BaseHTTPRequestHandler):
    """Three deterministic endpoints used by ``HttpApiToolAdapter``.

    ``/echo?text=...``     -> ``{"echo": "..."}``
    ``/sum?a=..&b=..``     -> ``{"sum": a+b}``
    ``/reverse?text=...``  -> ``{"reverse": "..."[::-1]}``
    """

    def log_message(self, format, *args):  # noqa: A002  - http.server signature
        # Silence the default stderr logging in tests.
        return

    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - http.server signature
        parsed = urllib.parse.urlsplit(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        if parsed.path == "/echo":
            text = params.get("text", [""])[0]
            self._send({"echo": text})
            return
        if parsed.path == "/sum":
            try:
                a = int(params.get("a", ["0"])[0])
                b = int(params.get("b", ["0"])[0])
            except ValueError:
                self._send({"error": "bad_int"}, status=400)
                return
            self._send({"sum": a + b})
            return
        if parsed.path == "/reverse":
            text = params.get("text", [""])[0]
            self._send({"reverse": text[::-1]})
            return
        self._send({"error": "not_found"}, status=404)


# Nine discrete (endpoint × parameter-template) actions. Each entry pairs
# an action label with the parameters and the expected response field.
_HTTP_ACTIONS: list[dict] = [
    {"endpoint": "/echo", "params": {"text": "hello"}, "expect": {"echo": "hello"}},
    {"endpoint": "/echo", "params": {"text": "world"}, "expect": {"echo": "world"}},
    {"endpoint": "/echo", "params": {"text": "ok"}, "expect": {"echo": "ok"}},
    {"endpoint": "/sum", "params": {"a": "1", "b": "2"}, "expect": {"sum": 3}},
    {"endpoint": "/sum", "params": {"a": "3", "b": "4"}, "expect": {"sum": 7}},
    {"endpoint": "/sum", "params": {"a": "5", "b": "6"}, "expect": {"sum": 11}},
    {"endpoint": "/reverse", "params": {"text": "abc"}, "expect": {"reverse": "cba"}},
    {"endpoint": "/reverse", "params": {"text": "noon"}, "expect": {"reverse": "noon"}},
    {"endpoint": "/reverse", "params": {"text": "tool"}, "expect": {"reverse": "loot"}},
]

HTTP_NUM_ACTIONS = len(_HTTP_ACTIONS)


def _http_action_prompt(action_index: int) -> str:
    action = _HTTP_ACTIONS[action_index]
    endpoint = action["endpoint"].lstrip("/")
    params = ",".join(f"{k}={v}" for k, v in action["params"].items())
    return f"call {endpoint} with {params}"


class _HttpScorer:
    """Per-sample HTTP scorer used by the ``tool_use_reward`` metric.

    Calls the locally-bound fixture server, then compares the JSON body to
    the action's declared expectation.
    """

    SUCCESS_REWARD = 1.0
    PENALTY_REWARD = 0.0

    def __init__(self, base_url: str, timeout_seconds: float = 1.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def run_action(self, action_index: int) -> tuple[float, dict]:
        if not (0 <= action_index < HTTP_NUM_ACTIONS):
            return self.PENALTY_REWARD, {"error": "out_of_range"}
        action = _HTTP_ACTIONS[action_index]
        query = urllib.parse.urlencode(action["params"])
        url = f"{self.base_url}{action['endpoint']}?{query}"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout_seconds) as response:
                body = response.read().decode("utf-8")
        except Exception as exc:  # noqa: BLE001 - we just want to penalise.
            return self.PENALTY_REWARD, {"error": str(exc)}
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            return self.PENALTY_REWARD, {"error": "bad_json", "body": body}
        match = all(data.get(key) == value for key, value in action["expect"].items())
        return (self.SUCCESS_REWARD if match else self.PENALTY_REWARD), {
            "url": url,
            "response": data,
            "match": match,
        }

    def evaluate_predictions(self, predictions, targets) -> list[float]:
        rewards: list[float] = []
        for pred, _ in zip(predictions, targets):
            try:
                action = int(pred)
            except (TypeError, ValueError):
                rewards.append(self.PENALTY_REWARD)
                continue
            reward, _ = self.run_action(action)
            rewards.append(reward)
        return rewards


class _ReusableTCPServer(socketserver.TCPServer):
    allow_reuse_address = True


class _HttpFixtureServer:
    """Daemonised loopback ``http.server`` used by ``HttpApiToolAdapter``."""

    def __init__(self):
        self.server = _ReusableTCPServer(("127.0.0.1", 0), _HttpFixtureHandler)
        self.host, self.port = self.server.server_address[:2]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def close(self) -> None:
        try:
            self.server.shutdown()
        except Exception:
            pass
        try:
            self.server.server_close()
        except Exception:
            pass
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)


class _HttpDataset(Dataset):
    def __init__(self, size: int, seed: int):
        rng = torch.Generator().manual_seed(seed)
        self.rows: list[tuple[str, int]] = []
        for _ in range(size):
            action = int(torch.randint(0, HTTP_NUM_ACTIONS, (1,), generator=rng).item())
            self.rows.append((_http_action_prompt(action), action))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[str, int]:
        return self.rows[index]


class _HttpWrapper(Dataset):
    def __init__(self, adapter: "HttpApiToolAdapter", base: _HttpDataset, split: str):
        self.adapter = adapter
        self.base = base
        self.split = split

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict:
        prompt, action = self.base[index]
        observation = tokenize(prompt, _HTTP_OBS_LEN)
        sample = Sample(
            observation=observation,
            target=int(action),
            metadata={
                "node_id": self.adapter.node_spec["id"],
                "node_version": self.adapter.node_spec["version"],
                "split": self.split,
                "index": index,
                "prompt": prompt,
            },
        )
        return sample.as_dict()


class HttpApiToolAdapter(BaseAdapter):
    """HTTP-API tool-use environment.

    Observation: tokenized prompt naming the desired endpoint and params.
    Target: discrete action index in ``[0, HTTP_NUM_ACTIONS)``.
    Reward (via ``tool_use_reward`` metric): the predicted action is sent
    to the loopback fixture server and scored against its expected body.

    The server is bound to ``127.0.0.1`` on an ephemeral port at
    construction time and torn down by :meth:`cleanup`. The metric reads
    the server's base URL from the adapter's class registry so the
    sandbox can find a live server during evaluation.
    """

    OBS_LEN = _HTTP_OBS_LEN
    NUM_ACTIONS = HTTP_NUM_ACTIONS
    VOCAB_SIZE = TOOLUSE_VOCAB_SIZE

    # Active server registry. The metric resolves this when the engine
    # owns the adapter — there's at most one live HTTP fixture per run.
    _active_servers: list["HttpApiToolAdapter"] = []

    def __init__(
        self,
        node_spec: dict,
        data_root: str = "~/.curriculum/data",
        cache_data_root: str | None = None,
        seed: int | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        prefetch_factor: int | None = None,
        **kwargs,
    ):
        super().__init__(node_spec, data_root, cache_data_root=cache_data_root)
        self.seed = 42 if seed is None else seed
        self._split_cache: dict[str, _HttpDataset] = {}
        self._dataloader_kwargs = {
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "persistent_workers": persistent_workers if num_workers > 0 else False,
        }
        if prefetch_factor is not None and num_workers > 0:
            self._dataloader_kwargs["prefetch_factor"] = prefetch_factor
        self._server = _HttpFixtureServer()
        self.scorer = _HttpScorer(self._server.base_url)
        HttpApiToolAdapter._active_servers.append(self)

    @property
    def base_url(self) -> str:
        return self._server.base_url

    def _build_splits(self) -> None:
        size = int(self.node_spec.get("generator", {}).get("samples", 256))
        train_ratio = float(self.node_spec.get("train_ratio", 0.8))
        train_size = max(1, int(size * train_ratio))
        val_size = max(1, size - train_size)
        self._split_cache = {
            "train": _HttpDataset(train_size, seed=self.seed),
            "val": _HttpDataset(val_size, seed=self.seed + 1),
            "test": _HttpDataset(val_size, seed=self.seed + 2),
        }

    def get_dataset(self, split: str) -> Dataset:
        self._validate_split(split)
        if not self._split_cache:
            self._build_splits()
        return _HttpWrapper(self, self._split_cache[split], split)

    def get_dataloader(self, split: str, batch_size: int = 32, shuffle: bool = True) -> DataLoader:
        if split != "train":
            shuffle = False
        return DataLoader(
            self.get_dataset(split),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=_collate_tooluse_samples,
            **self._dataloader_kwargs,
        )

    def get_sample(self, split: str, index: int) -> Sample:
        self.get_dataset(split)
        prompt, action = self._split_cache[split][index]
        return Sample(
            observation=tokenize(prompt, _HTTP_OBS_LEN),
            target=int(action),
            metadata={
                "node_id": self.node_spec["id"],
                "node_version": self.node_spec["version"],
                "split": split,
                "index": index,
                "prompt": prompt,
            },
        )

    def cleanup(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None  # type: ignore[assignment]
        try:
            HttpApiToolAdapter._active_servers.remove(self)
        except ValueError:
            pass

    def __del__(self):  # pragma: no cover - best-effort cleanup
        try:
            self.cleanup()
        except Exception:
            pass

    @staticmethod
    def _validate_split(split: str) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be 'train', 'val', or 'test'")


# ---------------------------------------------------------------------------
# Metric helpers (used by core.evaluation.tool_use_reward)
# ---------------------------------------------------------------------------


def compute_tool_use_reward(predictions, targets, *, tool: str = "calculator", **_kwargs) -> float:
    """Mean per-sample reward for a tool-use node.

    ``tool`` selects the scoring backend:
      - ``"calculator"`` — reward = 1.0 when predicted answer matches target.
      - ``"shell"``      — reward from ``_ShellSandbox.run_action``.
      - ``"http"``       — reward from the live ``HttpApiToolAdapter`` scorer.

    Returns 0.0 on an empty input so the metric stays well-defined.
    """
    if len(targets) == 0:
        return 0.0
    if tool == "calculator":
        rewards = [
            1.0 if int(pred) == int(target) else 0.0
            for pred, target in zip(predictions, targets)
        ]
    elif tool == "shell":
        rewards = _SHELL_SANDBOX.evaluate_predictions(predictions, targets)
    elif tool == "http":
        active = HttpApiToolAdapter._active_servers
        if not active:
            return 0.0
        scorer = active[-1].scorer
        rewards = scorer.evaluate_predictions(predictions, targets)
    else:
        raise ValueError(f"Unknown tool: {tool!r}")
    return sum(rewards) / len(rewards)


__all__ = [
    "CalculatorToolAdapter",
    "ShellSandboxToolAdapter",
    "HttpApiToolAdapter",
    "TOOLUSE_VOCAB",
    "TOOLUSE_VOCAB_SIZE",
    "tokenize",
    "compute_tool_use_reward",
    "SHELL_NUM_ACTIONS",
    "HTTP_NUM_ACTIONS",
]
