# NanoSim pinch-and-lift

NanoSim is a compact educational physics engine with a complete pinch-and-lift evaluation in
`eval/`:

- `hand_model.h`, `cube_model.h`, and `pinch_lift_core.h` define the task.
- `pinch_lift_bindings.cpp` exposes the hand, cube, and step result directly to Python.
- `pinch_lift_env.py` defines the Gymnasium environment using `rl_config.yaml`.
- `parallel_env.py` steps fixed environment shards on worker threads.
- `policy.py` defines the PPO actor and critic.
- `train.py` trains the policy from `rl_config.yaml`.
- `visualize.py` replays a checkpoint with the mesh renderer.
- `test.py` checks cube pushing and pinch-and-lift success.

Build and test:

```sh
cmake -S . -B build -DPython_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Install, train, and replay:

```sh
python -m pip install -e '.[train,visualize]'
python eval/train.py
python eval/visualize.py
```

An editable install reads `pinch_lift_env.py` and `rl_config.yaml` from `eval/`, so Python and
configuration edits need no reinstall. Rebuild after changing the C++ task or bindings.
