# Interactive Bayesian Optimization (iBO): roadmap

Bayesian Optimization for Unity becomes **Interactive Bayesian Optimization (iBO)**: one optimizer
backend that any engine or experiment tool can use to run human-in-the-loop studies, with Unity,
Unreal and Python as integrations.

## Decisions

| Topic | Decision |
|---|---|
| Name | Interactive Bayesian Optimization, short **iBO** |
| Repository | This repository, with the layout of Mark Colley's Bayesian-Optimization-for-Game-Engines |
| Package names | `interactive-bo` on PyPI and npm (`ibo` is taken on both); Python import `interactive_bo` |
| Protocol | Version 1 = the existing wire protocol, written down; new features go into version 2 |
| QuestionnaireToolkit | An optional Unity add-on; the Unity core works without it |
| Renamed | Repository, documentation, citation, Unity package folder and menus, Unreal plugin display name, Python package |
| Kept | Class names (`BoForUnityManager`), script GUIDs, assembly names and the Unreal module; the C# namespaces are those of Mark's layout (`BayesianOptimization.*`). Authored projects need no second migration |
| Existing Unity users | A migration guide (no compatibility layer) |

## Layout

```
Backend/        canonical Python optimizer and iBO server (ibo_server.py); copied into the engines
Unity/          Unity project: the iBO package, samples, tests, and the QuestionnaireToolkit add-on
Unreal/         Unreal plugin (C++, Blueprint component), launcher and backend copy
Python/         Python client and server launcher (pip install ./Python)
protocol/       iBO protocol specification and JSON schema
tools/          backend synchronization (sync_backends.py) and release packaging
tests/          Python tests of the backend
docs/           architecture, validation, guides
```

## Phases

1. **Core and protocol: done.** `ibo_server.py` picks the backend from the init message; protocol v1
   specification and schema; Python client and launcher; end-to-end studies in CI.
2. **Merge and rename: done in the repository.**
   - Mark's multi-engine layout (shared `Backend/` with synchronized engine copies, Unity core without
     QuestionnaireToolkit, URP/HDRP support, Unreal plugin, release packaging) with Phase 1 on top
     (`Backend/ibo_server.py`, `Python/`); QuestionnaireToolkit add-on with the questionnaire examples;
     iBO naming (README, citation, `Assets/iBO`, `Tools > iBO` menus, Unreal plugin name, artifact names);
     [migration guide](../migration-to-ibo.md).
   - Open: GitHub repository rename and Zenodo record title; the renamed package in Unity 6000.6 and Unreal
     Engine 5.8 (so far compiled and tested in Unity 6000.4); a Play-mode run of the questionnaire examples
     with Python on Windows and macOS; the three open license items of the add-on
     (`Unity/Assets/iBO-QuestionnaireToolkit/Third-Party Notices.txt`).
3. **Unreal: largely done** by Mark's plugin (built and tested with Unreal Engine 5.8 on Windows).
   Open: macOS and Linux validation; optionally start `ibo_server.py` from the launcher.
4. **Web client: started.** Browsers cannot open TCP sockets. The Python client has a small bridge with a page for the
   participant's answers (`run_page_study`). Open: a TypeScript client and a jsPsych plugin for online studies, and a
   WebSocket transport (protocol v2).
5. **Human-in-the-loop methods.**

| Feedback | Optimizer |
|---|---|
| Ratings and questionnaires (explicit) | Single- and multi-objective BO, cost-aware (CABOP), drifting objectives (DBO), contextual (LCE-M), transfer (MetaTAF): available |
| Behavior, telemetry, physiology (implicit) | Same as above: available |
| Pairwise choice ("A or B?") | Preferential BO (BoTorch `PairwiseGP`): available in the Python client, with a page for the participant; protocol, Unity and Unreal: new |
| Direct manipulation (slider along a proposed line) | Sequential line search (Koyama et al., SIGGRAPH 2017): new |
| Participant's own choice (refuse, change, go back) | BO and MOBO: available in the protocol and the Python client; Unity and Unreal: new |
| Settings that a participant takes to another system | Approved file with values and limits: available in the Python client; Unity and Unreal: new |
| Designer steering (lock, propose) | User-steered BO: new |
| Comfort and performance limits | Constrained BO and MOBO: available in the protocol and the Python client; Unity and Unreal: new |
| Safety limits that hold in every trial | Safe BO: new |

The new methods need client-driven commands (`suggest`, `observe`) from protocol v2. Also open for v2:
clients ignoring unknown server messages (the Unity and Unreal integrations still reject them), and an `error` message.
