"""Interactive Bayesian Optimization (iBO): human-in-the-loop Bayesian optimization for any engine.

The iBO server proposes designs and learns from the people who evaluate them; integrations (Unity,
Unreal, web, Python) show the designs and report the results over the iBO protocol
(protocol/README.md). This package holds the Python client and the server launcher.
"""

from .client import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    KERNEL_PRESETS,
    PROTOCOL_VERSION,
    Design,
    IboClient,
    Limit,
    Objective,
    Parameter,
    ProtocolError,
    Study,
    run_study,
)
from .page_study import Question, run_page_study, run_pair_study
from .preferences import Preferences, Setting
from .server import ServerProcess, default_backend_dir, launch_server
from .sim_runner import (
    MultiConditionEvaluator,
    SimCondition,
    aggregate_condition_scores,
    run_multicondition_study,
    run_sim_warmstarted_study,
)

__version__ = "2.1.0"

__all__ = [
    "DEFAULT_HOST", "DEFAULT_PORT", "PROTOCOL_VERSION", "Design", "IboClient", "Limit", "Objective", "Parameter",
    "KERNEL_PRESETS", "Preferences",
    "ProtocolError", "Question", "ServerProcess", "Setting", "Study", "default_backend_dir", "launch_server",
    "run_page_study", "run_pair_study", "run_study",
    "MultiConditionEvaluator", "SimCondition", "aggregate_condition_scores", "run_multicondition_study",
    "run_sim_warmstarted_study",
]
