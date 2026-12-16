"""⚖️ Verdict: ask a model a typed question and get probabilities, not prose."""

from llm_decide.adapters.disk_cache import DiskCache
from llm_decide.adapters.fake import FakeProvider, Scripted
from llm_decide.adapters.trajectory_judge import JudgeVerdict, Trajectory, TrajectoryJudge
from llm_decide.application.calibrate import (
    CalibrationRun,
    LabelledItem,
    TemperatureFit,
    calibrate,
    with_fitted_temperature,
)
from llm_decide.application.decide import (
    DecideOptions,
    Decider,
    DecisionRequest,
    ProgressCallback,
)
from llm_decide.application.ports import (
    ChatProvider,
    Completion,
    CompletionRequest,
    ContinuationScores,
    DecisionCache,
    LabelScorer,
    ProviderError,
    ScoreRequest,
)
from llm_decide.domain.batch import BatchProgress
from llm_decide.domain.calibration import CalibrationSummary, Prediction, summarise
from llm_decide.domain.distribution import Distribution, Interval
from llm_decide.domain.outcome import (
    Decision,
    DecisionFailure,
    FailureKind,
    Outcome,
    QuestionRef,
    Usage,
)
from llm_decide.domain.question_set import QuestionLock, QuestionSet, QuestionSetDriftError
from llm_decide.domain.questions import OneOf, Question, Scale, YesNo
from llm_decide.domain.temperature import (
    StoredTemperature,
    TemperatureMismatchError,
    TemperatureTable,
    fit_temperature,
    scale_distribution,
    scale_probabilities,
)

__version__ = "0.12.0"

__all__ = [
    "BatchProgress",
    "CalibrationRun",
    "CalibrationSummary",
    "ChatProvider",
    "Completion",
    "CompletionRequest",
    "ContinuationScores",
    "DecideOptions",
    "Decider",
    "Decision",
    "DecisionCache",
    "DecisionFailure",
    "DecisionRequest",
    "DiskCache",
    "Distribution",
    "FailureKind",
    "FakeProvider",
    "Interval",
    "JudgeVerdict",
    "LabelScorer",
    "LabelledItem",
    "OneOf",
    "Outcome",
    "Prediction",
    "ProgressCallback",
    "ProviderError",
    "Question",
    "QuestionLock",
    "QuestionRef",
    "QuestionSet",
    "QuestionSetDriftError",
    "Scale",
    "ScoreRequest",
    "Scripted",
    "StoredTemperature",
    "TemperatureFit",
    "TemperatureMismatchError",
    "TemperatureTable",
    "Trajectory",
    "TrajectoryJudge",
    "Usage",
    "YesNo",
    "__version__",
    "calibrate",
    "fit_temperature",
    "scale_distribution",
    "scale_probabilities",
    "summarise",
    "with_fitted_temperature",
]
