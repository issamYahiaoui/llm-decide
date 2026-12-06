"""⚖️ Verdict: ask a model a typed question and get probabilities, not prose."""

from llm_decide.adapters.fake import FakeProvider, Scripted
from llm_decide.adapters.trajectory_judge import JudgeVerdict, Trajectory, TrajectoryJudge
from llm_decide.application.calibrate import CalibrationRun, LabelledItem, calibrate
from llm_decide.application.decide import DecideOptions, Decider, DecisionRequest
from llm_decide.application.ports import ChatProvider, Completion, CompletionRequest, ProviderError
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

__version__ = "0.4.1"

__all__ = [
    "CalibrationRun",
    "CalibrationSummary",
    "ChatProvider",
    "Completion",
    "CompletionRequest",
    "DecideOptions",
    "Decider",
    "Decision",
    "DecisionFailure",
    "DecisionRequest",
    "Distribution",
    "FailureKind",
    "FakeProvider",
    "Interval",
    "JudgeVerdict",
    "LabelledItem",
    "OneOf",
    "Outcome",
    "Prediction",
    "ProviderError",
    "Question",
    "QuestionLock",
    "QuestionRef",
    "QuestionSet",
    "QuestionSetDriftError",
    "Scale",
    "Scripted",
    "Trajectory",
    "TrajectoryJudge",
    "Usage",
    "YesNo",
    "__version__",
    "calibrate",
    "summarise",
]
