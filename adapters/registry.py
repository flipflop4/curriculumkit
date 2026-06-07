from __future__ import annotations

from adapters.av_sync_adapter import AudioVideoSyncAdapter
from adapters.base import BaseAdapter
from adapters.causal_adapter import (
    CausalConfounderAdapter,
    CausalCounterfactualAdapter,
    CausalExperimentDesignAdapter,
    CausalInterventionAdapter,
    CausalSpuriousCorrelationAdapter,
)
from adapters.cohort_adapter import CohortAdapter
from adapters.environment_adapter import EnvironmentAdapter
from adapters.gym_adapter import GymCartPoleAdapter
from adapters.hf_text_adapter import HFTextAdapter
from adapters.multimodal_caption_adapter import MultimodalCaptionAdapter
from adapters.spatial_adapter import (
    FrameTranslationAdapter,
    MapFromTraversalAdapter,
    OcclusionReasoningAdapter,
)
from adapters.synthetic_adapter import (
    BongardAnalogyAdapter,
    BooleanLogicAdapter,
    BoundaryDetectionAdapter,
    BudgetRequestAdapter,
    BudgetedQAAdapter,
    BudgetAwareClassificationAdapter,
    CompareCountsAdapter,
    ConsistencyUnderPermutationAdapter,
    CopycatAnalogyAdapter,
    DelayedRecallAdapter,
    EstimateCountAdapter,
    EarlyExitAdapter,
    FewShotEpisodeAdapter,
    FlagInconsistentExamplesAdapter,
    GracefulDegradationAdapter,
    HeldBeliefUnderPressureAdapter,
    InductionRuleAdapter,
    MagnitudeEstimationAdapter,
    MentalRotationAdapter,
    MinimumEvidenceAdapter,
    ModeContextRoutingAdapter,
    NBackAdapter,
    NextEventPredictionAdapter,
    OrdinalVsCardinalAdapter,
    PerspectiveTakingAdapter,
    PeriodicityDetectionAdapter,
    PolyrhythmAdapter,
    ProportionAdapter,
    RavenAnalogyAdapter,
    RollbackAdapter,
    ScanAnalogyAdapter,
    SelfCorrectionAdapter,
    SubitizingAdapter,
    SyntheticArithmeticAdapter,
    TempoInvarianceAdapter,
    PreRegistrationAdapter,
)
from adapters.tooluse_adapter import (
    CalculatorToolAdapter,
    HttpApiToolAdapter,
    ShellSandboxToolAdapter,
)
from adapters.torchaudio_adapter import TorchaudioSpeechCommandsAdapter
from adapters.torchvision_adapter import TorchvisionAdapter


ADAPTER_REGISTRY = {
    "torchvision.mnist": TorchvisionAdapter,
    "torchvision.fashionmnist": TorchvisionAdapter,
    "torchvision.cifar10": TorchvisionAdapter,
    "torchvision.kmnist": TorchvisionAdapter,
    "torchvision.qmnist": TorchvisionAdapter,
    "torchvision.usps": TorchvisionAdapter,
    "torchvision.emnist_letters": TorchvisionAdapter,
    "torchvision.semeion": TorchvisionAdapter,
    "torchvision.svhn": TorchvisionAdapter,
    "torchvision.cifar100": TorchvisionAdapter,
    "torchvision.stl10": TorchvisionAdapter,
    "torchvision.omniglot": TorchvisionAdapter,
    "torchvision.gtsrb": TorchvisionAdapter,
    "torchvision.flowers102": TorchvisionAdapter,
    "torchvision.food101": TorchvisionAdapter,
    "torchvision.dtd": TorchvisionAdapter,
    "torchvision.eurosat": TorchvisionAdapter,
    "torchvision.oxford_iiit_pet": TorchvisionAdapter,
    "torchvision.imagenette": TorchvisionAdapter,
    "hf.ag_news": HFTextAdapter,
    "hf.imdb": HFTextAdapter,
    "torchaudio.speechcommands_v2": TorchaudioSpeechCommandsAdapter,
    "gym.cartpole_v1": GymCartPoleAdapter,
    "synthetic.arithmetic": SyntheticArithmeticAdapter,
    "synthetic.boolean_logic": BooleanLogicAdapter,
    "synthetic.nback": NBackAdapter,
    "synthetic.delayed_recall": DelayedRecallAdapter,
    "synthetic.fewshot_omniglot": FewShotEpisodeAdapter,
    "synthetic.compare_counts": CompareCountsAdapter,
    "synthetic.estimate_count": EstimateCountAdapter,
    "synthetic.periodicity_detection": PeriodicityDetectionAdapter,
    "synthetic.next_event_prediction": NextEventPredictionAdapter,
    "synthetic.copycat_analogy": CopycatAnalogyAdapter,
    "synthetic.induction_rule": InductionRuleAdapter,
    "synthetic.minimum_evidence": MinimumEvidenceAdapter,
    "synthetic.flag_inconsistent_examples": FlagInconsistentExamplesAdapter,
    "synthetic.budget_aware_classification": BudgetAwareClassificationAdapter,
    "synthetic.consistency_under_permutation": ConsistencyUnderPermutationAdapter,
    "synthetic.subitizing": SubitizingAdapter,
    "synthetic.ordinal_vs_cardinal": OrdinalVsCardinalAdapter,
    "synthetic.mode_context_routing": ModeContextRoutingAdapter,
    "synthetic.magnitude_estimation": MagnitudeEstimationAdapter,
    "synthetic.proportion": ProportionAdapter,
    "synthetic.mental_rotation": MentalRotationAdapter,
    "synthetic.perspective_taking": PerspectiveTakingAdapter,
    "synthetic.bongard_analogy": BongardAnalogyAdapter,
    "synthetic.raven_analogy": RavenAnalogyAdapter,
    "synthetic.scan_analogy": ScanAnalogyAdapter,
    "synthetic.polyrhythm": PolyrhythmAdapter,
    "synthetic.tempo_invariance": TempoInvarianceAdapter,
    "synthetic.boundary_detection": BoundaryDetectionAdapter,
    "synthetic.graceful_degradation": GracefulDegradationAdapter,
    "synthetic.rollback": RollbackAdapter,
    "synthetic.held_belief_under_pressure": HeldBeliefUnderPressureAdapter,
    "synthetic.budgeted_qa": BudgetedQAAdapter,
    "synthetic.budget_request": BudgetRequestAdapter,
    "synthetic.early_exit": EarlyExitAdapter,
    "synthetic.self_correction": SelfCorrectionAdapter,
    "synthetic.pre_registration": PreRegistrationAdapter,
    "synthetic.causal_intervention": CausalInterventionAdapter,
    "synthetic.causal_confounder": CausalConfounderAdapter,
    "synthetic.causal_counterfactual": CausalCounterfactualAdapter,
    "synthetic.causal_experiment_design": CausalExperimentDesignAdapter,
    "synthetic.causal_spurious_correlation": CausalSpuriousCorrelationAdapter,
    "synthetic.frame_translation": FrameTranslationAdapter,
    "synthetic.map_from_traversal": MapFromTraversalAdapter,
    "synthetic.occlusion_reasoning": OcclusionReasoningAdapter,
    "hf.flickr30k": MultimodalCaptionAdapter,
    "torchvision.ucf101": AudioVideoSyncAdapter,
    "tool.calculator": CalculatorToolAdapter,
    "tool.shell": ShellSandboxToolAdapter,
    "tool.http": HttpApiToolAdapter,
    "_stub.environment": EnvironmentAdapter,
    "_stub.cohort": CohortAdapter,
}


def get_adapter(node_spec: dict, **kwargs) -> BaseAdapter:
    key = node_spec["dataset_adapter"]
    if key not in ADAPTER_REGISTRY:
        raise ValueError(f"No adapter registered for '{key}'")
    return ADAPTER_REGISTRY[key](node_spec, **kwargs)
