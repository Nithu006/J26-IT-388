
from __future__ import annotations

import json

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

from integration_gateway import (
    IntegrationGateway,
    IntegrationGatewayError,
    ExternalPredictionBundleRequest,
    GatewayPredictionResult,
    GatewayAdaptationResult,
    GatewayBundleResult,
    stable_digest,
)

from prediction_provider import (
    PredictionRequest,
)

from external_adapter import (
    ExternalRecord,
    AdapterContext,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT_DIR
    / "configs"
    / "architecture"
    / "execution_mode_config.json"
)

INTERFACE_VERSION = (
    "execution-mode-manager-v1.0.0"
)

CONFIG_VERSION = (
    "execution-mode-config-v1.0.0"
)

SUPPORTED_MODES = (
    "standalone",
    "hybrid",
    "integrated",
)

SUPPORTED_DEPENDENCIES = (
    "C1",
    "C2",
    "C3",
)

READINESS_STATES = (
    "unknown",
    "unavailable",
    "available_unverified",
    "verified",
)


# ==================================================
# 1. Exception hierarchy
# ==================================================

class ExecutionModeError(Exception):
    """Base execution mode exception."""


class ModeConfigurationError(
    ExecutionModeError
):
    """Invalid mode configuration."""


class InvalidModeError(
    ExecutionModeError
):
    """Unsupported execution mode."""


class ModeTransitionError(
    ExecutionModeError
):
    """Invalid or rejected mode transition."""


class DependencyReadinessError(
    ExecutionModeError
):
    """Required dependency is not ready."""


class ModePolicyError(
    ExecutionModeError
):
    """Operation violates the active mode policy."""


class ModeRequestError(
    ExecutionModeError
):
    """Invalid managed execution request."""


class ManagedExecutionError(
    ExecutionModeError
):
    """Gateway execution failed."""

    def __init__(
        self,
        operation,
        mode,
        route_id,
        cause,
    ):

        self.operation = operation
        self.mode = mode
        self.route_id = route_id
        self.cause_type = type(cause).__name__

        super().__init__(
            f"{operation} failed in {mode} mode "
            f"for route {route_id}: "
            f"{self.cause_type}"
        )


# ==================================================
# 2. Runtime data structures
# ==================================================

@dataclass(frozen=True)
class DependencyReadiness:

    component_id: str
    status: str
    evidence_reference: str | None
    reason: str


@dataclass(frozen=True)
class ModeTransition:

    transition_id: str
    transition_index: int
    previous_mode: str
    target_mode: str
    reason: str
    readiness_digest: str


@dataclass(frozen=True)
class ModeSnapshot:

    interface_version: str
    active_mode: str
    transition_count: int
    dependencies: tuple[
        DependencyReadiness, ...
    ]
    configuration_digest: str
    state_digest: str


@dataclass(frozen=True)
class ModeExecutionContext:

    context_id: str
    interface_version: str
    operation: str
    active_mode: str
    route_id: str
    request_id: str
    transition_count: int
    state_digest: str
    gateway_receipt_ids: tuple[str, ...]
    fallback_used: bool


@dataclass(frozen=True)
class ManagedPredictionResult:

    result: GatewayPredictionResult
    context: ModeExecutionContext


@dataclass(frozen=True)
class ManagedAdaptationResult:

    result: GatewayAdaptationResult
    context: ModeExecutionContext


@dataclass(frozen=True)
class ManagedBundleResult:

    result: GatewayBundleResult
    context: ModeExecutionContext


# ==================================================
# 3. Utility functions
# ==================================================

def is_non_empty_string(value):

    return (
        isinstance(value, str)
        and bool(value.strip())
    )


def load_config(path=CONFIG_PATH):

    with Path(path).open(
        "r",
        encoding="utf-8-sig",
    ) as file:

        return json.load(file)


def expected_configuration():

    return {
        "config_version": CONFIG_VERSION,
        "interface_version": INTERFACE_VERSION,
        "default_mode": "standalone",
        "allow_automatic_transition": False,
        "allow_silent_fallback": False,
        "allow_automatic_retry": False,
        "require_transition_reason": True,
        "require_explicit_route_selection": True,
        "supported_dependencies": [
            "C1", "C2", "C3"
        ],
        "modes": {
            "standalone": {
                "allowed_prediction_origins": [
                    "simulated",
                    "reference_model",
                ],
                "allowed_data_origins": [
                    "synthetic",
                ],
                "allow_external_adapters": False,
                "allow_external_prediction_bundle": False,
                "required_verified_dependencies": [],
            },
            "hybrid": {
                "allowed_prediction_origins": [
                    "simulated",
                    "reference_model",
                    "external_model",
                ],
                "allowed_data_origins": [
                    "synthetic",
                    "external",
                    "mixed",
                ],
                "allow_external_adapters": True,
                "allow_external_prediction_bundle": True,
                "required_verified_dependencies": [],
            },
            "integrated": {
                "allowed_prediction_origins": [
                    "external_model",
                ],
                "allowed_data_origins": [
                    "external",
                ],
                "allow_external_adapters": True,
                "allow_external_prediction_bundle": True,
                "required_verified_dependencies": [
                    "C3",
                ],
            },
        },
    }


# ==================================================
# 4. Configuration validation
# ==================================================

def validate_config(config):

    errors = []

    def compare(actual, expected, path):

        if type(actual) is not type(expected):

            errors.append(
                f"{path}: invalid value type."
            )

            return

        if isinstance(expected, dict):

            if set(actual) != set(expected):

                errors.append(
                    f"{path}: invalid fields."
                )

            for key in expected:

                if key in actual:

                    compare(
                        actual[key],
                        expected[key],
                        f"{path}.{key}",
                    )

        elif isinstance(expected, list):

            if len(actual) != len(expected):

                errors.append(
                    f"{path}: invalid list length."
                )

                return

            for index, value in enumerate(expected):

                compare(
                    actual[index],
                    value,
                    f"{path}[{index}]",
                )

        elif actual != expected:

            errors.append(
                f"{path}: invalid policy value."
            )

    compare(
        config,
        expected_configuration(),
        "config",
    )

    return errors


# ==================================================
# 5. Execution Mode Manager
# ==================================================

class ExecutionModeManager:

    def __init__(
        self,
        gateway,
        config=None,
    ):

        if not isinstance(
            gateway,
            IntegrationGateway,
        ):

            raise ModeConfigurationError(
                "A valid IntegrationGateway "
                "instance is required."
            )

        try:

            supplied = (
                load_config()
                if config is None
                else deepcopy(config)
            )

        except Exception as error:

            raise ModeConfigurationError(
                "Mode configuration could "
                "not be loaded."
            ) from error

        errors = validate_config(supplied)

        if errors:

            raise ModeConfigurationError(
                "; ".join(errors)
            )

        self._gateway = gateway

        self._config = supplied

        self._configuration_digest = (
            stable_digest(supplied)
        )

        self._active_mode = (
            supplied["default_mode"]
        )

        self._transition_history = []

        self._dependencies = {
            component: DependencyReadiness(
                component_id=component,
                status="unknown",
                evidence_reference=None,
                reason="Initial unverified state.",
            )
            for component in SUPPORTED_DEPENDENCIES
        }


    # ==============================================
    # 5.1 Mode and state inspection
    # ==============================================

    @property
    def active_mode(self):

        return self._active_mode


    def get_policy(self, mode=None):

        selected = (
            self._active_mode
            if mode is None
            else mode
        )

        if selected not in SUPPORTED_MODES:

            raise InvalidModeError(
                "Unsupported execution mode."
            )

        return deepcopy(
            self._config["modes"][selected]
        )


    def get_transition_history(self):

        return tuple(
            deepcopy(
                self._transition_history
            )
        )


    def get_dependency_readiness(
        self,
        component_id,
    ):

        if (
            component_id
            not in SUPPORTED_DEPENDENCIES
        ):

            raise DependencyReadinessError(
                "Unsupported dependency."
            )

        return deepcopy(
            self._dependencies[component_id]
        )


    def _dependency_snapshot(self):

        return tuple(
            deepcopy(
                self._dependencies[component]
            )
            for component in SUPPORTED_DEPENDENCIES
        )


    def get_snapshot(self):

        dependencies = (
            self._dependency_snapshot()
        )

        state = {
            "interface_version": INTERFACE_VERSION,
            "active_mode": self._active_mode,
            "transition_count": len(
                self._transition_history
            ),
            "dependencies": [
                asdict(item)
                for item in dependencies
            ],
            "configuration_digest": (
                self._configuration_digest
            ),
        }

        return ModeSnapshot(
            interface_version=INTERFACE_VERSION,
            active_mode=self._active_mode,
            transition_count=len(
                self._transition_history
            ),
            dependencies=dependencies,
            configuration_digest=(
                self._configuration_digest
            ),
            state_digest=stable_digest(state),
        )


    # ==============================================
    # 5.2 Dependency readiness management
    # ==============================================

    def set_dependency_readiness(
        self,
        component_id,
        status,
        reason,
        evidence_reference=None,
    ):

        if (
            component_id
            not in SUPPORTED_DEPENDENCIES
        ):

            raise DependencyReadinessError(
                "Unsupported dependency."
            )

        if status not in READINESS_STATES:

            raise DependencyReadinessError(
                "Unsupported readiness state."
            )

        if not is_non_empty_string(reason):

            raise DependencyReadinessError(
                "A readiness reason is required."
            )

        if (
            evidence_reference is not None
            and not is_non_empty_string(
                evidence_reference
            )
        ):

            raise DependencyReadinessError(
                "Invalid evidence reference."
            )

        if (
            status == "verified"
            and not is_non_empty_string(
                evidence_reference
            )
        ):

            raise DependencyReadinessError(
                "Verified readiness requires "
                "an evidence reference."
            )

        record = DependencyReadiness(
            component_id=component_id,
            status=status,
            evidence_reference=(
                evidence_reference
            ),
            reason=reason.strip(),
        )

        self._dependencies[
            component_id
        ] = record

        return deepcopy(record)


    def require_verified_dependency(
        self,
        component_id,
    ):

        record = (
            self.get_dependency_readiness(
                component_id
            )
        )

        if record.status != "verified":

            raise DependencyReadinessError(
                f"{component_id} is not verified: "
                f"{record.status}."
            )

        return record


    def assess_mode_readiness(
        self,
        mode=None,
    ):

        selected = (
            self._active_mode
            if mode is None
            else mode
        )

        policy = self.get_policy(selected)

        required = tuple(
            policy[
                "required_verified_dependencies"
            ]
        )

        missing = tuple(
            component
            for component in required
            if self._dependencies[
                component
            ].status != "verified"
        )

        return {
            "mode": selected,
            "dependency_ready": not missing,
            "required_dependencies": required,
            "unverified_dependencies": missing,
            "route_availability_checked": False,
        }


    def _require_mode_readiness(
        self,
        mode,
    ):

        assessment = (
            self.assess_mode_readiness(mode)
        )

        if not assessment[
            "dependency_ready"
        ]:

            missing = ", ".join(
                assessment[
                    "unverified_dependencies"
                ]
            )

            raise DependencyReadinessError(
                f"{mode} mode requires verified "
                f"dependencies: {missing}."
            )


    # ==============================================
    # 5.3 Explicit mode transitions
    # ==============================================

    def transition_to(
        self,
        target_mode,
        reason,
    ):

        if target_mode not in SUPPORTED_MODES:

            raise InvalidModeError(
                "Unsupported target mode."
            )

        if not is_non_empty_string(reason):

            raise ModeTransitionError(
                "A transition reason is required."
            )

        if target_mode == self._active_mode:

            raise ModeTransitionError(
                "Target mode is already active."
            )

        self._require_mode_readiness(
            target_mode
        )

        transition_index = (
            len(self._transition_history) + 1
        )

        readiness_digest = stable_digest([
            asdict(item)
            for item in self._dependency_snapshot()
        ])

        identity = {
            "interface_version": INTERFACE_VERSION,
            "transition_index": transition_index,
            "previous_mode": self._active_mode,
            "target_mode": target_mode,
            "reason": reason.strip(),
            "readiness_digest": readiness_digest,
            "configuration_digest": (
                self._configuration_digest
            ),
        }

        transition = ModeTransition(
            transition_id=(
                "MODE-TRN-"
                + stable_digest(identity)[:32]
            ),
            transition_index=transition_index,
            previous_mode=self._active_mode,
            target_mode=target_mode,
            reason=reason.strip(),
            readiness_digest=readiness_digest,
        )

        self._active_mode = target_mode

        self._transition_history.append(
            transition
        )

        return deepcopy(transition)


    # ==============================================
    # 5.4 Provider eligibility
    # ==============================================

    def assess_provider(
        self,
        provider_id,
    ):

        descriptor = (
            self._gateway
            .get_provider_descriptor(provider_id)
        )

        policy = self.get_policy()

        reasons = []

        if (
            self._active_mode
            not in descriptor.supported_execution_modes
        ):

            reasons.append(
                "provider_mode_unsupported"
            )

        if (
            descriptor.prediction_origin
            not in policy[
                "allowed_prediction_origins"
            ]
        ):

            reasons.append(
                "prediction_origin_not_permitted"
            )

        if not self.assess_mode_readiness()[
            "dependency_ready"
        ]:

            reasons.append(
                "mode_dependencies_unverified"
            )

        if (
            descriptor.prediction_origin
            == "external_model"
            and self._dependencies[
                "C3"
            ].status != "verified"
        ):

            reasons.append(
                "external_model_dependency_unverified"
            )

        return {
            "provider_id": provider_id,
            "mode": self._active_mode,
            "prediction_origin": (
                descriptor.prediction_origin
            ),
            "eligible": not reasons,
            "reasons": tuple(reasons),
            "runtime_availability_checked": False,
        }


    # ==============================================
    # 5.5 Execution context
    # ==============================================

    def _build_context(
        self,
        operation,
        route_id,
        request_id,
        snapshot,
        receipt_ids,
    ):

        identity = {
            "interface_version": INTERFACE_VERSION,
            "operation": operation,
            "active_mode": snapshot.active_mode,
            "route_id": route_id,
            "request_id": request_id,
            "transition_count": (
                snapshot.transition_count
            ),
            "state_digest": snapshot.state_digest,
            "gateway_receipt_ids": list(
                receipt_ids
            ),
        }

        return ModeExecutionContext(
            context_id=(
                "MODE-CTX-"
                + stable_digest(identity)[:32]
            ),
            interface_version=INTERFACE_VERSION,
            operation=operation,
            active_mode=snapshot.active_mode,
            route_id=route_id,
            request_id=request_id,
            transition_count=(
                snapshot.transition_count
            ),
            state_digest=snapshot.state_digest,
            gateway_receipt_ids=tuple(
                receipt_ids
            ),
            fallback_used=False,
        )


    def _require_data_origin(
        self,
        record,
    ):

        if not isinstance(record, dict):

            raise ModeRequestError(
                "Canonical record must be "
                "a dictionary."
            )

        allowed = self.get_policy()[
            "allowed_data_origins"
        ]

        if record.get("data_origin") not in allowed:

            raise ModePolicyError(
                "Data origin is not permitted "
                "in the active mode."
            )


    # ==============================================
    # 5.6 Managed prediction execution
    # ==============================================

    def execute_prediction(
        self,
        provider_id,
        request,
    ):

        if not isinstance(
            request,
            PredictionRequest,
        ):

            raise ModeRequestError(
                "Invalid prediction request."
            )

        if not is_non_empty_string(
            request.request_id
        ):

            raise ModeRequestError(
                "Invalid request identifier."
            )

        if (
            request.execution_mode
            != self._active_mode
        ):

            raise ModePolicyError(
                "Request mode does not match "
                "the active execution mode."
            )

        self._require_mode_readiness(
            self._active_mode
        )

        self._require_data_origin(
            request.observation
        )

        self._require_data_origin(
            request.feature_set
        )

        assessment = self.assess_provider(
            provider_id
        )

        if not assessment["eligible"]:

            raise ModePolicyError(
                "; ".join(
                    assessment["reasons"]
                )
            )

        snapshot = self.get_snapshot()

        try:

            result = (
                self._gateway.execute_prediction(
                    provider_id,
                    request,
                )
            )

        except IntegrationGatewayError as error:

            raise ManagedExecutionError(
                operation="prediction",
                mode=snapshot.active_mode,
                route_id=provider_id,
                cause=error,
            ) from error

        context = self._build_context(
            operation="prediction",
            route_id=provider_id,
            request_id=request.request_id,
            snapshot=snapshot,
            receipt_ids=(
                result.receipt.receipt_id,
            ),
        )

        return ManagedPredictionResult(
            result=result,
            context=context,
        )


    # ==============================================
    # 5.7 Managed adapter execution
    # ==============================================

    def execute_adapter(
        self,
        adapter_id,
        record,
        context=None,
    ):

        if not isinstance(
            record,
            ExternalRecord,
        ):

            raise ModeRequestError(
                "Invalid external record."
            )

        if not is_non_empty_string(
            record.request_id
        ):

            raise ModeRequestError(
                "Invalid external request ID."
            )

        if (
            context is not None
            and not isinstance(
                context,
                AdapterContext,
            )
        ):

            raise ModeRequestError(
                "Invalid adapter context."
            )

        policy = self.get_policy()

        if not policy[
            "allow_external_adapters"
        ]:

            raise ModePolicyError(
                "External adapters are prohibited "
                "in the active mode."
            )

        self._require_mode_readiness(
            self._active_mode
        )

        descriptor = (
            self._gateway
            .get_adapter_descriptor(adapter_id)
        )

        if (
            record.source_component
            != descriptor.source_component
        ):

            raise ModePolicyError(
                "Adapter source component mismatch."
            )

        self.require_verified_dependency(
            descriptor.source_component
        )

        if record.data_origin != "external":

            raise ModePolicyError(
                "External adapter requires "
                "external source data."
            )

        if context is not None:

            for field in (
                "observation",
                "feature_set",
                "prediction",
            ):

                canonical = getattr(
                    context,
                    field,
                    None,
                )

                if canonical is not None:

                    self._require_data_origin(
                        canonical
                    )

        snapshot = self.get_snapshot()

        try:

            result = self._gateway.execute_adapter(
                adapter_id,
                record,
                context,
            )

        except IntegrationGatewayError as error:

            raise ManagedExecutionError(
                operation="adaptation",
                mode=snapshot.active_mode,
                route_id=adapter_id,
                cause=error,
            ) from error

        canonical = (
            result.result.canonical_record
        )

        if "data_origin" in canonical:

            self._require_data_origin(
                canonical
            )

        if record.record_type == "prediction":

            if (
                canonical.get("execution_mode")
                != snapshot.active_mode
            ):

                raise ModePolicyError(
                    "Adapted prediction mode "
                    "does not match active mode."
                )

            if (
                canonical.get("prediction_origin")
                not in policy[
                    "allowed_prediction_origins"
                ]
            ):

                raise ModePolicyError(
                    "Adapted prediction origin "
                    "is not permitted."
                )

        context_result = self._build_context(
            operation="adaptation",
            route_id=adapter_id,
            request_id=record.request_id,
            snapshot=snapshot,
            receipt_ids=(
                result.receipt.receipt_id,
            ),
        )

        return ManagedAdaptationResult(
            result=result,
            context=context_result,
        )


    # ==============================================
    # 5.8 Managed external prediction bundle
    # ==============================================

    def execute_external_prediction_bundle(
        self,
        request,
    ):

        if not isinstance(
            request,
            ExternalPredictionBundleRequest,
        ):

            raise ModeRequestError(
                "Invalid external bundle request."
            )

        policy = self.get_policy()

        if not policy[
            "allow_external_prediction_bundle"
        ]:

            raise ModePolicyError(
                "External prediction bundles "
                "are prohibited in the active mode."
            )

        self._require_mode_readiness(
            self._active_mode
        )

        self.require_verified_dependency("C3")

        self._require_data_origin(
            request.observation
        )

        self._require_data_origin(
            request.feature_set
        )

        snapshot = self.get_snapshot()

        route_id = (
            f"{request.prediction_adapter_id}"
            f"|{request.capability_adapter_id}"
        )

        try:

            result = (
                self._gateway
                .execute_external_prediction_bundle(
                    request
                )
            )

        except IntegrationGatewayError as error:

            raise ManagedExecutionError(
                operation="external_prediction_bundle",
                mode=snapshot.active_mode,
                route_id=route_id,
                cause=error,
            ) from error

        if (
            result.prediction["execution_mode"]
            != snapshot.active_mode
        ):

            raise ModePolicyError(
                "Bundle prediction mode does not "
                "match the active mode."
            )

        if (
            result.prediction["prediction_origin"]
            not in policy[
                "allowed_prediction_origins"
            ]
        ):

            raise ModePolicyError(
                "Bundle prediction origin "
                "is not permitted."
            )

        self._require_data_origin(
            result.prediction
        )

        context = self._build_context(
            operation="external_prediction_bundle",
            route_id=route_id,
            request_id=request.bundle_id,
            snapshot=snapshot,
            receipt_ids=tuple(
                receipt.receipt_id
                for receipt in result.receipts
            ),
        )

        return ManagedBundleResult(
            result=result,
            context=context,
        )
