
from __future__ import annotations

import hashlib
import json

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

from prediction_provider import (
    PredictionProvider,
    PredictionProviderError,
    PredictionRequest,
    PredictionResponse,
    ProviderDescriptor,
    validate_provider_descriptor,
    execute_prediction as run_prediction_provider,
)

from external_adapter import (
    ExternalAdapter,
    ExternalAdapterError,
    AdapterDescriptor,
    AdapterContext,
    AdapterResult,
    ExternalRecord,
    validate_descriptor,
    execute_adapter as run_external_adapter,
)

from validate_explanation_contract import (
    validate_model_alignment,
)


ROOT_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    ROOT_DIR
    / "configs"
    / "architecture"
    / "integration_gateway_config.json"
)

INTERFACE_VERSION = "integration-gateway-v1.0.0"

CONFIG_VERSION = (
    "integration-gateway-config-v1.0.0"
)

SUPPORTED_MODES = (
    "standalone",
    "hybrid",
    "integrated",
)

SUPPORTED_OPERATIONS = (
    "prediction",
    "adaptation",
    "external_prediction_bundle",
)


# ==================================================
# 1. Exception hierarchy
# ==================================================

class IntegrationGatewayError(Exception):
    """Base gateway exception."""


class GatewayConfigurationError(
    IntegrationGatewayError
):
    """Invalid gateway configuration."""


class GatewayRegistrationError(
    IntegrationGatewayError
):
    """Invalid or duplicate registration."""


class GatewayRoutingError(
    IntegrationGatewayError
):
    """Requested route is not registered."""


class GatewayRequestError(
    IntegrationGatewayError
):
    """Invalid gateway request."""


class GatewayDescriptorError(
    IntegrationGatewayError
):
    """Registered descriptor changed."""


class GatewayExecutionError(
    IntegrationGatewayError
):
    """Selected provider or adapter failed."""

    def __init__(
        self,
        operation,
        route_id,
        request_id,
        cause,
    ):

        self.operation = operation
        self.route_id = route_id
        self.request_id = request_id
        self.cause_type = type(cause).__name__

        super().__init__(
            f"{operation} failed for route "
            f"{route_id}: {self.cause_type}"
        )


class GatewayBundleError(
    IntegrationGatewayError
):
    """External prediction bundle failed."""

    def __init__(
        self,
        bundle_id,
        stage,
        cause,
        completed_receipts=(),
    ):

        self.bundle_id = bundle_id
        self.stage = stage
        self.cause_type = type(cause).__name__

        self.completed_receipts = tuple(
            deepcopy(completed_receipts)
        )

        super().__init__(
            f"Bundle {bundle_id} failed at "
            f"{stage}: {self.cause_type}"
        )


# ==================================================
# 2. Gateway result structures
# ==================================================

@dataclass(frozen=True)
class ExecutionReceipt:

    receipt_id: str
    gateway_version: str
    operation: str
    request_id: str
    route_id: str
    route_version: str
    execution_mode: str | None
    execution_status: str
    input_digest: str
    output_digest: str
    fallback_used: bool
    retry_count: int


@dataclass(frozen=True)
class GatewayPredictionResult:

    response: PredictionResponse
    receipt: ExecutionReceipt


@dataclass(frozen=True)
class GatewayAdaptationResult:

    result: AdapterResult
    receipt: ExecutionReceipt


@dataclass(frozen=True)
class ExternalPredictionBundleRequest:

    bundle_id: str
    prediction_adapter_id: str
    capability_adapter_id: str
    prediction_record: ExternalRecord
    capability_record: ExternalRecord
    observation: dict
    feature_set: dict


@dataclass(frozen=True)
class GatewayBundleResult:

    bundle_id: str
    prediction: dict
    model_capability: dict
    prediction_adaptation: AdapterResult
    capability_adaptation: AdapterResult
    receipts: tuple[ExecutionReceipt, ...]
    bundle_digest: str


# ==================================================
# 3. Utility functions
# ==================================================

def is_non_empty_string(value):

    return (
        isinstance(value, str)
        and bool(value.strip())
    )


def stable_digest(value):

    serialized = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def load_config(path=CONFIG_PATH):

    with Path(path).open(
        "r",
        encoding="utf-8-sig",
    ) as file:

        return json.load(file)


# ==================================================
# 4. Configuration validation
# ==================================================

def validate_config(config):

    if not isinstance(config, dict):

        return [
            "Gateway configuration must be a dictionary."
        ]

    expected = {
        "config_version": CONFIG_VERSION,
        "interface_version": INTERFACE_VERSION,
        "routing_strategy": "explicit",
        "default_execution_mode": "standalone",
        "supported_execution_modes": list(
            SUPPORTED_MODES
        ),
        "allow_silent_fallback": False,
        "allow_automatic_retry": False,
        "allow_duplicate_registration": False,
        "require_contract_validation": True,
        "require_descriptor_consistency": True,
        "record_execution_receipts": True,
        "record_raw_payloads_in_receipts": False,
        "supported_operations": list(
            SUPPORTED_OPERATIONS
        ),
    }

    errors = []

    if set(config) != set(expected):

        errors.append(
            "Invalid gateway configuration fields."
        )

    for key, expected_value in expected.items():

        if key not in config:
            continue

        actual = config[key]

        if type(expected_value) is bool:

            if actual is not expected_value:

                errors.append(
                    f"Invalid policy: {key}."
                )

        elif actual != expected_value:

            errors.append(
                f"Invalid configuration value: {key}."
            )

    return errors


# ==================================================
# 5. Execution receipt creation
# ==================================================

def build_receipt(
    operation,
    request_id,
    route_id,
    route_version,
    execution_mode,
    input_digest,
    output_digest,
):

    identity = {
        "gateway_version": INTERFACE_VERSION,
        "operation": operation,
        "request_id": request_id,
        "route_id": route_id,
        "route_version": route_version,
        "execution_mode": execution_mode,
        "input_digest": input_digest,
        "output_digest": output_digest,
    }

    receipt_id = (
        "GW-RCP-"
        + stable_digest(identity)[:32]
    )

    return ExecutionReceipt(
        receipt_id=receipt_id,
        gateway_version=INTERFACE_VERSION,
        operation=operation,
        request_id=request_id,
        route_id=route_id,
        route_version=route_version,
        execution_mode=execution_mode,
        execution_status="completed",
        input_digest=input_digest,
        output_digest=output_digest,
        fallback_used=False,
        retry_count=0,
    )


# ==================================================
# 6. Integration Gateway
# ==================================================

class IntegrationGateway:

    def __init__(self, config=None):

        try:

            supplied_config = (
                load_config()
                if config is None
                else deepcopy(config)
            )

        except Exception as error:

            raise GatewayConfigurationError(
                "Gateway configuration could "
                "not be loaded."
            ) from error

        errors = validate_config(
            supplied_config
        )

        if errors:

            raise GatewayConfigurationError(
                "; ".join(errors)
            )

        self._config = supplied_config

        self._providers = {}
        self._provider_descriptors = {}

        self._adapters = {}
        self._adapter_descriptors = {}


    # ==============================================
    # 6.1 Registry management
    # ==============================================

    def register_provider(self, provider):

        if not isinstance(
            provider,
            PredictionProvider,
        ):

            raise GatewayRegistrationError(
                "Invalid prediction provider."
            )

        try:

            descriptor = provider.describe()

            errors = validate_provider_descriptor(
                descriptor
            )

        except Exception as error:

            raise GatewayRegistrationError(
                "Provider descriptor validation failed."
            ) from error

        if errors:

            raise GatewayRegistrationError(
                "; ".join(errors)
            )

        provider_id = descriptor.provider_id

        if provider_id in self._providers:

            raise GatewayRegistrationError(
                f"Provider already registered: "
                f"{provider_id}"
            )

        self._providers[provider_id] = provider

        self._provider_descriptors[
            provider_id
        ] = deepcopy(descriptor)

        return provider_id


    def register_adapter(self, adapter):

        if not isinstance(
            adapter,
            ExternalAdapter,
        ):

            raise GatewayRegistrationError(
                "Invalid external adapter."
            )

        try:

            descriptor = adapter.describe()

            errors = validate_descriptor(
                descriptor
            )

        except Exception as error:

            raise GatewayRegistrationError(
                "Adapter descriptor validation failed."
            ) from error

        if errors:

            raise GatewayRegistrationError(
                "; ".join(errors)
            )

        adapter_id = descriptor.adapter_id

        if adapter_id in self._adapters:

            raise GatewayRegistrationError(
                f"Adapter already registered: "
                f"{adapter_id}"
            )

        self._adapters[adapter_id] = adapter

        self._adapter_descriptors[
            adapter_id
        ] = deepcopy(descriptor)

        return adapter_id


    def list_providers(self):

        return tuple(
            deepcopy(
                self._provider_descriptors[key]
            )
            for key in sorted(
                self._provider_descriptors
            )
        )


    def list_adapters(self):

        return tuple(
            deepcopy(
                self._adapter_descriptors[key]
            )
            for key in sorted(
                self._adapter_descriptors
            )
        )


    def get_provider_descriptor(
        self,
        provider_id,
    ):

        if (
            not is_non_empty_string(provider_id)
            or provider_id
            not in self._provider_descriptors
        ):

            raise GatewayRoutingError(
                "Requested provider is not registered."
            )

        return deepcopy(
            self._provider_descriptors[
                provider_id
            ]
        )


    def get_adapter_descriptor(
        self,
        adapter_id,
    ):

        if (
            not is_non_empty_string(adapter_id)
            or adapter_id
            not in self._adapter_descriptors
        ):

            raise GatewayRoutingError(
                "Requested adapter is not registered."
            )

        return deepcopy(
            self._adapter_descriptors[
                adapter_id
            ]
        )


    def unregister_provider(
        self,
        provider_id,
    ):

        self.get_provider_descriptor(
            provider_id
        )

        del self._providers[provider_id]

        del self._provider_descriptors[
            provider_id
        ]


    def unregister_adapter(
        self,
        adapter_id,
    ):

        self.get_adapter_descriptor(
            adapter_id
        )

        del self._adapters[adapter_id]

        del self._adapter_descriptors[
            adapter_id
        ]


    # ==============================================
    # 6.2 Descriptor consistency
    # ==============================================

    def _check_provider_descriptor(
        self,
        provider_id,
    ):

        expected = self.get_provider_descriptor(
            provider_id
        )

        try:

            current = self._providers[
                provider_id
            ].describe()

            errors = validate_provider_descriptor(
                current
            )

        except Exception as error:

            raise GatewayDescriptorError(
                "Provider descriptor check failed."
            ) from error

        if errors or current != expected:

            raise GatewayDescriptorError(
                "Registered provider descriptor changed."
            )

        return expected


    def _check_adapter_descriptor(
        self,
        adapter_id,
    ):

        expected = self.get_adapter_descriptor(
            adapter_id
        )

        try:

            current = self._adapters[
                adapter_id
            ].describe()

            errors = validate_descriptor(
                current
            )

        except Exception as error:

            raise GatewayDescriptorError(
                "Adapter descriptor check failed."
            ) from error

        if errors or current != expected:

            raise GatewayDescriptorError(
                "Registered adapter descriptor changed."
            )

        return expected


    # ==============================================
    # 6.3 Prediction execution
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

            raise GatewayRequestError(
                "Invalid prediction request."
            )

        if not is_non_empty_string(
            request.request_id
        ):

            raise GatewayRequestError(
                "Invalid prediction request identifier."
            )

        descriptor = (
            self._check_provider_descriptor(
                provider_id
            )
        )

        if (
            request.execution_mode
            not in SUPPORTED_MODES
        ):

            raise GatewayRequestError(
                "Unsupported execution mode."
            )

        if (
            request.execution_mode
            not in descriptor.supported_execution_modes
        ):

            raise GatewayRoutingError(
                "Selected provider does not support "
                "the requested execution mode."
            )

        original_request = deepcopy(request)

        try:

            input_digest = stable_digest(
                asdict(original_request)
            )

        except (TypeError, ValueError) as error:

            raise GatewayRequestError(
                "Prediction request is not "
                "serializable."
            ) from error

        try:

            response = run_prediction_provider(
                self._providers[provider_id],
                deepcopy(original_request),
            )

        except PredictionProviderError as error:

            raise GatewayExecutionError(
                operation="prediction",
                route_id=provider_id,
                request_id=request.request_id,
                cause=error,
            ) from error

        self._check_provider_descriptor(
            provider_id
        )

        if request != original_request:

            raise GatewayRequestError(
                "Original prediction request changed."
            )

        output_digest = stable_digest(
            asdict(response)
        )

        receipt = build_receipt(
            operation="prediction",
            request_id=request.request_id,
            route_id=provider_id,
            route_version=(
                descriptor.provider_version
            ),
            execution_mode=(
                request.execution_mode
            ),
            input_digest=input_digest,
            output_digest=output_digest,
        )

        return GatewayPredictionResult(
            response=deepcopy(response),
            receipt=receipt,
        )


    # ==============================================
    # 6.4 External adaptation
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

            raise GatewayRequestError(
                "Invalid external record."
            )

        if not is_non_empty_string(
            record.request_id
        ):

            raise GatewayRequestError(
                "Invalid external request identifier."
            )

        if context is None:
            context = AdapterContext()

        if not isinstance(
            context,
            AdapterContext,
        ):

            raise GatewayRequestError(
                "Invalid adapter context."
            )

        descriptor = (
            self._check_adapter_descriptor(
                adapter_id
            )
        )

        original_record = deepcopy(record)

        original_context = deepcopy(context)

        try:

            input_digest = stable_digest({
                "record": asdict(
                    original_record
                ),
                "context": asdict(
                    original_context
                ),
            })

        except (TypeError, ValueError) as error:

            raise GatewayRequestError(
                "Adapter input is not serializable."
            ) from error

        try:

            result = run_external_adapter(
                self._adapters[adapter_id],
                deepcopy(original_record),
                deepcopy(original_context),
            )

        except ExternalAdapterError as error:

            raise GatewayExecutionError(
                operation="adaptation",
                route_id=adapter_id,
                request_id=record.request_id,
                cause=error,
            ) from error

        self._check_adapter_descriptor(
            adapter_id
        )

        if (
            record != original_record
            or context != original_context
        ):

            raise GatewayRequestError(
                "Original adapter input changed."
            )

        output_digest = stable_digest(
            asdict(result)
        )

        receipt = build_receipt(
            operation="adaptation",
            request_id=record.request_id,
            route_id=adapter_id,
            route_version=(
                descriptor.adapter_version
            ),
            execution_mode=None,
            input_digest=input_digest,
            output_digest=output_digest,
        )

        return GatewayAdaptationResult(
            result=deepcopy(result),
            receipt=receipt,
        )


    # ==============================================
    # 6.5 Bundle request validation
    # ==============================================

    def _validate_bundle_request(
        self,
        request,
    ):

        if not isinstance(
            request,
            ExternalPredictionBundleRequest,
        ):

            raise GatewayRequestError(
                "Invalid external bundle request."
            )

        for field in (
            "bundle_id",
            "prediction_adapter_id",
            "capability_adapter_id",
        ):

            if not is_non_empty_string(
                getattr(request, field)
            ):

                raise GatewayRequestError(
                    f"Invalid bundle field: {field}."
                )

        if not isinstance(
            request.observation,
            dict,
        ):

            raise GatewayRequestError(
                "Bundle observation is required."
            )

        if not isinstance(
            request.feature_set,
            dict,
        ):

            raise GatewayRequestError(
                "Bundle feature set is required."
            )

        if not isinstance(
            request.prediction_record,
            ExternalRecord,
        ):

            raise GatewayRequestError(
                "External prediction record required."
            )

        if not isinstance(
            request.capability_record,
            ExternalRecord,
        ):

            raise GatewayRequestError(
                "External capability record required."
            )

        for record, expected_type in (
            (
                request.prediction_record,
                "prediction",
            ),
            (
                request.capability_record,
                "model_capability",
            ),
        ):

            if record.source_component != "C3":

                raise GatewayRequestError(
                    "Bundle records must originate "
                    "from Component 3."
                )

            if record.record_type != expected_type:

                raise GatewayRequestError(
                    "Bundle record type mismatch."
                )

            if record.data_origin != "external":

                raise GatewayRequestError(
                    "External bundle requires "
                    "external source declarations."
                )

            if not is_non_empty_string(
                record.request_id
            ):

                raise GatewayRequestError(
                    "Invalid bundle record request ID."
                )

        prediction_descriptor = (
            self._check_adapter_descriptor(
                request.prediction_adapter_id
            )
        )

        capability_descriptor = (
            self._check_adapter_descriptor(
                request.capability_adapter_id
            )
        )

        for descriptor, expected_type in (
            (
                prediction_descriptor,
                "prediction",
            ),
            (
                capability_descriptor,
                "model_capability",
            ),
        ):

            if (
                descriptor.source_component != "C3"
                or expected_type
                not in descriptor.supported_record_types
            ):

                raise GatewayRoutingError(
                    "Selected adapter does not "
                    "support the bundle operation."
                )


    # ==============================================
    # 6.6 External prediction bundle
    # ==============================================

    def execute_external_prediction_bundle(
        self,
        request,
    ):

        self._validate_bundle_request(
            request
        )

        original = deepcopy(request)

        completed_receipts = []

        prediction_context = AdapterContext(
            observation=deepcopy(
                original.observation
            ),
            feature_set=deepcopy(
                original.feature_set
            ),
        )

        try:

            prediction_execution = (
                self.execute_adapter(
                    original.prediction_adapter_id,
                    original.prediction_record,
                    prediction_context,
                )
            )

        except IntegrationGatewayError as error:

            raise GatewayBundleError(
                bundle_id=original.bundle_id,
                stage="prediction_adaptation",
                cause=error,
                completed_receipts=(
                    completed_receipts
                ),
            ) from error

        completed_receipts.append(
            prediction_execution.receipt
        )

        prediction = deepcopy(
            prediction_execution.result
            .canonical_record
        )

        capability_context = AdapterContext(
            observation=deepcopy(
                original.observation
            ),
            feature_set=deepcopy(
                original.feature_set
            ),
            prediction=deepcopy(prediction),
        )

        try:

            capability_execution = (
                self.execute_adapter(
                    original.capability_adapter_id,
                    original.capability_record,
                    capability_context,
                )
            )

        except IntegrationGatewayError as error:

            raise GatewayBundleError(
                bundle_id=original.bundle_id,
                stage="capability_adaptation",
                cause=error,
                completed_receipts=(
                    completed_receipts
                ),
            ) from error

        completed_receipts.append(
            capability_execution.receipt
        )

        capability = deepcopy(
            capability_execution.result
            .canonical_record
        )

        errors = validate_model_alignment(
            prediction,
            original.feature_set,
            capability,
        )

        if errors:

            cause = GatewayRequestError(
                "; ".join(errors)
            )

            raise GatewayBundleError(
                bundle_id=original.bundle_id,
                stage="model_alignment",
                cause=cause,
                completed_receipts=(
                    completed_receipts
                ),
            ) from cause

        if request != original:

            raise GatewayRequestError(
                "Original bundle request changed."
            )

        bundle_digest = stable_digest({
            "bundle_id": original.bundle_id,
            "prediction": prediction,
            "model_capability": capability,
            "receipts": [
                asdict(receipt)
                for receipt in completed_receipts
            ],
        })

        return GatewayBundleResult(
            bundle_id=original.bundle_id,
            prediction=prediction,
            model_capability=capability,
            prediction_adaptation=deepcopy(
                prediction_execution.result
            ),
            capability_adaptation=deepcopy(
                capability_execution.result
            ),
            receipts=tuple(
                completed_receipts
            ),
            bundle_digest=bundle_digest,
        )
