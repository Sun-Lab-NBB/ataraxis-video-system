from typing import Literal
from pathlib import Path
from contextlib import contextmanager
from dataclasses import dataclass
from collections.abc import (
    Callable as Callable,
    Iterator,
)

import click
from _typeshed import Incomplete

from ..video import (
    DEFAULT_BLACKLISTED_NODES as DEFAULT_BLACKLISTED_NODES,
    VideoSystem as VideoSystem,
    CameraInterfaces as CameraInterfaces,
    HarvestersCamera as HarvestersCamera,
    OutputPixelFormats as OutputPixelFormats,
    EncoderSpeedPresets as EncoderSpeedPresets,
    GenicamConfiguration as GenicamConfiguration,
    add_cti_file as add_cti_file,
    check_cti_file as check_cti_file,
    read_genicam_node as read_genicam_node,
    discover_camera_ids as discover_camera_ids,
    format_genicam_node as format_genicam_node,
    harvester_connection as harvester_connection,
    check_gpu_availability as check_gpu_availability,
    enumerate_genicam_nodes as enumerate_genicam_nodes,
    check_ffmpeg_availability as check_ffmpeg_availability,
)
from ..orchestration import run_log_processing_pipeline as run_log_processing_pipeline

_CONTEXT_SETTINGS: dict[str, int]
_MCP_SERVER: str
_CLI_REFERENCE_SKILL: str
_AGENT_REPLACEMENTS: dict[str, str | None]

@dataclass(frozen=True, slots=True)
class _SharedConfigurationParameters:
    camera_index: int | None
    blacklisted_nodes: frozenset[str]
    def require_camera_index(self) -> int: ...

_pass_shared_parameters: Incomplete

def _report_command_failure[**P](command: Callable[P, None]) -> Callable[P, None]: ...

class _AgentGuardedGroup(click.Group):
    group_class = type
    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]: ...

def axvs_cli() -> None: ...
def cti_group() -> None: ...
@_report_command_failure
def set_cti_file(file_path: Path) -> None: ...
@_report_command_failure
def check_cti_status() -> None: ...
def check_group() -> None: ...
@_report_command_failure
def check_devices() -> None: ...
@_report_command_failure
def check_compatibility() -> None: ...
@_report_command_failure
def live_run(
    interface: str,
    camera_index: int,
    gpu_index: int,
    output_directory: Path,
    width: int,
    height: int,
    frame_rate: int,
    *,
    monochrome: bool,
) -> None: ...
@_report_command_failure
def process_log_archives(
    log_directory: Path,
    output_directory: Path,
    job_id: str | None,
    specifier: tuple[str, ...],
    *,
    workers: int,
    no_progress: bool,
) -> None: ...
@_report_command_failure
def run_mcp_server(transport: Literal["stdio", "streamable-http"]) -> None: ...
@click.pass_context
def configure_group(
    context: click.Context, camera_index: int | None, blacklisted_node: tuple[str, ...], *, no_blacklist: bool
) -> None: ...
@_pass_shared_parameters
@_report_command_failure
def read_genicam_configuration(shared: _SharedConfigurationParameters, node_name: str) -> None: ...
@_pass_shared_parameters
@_report_command_failure
def write_genicam_configuration(shared: _SharedConfigurationParameters, node_name: str, value: str) -> None: ...
@_pass_shared_parameters
@_report_command_failure
def dump_genicam_configuration(shared: _SharedConfigurationParameters, output_file: Path) -> None: ...
@_pass_shared_parameters
@_report_command_failure
def load_genicam_configuration(shared: _SharedConfigurationParameters, config_file: Path, *, strict: bool) -> None: ...
@contextmanager
def _connected_genicam_camera(shared: _SharedConfigurationParameters) -> Iterator[HarvestersCamera]: ...
