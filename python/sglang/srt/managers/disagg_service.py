"""Start bootstrap/kv-store-related server"""

import logging
import os

from sglang.srt.disaggregation.utils import (
    DisaggregationMode,
    KVClassType,
    TransferBackend,
    get_kv_class,
)
from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


def _should_create_ascend_mf_store(server_args: ServerArgs) -> bool:
    """Whether this prefill process should call create_config_store.

    Multiple independent prefill instances each default to ``node_rank=0``, so
    the legacy "create when node_rank==0" rule can recreate the shared Ascend MF
    store and invalidate peer SMEM sessions (``session not found`` / ret=-2000).

    ``ASCEND_MF_CREATE_STORE``:
      - ``auto`` / unset: create only when ``node_rank == 0`` (backward compatible)
      - ``1`` / ``true``: always create on this process
      - ``0`` / ``false``: never create; join ``ASCEND_MF_STORE_URL`` only
    """
    mode = os.getenv("ASCEND_MF_CREATE_STORE", "auto").strip().lower()
    if mode in ("1", "true", "yes"):
        return True
    if mode in ("0", "false", "no"):
        return False
    if mode not in ("auto", ""):
        logger.warning(
            "Invalid ASCEND_MF_CREATE_STORE=%r, falling back to auto "
            "(create when node_rank==0).",
            mode,
        )
    return server_args.node_rank == 0


def start_disagg_service(
    server_args: ServerArgs,
):
    # Start kv bootstrap server on prefill
    disagg_mode = DisaggregationMode(server_args.disaggregation_mode)
    transfer_backend = TransferBackend(server_args.disaggregation_transfer_backend)

    if disagg_mode == DisaggregationMode.PREFILL:
        # only start bootstrap server on prefill tm
        kv_bootstrap_server_class = get_kv_class(
            transfer_backend, KVClassType.BOOTSTRAP_SERVER
        )
        bootstrap_server = kv_bootstrap_server_class(
            host=server_args.host,
            port=server_args.disaggregation_bootstrap_port,
        )
        is_create_store = (
            transfer_backend == TransferBackend.ASCEND
            and _should_create_ascend_mf_store(server_args)
        )
        if is_create_store:
            try:
                from memfabric_hybrid import create_config_store

                ascend_url = os.getenv("ASCEND_MF_STORE_URL")
                logger.info(
                    "Creating Ascend MF store at ASCEND_MF_STORE_URL=%s "
                    "(ASCEND_MF_CREATE_STORE=%s, node_rank=%s)",
                    ascend_url,
                    os.getenv("ASCEND_MF_CREATE_STORE", "auto"),
                    server_args.node_rank,
                )
                create_config_store(ascend_url)
            except Exception as e:
                error_message = f"Failed create mf store, invalid ascend_url."
                error_message += f" With exception {e}"
                raise error_message
        elif transfer_backend == TransferBackend.ASCEND:
            logger.info(
                "Skip creating Ascend MF store "
                "(ASCEND_MF_CREATE_STORE=%s, node_rank=%s); "
                "joining existing ASCEND_MF_STORE_URL=%s",
                os.getenv("ASCEND_MF_CREATE_STORE", "auto"),
                server_args.node_rank,
                os.getenv("ASCEND_MF_STORE_URL"),
            )

        return bootstrap_server
