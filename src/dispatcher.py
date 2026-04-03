"""
Operator Dispatcher: Registry-based routing system.

The Dispatcher uses the Registry pattern to route function calls to the correct
backend (CPU, CUDA, etc.) based on the input Tensor's device attribute.
"""

from typing import Callable, Dict, Any, Optional
from src.tensor import Tensor


class Dispatcher:
    """
    Registry-based operator dispatcher.

    Routes tensor operations to CPU/CUDA implementations based on tensor device.
    Uses a nested dictionary structure: ops_registry[op_name][device_type] = func
    """

    def __init__(self):
        """Initialize an empty operator registry."""
        self.ops_registry: Dict[str, Dict[str, Callable]] = {}

    def register(self, op_name: str, device: str, func: Callable) -> None:
        """
        Register an operator implementation for a specific device.

        Args:
            op_name: Name of the operation (e.g., 'matmul', 'rmsnorm')
            device: Device type ('cpu', 'cuda', etc.)
            func: Implementation function
        """
        if op_name not in self.ops_registry:
            self.ops_registry[op_name] = {}

        self.ops_registry[op_name][device] = func

    def dispatch(self, op_name: str, tensor: Tensor, *args, **kwargs) -> Any:
        """
        Dispatch an operation to the correct backend.

        Args:
            op_name: Name of the operation
            tensor: Primary input tensor (determines routing device)
            *args: Additional positional arguments for the operation
            **kwargs: Keyword arguments for the operation

        Returns:
            Result of the operation

        Raises:
            ValueError: If operation is not registered or device is unsupported
        """
        # Extract device type: 'cuda:0' -> 'cuda', 'cpu' -> 'cpu'
        device_type = tensor.device.split(':')[0]

        if op_name not in self.ops_registry:
            raise ValueError(
                f"Operation '{op_name}' not registered. "
                f"Available ops: {list(self.ops_registry.keys())}"
            )

        if device_type not in self.ops_registry[op_name]:
            raise ValueError(
                f"Operation '{op_name}' not implemented for device '{device_type}'. "
                f"Available devices: {list(self.ops_registry[op_name].keys())}"
            )

        func = self.ops_registry[op_name][device_type]
        return func(tensor, *args, **kwargs)

    def get_registered_ops(self) -> Dict[str, list]:
        """
        Get a summary of all registered operations and their devices.

        Returns:
            Dictionary mapping op_name to list of supported devices
        """
        return {
            op_name: list(devices.keys())
            for op_name, devices in self.ops_registry.items()
        }


# Global dispatcher instance used throughout the framework
dispatcher = Dispatcher()
