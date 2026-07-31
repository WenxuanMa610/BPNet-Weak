"""
Model zoo for polyp segmentation.
"""

from .pranet import PraNet
from .acsnet import ACSNet
from .caranet import CaraNet
from .sanet import SANet
from .polyp_pvt import PolypPVT
from .textpolyp import TextPolyp
from .sepnet import SEPNet
from .boundary_promptnet import BPNet, BoundaryPromptNetAblation

__all__ = [
    'PraNet',
    'ACSNet', 
    'CaraNet',
    'SANet',
    'PolypPVT',
    'TextPolyp',
    'SEPNet',
    'BPNet',  # Main model: BPNet for weakly-supervised polyp segmentation
    'BoundaryPromptNetAblation'
]


def get_model(model_name, num_classes=1, **kwargs):
    """
    Get model by name.
    
    Args:
        model_name: Name of the model
        num_classes: Number of output classes
        **kwargs: Additional arguments for the model
    
    Returns:
        Model instance
    """
    model_dict = {
        'pranet': PraNet,
        'acsnet': ACSNet,
        'caranet': CaraNet,
        'sanet': SANet,
        'polyp_pvt': PolypPVT,
        'textpolyp': TextPolyp,
        'sepnet': SEPNet,
        'bpnet': BPNet,  # BPNet: weakly-supervised polyp segmentation
        'boundary_promptnet': BPNet,  # Alias for backward compatibility
    }
    
    if model_name.lower() not in model_dict:
        raise ValueError(f"Unknown model: {model_name}. Available models: {list(model_dict.keys())}")
    
    model_class = model_dict[model_name.lower()]
    
    # Handle special cases
    if model_name.lower() in ['bpnet', 'boundary_promptnet']:
        return model_class(num_classes=num_classes, **kwargs)
    elif model_name.lower() in ['pranet', 'acsnet', 'caranet', 'sanet']:
        # These models don't accept num_classes parameter
        return model_class()
    elif model_name.lower() in ['polyp_pvt', 'textpolyp', 'sepnet']:
        # These models accept num_classes
        return model_class(num_classes=num_classes)
    
    return model_class(num_classes=num_classes)


def get_ablation_model(variant='full'):
    """
    Get ablation study model variant.
    
    Args:
        variant: One of ['baseline', 'prompt', 'boundary_branch', 'boundary_loss', 'prompt_boundary', 'full']
    
    Returns:
        Model instance
    """
    return BoundaryPromptNetAblation(variant=variant)
