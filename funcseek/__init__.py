__version__ = "0.1.0"

import numpy as _np
# Restore numpy 1.x type aliases removed in numpy 2.0.
# Required for tensorflow 2.15.x and tensorflow-addons 0.23.0 compatibility.
import warnings as _warnings
with _warnings.catch_warnings():
    _warnings.simplefilter('ignore')
    _numpy2_aliases = {
        'complex_': 'complex128',
        'float_':   'float64',
        'string_':  'bytes_',
        'unicode_': 'str_',
    }
    for _alias, _target in _numpy2_aliases.items():
        if not hasattr(_np, _alias):
            setattr(_np, _alias, getattr(_np, _target))
