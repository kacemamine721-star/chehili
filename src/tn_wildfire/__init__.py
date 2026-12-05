"""tn-wildfire: wildfire susceptibility and spread modelling for Northern Tunisia."""

import os as _os
import sys as _sys

__version__ = "0.1.0"

# Other software (e.g. PostgreSQL/PostGIS on Windows) may set PROJ_LIB/PROJ_DATA to an incompatible proj.db.
# rasterio and pyproj ship their own PROJ data; drop foreign settings for this process only.
for _var in ("PROJ_LIB", "PROJ_DATA"):
    _val = _os.environ.get(_var)
    if _val and not _os.path.abspath(_val).startswith(_os.path.abspath(_sys.prefix)):
        del _os.environ[_var]
