"""List recorded training runs: python -m ml.compare [tracking-uri]"""

import sys

from ml.tracking import main

if __name__ == "__main__":
    sys.exit(main())
