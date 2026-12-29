import os
import sys
import tempfile

# Never touch the real database: point it at a throwaway file before any
# backend module is imported. Tests that need a clean DB set their own.
os.environ.setdefault("OCUSCAN_DB_PATH", os.path.join(tempfile.mkdtemp(prefix="ocuscan-test-"), "test.db"))
os.environ.setdefault("OCUSCAN_SEED_DEMO", "0")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
