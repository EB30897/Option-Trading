"""Tests run offline: no EDGAR calls from the committee (see config.settings.load_settings)."""

import os

os.environ.setdefault("OPTIONS_COMMITTEE_OFFLINE", "1")
