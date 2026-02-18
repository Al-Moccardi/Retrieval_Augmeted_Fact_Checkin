#!/usr/bin/env bash
set -euo pipefail

python -m unittest -v \
  backend.tests.test_api_suite \
  backend.tests.test_api_lifecycle_integration \
  backend.tests.test_api_schemas \
  backend.tests.test_auth
