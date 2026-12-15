#!/bin/sh
# Run from the worker repository. The image has no network and receives no real secrets.
set -eu
docker run --rm --network none --read-only --tmpfs /tmp:rw,size=256m \
  -v "$PWD/tests:/tests:ro" \
  -e SUPABASE_URL=https://db.invalid -e SUPABASE_SERVICE_ROLE_KEY=offline \
  -e GEMINI_API_KEY=offline -e GEOSPATIAL_AUTO_INGEST_ENABLED=0 -e HOME=/tmp \
  "${1:-geocongoai-mtumishi-worker:0.5.0rc2}" sh -ec '
    python -m pip check
    MTUMISHI_REQUIRE_AUTH=1 python -B -c "exec(open(\"/tests/check_container.py\").read())"
    python -B -m unittest discover -s /tests -p "test_*.py"
  '
