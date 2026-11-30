#!/usr/bin/env bash
# Convenience wrapper — see scripts/start_stack.sh --help
exec "$(cd "$(dirname "$0")" && pwd)/scripts/start_stack.sh" "$@"
