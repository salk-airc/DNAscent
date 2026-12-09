#!/bin/sh
# Run gcc inside the rsbuild container (glibc 2.31) with identical paths.
exec docker exec -w "$PWD" rsbuild gcc "$@"
