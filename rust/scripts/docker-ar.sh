#!/bin/sh
# Run ar inside the rsbuild container (glibc 2.31) with identical paths.
exec docker exec -w "$PWD" rsbuild ar "$@"
