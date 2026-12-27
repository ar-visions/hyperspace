#!/bin/sh
set -eu
case "$1" in
    eyes|gaze) set -- "--$1" true ;;
    hands|point|handfind)
        set -- "--$1" true --epochs 30 --size 8000 --batch 64 ;;
    *) exit 2 ;;
esac
exec hytrain --hidden true "$@"
