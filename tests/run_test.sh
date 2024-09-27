#!/bin/bash

if command -v python3 &> /dev/null; then
    python_command=python3
else
    python_command=python
fi

current_directory=$(dirname "$(readlink -f "$0")")

${python_command} ${current_directory}/run.py 2>&1 | tee ${current_directory}/run.log

${python_command} ${current_directory}/scripts/unittest_summary.py ${current_directory}/run.log