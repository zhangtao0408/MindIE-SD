#!/usr/bin/env python
# coding=utf-8
# Copyright(C) 2024. Huawei Technologies Co.,Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License

import re
import argparse
import logging

logging.basicConfig(level=logging.ERROR)
logger = logging.getLogger(__name__)


# Function to parse the failures summary details
def parse_fail_summary(details, failure_error_count):
    details_list = details.split(', ')
    for item in details_list:
        key, value = item.split('=')
        value = int(value)
        if key == 'failures':
            failure_error_count[0] += value
        elif key == 'errors':
            failure_error_count[1] += value


def file_summary(log_file):
    # Matches summary message: "Ran X tests in Y.YYYs"
    test_summary_re = re.compile(r'Ran (\d+) tests? in ([\d\.]+)s')
    # Matches failure summary message: "FAILED (details)"
    fail_summary_re = re.compile(r'FAILED \((.*?)\)')
    # Matches detailed fail or error message: "ERROR/FAIL: test_name (function)"
    error_fail_re = re.compile(r'(ERROR|FAIL): (\w+) \(([\w\.]+)\)')

    total_tests = 0
    total_time = 0.0
    failure_error_count = [0, 0]
    error_fail_details = []
    with open(log_file, 'r') as file:
        for line in file:
            # Parse test summary
            test_summary_match = test_summary_re.search(line)
            if test_summary_match:
                total_tests += int(test_summary_match.group(1))
                total_time += float(test_summary_match.group(2))
                continue
            
            # Parse fail summary
            fail_summary_match = fail_summary_re.search(line)
            if fail_summary_match:
                parse_fail_summary(fail_summary_match.group(1), failure_error_count)
                continue
            
            # Parse detailed error and fail information
            error_fail_match = error_fail_re.search(line)
            if error_fail_match:
                error_fail_details.append(line.strip())
    
    # Print aggregated results
    summary = (
        f"Total tests run: {total_tests}\n"
        f"Total time: {total_time:.3f}s\n"
        f"Failures: {failure_error_count[0]}\n"
        f"Errors: {failure_error_count[1]}\n"
        "\nDetailed error and fail information:\n"
    )
    summary += "\n".join(error_fail_details)
    logger.info(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize unitest logs.")
    parser.add_argument("file", help="unitest log file")
    args = parser.parse_args()

    file_summary(args.file)

    