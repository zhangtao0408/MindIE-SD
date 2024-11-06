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
# limitations under the License.

import os
import sys
import io
from datetime import datetime, timedelta
import re
import logging
from logging.handlers import BaseRotatingHandler
import configparser
import time

from ..env import ENV


POSITIVE_BOOLEAN = ['true', '1']
MINDIE_DEFAULTS_LOG_PATH = '~/mindie/log/'
MAX_PATH_LEN = 4096
FILE_OWNER_SHIP = 0o640
PATH_OWNER_SHIP = 0o750
MB = 1024 * 1024
MAX_LOG_STRING_LEN = 256

def get_pid():
    return os.getpid()


def get_uid():
    return os.getuid()


def check_owner_permission(file_path, max_mode) -> bool:
    # check owner
    file_owner = os.stat(file_path).st_uid
    cur_owner = get_uid()
    if file_owner != cur_owner:
        logging.warning("File %s doesn't belong to current user.", file_path)
        return False

    # check permission
    file_mode = os.stat(file_path).st_mode & 0o777 # use 777 as mask to get 3-digit octal number
    file_mode_bin = bin(file_mode).zfill(9) # transeform into 9-bit binary number
    max_mode_bin = bin(max_mode).zfill(9) # transeform into 9-bit binary number
    for i in range(9): # 9 means 9-bit binary number, checking every bit
        if file_mode_bin[i + 2] > max_mode_bin[i + 2]: # 2 means the head of binary number '0b'
            logging.warning("The permission of %s is higher than %s.", file_path, oct(max_mode))
            return False

    return True


def check_path(file_path, checking_conf=False):
    # check path length
    if not file_path or len(file_path) >= MAX_PATH_LEN:
        return False

    # check if the path is symbolic link
    trimmed_path = file_path[:-1] if file_path.endswith('/') else file_path
    if os.path.islink(trimmed_path):
        logging.warning("File %s is a soft link.", file_path)
        return False

    if checking_conf:
        return check_owner_permission(trimmed_path, PATH_OWNER_SHIP)

    return True


class MindIELogFileHandler(BaseRotatingHandler):
    """
    Adapt from logging's TimedRotatingHandler and RotationFileHandler to combine both of their features.
    Beside, add more detail about controlling log files' owner ships and rotation.
    """
    def __init__(self, real_log_path, max_file_num, max_file_size, rotate_cycle_num, rotate_cycle):
        encoding = io.text_encoding(None)
        now_time_str = time.strftime("_%Y%m%d%H%M%S", time.localtime())
        init_log_file = "mindie-sd_" + str(get_pid()) + now_time_str + ".log"
        init_log_path = os.path.realpath(os.path.join(real_log_path, init_log_file))
        
        super().__init__(init_log_path, mode='a', encoding=encoding, delay=True, errors=None)
        self._real_log_path = real_log_path
        self._cur_log_file = init_log_path
        self._max_file_size = max_file_size
        self._max_file_num = max_file_num
        self._rotate_cycle_num = rotate_cycle_num
        self._rotate_cycle = rotate_cycle
        self._next_rollover = self._get_rollover_timepoint() # use time() since it is easier to compute

        # Be aware that, at this point, _cur_log_file is not created yet since the use of delay mode.
        log_path_files = os.listdir(real_log_path)
        log_files = []
        for it in log_path_files:
            real_file_path = os.path.realpath(os.path.join(real_log_path, it))
            time_str = self._get_time_str(it)
            if time_str and real_file_path.startswith(real_log_path) and os.path.exists(real_file_path):
                log_files.append((real_file_path, time_str))
        self._history_files = sorted(log_files, key=lambda x : x[1])
        # Deal with history file number by deleting oldest one
        self._delete_file_by_number()
        self._delete_file_by_time()

    def emit(self, record):
        try:
            if self.should_rollover(record):
                self.do_rollover()
            logging.FileHandler.emit(self, record)
        except Exception:
            self.handleError(record)

    def should_rollover(self, record):
        """
        This method will be called when a LogRecord is emitted.
        """
        # check if current log file exist and is valid
        if not os.path.exists(self._cur_log_file):
            return False
        if not os.path.isfile(self._cur_log_file):
            return False

        # check if current log file exceed max file size
        if self.stream is None:
            self.stream = self._open()
        if self._max_file_size > 0:
            msg = "%s\n" % self.format(record)
            self.stream.seek(0, 2)
            if self.stream.tell() + len(msg) >= self._max_file_size:
                return True
        
        # check if the timestamp of the current log exceeds next rollover time
        cur_time = int(time.time())
        if cur_time >= self._next_rollover:
            return True

        return False
    
    def do_rollover(self):
        """
        rotate log file according to file size and time interval
        """
        if self.stream:
            # when doing rollover, close the file object
            self.stream.close()
            self.stream = None

        # add current log file to history
        cur_log_name = os.path.basename(self._cur_log_file)
        cur_time_str = self._get_time_str(cur_log_name)
        self._history_files.append((self._cur_log_file, cur_time_str))

        # delete oldest file by file number constaint
        self._delete_file_by_number()

        # delete oldest file by time
        self._delete_file_by_time()

        self.rotate_file()
        if not self.delay:
            self.stream = self._open()

    def rotate_file(self):
        # modify backup file's owner ship
        os.chmod(self._cur_log_file, BACKUP_OWNER_SHIP)

        # rotate current log file path
        log_file_name = self._get_log_name()
        self._cur_log_file = os.path.join(self._real_log_path, log_file_name)

        # refresh next rollover time point, may have a very slight time difference,
        # but it won't matter since log files are built at least every second.
        self._next_rollover = self._get_rollover_timepoint()
    
    def _get_log_name(self):
        now_time_str = time.strftime("_%Y%m%d%H%M%S", time.localtime())
        log_file_name = "mindie-sd" + str(get_pid()) + now_time_str + ".log"
        return log_file_name
    
    def _get_time_str(self, file_name):
        log_time = None
        reg = re.compile(R"mindie-sd_\d+_(\d{4}\d{2}\d{2}\d{6}).log")
        match = re.match(reg, file_name)
        if match and len(match.groups()) > 0:
            log_time = match.group(1)
        return log_time

    def _get_rollover_timepoint(self):
        # rollover timepoint is everyday's midnight, no log file will have log that cross two days.
        now = time.time()
        tomorrow = datetime.fromtimestamp(now) + timedelta(days=1)
        tomorrow_midnight = datetime(tomorrow.year, tomorrow.month, tomorrow.day, 0, 0, 0) # midnight is 00:00
        rollover_timepoint = int(time.mktime(tomorrow_midnight.timetuple()))
        return rollover_timepoint

    def _delete_file_by_number(self):
        if self._max_file_num > 0:
            while len(self._history_files) >= self._max_file_num:
                self._remove_oldest_log()

    def _delete_file_by_time(self):
        date_format = "%Y%m%d%H%M%S"
        cur_date = datetime.fromtimestamp(time.mktime(time.localtime()))
        while self._history_files:
            oldest_log = self._history_files[0]
            log_time = time.strptime(oldest_log[1], date_format)
            log_date = datetime.fromtimestamp(time.mktime(log_time))
            
            if self._check_time_rotate(log_date, cur_date):
                break
            self._remove_oldest_log()
    
    def _check_daily(self, log_date, cur_date):
        return cur_date - log_date < timedelta(days=self._rotate_cycle_num)

    def _check_weekly(self, log_date, cur_date):
        return cur_date - log_date < timedelta(weeks=self._rotate_cycle_num)

    def _check_month(self, log_date, cur_date):
        if cur_date.year > log_date.year:
            return False
        # 20240306 vs 20240130 rotate_cycle_num=1
        if cur_date.month - log_date.month > self._rotate_cycle_num:
            return False
        # 20240306 vs 20240203 rotate_cycle_num=1, rotate one month and cur_day >= log_day
        if cur_date.month - log_date.month == self._rotate_cycle_num and cur_date.day >= log_date.day:
            return False
        return True

    def _check_year(self, log_date, cur_date):
        # 20240306 vs 20221230 rotate_cycle_num=1
        if cur_date.year - log_date.year > self._rotate_cycle_num:
            return False
        
        if cur_date.year - log_date.year == self._rotate_cycle_num:
            # 20240306 vs 20230208 rotate_cycle_num=1
            if cur_date.month > log_date.month:
                return False
            if cur_date.month == log_date.month:
                # 20240306 vs 20230301
                if cur_date.day >= log_date.day:
                    return False
        return True

    def _check_time_rotate(self, log_date, cur_date):
        match self._rotate_cycle:
            case "daily":
                return self._check_daily(log_date, cur_date)
            case "weekly":
                return self._check_weekly(log_date, cur_date)
            case "monthly":
                return self._check_month(log_date, cur_date)
            case "yearly":
                return self._check_year(log_date, cur_date)
            case _:
                raise ValueError(f"Unknown rotate cycle: {self._rotate_cycle}")

    def _remove_oldest_log(self):
        oldest_log = self._history_files.pop(0)
        if os.path.exists(oldest_log[0]):
            os.remove(oldest_log[0])

    def _open(self):
        create_flags = os.O_RDWR | os.O_CREAT
        open_func = os.fdopen(os.open(self._cur_log_file, create_flags, FILE_OWNER_SHIP),
                              self.mode, encoding=self.encoding, errors=self.errors)
        return open_func


class Base(type):
    _instances = {}

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            cls._instances[cls] = super(Base,
                                        cls).__call__(*args, **kwargs)
        return cls._instances[cls]


def str_to_loglevel(level_str):
    match level_str.upper():
        case "DEBUG":
            return logging.DEBUG
        case "INFO":
            return logging.INFO
        case "WARNING":
            return logging.WARNING
        case "ERROR":
            return logging.ERROR
        case "CRITICAL":
            return logging.CRITICAL
        case _:
            raise ValueError(f"Unknown log level: {level_str}")


class Logger(metaclass=Base):
    def __init__(self):
        self._logger = logging.getLogger('mindie-sd')
        log_level = str_to_loglevel(ENV.component_log_level)
        self._logger.setLevel(log_level)

        if ENV.disable_log:
            self._logger.disabled=True
            return
        if ENV.component_log_verbose in POSITIVE_BOOLEAN:
            # time pid tid 
            formatter = logging.Formatter(
                '%(asctime)s.%(msecs)03d [%(process)d] [%(thread)d] [MindIE-SD] ' \
                '[%(levelname)s] %(filename)s:%(lineno)d: %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
        else:
            formatter = logging.Formatter('%(asctime)s.%(msecs)03d: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

        if ENV.component_log_stdout in POSITIVE_BOOLEAN:
            print_handler = logging.StreamHandler(stream=sys.stdout)
            print_handler.setFormatter(formatter)
            print_handler.setLevel(log_level)
            self._logger.addHandler(print_handler)
        
        # check and standarlize the path
        log_base_path = ENV.mindie_log_path
        log_base_path = os.path.expanduser(log_base_path) # expand '~'
        # relative path
        if not log_base_path.startswith("/"):
            log_base_path = os.path.join(MINDIE_DEFAULTS_LOG_PATH, log_base_path)
            log_base_path = os.path.expanduser(log_base_path) # expand '~'
        
        real_log_path = ""
        if check_path(log_base_path):
            real_log_path = os.path.realpath(log_base_path)
        if real_log_path:
            if not os.path.exists(real_log_path):
                os.makedirs(real_log_path)
            os.chmod(real_log_path, PATH_OWNER_SHIP)
            debug_log_path = os.path.join(real_log_path, "debug")
            if not os.path.exists(debug_log_path):
                os.mkdir(debug_log_path)
            os.chmod(debug_log_path, PATH_OWNER_SHIP)
            file_handler = MindIELogFileHandler(debug_log_path,
                                                max_file_num=ENV.rotate_max_file_num,
                                                max_file_size=ENV.rotate_max_file_size*MB,
                                                rotate_cycle_num=ENV.rotate_cycle_num,
                                                rotate_cycle=ENV.rotate_cycle)
            file_handler.setFormatter(formatter)
            file_handler.setLevel(log_level)
            self._logger.addHandler(file_handler)
        else:
            logging.warning("Log file path is invalid or not exist, will not save log to log file!")
        self._logger.propagate = False
        self._cur_pid = str(get_pid())

    def send_word(self, level, msg, *args, **kwargs):
        if msg is not None:
            invalid_chars = {
                '\f', '\r', '\b', '\t', '\v', '\n',
                '\u000D', '\u000C', '\u000B', '\u0009',
                '\u0008', '\u007F'
            }
            for char in invalid_chars:
                msg = msg.replace(char, "")
            msg = re.sub(R"[ ]+", " ", msg)
            if len(msg) > MAX_LOG_STRING_LEN:
                msg = msg[:MAX_LOG_STRING_LEN]
        else:
            msg = f'log is None!'
        self._func_wrapper(level)(msg, *args, **kwargs)

    def error(self, word, *args, **kwargs):
        self.send_word("[ERROR]", word, *args, **kwargs)

    def warning(self, word, *args, **kwargs):
        self.send_word("[WARNING]", word, *args, **kwargs)

    def info(self, word, *args, **kwargs):
        self.send_word("[INFO]", word, *args, **kwargs)

    def debug(self, word, *args, **kwargs):
        self.send_word("[DEBUG]", word, *args, **kwargs)

    def _func_wrapper(self, level):
        if level == "[ERROR]":
            return self._logger.error
        elif level == '[WARNING]':
            return self._logger.warning
        elif level == "[INFO]":
            return self._logger.info
        elif level == "[DEBUG]":
            return self._logger.debug
        else:
            raise AttributeError(f'No such severity: {level}')


logger = Logger()


def mindie_assert_true(condition, message):
    if not condition:
        logger.error(message)
        raise ValueError(message)


def mindie_assert_false(condition, message):
    if condition:
        logger.error(message)
        raise ValueError(message)