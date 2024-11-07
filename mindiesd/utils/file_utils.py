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


from functools import reduce
import os
import logging
import argparse

MAX_PATH_LENGTH = 4096
MAX_FILE_SIZE = 5 * 1024 * 1024 * 1024
MAX_FILENUM_PER_DIR = 1024
MAX_LINENUM_PER_FILE = 10 * 1024 * 1024

FLAG_OS_MAP = {
    'r': os.O_RDONLY, 'r+': os.O_RDWR,
    'w': os.O_CREAT | os.O_TRUNC | os.O_WRONLY,
    'w+': os.O_CREAT | os.O_TRUNC | os.O_RDWR,
    'a': os.O_CREAT | os.O_APPEND | os.O_WRONLY,
    'a+': os.O_CREAT | os.O_APPEND | os.O_RDWR,
    'x': os.O_CREAT | os.O_EXCL,
    "b": getattr(os, "O_BINARY", 0)
}


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def safe_open(file_path: str, mode='r', encoding=None, permission_mode=0o600, **kwargs):
    """
    Args:
        file_path (str): 文件路径
        mode (str): 文件打开模式
        encoding (str): 文件编码方式
        permission_mode: 文件权限模式
        max_path_length (int): 文件路径最大长度
        max_file_size (int): 文件最大大小，单位: 字节, 默认值10MB
        check_link (bool): 是否校验软链接
        kwargs:
    """
    max_path_length = kwargs.get('max_path_length', MAX_PATH_LENGTH)
    max_file_size = kwargs.get('max_file_size', MAX_FILE_SIZE)
    check_link = kwargs.get('check_link', True)

    file_path = standardize_path(file_path, max_path_length, check_link)
    check_file_safety(file_path, max_file_size)

    flags = []
    for item in list(mode):
        if item == "+" and flags:
            flags[-1] = f"{flags[-1]}+"
            continue
        flags.append(item)
    flags = [FLAG_OS_MAP.get(mode, os.O_RDONLY) for mode in flags]
    total_flag = reduce(lambda a, b: a | b, flags)

    return os.fdopen(os.open(file_path, total_flag, permission_mode),
                     mode, encoding=encoding)


def standardize_path(path: str, max_path_length=MAX_PATH_LENGTH, check_link=True):
    """
    Check and standardize path.
    Args:
        path (str): 未标准化路径
        max_path_length (int): 文件路径最大长度
        check_link (bool): 是否校验软链接
    Return: 
        path (str): 标准化后的绝对路径
    """
    check_path_is_none(path)
    check_path_length_lt(path, max_path_length)
    if check_link:
        check_path_is_link(path)
    path = os.path.realpath(path)
    return path


def is_path_exists(path: str):
    return os.path.exists(path)


def check_path_is_none(path: str):
    if path is None:
        s = "The path should not be None."
        logger.error(s)
        raise argparse.ArgumentTypeError(s)


def check_path_is_link(path: str):
    if os.path.islink(os.path.normpath(path)):
        s = "The path should not be a symbolic link file."
        logger.error(s)
        raise argparse.ArgumentTypeError(s)


def check_path_length_lt(path: str, max_path_length=MAX_PATH_LENGTH):
    if path.__len__() > max_path_length:
        s = f"The length of path is {path.__len__()}, which exceeds the limit {max_path_length}."
        logger.error(s)
        raise argparse.ArgumentTypeError(s)


def check_file_size_lt(path: str, max_file_size=MAX_FILE_SIZE):
    if os.path.getsize(path) > max_file_size:
        s = f"The size of file is {os.path.getsize(path)}, which exceeds the limit {max_file_size}."
        logger.error(s)
        raise argparse.ArgumentTypeError(s)


def check_owner(path: str):
    path_stat = os.stat(path)
    path_owner, path_gid = path_stat.st_uid, path_stat.st_gid
    user_check = path_owner == os.getuid() and path_owner == os.geteuid()
    if not (os.geteuid() == 0 or path_gid in os.getgroups() or user_check):
        s = "The path is not owned by current user or root"
        logger.error(s)
        raise argparse.ArgumentTypeError(s)


def check_file_safety(file_path: str, max_file_size=MAX_FILE_SIZE, is_check_file_size=True):
    if not is_path_exists(file_path):
        s = "The path doesn't exist."
        logger.error(s)
        raise argparse.ArgumentTypeError(s)
    if not os.path.isfile(file_path):
        s = "The path is not a file."
        logger.error(s)
        raise argparse.ArgumentTypeError(s)
    if is_check_file_size:
        check_file_size_lt(file_path, max_file_size)
    check_owner(file_path)


def check_dir_safety(dir_path: str, max_file_num=MAX_FILENUM_PER_DIR, is_check_file_num=True):
    if not is_path_exists(dir_path):
        s = "The path doesn't exist."
        logger.error(s)
        raise argparse.ArgumentTypeError(s)
    if not os.path.isdir(dir_path):
        s = "The path is not a dir."
        logger.error(s)
        raise argparse.ArgumentTypeError(s)
    if is_check_file_num:
        check_file_num_lt(dir_path, max_file_num)
    check_owner(dir_path)


def check_file_num_lt(path: str, max_file_num=MAX_FILENUM_PER_DIR):
    filenames = os.listdir(path)
    if len(filenames) > max_file_num:
        s = f"The file num in dir is {len(filenames)}, which exceeds the limit {max_file_num}."
        logger.error(s)
        raise argparse.ArgumentTypeError(s)


def safe_listdir(file_path: str, max_file_num=MAX_FILENUM_PER_DIR):
    filenames = os.listdir(file_path)
    if len(filenames) > max_file_num:
        s = f"The file num in dir is {len(filenames)}, which exceeds the limit {max_file_num}."
        logger.error(s)
        raise argparse.ArgumentTypeError(s)
    return filenames


def safe_readlines(file_obj, max_line_num=MAX_LINENUM_PER_FILE):
    lines = file_obj.readlines()
    if len(lines) > max_line_num:
        s = f"The file line num is {len(lines)}, which exceeds the limit {max_line_num}."
        logger.error(s)
        raise argparse.ArgumentTypeError(s)
    return lines