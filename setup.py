#!/usr/bin/env python
# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.

# MindIE is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:

#     http://license.coscl.org.cn/MulanPSL2

# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, 
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

import logging
import os
import sys
import glob
import shutil
import argparse
import platform
import subprocess
import pkg_resources
from typing import Optional
from setuptools import setup, find_packages, Extension

os.environ["SOURCE_DATE_EPOCH"] = "0"
MINDIE_SD_VERSION_DEFAULT = "0.0.1.dev20251124"
VERSION_ENV = "MINDIE_SD_VERSION_OVERRIDE"
VERSION_FILE_PATH = "mindiesd/version.py"
BDIST_WHEEL_DIR = "output"
DEFAULT_BUILD_BASE = os.path.join(BDIST_WHEEL_DIR, "build")
DEFAULT_DIST_DIR = os.path.join(BDIST_WHEEL_DIR, "dist")

def make_clean():
    build_path = "build"
    if os.path.exists(BDIST_WHEEL_DIR):
        shutil.rmtree(BDIST_WHEEL_DIR)
    for item in os.listdir(build_path):
        item_path = os.path.join(build_path, item)
        if os.path.isdir(item_path):
            shutil.rmtree(item_path)

def set_default_build_dirs():
    sys.argv.insert(1, "build")
    sys.argv.insert(2, f"--build-base={DEFAULT_BUILD_BASE}")
    sys.argv.insert(4, f"--dist-dir={DEFAULT_DIST_DIR}")

def get_mindiesd_version():
    version = os.environ.get(VERSION_ENV, None)
    if version:
        print(f"The current version of mindiesd is: {version}")
        return version

    else:
        print(f"The current version of mindiesd is: {MINDIE_SD_VERSION_DEFAULT}")
        return MINDIE_SD_VERSION_DEFAULT

def get_python_tag():
    python_version = f"cp{sys.version_info.major}{sys.version_info.minor}"
    return python_version

def get_torch_npu_version():
    try:
        import re
        import torch_npu
        full_version = torch_npu.__version__
        core_version = re.match(r'(\d+\.\d+\.\d+)', full_version).group(1)
        return core_version, full_version
    except ImportError:
        raise ImportError("torch_npu not installed")
    except Exception:
        raise Exception("torch_npu version unknown")
    
def get_pytorch_abi_version():
    try:
        import torch
        cxx11_abi = torch.compiled_with_cxx11_abi()
        return cxx11_abi
    except ImportError:
        raise ImportError("torch not found")
    except Exception:
        raise Exception("torch cxx11 abi version unknown")

def get_platform_tag():
    machine = platform.machine().lower()
    system = platform.system().lower()
    arch_map = {
        'x86_64': 'x86_64',
        'aarch64': 'aarch64',
        'arm64': 'aarch64',
    }
    
    arch = arch_map.get(machine, machine)
    return f"{system}_{arch}"

def copy_so_files(src_dir, dest_dir):
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)

    so_files = [f for f in os.listdir(src_dir) if f.endswith('.so')]
    if not so_files:
        logging.warning(f"No .so files found in {src_dir}")
        return
    for so_file in so_files:
        src_file = os.path.join(src_dir, so_file)
        dest_file = os.path.join(dest_dir, so_file)
        subprocess.check_call(['/bin/cp', src_file, dest_file])
        logging.info(f"Copied {src_file} to {dest_file}")

def copy_vendors_to_ops(src_dir, dest_dir):
    if os.path.exists(dest_dir):
        logging.info(f"Target directory {dest_dir} exists, deleting...")
        shutil.rmtree(dest_dir)  

    os.makedirs(dest_dir)
    logging.info(f"Created new target directory: {dest_dir}")

    if not os.path.exists(src_dir):
        logging.warning(f"Source vendors directory not found: {src_dir}")
        return

    cmd = f'/bin/cp -r "{src_dir}"/ "{dest_dir}"/'
    try:
        subprocess.check_call(cmd, shell=True)
        logging.info(f"Successfully copied all content from {src_dir} to {dest_dir}")
    except subprocess.CalledProcessError as e:
        logging.error(f"Failed to copy vendors directory: {e}")
        raise  

def get_requirements():
    requirements = []
    for dist in pkg_resources.working_set:
        name = dist.project_name.lower()
        if name.startswith("torch"):
            requirements.append(f"{dist.project_name}=={dist.version}")
    return requirements

def post_build_wheel_rename():
    torch_npu_tag, torch_npu_version = get_torch_npu_version()
    cxx11_abi = get_pytorch_abi_version()

    enable_abi_tag = int(os.environ.get("NAME_WITH_CXX11_ABI", 0))
    if enable_abi_tag == 1 and cxx11_abi:
        torch_npu_tag = torch_npu_tag + ".cxx11.abi"
    
    platform_tag = get_platform_tag()
    python_tag = get_python_tag()
    
    print(f"torch_npu version: {torch_npu_version}")
    print(f"torch_npu tag: {torch_npu_tag}")
    print(f"Platform: {platform_tag}")
    print(f"Python: {python_tag}")
    
    wheel_files = [f for f in os.listdir(DEFAULT_DIST_DIR) if f.endswith('.whl')]
    if len(wheel_files) == 0:
        print(f"No wheel files found in {DEFAULT_DIST_DIR}")
        return

    original_wheel = wheel_files[0]
    original_path = os.path.join(DEFAULT_DIST_DIR, original_wheel)
    
    name_version = original_wheel.split('-')
    package_name = name_version[0]
    version = name_version[1]

    new_wheel_name = f"{package_name}-{version}+torch_npu{torch_npu_tag}-{python_tag}-{python_tag}-{platform_tag}.whl"
    new_path = os.path.join("output", new_wheel_name)
    cmd = f'/bin/cp  "{original_path}" "{new_path}"'
    try:
        subprocess.check_call(cmd, shell=True)
    except subprocess.CalledProcessError as e:
        logging.error(f"Failed to copy whl: {e}")
        raise  

def clean_bdist_wheel_artifacts(root_dir: Optional[str] = None) -> None:
    root = root_dir if root_dir else os.getcwd()
    if not os.path.isdir(root):
        return 

    all_artifacts = [
        "build/build",
        "build/vendors",
        "*.egg-info",
        "__pycache__",
        "output/build",
        "output/dist"
    ]

    to_delete = []
    for item in all_artifacts:
        if "*" in item:
            matched = glob.glob(os.path.join(root, item))
            to_delete.extend([p for p in matched if os.path.exists(p)])
        else:
            path = os.path.join(root, item)
            if os.path.exists(path):
                to_delete.append(path)

    to_delete = list(set(to_delete))
    if len(all_artifacts) == 0:
        return

    for path in to_delete:
        print(f"To delete path - {path}")

    for path in to_delete:
        try:
            if os.path.isdir(path):
                shutil.rmtree(path)
            elif os.path.isfile(path):
                os.remove(path)
        except Exception as e:
            print(f"Delete ({path}) failed:{str(e)}")
            failed += 1


if __name__ == "__main__":
    make_clean()
    set_default_build_dirs()
    build_script_path = os.path.join(os.path.abspath(os.getcwd()), 'build')
    subprocess.check_call(['bash', './build.sh'], cwd=build_script_path)

    source_dir = os.path.join(build_script_path, 'build')
    destination_dir = os.path.join(os.path.abspath(os.getcwd()), 'mindiesd', 'plugin')
    copy_so_files(source_dir, destination_dir)
    src_vendors = os.path.join(build_script_path, 'vendors')
    dest_ops = os.path.join(os.path.abspath(os.getcwd()), 'mindiesd', 'ops')
    copy_vendors_to_ops(src_vendors, dest_ops)

    requirements = get_requirements()
    mindie_sd_version = get_mindiesd_version()

    setup(
        name="mindiesd",
        version=mindie_sd_version,
        author="ascend",
        description="build wheel for mindie sd",
        setup_requires=[],
        install_requires=requirements,
        zip_safe=False,
        python_requires=">=3.10",
        include_package_data=True,
        packages=find_packages(),
        package_data={
            "": [
                "*.so",  
                "ops/**/*"
            ]
        },
    )
    post_build_wheel_rename()
    clean_bdist_wheel_artifacts()
