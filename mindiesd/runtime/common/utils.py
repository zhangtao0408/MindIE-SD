# Copyright 2024 Huawei Technologies Co., Ltd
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

import argparse
import os
import csv
import logging
import hpsv2


def check_soc_version(arg_soc: str):
    if arg_soc == "Duo":
        soc_version = "Ascend310P3"
    elif arg_soc == "A2":
        soc_version = "Ascend910B4"
    else:
        logging.error("unsupport soc_version, please check!")
        soc_version = None
    return soc_version


def check_device_range_valid(value):
    # if contain , split to int list
    min_value = 0
    max_value = 255
    if ',' in value:
        ilist = [int(v) for v in value.split(',')]
        for ivalue in ilist[:2]:
            if ivalue < min_value or ivalue > max_value:
                raise argparse.ArgumentTypeError(
                    "{} of device:{} is invalid. valid value range is [{}, {}]"
                    .format(ivalue, value, min_value, max_value))
        return ilist[:2]
    else:
        # default as single int value
        ivalue = int(value)
        if ivalue < min_value or ivalue > max_value:
            raise argparse.ArgumentTypeError(
                "device:{} is invalid. valid value range is [{}, {}]".format(
                    ivalue, min_value, max_value))
        return ivalue


def check_symlink(path: str):
    # 校验软链接
    if not os.path.islink(path):
        ret = True
    else:
        logging.error("Path is symlink")
        ret = False
    return ret


def path_check(path: str):
    """
    check path
    param: path
    return: data real path after check
    """
    if os.path.islink(path) or path is None:
        raise RuntimeError("The path should not be None or a symbolic link file.")
    path = os.path.realpath(path)
    if not check_owner(path):
        raise RuntimeError("The path is not owned by current user or root.")
    return path


def check_owner(path: str):
    """
    check the path owner
    param: the input path
    return: whether the path owner is current user or not
    """
    path_stat = os.stat(path)
    path_owner, path_gid = path_stat.st_uid, path_stat.st_gid
    user_check = path_owner == os.getuid() and path_owner == os.geteuid()
    return path_owner == 0 or path_gid in os.getgroups() or user_check


def mkdir_path(path: str):
    if not os.path.exists(path):
        os.makedirs(path, mode=0o640)
    else:
        logging.info("path already exists.")


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default="./stable-diffusion-2-1-base",
        help="Path or name of the pre-trained model.",
    )
    parser.add_argument(
        "--prompt_file",
        type=str,
        default="./prompts.txt",
        help="A text file of prompts for generating images.",
    )
    parser.add_argument(
        "--prompt_file_type",
        choices=["plain", "parti", "hpsv2"],
        default="plain",
        help="Type of prompt file.",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./results",
        help="Path to save result images.",
    )
    parser.add_argument(
        "--info_file_save_path",
        type=str,
        default="./image_info.json",
        help="Path to save image information file.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Number of inference steps.",
    )
    parser.add_argument(
        "--device",
        type=check_device_range_valid,
        default=0,
        help="NPU device id. Give 2 ids to enable parallel inferencing.",
    )
    parser.add_argument(
        "--num_images_per_prompt",
        default=1,
        type=int,
        help="Number of images generated for each prompt.",
    )
    parser.add_argument(
        "-bs",
        "--batch_size",
        type=int,
        default=1,
        help="Batch size."
    )
    parser.add_argument(
        "--scheduler",
        choices=["DDIM", "Euler", "DPM", "SA-Solver", "EulerAncestral", "DPM++SDEKarras"],
        default="DDIM",
        help="Type of Sampling methods. Can choose from DDIM, Euler, DPM, SA-Solver",
    )
    parser.add_argument(
        "--soc",
        choices=["Duo", "A2"],
        default="A2",
        help="soc_version.",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        type=str,
        default="./models",
        help="Path of directory to save compiled models.",
    )
    parser.add_argument(
        "--use_cache",
        action="store_true",
        help="Use cache during inference."
    )
    parser.add_argument(
        "--cache_steps",
        type=str,
        default="1,2,3,4,5,7,9,10,12,13,14,16,18,19,21,23,24,26,27,29,\
                30,31,33,34,36,37,39,40,41,43,44,45,47,48,49",
        help="Steps to use cache data."
    )
    parser.add_argument(
        "-p",
        "--parallel",
        action="store_true",
        help="Export the unet of bs=1 for parallel inferencing.",
    )
    parser.add_argument(
        "-guid",
        "--guidance_scale",
        type=float,
        default=7.5,
        help="guidance_scale"
    )
    parser.add_argument(
        "--max_num_prompts",
        default=0,
        type=int,
        help="Limit the number of prompts (0: no limit).",
    )
    parser.add_argument(
        "--flag",
        choices=[0, 1, 2, 3],
        default=0,
        type=int,
        help="0 is static; 1 is dynami dims; 2 is dynamic range; 3 is quant",
    )
    parser.add_argument(
        "--height",
        default=1024,
        type=int,
        help="image height",
    )
    parser.add_argument(
        "--width",
        default=1024,
        type=int,
        help="image width"
    )
    parser.add_argument(
        "--save_unet_input",
        action="store_true",
        help="save unet input for quant."
    )
    parser.add_argument(
        "--quant",
        action="store_true",
        help="use quantize unet."
    )

    return parser.parse_args()


class PromptLoader:
    def __init__(
            self,
            prompt_file: str,
            prompt_file_type: str,
            batch_size: int,
            num_images_per_prompt: int = 1,
    ):
        self.prompts = []
        self.catagories = ['Not_specified']
        self.batch_size = batch_size
        self.num_images_per_prompt = num_images_per_prompt

        prompt_file = path_check(prompt_file)
        if prompt_file_type == 'plain':
            self.load_prompts_plain(prompt_file)
        elif prompt_file_type == 'parti':
            self.load_prompts_parti(prompt_file)

        self.current_id = 0
        self.inner_id = 0

    def __len__(self):
        return len(self.prompts) * self.num_images_per_prompt

    def __iter__(self):
        return self

    def __next__(self):
        if self.current_id == len(self.prompts):
            raise StopIteration

        ret = {
            'prompts': [],
            'catagories': [],
            'save_names': [],
            'n_prompts': self.batch_size,
        }
        for _ in range(self.batch_size):
            if self.current_id == len(self.prompts):
                ret['prompts'].append('')
                ret['save_names'].append('')
                ret['catagories'].append('')
                ret['n_prompts'] -= 1

            else:
                prompt, catagory_id = self.prompts[self.current_id]
                ret['prompts'].append(prompt)
                ret['catagories'].append(self.catagories[catagory_id])
                ret['save_names'].append(f'{self.current_id}_{self.inner_id}')

                self.inner_id += 1
                if self.inner_id == self.num_images_per_prompt:
                    self.inner_id = 0
                    self.current_id += 1

        return ret

    def load_prompts_plain(self, file_path: str):
        ret = check_symlink(file_path)
        real_path = os.path.relpath(file_path)
        if ret and real_path:
            with os.fdopen(os.open(real_path, os.O_RDONLY), "r") as f:
                for _, line in enumerate(f):
                    prompt = line.strip()
                    self.prompts.append((prompt, 0))

    def load_prompts_parti(self, file_path: str):
        ret = check_symlink(file_path)
        real_path = os.path.relpath(file_path)
        if ret and real_path:
            with os.fdopen(os.open(real_path, os.O_RDONLY), "r", encoding='utf8') as f:
                # Skip the first line
                next(f)
                tsv_file = csv.reader(f, delimiter="\t")
                for _, line in enumerate(tsv_file):
                    if len(line) >= 2:
                        prompt = line[0]
                        catagory = line[1]
                        if catagory not in self.catagories:
                            self.catagories.append(catagory)

                        catagory_id = self.catagories.index(catagory)
                        self.prompts.append((prompt, catagory_id))
                    else:
                        logging.error("parti prompts is invalid.")
                        raise RuntimeError


class XLPromptLoader:
    def __init__(
            self,
            prompt_file: str,
            prompt_file_type: str,
            batch_size: int,
            num_images_per_prompt: int = 1,
            max_num_prompts: int = 0
    ):
        self.prompts = []
        self.catagories = ['Not_specified']
        self.batch_size = batch_size
        self.num_images_per_prompt = num_images_per_prompt

        prompt_file = path_check(prompt_file)
        if prompt_file_type == 'plain':
            self.load_prompts_plain(prompt_file, max_num_prompts)
        elif prompt_file_type == 'parti':
            self.load_prompts_parti(prompt_file, max_num_prompts)
        elif prompt_file_type == 'hpsv2':
            self.load_prompts_hpsv2(max_num_prompts)
        else:
            logging.error("This operation is not supported!")
            raise ValueError

        self.current_id = 0
        self.inner_id = 0

    def __len__(self):
        return len(self.prompts) * self.num_images_per_prompt

    def __iter__(self):
        return self

    def __next__(self):
        if self.current_id == len(self.prompts):
            raise StopIteration

        ret = {
            'prompts': [],
            'catagories': [],
            'save_names': [],
            'n_prompts': self.batch_size,
        }
        for _ in range(self.batch_size):
            if self.current_id == len(self.prompts):
                ret['prompts'].append('')
                ret['save_names'].append('')
                ret['catagories'].append('')
                ret['n_prompts'] -= 1

            else:
                prompt, catagory_id = self.prompts[self.current_id]
                ret['prompts'].append(prompt)
                ret['catagories'].append(self.catagories[catagory_id])
                ret['save_names'].append(f'{self.current_id}_{self.inner_id}')

                self.inner_id += 1
                if self.inner_id == self.num_images_per_prompt:
                    self.inner_id = 0
                    self.current_id += 1

        return ret

    def load_prompts_plain(self, file_path: str, max_num_prompts: int):
        with os.fdopen(os.open(file_path, os.O_RDONLY), "r") as f:
            for i, line in enumerate(f):
                if max_num_prompts and i == max_num_prompts:
                    break

                prompt = line.strip()
                self.prompts.append((prompt, 0))

    def load_prompts_parti(self, file_path: str, max_num_prompts: int):

        with os.fdopen(os.open(file_path, os.O_RDONLY), "r") as f:
            # Skip the first line
            next(f)
            tsv_file = csv.reader(f, delimiter="\t")
            for i, line in enumerate(tsv_file):
                if max_num_prompts and i == max_num_prompts:
                    break
                if len(line) >= 2:
                    prompt = line[0]
                    catagory = line[1]
                    if catagory not in self.catagories:
                        self.catagories.append(catagory)

                    catagory_id = self.catagories.index(catagory)
                    self.prompts.append((prompt, catagory_id))
                else:
                    logging.error("parti prompts is invalid.")
                    raise RuntimeError

    def load_prompts_hpsv2(self, max_num_prompts: int):
        all_prompts = hpsv2.benchmark_prompts('all')
        count = 0
        for style, prompts in all_prompts.items():
            for prompt in prompts:
                count += 1
                if max_num_prompts and count >= max_num_prompts:
                    break

                if style not in self.catagories:
                    self.catagories.append(style)

                catagory_id = self.catagories.index(style)
                self.prompts.append((prompt, catagory_id))
