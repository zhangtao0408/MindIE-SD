import unittest
import os
import argparse
import torch
import torch_npu

from parameterized import parameterized
from transformers import T5EncoderModel, AutoTokenizer
from mindiesd import OpenSoraPipeline12, compile_pipe, VideoAutoencoder, RFlowScheduler, STDiT3


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path",
        type=str,
        default='/home/gongen/open-sora',
        help="The path of all model weights, such as vae, transformer, text_encoder, tokenizer, scheduler",
    )
    parser.add_argument(
        "--device_id",
        type=int,
        default=7,
        help="NPU device id",
    )
    return parser.parse_args()


class TestOpenSoraPipeline12(unittest.TestCase):

    @classmethod
    def setUpClass(cls, model_path, num_frames, image_size, fps, dtype):
        cls.model_path = model_path
        cls.num_frames = num_frames
        cls.image_size = image_size
        cls.fps = fps
        cls.dtype = dtype

        vae_path = os.path.join(model_path, "vae")
        text_encoder_path = os.path.join(model_path, "text_encoder")
        tokenizer_path = os.path.join(model_path, "tokenizer")
        transformer_path = os.path.join(model_path, "transformer")

        cls.vae = VideoAutoencoder.from_pretrained(vae_path,
                                                   from_pretrained=vae_path, set_patch_parallel=False).to(cls.dtype)

        cls.text_encoder = T5EncoderModel.from_pretrained(text_encoder_path)
        cls.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, dtype=cls.dtype)

        cls.transformer = STDiT3.from_pretrained(transformer_path,
                                                 input_size=cls.vae.get_latent_size((cls.num_frames, *cls.image_size)),
                                                 in_channels=cls.vae.out_channels,
                                                 caption_channels=cls.text_encoder.config.d_model,
                                                 enable_flash_attn=True,
                                                 enable_sequence_parallelism=False,
                                                 use_cache=True,
                                                 cache_interval=2,
                                                 cache_start=3,
                                                 num_cache_layer=13,
                                                 cache_start_steps=5).to(cls.dtype)

        cls.scheduler = RFlowScheduler(num_timesteps=1000, num_sampling_steps=30)

        cls.pipe = OpenSoraPipeline12(
            text_encoder=cls.text_encoder,
            tokenizer=cls.tokenizer,
            transformer=cls.transformer,
            vae=cls.vae,
            scheduler=cls.scheduler,
            num_frames=cls.num_frames,
            image_size=cls.image_size,
            fps=cls.fps,
            dtype=cls.dtype
        )
        cls.pipe = compile_pipe(cls.pipe)

    @parameterized.expand([
        (32, (512, 512), torch.bfloat16, 8),
        (32, (512, 512), torch.bfloat16, 16),
        (32, (512, 512), torch.bfloat16, 24),
        (32, (512, 512), torch.float16, 8),
        (32, (512, 512), torch.float16, 16),
        (32, (512, 512), torch.float16, 24),
        (32, (720, 1280), torch.bfloat16, 8),
        (32, (720, 1280), torch.bfloat16, 16),
        (32, (720, 1280), torch.bfloat16, 24),
        (32, (720, 1280), torch.float16, 8),
        (32, (720, 1280), torch.float16, 16),
        (32, (720, 1280), torch.float16, 24),
        (128, (512, 512), torch.bfloat16, 8),
        (128, (512, 512), torch.bfloat16, 16),
        (128, (512, 512), torch.bfloat16, 24),
        (128, (512, 512), torch.float16, 8),
        (128, (512, 512), torch.float16, 16),
        (128, (512, 512), torch.float16, 24),
        (128, (720, 1280), torch.bfloat16, 8),
        (128, (720, 1280), torch.bfloat16, 16),
        (128, (720, 1280), torch.bfloat16, 24),
        (128, (720, 1280), torch.float16, 8),
        (128, (720, 1280), torch.float16, 16),
        (128, (720, 1280), torch.float16, 24),
    ])
    def test_pipeline_call(self, num_frames, image_size, dtype, fps):
        prompts = ["A cat playing with a ball"]
        seed = 42
        output_type = "thwc"

        result = self.pipe(prompts=prompts, seed=seed, output_type=output_type)

        self.assertEqual(result.shape[0], num_frames)
        self.assertEqual(result.shape[1], image_size[0])
        self.assertEqual(result.shape[2], image_size[1])


if __name__ == "__main__":
    args = parse_arguments()
    torch.npu.set_device(args.device_id)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    for num_frames, image_size, dtype, fps in [
        (32, (512, 512), torch.bfloat16, 8),
        (32, (512, 512), torch.bfloat16, 16),
        (32, (512, 512), torch.bfloat16, 24),
        (32, (512, 512), torch.float16, 8),
        (32, (512, 512), torch.float16, 16),
        (32, (512, 512), torch.float16, 24),
        (32, (720, 1280), torch.bfloat16, 8),
        (32, (720, 1280), torch.bfloat16, 16),
        (32, (720, 1280), torch.bfloat16, 24),
        (32, (720, 1280), torch.float16, 8),
        (32, (720, 1280), torch.float16, 16),
        (32, (720, 1280), torch.float16, 24),
        (128, (512, 512), torch.bfloat16, 8),
        (128, (512, 512), torch.bfloat16, 16),
        (128, (512, 512), torch.bfloat16, 24),
        (128, (512, 512), torch.float16, 8),
        (128, (512, 512), torch.float16, 16),
        (128, (512, 512), torch.float16, 24),
        (128, (720, 1280), torch.bfloat16, 8),
        (128, (720, 1280), torch.bfloat16, 16),
        (128, (720, 1280), torch.bfloat16, 24),
        (128, (720, 1280), torch.float16, 8),
        (128, (720, 1280), torch.float16, 16),
        (128, (720, 1280), torch.float16, 24),
    ]:
        test_case = loader.loadTestsFromTestCase(TestOpenSoraPipeline12)
        for test in test_case:
            test.setUpClass(args.path, num_frames, image_size, fps, dtype)
        suite.addTest(test_case)
        print("TestCase success, {} - {} - {} - {}".format(num_frames, *image_size, dtype, fps))

    runner = unittest.TextTestRunner()
    runner.run(suite)