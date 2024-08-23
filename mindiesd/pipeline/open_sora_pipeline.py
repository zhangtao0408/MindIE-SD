import os
from models import STDiT3


# open-sora 没有pipeline，此处将其执行过程进行封装
class TextToAudioPipeline():
    def __init__(
        self,
        transformers,
        scheduler,
        vae,
        text_encoder,
    ):
        self.transformers = transformers
        self.scheduler = scheduler
        self.vae = vae
        self.text_encoder = text_encoder
        self.backend = "npu"
    
    @torch.no_grad()
    def __call__(
        self,
        prompt,
        num_frames,
        num_sampling_steps,
    ):
        # to implement open-sora func here.
        # generate hidden_states
        hidden_states = prompt
        # for example, just infer transformer
        noise_pred = self.transformers(prompt)
        return noise_pred
    
    def to(device)
        self.transformers.to(device)
        self.vae.to(device)
        self.text_encoder.to(device)

    @classmethod
    def from_pretrained(cls, model_path):
        transformers = STDiT3.from_pretrained(os.path.join(model_path, 'dit'))
        scheduler = None
        vae = None
        text_encoder = None
        return cls(transformers, scheduler, vae, text_encoder)
