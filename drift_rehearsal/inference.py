"""Image editing with the Drift Rehearsal student LoRA."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from .data import PACKAGE_ROOT, load_tasks, select_tasks
TARGET_MODULES = ['to_q', 'to_k', 'to_v', 'to_out.0', 'add_q_proj', 'add_k_proj', 'add_v_proj', 'to_add_out', 'img_mlp.net.2', 'img_mod.1', 'txt_mlp.net.2', 'txt_mod.1']

def need(ok, message):
    if not ok:
        raise ValueError(message)

def finite(value, name):
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError('Nonfinite ' + name)
    return value

def open_rgb(image):
    if isinstance(image, Image.Image):
        return image.convert('RGB')
    with Image.open(image) as opened:
        return opened.convert('RGB')

def cfg_combine(pos, neg, scale):
    combined = neg + scale * (pos - neg)
    return finite(combined * (torch.norm(pos, dim=-1, keepdim=True) / torch.norm(combined, dim=-1, keepdim=True)), 'CFG norm-rescale')

def load_student(transformer, filename):
    from safetensors.torch import load_file
    values = {name.replace('.student.', '.'): parameter for name, parameter in transformer.named_parameters() if '.student.' in name and 'lora_' in name}
    state = load_file(str(filename), device='cpu')
    need(set(values) == set(state), 'Student LoRA parameter keys differ from model')
    with torch.no_grad():
        for name, parameter in values.items():
            value = state[name]
            need(value.dtype == torch.float32 and value.shape == parameter.shape, 'Student LoRA dtype/shape differs: ' + name)
            parameter.data = parameter.data.float()
            parameter.copy_(finite(value, name))
    return values

class Editor:

    def __init__(self, base_model, lora=None, device='cuda:0'):
        from accelerate import cpu_offload_with_hook
        from diffusers import QwenImageEditPlusPipeline
        from diffusers.pipelines.qwenimage import pipeline_qwenimage_edit_plus as native
        from peft import LoraConfig
        self.device = torch.device(device)
        need(self.device.type == 'cuda', 'Native BF16 inference requires CUDA')
        self.native = native
        self.contract = {'inference': {'area': 1048576, 'steps': 40, 'cfg': 4.0, 'negative_prompt': ' '}}
        self.pipe = QwenImageEditPlusPipeline.from_pretrained(str(base_model), torch_dtype=torch.bfloat16, local_files_only=True)
        need(self.pipe.latent_channels == 16 and self.pipe.vae_scale_factor == 8, 'Expected Qwen-Image-Edit-2511 VAE')
        need(self.pipe.transformer.config.in_channels == 64 and self.pipe.transformer.config.num_layers == 60 and self.pipe.transformer.config.zero_cond_t, 'Expected native Qwen-Image-Edit-2511 transformer')
        for model in (self.pipe.transformer, self.pipe.vae, self.pipe.text_encoder):
            model.requires_grad_(False)
            model.eval()
        self.pipe.transformer.add_adapter(LoraConfig(r=128, lora_alpha=128, lora_dropout=0.0, target_modules=TARGET_MODULES, bias='none'), adapter_name='student')
        self.pipe.transformer.set_adapter('student')
        self.parameters = load_student(self.pipe.transformer, lora or PACKAGE_ROOT / "models/student-lora-fp32.safetensors")
        self.pipe.transformer.to(self.device)
        self.pipe.vae.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.pipe.text_encoder, self.text_encoder_hook = cpu_offload_with_hook(self.pipe.text_encoder, execution_device=self.device)
        self.text_encoder_hook.offload()

    def prediction(self, packed, timestep, condition, branch, category):
        embeddings = condition['positive'] if branch == 'positive' else condition['negative']
        mask = condition['mask'] if branch == 'positive' else condition['negative_mask']
        need(embeddings is not None, 'CFG prompt embedding missing')
        model_input = torch.cat([packed, self.pack(condition['latent'])], dim=1)
        timestep = timestep.expand(packed.shape[0]).to(torch.bfloat16) / 1000
        with self.autocast():
            output = self.pipe.transformer(hidden_states=model_input.to(torch.bfloat16), timestep=timestep, guidance=None, encoder_hidden_states=embeddings, encoder_hidden_states_mask=mask, img_shapes=condition['shapes'], attention_kwargs={}, return_dict=False)[0][:, :packed.shape[1]]
        return finite(output, category + ':' + branch)

    def endpoint(self, condition, seed):
        from diffusers.utils.torch_utils import randn_tensor
        generator = torch.Generator(device=self.device).manual_seed(seed)
        shape = (1, 1, 16, condition['height'] // 8, condition['width'] // 8)
        noise = randn_tensor(shape, generator=generator, device=self.device, dtype=torch.bfloat16)
        packed = self.pipe._pack_latents(noise, 1, 16, condition['height'] // 8, condition['width'] // 8)
        scheduler = self.schedule(condition)
        for timestep in scheduler.timesteps:
            packed = self.step(packed, timestep, condition, scheduler, 'inference')
        return self.unpack(packed, condition).detach()

    @torch.inference_mode()
    def edit(self, image, prompt, seed):
        condition = self.condition(image, prompt, negative=True)
        return self.decode(self.endpoint(condition, seed))

    def autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)

    def dimensions(self, image):
        width, height = self.native.calculate_dimensions(self.contract['inference']['area'], image.width / image.height)
        return (height // 16 * 16, width // 16 * 16)

    @torch.no_grad()
    def encode_latent(self, image, height, width):
        image = open_rgb(image)
        pixels = self.pipe.image_processor.preprocess(image, height, width).unsqueeze(2)
        pixels = pixels.to(device=self.device, dtype=torch.bfloat16)
        with self.autocast():
            value = self.pipe._encode_vae_image(pixels, generator=None)
        need(value.ndim == 5 and value.shape[1:3] == (16, 1), 'Normalized16channel BCHW single-frame')
        return finite(value[:, :, 0].detach(), 'VAE normalized latent')

    @torch.no_grad()
    def decode(self, value):
        need(value.ndim == 4 and value.shape[1] == 16, 'Decode normalized16channel BCHW')
        value = value[:, :, None].to(dtype=self.pipe.vae.dtype)
        mean = torch.tensor(self.pipe.vae.config.latents_mean, device=value.device, dtype=value.dtype).view(1, 16, 1, 1, 1)
        std = torch.tensor(self.pipe.vae.config.latents_std, device=value.device, dtype=value.dtype).view(1, 16, 1, 1, 1)
        with self.autocast():
            decoded = self.pipe.vae.decode(value * std + mean, return_dict=False)[0][:, :, 0]
        finite(decoded, 'VAE decode')
        image = self.pipe.image_processor.postprocess(decoded, output_type='pil')[0]
        return image.convert('RGB')

    @torch.no_grad()
    def condition(self, image, prompt, output_hw=None, latent=None, negative=False, condition_hw=None):
        image = open_rgb(image)
        height, width = output_hw or self.dimensions(image)
        vh, vw = condition_hw or self.dimensions(image)
        if latent is None:
            latent = self.encode_latent(image, vh, vw)
        need(tuple(latent.shape) == (1, 16, vh // 8, vw // 8), 'Physical RGB/VAE grid binding')
        cw, ch = self.native.calculate_dimensions(384 * 384, image.width / image.height)
        visual = self.pipe.image_processor.resize(image, ch, cw)
        try:
            with self.autocast():
                positive, mask = self.pipe.encode_prompt(prompt=prompt, image=[visual], device=self.device)
                negative_embedding = negative_mask = None
                if negative:
                    negative_embedding, negative_mask = self.pipe.encode_prompt(prompt=self.contract['inference']['negative_prompt'], image=[visual], device=self.device)
        finally:
            self.text_encoder_hook.offload()
        return dict(latent=latent.detach(), positive=positive.detach(), mask=mask, negative=negative_embedding, negative_mask=negative_mask, height=height, width=width, shapes=[[(1, height // 16, width // 16), (1, vh // 16, vw // 16)]], physical_mode=image.mode, physical_size=list(image.size), vae_size=[vw, vh], vl_size=[cw, ch])

    def pack(self, value):
        need(value.ndim == 4 and value.shape[1] == 16 and (value.shape[-1] % 2 == value.shape[-2] % 2 == 0), 'Pack normalized16 BCHW with even spatial dimensions')
        return self.pipe._pack_latents(value, value.shape[0], 16, *value.shape[-2:])

    def unpack(self, value, condition):
        return self.pipe._unpack_latents(value, condition['height'], condition['width'], 8)[:, :, 0]

    def schedule(self, condition, steps=None):
        steps = self.contract['inference']['steps'] if steps is None else steps
        from diffusers import FlowMatchEulerDiscreteScheduler
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(self.pipe.scheduler.config)
        need(not scheduler.config.stochastic_sampling and (not scheduler.config.invert_sigmas), 'Native deterministic flow Euler contract')
        tokens = condition['height'] * condition['width'] // 256
        config = scheduler.config
        mu = self.native.calculate_shift(tokens, config.base_image_seq_len, config.max_image_seq_len, config.base_shift, config.max_shift)
        scheduler.set_timesteps(steps, device=self.device, sigmas=np.linspace(1.0, 1.0 / steps, steps), mu=mu)
        scheduler.set_begin_index(0)
        need(len(scheduler.timesteps) == steps and len(scheduler.sigmas) == steps + 1, 'Full native schedule length')
        return scheduler

    def guided_velocity(self, packed, timestep, condition, category):
        pos = self.prediction(packed, timestep, condition, 'positive', category)
        neg = self.prediction(packed, timestep, condition, 'negative', category)
        return cfg_combine(pos, neg, self.contract['inference']['cfg'])

    def step(self, packed, timestep, condition, scheduler, category):
        combined = self.guided_velocity(packed, timestep, condition, category)
        return scheduler.step(combined, timestep, packed, return_dict=False)[0]

def main(argv=None):
    parser = argparse.ArgumentParser(description="Run Drift Rehearsal multi-turn inference")
    parser.add_argument("--base-model", required=True, type=Path)
    parser.add_argument("--lora", type=Path, default=PACKAGE_ROOT/"models/student-lora-fp32.safetensors")
    parser.add_argument("--benchmark", type=Path, default=PACKAGE_ROOT/"MTERBenchmark")
    parser.add_argument("--tasks-file", type=Path, help="Task file relative to --benchmark")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0, help="Base seed; each turn uses seed + index * 1000 + turn - 1")
    parser.add_argument("--indices", nargs="+", type=int)
    parser.add_argument("--image", type=Path, help="Single-image input instead of a benchmark task file")
    parser.add_argument("--prompt", help="Editing instruction for --image")
    args = parser.parse_args(argv)
    if args.image is not None or args.prompt is not None:
        if args.image is None or not args.prompt or not args.prompt.strip():
            parser.error("--image and a nonempty --prompt must be supplied together")
        if args.tasks_file is not None or args.indices is not None:
            parser.error("--tasks-file/--indices are for benchmark generation")
        if args.output.suffix.lower() != ".png":
            parser.error("Single-image --output must be a .png file")
        if args.output.exists():
            raise FileExistsError(args.output)
        image = open_rgb(args.image)
        editor = Editor(args.base_model, args.lora, args.device)
        result = editor.edit(image, args.prompt, args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.save(args.output, format="PNG")
        return
    tasks = select_tasks(load_tasks(args.benchmark, tasks_file=args.tasks_file), args.indices)
    args.output.mkdir(parents=True, exist_ok=True)
    run_info = {"base_model": str(args.base_model), "lora": str(args.lora),
                "steps": 40, "cfg": 4.0, "area": 1048576, "seed": args.seed,
                "feedback": "RGB", "tasks_file": str(args.tasks_file or "tasks.jsonl"), "task_indices": [t["index"] for t in tasks]}
    existing = args.output/"inference.json"
    if existing.exists():
        raise FileExistsError("Choose a fresh output directory: " + str(args.output))
    if any(args.output.iterdir()):
        raise ValueError("Output directory must be empty")
    editor = Editor(args.base_model, args.lora, args.device)
    existing.write_text(json.dumps(run_info, indent=2)+"\n")
    for task in tasks:
        destination = args.output/str(task["index"])
        destination.mkdir()
        image = open_rgb(args.benchmark/task["image"])
        for turn, prompt in enumerate(task["context"], 1):
            image = editor.edit(image, prompt, args.seed + task["index"] * 1000 + turn - 1)
            image.save(destination/f"turn{turn}.png")
        print(json.dumps({"index": task["index"], "turns": len(task["context"])}), flush=True)

if __name__ == "__main__":
    main()
