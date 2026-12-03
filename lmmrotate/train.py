import pathlib
from typing import Optional, List
from dataclasses import dataclass, field

import torch
import transformers

from lmmrotate.dataset import (
    VisPromptSFTDataset,
    ReferenceGuidedDataset,
    MixedSFTOptSarDataset,
)
from lmmrotate.trainer import CustomTrainer, DatasetResetCallback, initialize_model_and_processor

@dataclass
class ModelArguments:
    model_type: Optional[str] = field(default="florence2")
    model_name_or_path: Optional[str] = field(default="microsoft/florence-2-large")
    image_square_length: Optional[int] = field(default=None)
    language_model_max_length: Optional[int] = field(default=None)
    model_revision: Optional[str] = field(default=None)
    language_model_lora: Optional[int] = field(default=None)
    MoE_Block_inds: Optional[str] = field(default="[[], [], [], []]")
    num_experts: Optional[int] = field(default=2, metadata={'help': '硬路由专家数，约定 2：[0]=OPT, [1]=SAR'})
    modality_ffn: Optional[bool] = field(
        default=False,
        metadata={'help': 'In MoE_Block_inds blocks, replace the FFN with a modality-routed dual FFN '
                          '(experts[0]=OPT, experts[1]=SAR), hard-routed by each image\'s modality label '
                          '(SARDet=SAR, else OPT). Requires num_experts=2.'},
    )
    moe_subblock: Optional[str] = field(
        default="spatial",
        metadata={'help': 'Which DaViT sub-block(s) in MoE_Block_inds get the ModalityFFN experts: '
                          '"spatial" (default, legacy), "channel", or "both".'},
    )
    moe_routing: Optional[str] = field(
        default="modality",
        metadata={'help': 'Expert 路由方式：'
                          '"modality"=按已知模态标签硬路由(ModalityFFN，需 modality_ffn=True)；'
                          '"learned"=门控网络自己判断走哪个 expert(LearnedTopKFFN，top-1+负载均衡)。'},
    )
    ref_compress_mode: Optional[str] = field(
        default="none",
        metadata={'help': 'Reference token compression mode: none | region | random | visionzip | similarity_reference_avg | similarity_target_avg (similarity_target_avg is the default when compression is enabled).'},
    )
    
@dataclass
class DataArguments:
    data_type:str = field(default="REFERENCE_GUIDED")
    data_path: str = field(default=None, metadata={"help": "Path to the training data.", "nargs": "+"})
    visual_prompt_type:str = field(default=None)
    category_prompt: Optional[bool] = field(default=False)
    image_folder: Optional[str] = field(default=None, metadata={"nargs": "+"})
    dataset_mode: str = field(default="single")  # single / concat / balanced concat
    response_format: Optional[str] = field(default="florence2")
    mode_weights: Optional[str] = field(
        default="2,2,1",
        metadata={"help": "Sampling weights for visual,text,both modes (e.g. '2,2,1')"},
    )
    exclude_classes: Optional[str] = field(
        default=None,
        metadata={"help": "逗号分隔的排除类别列表，用于 zero-shot 实验（如 'airplane,bridge,harbor,ship,storage tank'）"},
    )
    opt_sar_manifest: Optional[str] = field(
        default=None,
        metadata={"help": "Path to OPT-SAR paired-image manifest. Enables mixed SFT + visual alignment batches."},
    )
    opt_sar_mix_ratio: float = field(
        default=0.25,
        metadata={"help": "Number of OPT-SAR samples per epoch as a ratio of SFT samples."},
    )
    opt_sar_source: Optional[str] = field(
        default=None,
        metadata={"help": "Optional source filter in OPT-SAR manifest, e.g. OpenEarthMap-SAR."},
    )
    opt_sar_max_samples: Optional[int] = field(
        default=None,
        metadata={"help": "Optional cap for OPT-SAR pairs loaded from the manifest."},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    full_determinism: bool = field(default=True, metadata={"help": "Enable full determinism for reproducibility."})
    freeze_language: bool = field(
        default=False,
        metadata={'help': 'Set to True to freeze the language model.'},
    )
    freeze_vision: bool = field(
        default=False,
        metadata={'help': 'Set to True to freeze the vision backbone of the model.'},
    )
    freeze_multimodal_projection: bool = field(
        default=False,
        metadata={'help': 'Set to True to freeze the multimodal projection.'},
    )
    freeze_vision_except_moe: bool = field(
        default=False,
        metadata={'help': 'Set to True to freeze the vision tower, except for MoE experts and router parameters.'},
    )
    attn_implementation: str = field(default="flash_attention_2", metadata={"help": "Use transformers attention implementation."})
    opt_sar_align_weight: float = field(
        default=1.0,
        metadata={"help": "Loss weight for OPT-SAR visual feature alignment."},
    )
    opt_sar_detach_optical: bool = field(
        default=True,
        metadata={"help": "Detach optical features as teacher targets for OPT-SAR alignment. False means bidirectional alignment."},
    )
    opt_sar_exclude_global_token: bool = field(
        default=True,
        metadata={"help": "Exclude the first/global visual token when aligning OPT-SAR features."},
    )
    opt_sar_use_infonce: bool = field(
        default=False,
        metadata={"help": "Use InfoNCE (contrastive) loss instead of pointwise cosine loss for OPT-SAR alignment."},
    )
    opt_sar_infonce_temp: float = field(
        default=0.07,
        metadata={"help": "Temperature for InfoNCE alignment loss."},
    )
    opt_sar_align_batch_size: int = field(
        default=0,
        metadata={"help": "If >0, switch OPT-SAR alignment to per-optimizer-step mode: the SFT loader no longer "
                          "scatters pairs into micro-batches; instead the trainer runs ONE alignment-only micro-batch "
                          "(this many pairs) on a fraction of optimizer steps. The fraction is opt_sar_mix_ratio "
                          "(e.g. 0.25 -> every 4th step). Fixes OOM (peak = max(SFT, align), not the sum) and gives "
                          "real InfoNCE negatives. 0 keeps the legacy scatter-into-every-micro-batch behavior."},
    )
    opt_sar_align_only_sar_expert: bool = field(
        default=False,
        metadata={"help": "If True, on each ALIGN-only micro-batch the trainer temporarily freezes every parameter "
                          "except the SAR expert (ModalityFFN experts.1) so the alignment loss updates ONLY the SAR "
                          "expert (the shared DaViT backbone, OPT expert, and LLM are not touched by alignment), "
                          "while SFT micro-batches still train the full model. Isolates alignment to protect OPT/text. "
                          "Requires modality_ffn=True. Does NOT freeze anything during SFT steps."},
    )
    train_only_sar_expert: bool = field(
        default=False,
        metadata={"help": "Stage-2 mode: permanently freeze EVERY parameter except the SAR expert (ModalityFFN "
                          "experts.1) for the whole run -- both SFT and ALIGN micro-batches only update the SAR "
                          "expert. Use with model_name_or_path pointing at a finished SFT checkpoint: the backbone, "
                          "OPT expert and LLM stay bit-identical to that checkpoint, so OPT/TEXT metrics cannot "
                          "regress. Requires modality_ffn=True. Subsumes opt_sar_align_only_sar_expert."},
    )


def parse_args():
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    data_args.language_model_max_length = model_args.language_model_max_length
    data_args.model_type = model_args.model_type
    model_args.response_format = data_args.response_format
    return model_args, data_args, training_args


def train():
    # Initialize arguments
    model_args, data_args, training_args = parse_args()

    # Set deterministic behavior if requested
    if training_args.full_determinism:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    # Initialize model and processor
    model, processor = initialize_model_and_processor(model_args, training_args)

    # Initialize dataset
    if data_args.data_type == "VISUAL_PROMPT":
        train_dataset = VisPromptSFTDataset(processor=processor, data_args=data_args, model=model, visual_prompt_type=data_args.visual_prompt_type, category_prompt=data_args.category_prompt)
    elif data_args.data_type == "REFERENCE_GUIDED":
        train_dataset = ReferenceGuidedDataset(processor=processor, data_args=data_args, model=model, visual_prompt_type=data_args.visual_prompt_type)
    else:
        raise ValueError(f"Unknown data_type {data_args.data_type}")

    if data_args.opt_sar_manifest:
        train_dataset = MixedSFTOptSarDataset(
            sft_dataset=train_dataset,
            processor=processor,
            manifest_path=data_args.opt_sar_manifest,
            opt_sar_mix_ratio=data_args.opt_sar_mix_ratio,
            opt_sar_source=data_args.opt_sar_source,
            opt_sar_max_samples=data_args.opt_sar_max_samples,
            # per_step_align: align 作为独立数据条目（方案 B），由 sampler 调度。
            per_step_align=training_args.opt_sar_align_batch_size > 0,
            # 每个 align micro-batch 凑够 opt_sar_align_batch_size 对/卡（多负样本，align 不过 LLM 显存富裕）。
            align_pairs_per_device=training_args.opt_sar_align_batch_size,
            per_device_batch_size=training_args.per_device_train_batch_size,
        )

    # Initialize trainer
    trainer = CustomTrainer(
        model=model,
        processor=processor,
        tokenizer=processor.tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=train_dataset,
        data_collator=train_dataset.collate_fn,
        callbacks=[DatasetResetCallback(train_dataset)],
    )

    # Train
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # Save final model
    trainer.save_final_model()


if __name__ == "__main__":
    train()
