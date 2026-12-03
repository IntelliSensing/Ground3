import os
import torch
import torch.distributed as dist
import torch.nn.functional as F
from typing import Optional
from transformers import Trainer, TrainerCallback, AutoConfig

from .models import Florence2Processor
from .utils import (print_trainable_parameters, check_pretrained_load, 
                    rank0_print, maybe_zero3_gathered_parameters, 
                    freeze_params, unfreeze_params, freeze_partial_embeddings)
import ast
from safetensors.torch import load_file

def dense_to_moe(state_dict, config):
    """
    在 state_dict 中，将原始 MLP 权重复制为 MoE 专家的权重。
    直接修改传入的 state_dict 对象。
    """
    moeblock_inds_per_stage = config.vision_config.MoE_Block_inds
    # 只把专家放在 moe_subblock 指定的子块上，避免给不存在专家的子块复制多余权重
    moe_subblock = getattr(config.vision_config, "moe_subblock", "spatial")
    subblock_names = {
        "spatial": ["spatial_block"],
        "channel": ["channel_block"],
        "both": ["spatial_block", "channel_block"],
    }.get(moe_subblock, ["spatial_block"])

    already_moe = 0

    for stage_idx, moe_block_indices in enumerate(moeblock_inds_per_stage):
        if not moe_block_indices:
            continue

        for block_idx in moe_block_indices:
            for subblock_name in subblock_names:
                # 从 state_dict 中获取原始 MLP 的权重路径
                expert_prefix = f"vision_tower.blocks.{stage_idx}.{block_idx}.{subblock_name}.ffn.fn"
                base_key = f"{expert_prefix}.net"

                fc1_weight_key = f"{base_key}.fc1.weight"
                fc1_bias_key = f"{base_key}.fc1.bias"
                fc2_weight_key = f"{base_key}.fc2.weight"
                fc2_bias_key = f"{base_key}.fc2.bias"

                # 检查这些键是否存在
                if (fc1_weight_key in state_dict and
                    fc1_bias_key in state_dict and
                    fc2_weight_key in state_dict and
                    fc2_bias_key in state_dict):

                    # 获取原始权重
                    original_fc1_weight = state_dict[fc1_weight_key]
                    original_fc1_bias = state_dict[fc1_bias_key]
                    original_fc2_weight = state_dict[fc2_weight_key]
                    original_fc2_bias = state_dict[fc2_bias_key]

                    # 复制给每个专家（在 state_dict 中创建新的 key）
                    for expert_idx in range(config.vision_config.num_experts):
                        # 构建专家的 key
                        expert_base_key = f"vision_tower.blocks.{stage_idx}.{block_idx}.{subblock_name}.ffn.fn.experts.{expert_idx}.net"
                        expert_fc1_weight_key = f"{expert_base_key}.fc1.weight"
                        expert_fc1_bias_key = f"{expert_base_key}.fc1.bias"
                        expert_fc2_weight_key = f"{expert_base_key}.fc2.weight"
                        expert_fc2_bias_key = f"{expert_base_key}.fc2.bias"

                        # 在 state_dict 中添加新的 key
                        state_dict[expert_fc1_weight_key] = original_fc1_weight.clone()
                        state_dict[expert_fc1_bias_key] = original_fc1_bias.clone()
                        state_dict[expert_fc2_weight_key] = original_fc2_weight.clone()
                        state_dict[expert_fc2_bias_key] = original_fc2_bias.clone()

                    print(f"✅ Copied weights to experts in {subblock_name} (Stage {stage_idx}, Block {block_idx})")
                elif f"{expert_prefix}.experts.0.net.fc1.weight" in state_dict:
                    # ckpt 已是 MoE 结构（如从 align/GRPO checkpoint 热启动）：专家权重直接加载，无需转换。
                    already_moe += 1
                else:
                    print(f"⚠️ Neither dense MLP nor expert weights found for {subblock_name} "
                          f"(Stage {stage_idx}, Block {block_idx}) -- experts will be randomly initialized!")

    if already_moe:
        print(f"ℹ️ {already_moe} sub-block(s) already contain ModalityFFN expert weights; loaded as-is.")


def initialize_model(model_args, training_args):
    model_kwargs = {}
    if model_args.model_type == "florence2":
        from .models import Florence2ForConditionalGeneration

        if model_args.model_revision is None:
            from .models import default_version_commit_id
            model_path_lower = model_args.model_name_or_path.lower()
            if "base" in model_path_lower or "florence-2-b" in model_path_lower:
                model_args.model_revision = default_version_commit_id["florence2"]["base"]
            elif "large" in model_path_lower or "florence-2-l" in model_path_lower:
                model_args.model_revision = default_version_commit_id["florence2"]["large"]
            else:
                raise ValueError("model_revision must be specified for custom model.")
        
        MODEL_CLASS = Florence2ForConditionalGeneration
    elif model_args.model_type == "qwen2_vl":
        from transformers import Qwen2VLForConditionalGeneration

        if model_args.model_revision is None:
            model_args.model_revision = "main"

        MODEL_CLASS = Qwen2VLForConditionalGeneration
    else:
        raise ValueError(f"model_type={model_args.model_type} is not supported.")

    config = AutoConfig.from_pretrained(model_args.model_name_or_path)
    config.vision_config.MoE_Block_inds = ast.literal_eval(model_args.MoE_Block_inds)
    config.vision_config.num_experts = model_args.num_experts
    config.vision_config.modality_ffn = getattr(model_args, 'modality_ffn', False)
    config.vision_config.moe_subblock = getattr(model_args, 'moe_subblock', 'spatial')
    config.vision_config.moe_routing = getattr(model_args, 'moe_routing', 'modality')

    # Q-Former reference token compressor hyperparameters
    config.ref_compress_mode = getattr(model_args, 'ref_compress_mode', 'none')

    torch_dtype = None
    if training_args.bf16:
        torch_dtype = torch.bfloat16  # 如果启用 bf16，则设置为 bfloat16
    elif training_args.fp16:
        torch_dtype = torch.float16  # 如果启用 fp16，则设置为 float16

    model = MODEL_CLASS(config)
    model = model.to(dtype=torch_dtype, device="cuda")
    
    model_path = model_args.model_name_or_path
    if not os.path.exists(model_path):
        # Hub id (e.g. microsoft/Florence-2-large): download the pinned revision.
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(model_path, revision=model_args.model_revision,
                                       allow_patterns=["*.json", "*.safetensors", "*.bin"])
    if os.path.isdir(model_path):
        for name in ("model.safetensors", "pytorch_model.bin"):
            if os.path.isfile(os.path.join(model_path, name)):
                model_path = os.path.join(model_path, name)
                break

    if model_path.endswith(".bin"):
        state_dict = torch.load(model_path, map_location="cpu")
    elif model_path.endswith(".safetensors"):
        state_dict = load_file(model_path, device="cpu")
    else:
        raise ValueError(f"Unsupported file format: {model_path}")

    dense_to_moe(state_dict, config)

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("missing", missing)
    print("unexpected", unexpected)
    # model = MODEL_CLASS.from_pretrained(
    #     model_args.model_name_or_path,
    #     cache_dir=training_args.cache_dir,
    #     attn_implementation=training_args.attn_implementation,
    #     torch_dtype=torch_dtype,
    #     low_cpu_mem_usage=True,
    #     revision=model_args.model_revision,
    #     ignore_mismatched_sizes=True,
    #     **model_kwargs
    # )

    rank0_print(check_pretrained_load(model, model_args.model_name_or_path))

    if model_args.model_type == "florence2" and not hasattr(model.config, "hidden_size"):
        # deepspeed may touch this attribute
        model.config.hidden_size = model.config.text_config.d_model

    if hasattr(model_args, "response_format"):
        model.response_format = model_args.response_format
        model.config.response_format = model_args.response_format

    return model
        

def setting_training_options(model, model_args, training_args):
    model_cls_name = type(model).__name__
    assert model_cls_name in [
        "Florence2ForConditionalGeneration", "Qwen2VLForConditionalGeneration", 
        "InternVLChatModel", "LlavaQwenForCausalLM"
    ], f"Model class name {model_cls_name} is not supported."
        
    if training_args.freeze_vision:
        if model_cls_name in ["Florence2ForConditionalGeneration", "InternVLChatModel"]:
            freeze_params(model.vision_tower)
        elif model_cls_name == "LlavaQwenForCausalLM":
            freeze_params(model.get_vision_tower())
        elif model_cls_name == "Qwen2VLForConditionalGeneration":
            freeze_params([model.visual.patch_embed, model.visual.rotary_pos_emb, model.visual.blocks])
    
    if training_args.freeze_language:
        if model_cls_name in ["Florence2ForConditionalGeneration", "InternVLChatModel"]:
            freeze_params(model.language_model)
        elif model_cls_name == "LlavaQwenForCausalLM":
            freeze_params([model.get_model().layers, model.get_input_embeddings(), model.get_output_embeddings()])
        elif model_cls_name == "Qwen2VLForConditionalGeneration":
            freeze_params(model.model)

    if training_args.freeze_multimodal_projection:
        if model_cls_name == "Florence2ForConditionalGeneration":
            freeze_params([model.image_projection, model.image_proj_norm, model.image_pos_embed, model.visual_temporal_embed])
        elif model_cls_name == "Qwen2VLForConditionalGeneration":
            freeze_params(model.visual.merger)
        elif model_cls_name == "InternVLChatModel":
            freeze_params(model.mlp1)

    if training_args.freeze_vision_except_moe:
        # Step 1: 冻结整个 vision_model
        freeze_params(model.vision_tower)

        # Step 2: 解冻 MoE 专家和路由器的参数
        MoE_Block_inds = ast.literal_eval(model_args.MoE_Block_inds)
        for stage_idx, moe_block_indices in enumerate(MoE_Block_inds):
            if not moe_block_indices:
                continue
            block_list = model.vision_tower.blocks[stage_idx]
            for block_idx in moe_block_indices:
                current_block = block_list[block_idx]
                # 遍历 spatial_block 和 channel_block
                for subblock_name in ['spatial_block', 'channel_block']:
                    subblock = getattr(current_block, subblock_name)
                    moe_layer = subblock.ffn.fn
                    for name, param in moe_layer.named_parameters():
                        param.requires_grad = True

    if getattr(training_args, "train_only_sar_expert", False):
        # Stage-2：全程只训 SAR expert。除 ModalityFFN experts.1 外全部冻结（含 SFT 步），
        # 主干/expert0/LLM 与加载的 SFT checkpoint 逐位一致 -> OPT/TEXT 指标保证不退化。
        assert getattr(model_args, "modality_ffn", False), \
            "train_only_sar_expert requires modality_ffn=True"
        for n, p in model.named_parameters():
            p.requires_grad = ".experts.1." in n

    print_trainable_parameters(model)

    # hack for gradient checkpointing（HF 的 gradient_checkpointing 只覆盖 LLM/decoder）
    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    # DaViT 视觉塔走自己的 enable_checkpoint，与 LLM 的 gradient_checkpointing 解耦：
    # align 步只过 DaViT、不过 LLM，所以只想给视觉塔开 checkpoint（省 align 显存）而不拖慢 LLM/SFT 时，
    # 设 DAVIT_GRADIENT_CHECKPOINT=1 即可，无需开 LLM 的 --gradient_checkpointing。
    if os.environ.get("DAVIT_GRADIENT_CHECKPOINT", "0") == "1":
        if hasattr(model, "vision_tower") and hasattr(model.vision_tower, "enable_checkpoint"):
            model.vision_tower.enable_checkpoint = True
            print("[DaViT] enable_checkpoint=True (vision tower gradient checkpointing on)", flush=True)
    return model
        

def resize_positional_embeddings(model, model_args):
    if model_args.image_square_length is None and model_args.language_model_max_length is None:
        return model, {}
    
    if model_args.model_type != "florence2":
        rank0_print(
            "The resize_positional_embeddings function is only used for Florence2 model. "
            f"The image_square_length option is not required for {model_args.model_type} because of dynamic input resolutions."
            "The language_model_max_length option will only be used in dataset."
        )
        return model, {}

    config = model.config
    processor_kwargs = {}
    
    if model_args.image_square_length is not None:
        size = {"height": model_args.image_square_length, "width": model_args.image_square_length}
        feature_square_length = int(model_args.image_square_length / 32)
        assert feature_square_length * 32 == model_args.image_square_length, \
            "image_square_length must be a multiple of 32"
        
        image_seq_length = feature_square_length ** 2 + 1
        
        vision_pos_embed_square_length = config.vision_config.image_pos_embed["max_pos_embeddings"]
        if vision_pos_embed_square_length < feature_square_length:
            config.vision_config.image_pos_embed["max_pos_embeddings"] = feature_square_length
            
            def _resize_vision_pos_embed(module, size):
                with maybe_zero3_gathered_parameters(module.weight, modifier_rank=0):
                    pe_old = module.weight.data
                    pe_new = torch.nn.functional.interpolate(
                        pe_old.permute(1, 0).unsqueeze(0), 
                        size=size, mode='linear', align_corners=True).squeeze(0).permute(1, 0)
                new_embedding = type(module).from_pretrained(pe_new, freeze=False)  # nn.Embeddings
                return new_embedding
                
            model.image_pos_embed.row_embeddings = _resize_vision_pos_embed(
                model.image_pos_embed.row_embeddings, feature_square_length)
            model.image_pos_embed.column_embeddings = _resize_vision_pos_embed(
                model.image_pos_embed.column_embeddings, feature_square_length)
        
        processor_kwargs.update({
            "size": size, "crop_size": size,
            "image_seq_length": image_seq_length
        })
            
    if model_args.language_model_max_length is not None:
        config.text_config.max_position_embeddings = model_args.language_model_max_length
        
        def _resize_language_pos_embed(module, size):
            with maybe_zero3_gathered_parameters(module.weight, modifier_rank=0):
                pe_old = module.weight.data
                old_size, embed_dim = pe_old.shape
                size += module.offset
                # print(f"size={size}, pe_old.shape={pe_old.shape}, module.offset={module.offset}")
            if size - old_size <= 0:
                return module
            with maybe_zero3_gathered_parameters(module.weight, modifier_rank=0):
                pe_to_cat = torch.randn(size - old_size, embed_dim, device=pe_old.device, dtype=pe_old.dtype) * 0.02
                pe_new = torch.cat([pe_old, pe_to_cat], dim=0)
                new_embedding = type(module).from_pretrained(pe_new, freeze=False)  # Florence2LearnedPositionalEmbedding
        
            def _freeze_old_embeddings(grad, _old_size=old_size):
                grad[:_old_size].zero_()
                return grad
            
            new_embedding.weight.register_hook(_freeze_old_embeddings)
            return new_embedding
        
        model.language_model.model.encoder.embed_positions = _resize_language_pos_embed(
            model.language_model.model.encoder.embed_positions, model_args.language_model_max_length)
        model.language_model.model.decoder.embed_positions = _resize_language_pos_embed(
            model.language_model.model.decoder.embed_positions, model_args.language_model_max_length)
    return model, processor_kwargs


def initialize_processor(model_args, **processor_kwargs):
    if model_args.model_type == "florence2":
        processor = Florence2Processor.from_pretrained(model_args.model_name_or_path, **processor_kwargs)
    elif model_args.model_type == "qwen2_vl":
        from transformers import Qwen2VLProcessor
        processor = Qwen2VLProcessor.from_pretrained(model_args.model_name_or_path, **processor_kwargs)
    else:
        raise ValueError(f"model_type={model_args.model_type} is not supported.")
    return processor


def _init_coordinate_tokens_weight(model, num_new_tokens):
    input_embeddings = model.get_input_embeddings().weight.data
    output_embeddings = model.get_output_embeddings().weight.data

    input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)
    output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(dim=0, keepdim=True)

    input_embeddings[-num_new_tokens:] = input_embeddings_avg
    output_embeddings[-num_new_tokens:] = output_embeddings_avg


def add_coordinate_tokens(model, processor, NUM_BBOX_BINS=1000):
    if model.config.model_type == "florence2":
        return model, processor

    tokenizer = processor.tokenizer
    model_class = type(model).__name__
    
    old_tokenizer_len = len(tokenizer)
    old_embedding_len = len(model.get_input_embeddings().weight.data)

    coordinate_tokens = [f"<loc_{i}>" for i in range(NUM_BBOX_BINS)] + ["<sep>"]
    num_new_tokens = processor.tokenizer.add_tokens(coordinate_tokens, special_tokens=True)
    if num_new_tokens > 0 or old_tokenizer_len != old_embedding_len:
        # The embedding number of Qwen model is more than token number of tokenizer
        rank0_print(f"Added {num_new_tokens} new tokens to the tokenizer. Hence, resizing the "
                    f"language model's output embeddings. ({old_tokenizer_len}->{len(tokenizer)})")

        if model_class in ["Qwen2VLForConditionalGeneration", "LlavaQwenForCausalLM"]:
            model.config.tie_word_embeddings = False
            model.model.resize_token_embeddings(len(tokenizer))
            
            _init_coordinate_tokens_weight(model, num_new_tokens)

            model.config.vocab_size = len(tokenizer)
            model.model.config.vocab_size = len(tokenizer)
        elif model_class == "InternVLChatModel":
            model.config.tie_word_embeddings = False
            model.resize_token_embeddings(len(tokenizer))
            
            _init_coordinate_tokens_weight(model, num_new_tokens)

            model.config.vocab_size = len(tokenizer)
            model.language_model.config.vocab_size = len(tokenizer)
        else:
            raise ValueError(f"model_class={model_class} is not supported.")

        # check whether the lora is initialized for the model.
        # if lora is initialized, we should make sure the coordinate tokens are trainable.
        
        language_model_lora = getattr(model.config, "use_llm_lora", None)  # maybe only used for InternVL2 model
        if language_model_lora is not None:
            if language_model_lora > 0:
                # plan A: just unfreeze the whole coordinate tokens
                unfreeze_params(model.get_input_embeddings())
                unfreeze_params(model.get_output_embeddings())

                # # plan B:  we should test freezing the previous tokens and only tune the new tokens, that's interesting
                # freeze_partial_embeddings(model.get_output_embeddings(), old_tokenizer_len)
                # freeze_partial_embeddings(model.get_input_embeddings(), old_tokenizer_len)
    return model, processor


def deal_with_response_format(model, processor):
    if model.response_format == "florence2":
        model, processor = add_coordinate_tokens(model, processor)
    elif model.response_format == "allseeing":
        assert model.config.model_type != "florence2", \
            "The allseeing response format does not support for florence2 model."
    else:
        raise NotImplementedError(f"response_format={model.response_format} is not supported.")
    return model, processor


def initialize_model_and_processor(model_args, training_args):
    model = initialize_model(model_args, training_args)
    model = setting_training_options(model, model_args, training_args)
    model, processor_kwargs = resize_positional_embeddings(model, model_args)
    processor = initialize_processor(model_args, **processor_kwargs)
    model, processor = deal_with_response_format(model, processor)
    if type(model).__name__ == "InternVLChatModel":
        model.img_context_token_id = processor.img_context_token_id
    return model, processor


class DatasetResetCallback(TrainerCallback):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset

    def on_epoch_begin(self, args, state, control, **kwargs):
        # round 而非截断：epoch 浮点累加到不了整数（4.99992...），int() 会差一轮（off-by-one）。
        seed = int(round(state.epoch)) if state.epoch is not None else 0
        self.dataset.deal_with_multidataset_mode(seed)


class CustomTrainer(Trainer):
    def __init__(self, *args, processor=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.processor = processor

    def _unwrap_model(self, model):
        return model.module if hasattr(model, "module") else model

    # ---------------- 方案 B：align 是数据集条目，由 ModalityInterleaveSampler 调度 ----------------
    def _per_step_align_enabled(self):
        ds = getattr(self, "train_dataset", None)
        return bool(getattr(ds, "per_step_align", False) and getattr(ds, "align_count", 0) > 0)

    def _get_train_sampler(self, *args, **kwargs):
        # per-step 对齐：用 ModalityInterleaveSampler 让每 (world*bs) 个连续 index 同类型，
        # 各卡同一个 step 拿到同类型 micro-batch（纯净省显存 + 同步不死锁）。否则回退父类默认。
        if self._per_step_align_enabled():
            from .dataset import ModalityInterleaveSampler
            ds = self.train_dataset
            return ModalityInterleaveSampler(
                sft_len=ds.sft_len,
                align_count=ds.align_count,
                world_size=max(1, self.args.world_size),
                batch_size=self.args.per_device_train_batch_size,
                seed=int(self.args.seed),
            )
        return super()._get_train_sampler(*args, **kwargs)

    def _should_gather_infonce_features(self):
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return False
        # per-step 模式：align micro-batch 由 sampler 调度，各卡同一 step 同类型、size 永远相等
        # （= per_device_batch_size）-> all_gather 安全，跨卡把负样本池扩大 world_size 倍。
        if self._per_step_align_enabled():
            return True
        # 旧散播模式：只有 mix_ratio==1 时每个位置都有 pair、各 rank 必同步对齐，才安全 gather；
        # 其他比例下部分 rank 可能不进对齐分支 -> all_gather 会死锁，故只用本地负样本。
        mix_ratio = getattr(getattr(self, "train_dataset", None), "opt_sar_mix_ratio", 0)
        return abs(float(mix_ratio) - 1.0) < 1e-8

    def _maybe_gather_infonce_features(self, opt_features, sar_features):
        local_batch = opt_features.shape[0]
        if not self._should_gather_infonce_features():
            return opt_features, sar_features, opt_features, sar_features, 0

        local_size = torch.tensor([local_batch], device=opt_features.device, dtype=torch.long)
        sizes = [torch.zeros_like(local_size) for _ in range(dist.get_world_size())]
        dist.all_gather(sizes, local_size)
        sizes = torch.cat(sizes)
        if not torch.all(sizes == local_size):
            return opt_features, sar_features, opt_features, sar_features, 0

        rank = dist.get_rank()
        opt_gathered = [torch.empty_like(opt_features) for _ in range(dist.get_world_size())]
        sar_gathered = [torch.empty_like(sar_features) for _ in range(dist.get_world_size())]
        dist.all_gather(opt_gathered, opt_features.contiguous())
        dist.all_gather(sar_gathered, sar_features.contiguous())
        opt_gathered[rank] = opt_features
        sar_gathered[rank] = sar_features
        label_offset = int(sizes[:rank].sum().item())
        return opt_features, sar_features, torch.cat(opt_gathered, dim=0), torch.cat(sar_gathered, dim=0), label_offset

    def _info_nce_loss(self, opt_features, sar_features):
        """
        Three-level contrastive loss (CGCL style):
          L_global: image-level (mean-pool) InfoNCE
          L_patch:  per-position patch-to-patch InfoNCE
          L_cross:  each patch vs the other modality's global feature

        opt_sar_mix_ratio == 1 时跨卡 all_gather 扩大负样本池；
        其他混合比例下只用本地 batch，避免部分 rank 不进入对齐分支导致死锁。
        """
        opt_anchor, sar_anchor, opt_all, sar_all, label_offset = self._maybe_gather_infonce_features(
            opt_features,
            sar_features,
        )
        temp = self.args.opt_sar_infonce_temp
        B_local, N, D = opt_anchor.shape
        B_all = opt_all.shape[0]

        opt_p = F.normalize(opt_anchor.float(), dim=-1)           # (B_local, N, D)
        sar_p = F.normalize(sar_anchor.float(), dim=-1)           # (B_local, N, D)
        opt_all_p = F.normalize(opt_all.float(), dim=-1)          # (B_all, N, D)
        sar_all_p = F.normalize(sar_all.float(), dim=-1)          # (B_all, N, D)
        opt_g = F.normalize(opt_anchor.float().mean(dim=1), dim=-1)      # (B_local, D)
        sar_g = F.normalize(sar_anchor.float().mean(dim=1), dim=-1)      # (B_local, D)
        opt_all_g = F.normalize(opt_all.float().mean(dim=1), dim=-1)     # (B_all, D)
        sar_all_g = F.normalize(sar_all.float().mean(dim=1), dim=-1)     # (B_all, D)

        labels_img = torch.arange(B_local, device=opt_g.device) + label_offset
        labels_patch = labels_img.unsqueeze(1).expand(B_local, N).reshape(B_local * N)

        # --- L_global ---
        loss_g = (F.cross_entropy(sar_g @ opt_all_g.T / temp, labels_img) +
                  F.cross_entropy(opt_g @ sar_all_g.T / temp, labels_img)) / 2

        # --- L_patch ---
        sim_pp_s2o = torch.einsum('bnd,wnd->bnw', sar_p, opt_all_p) / temp  # (B_local, N, B_all)
        sim_pp_o2s = torch.einsum('bnd,wnd->bnw', opt_p, sar_all_p) / temp
        loss_p = (F.cross_entropy(sim_pp_s2o.reshape(B_local * N, B_all), labels_patch) +
                  F.cross_entropy(sim_pp_o2s.reshape(B_local * N, B_all), labels_patch)) / 2

        # --- L_cross ---
        sim_pg_s2o = torch.einsum('bnd,wd->bnw', sar_p, opt_all_g) / temp   # (B_local, N, B_all)
        sim_pg_o2s = torch.einsum('bnd,wd->bnw', opt_p, sar_all_g) / temp
        loss_c = (F.cross_entropy(sim_pg_s2o.reshape(B_local * N, B_all), labels_patch) +
                  F.cross_entropy(sim_pg_o2s.reshape(B_local * N, B_all), labels_patch)) / 2

        # ALIGN_DEBUG：分项定位尖峰——每项(L_global/L_patch/L_cross)对 OPT/SAR 特征的梯度范数。
        # 用 autograd.grad(retain_graph=True) 单独探，不影响后续真实 backward。
        if os.environ.get("ALIGN_DEBUG", "0") == "1" and self.accelerator.is_main_process:
            for nm, lt in (("Lglob", loss_g), ("Lpatch", loss_p), ("Lcross", loss_c)):
                go = torch.autograd.grad(lt, opt_anchor, retain_graph=True)[0].float().norm().item() \
                    if opt_anchor.requires_grad else -1.0
                gs = torch.autograd.grad(lt, sar_anchor, retain_graph=True)[0].float().norm().item() \
                    if sar_anchor.requires_grad else -1.0
                print(f"[align-dbg-term] {nm}: loss={lt.item():.3f} grad_OPT={go:.3f} grad_SAR={gs:.3f}", flush=True)

        return (loss_g + loss_p + loss_c) / 3

    def _compute_opt_sar_alignment_loss(self, model, pixel_values):
        unwrapped = self._unwrap_model(model)
        if pixel_values.ndim != 5 or pixel_values.shape[1] != 2:
            raise ValueError(f"opt_sar_pixel_values should have shape (B, 2, C, H, W), got {tuple(pixel_values.shape)}")

        batch_size, _, channels, height, width = pixel_values.shape
        param = next(unwrapped.parameters())

        opt_images = pixel_values[:, 0]
        sar_images = pixel_values[:, 1]
        if opt_images.dtype.is_floating_point:
            opt_images = opt_images.to(dtype=param.dtype)
            sar_images = sar_images.to(dtype=param.dtype)

        # 模态标签：OPT=0 走 OPT-FFN，SAR=1 走 SAR-FFN（与 ModalityFFN 约定一致）
        opt_modality = torch.zeros(batch_size, dtype=torch.long, device=opt_images.device)
        sar_modality = torch.ones(batch_size, dtype=torch.long, device=sar_images.device)

        if self.args.opt_sar_detach_optical:
            with torch.no_grad():
                opt_features, _ = unwrapped._encode_image(opt_images, modality=opt_modality)
        else:
            opt_features, _ = unwrapped._encode_image(opt_images, modality=opt_modality)

        sar_features, aux_loss = unwrapped._encode_image(sar_images, modality=sar_modality)

        # 剔除自带 global token（tokens[0]）：L_patch 是逐位置对齐，序列必须只含 1024 个空间位置。
        # L_global 随后对 spatial tokens 重算 mean —— 数学上 ≈ 被剔掉的 global token 本身
        # （它就是 spatial 的平均池化，仅投影后 LayerNorm 打破严格相等），并非丢弃图级信息。
        if self.args.opt_sar_exclude_global_token and opt_features.shape[1] > 1:
            opt_features = opt_features[:, 1:]
            sar_features = sar_features[:, 1:]

        # ALIGN_DEBUG=1：诊断尖峰梯度的来源（仅 rank0 打印，gated，正式训练不开）。
        # - feat_norm：每张图各 token 特征的 L2 范数 min/mean/max -> 验证“是否某特征范数过小（归一化 1/‖x‖ 爆）”。
        # - grad@OPT_feat / grad@SAR_feat：InfoNCE 回传到 OPT/SAR 特征边界处的梯度范数 ->
        #   一刀切开尖峰来自 OPT 侧还是 SAR 侧、是否发生在进 DaViT 之前（即 InfoNCE 这层）。
        if os.environ.get("ALIGN_DEBUG", "0") == "1" and self.accelerator.is_main_process:
            with torch.no_grad():
                on = opt_features.detach().float().norm(dim=-1)
                sn = sar_features.detach().float().norm(dim=-1)
            print(f"[align-dbg] feat_norm OPT {on.min():.3f}/{on.mean():.3f}/{on.max():.3f} | "
                  f"SAR {sn.min():.3f}/{sn.mean():.3f}/{sn.max():.3f}", flush=True)
            if opt_features.requires_grad:
                opt_features.register_hook(
                    lambda g: print(f"[align-dbg]   grad@OPT_feat = {g.float().norm().item():.3f}", flush=True))
            if sar_features.requires_grad:
                sar_features.register_hook(
                    lambda g: print(f"[align-dbg]   grad@SAR_feat = {g.float().norm().item():.3f}", flush=True))

        if getattr(self.args, 'opt_sar_use_infonce', False):
            align_loss = self._info_nce_loss(opt_features, sar_features)
        else:
            opt_n = F.normalize(opt_features.float(), dim=-1)
            sar_n = F.normalize(sar_features.float(), dim=-1)
            align_loss = 1.0 - (opt_n * sar_n).sum(dim=-1).mean()

        return align_loss, aux_loss

    def _align_only_sar_expert_enabled(self):
        return bool(getattr(self.args, "opt_sar_align_only_sar_expert", False))

    @staticmethod
    def _is_align_only_microbatch(inputs):
        # 纯 align micro-batch：只有 opt_sar_pixel_values、没有 sft_inputs（sampler 保证两者互斥）。
        return isinstance(inputs, dict) and ("opt_sar_pixel_values" in inputs) and ("sft_inputs" not in inputs)

    def training_step(self, model, inputs, *args, **kwargs):
        # 外科隔离：仅在 align micro-batch 上，临时冻结除 SAR-expert(ModalityFFN experts.1) 外的所有参数，
        # 让对齐损失只更新 SAR-expert；主干/expert0/LLM 不被对齐触碰。SFT micro-batch 不受影响、照常全训。
        # （梯度仍能“穿过”被冻的后续层回到 experts.1：穿过≠更新；与“align 步本就不碰 LLM”是同一类操作，DeepSpeed 可接受。）
        if self._align_only_sar_expert_enabled() and self._is_align_only_microbatch(inputs):
            saved = [(p, p.requires_grad) for p in model.parameters()]
            for n, p in model.named_parameters():
                if ".experts.1." not in n:
                    p.requires_grad_(False)
            try:
                return super().training_step(model, inputs, *args, **kwargs)
            finally:
                for p, rg in saved:
                    p.requires_grad_(rg)
        return super().training_step(model, inputs, *args, **kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # 方案 B：每个 micro-batch 要么纯 SFT、要么纯 align（sampler 保证），照类型分流。
        # 纯 align micro-batch 不跑 SFT(LLM) 前向 -> 峰值显存 = max(SFT, align)，不相加。
        if "sft_inputs" not in inputs and "opt_sar_pixel_values" not in inputs:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)

        total_loss = None
        outputs = {}

        if "sft_inputs" in inputs:
            sft_outputs = model(**inputs["sft_inputs"])
            if sft_outputs.loss is None:
                raise ValueError("SFT batch did not return a loss.")
            total_loss = sft_outputs.loss
            outputs["sft_outputs"] = sft_outputs

        if "opt_sar_pixel_values" in inputs:
            align_loss, aux_loss = self._compute_opt_sar_alignment_loss(
                model,
                inputs["opt_sar_pixel_values"],
            )
            weighted_align_loss = align_loss * self.args.opt_sar_align_weight
            total_loss = weighted_align_loss if total_loss is None else total_loss + weighted_align_loss
            if self.accelerator.is_main_process:
                print(f"[infonce_loss] {align_loss.item():.4f}", flush=True)
            if aux_loss is not None:
                # zero-grad 占位（值=0）：纯 align micro-batch 里没被选中的那个 expert(如 OPT-FFN)
                # 拿不到梯度，加进 loss 让它在 DeepSpeed 同步时不被漏掉（避免 reduce 不一致 -> 死锁）。
                total_loss = total_loss + aux_loss

        if total_loss is None:
            raise ValueError("Mixed batch has neither SFT samples nor OPT-SAR samples.")

        return (total_loss, outputs) if return_outputs else total_loss

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        super()._save(output_dir, state_dict)
        
        if getattr(self, "processor", None) is not None:
            self.processor.save_pretrained(output_dir)

    def save_final_model(self):
        self.save_state()
        if self.deepspeed:
            torch.cuda.synchronize()
            self.save_model(self.args.output_dir)
        else:
            state_dict = self.model.state_dict()
            if self.args.should_save:
                cpu_state_dict = {
                    key: value.cpu()
                    for key, value in state_dict.items()
                }
                del state_dict
                self._save(self.args.output_dir, state_dict=cpu_state_dict)
