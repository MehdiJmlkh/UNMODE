import torch
import os
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from peft import PeftModel

from .config import LoraTargets

def get_quant_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def load_tokenizer(model_name):

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    return tokenizer


def get_lora_config(
    rank: int = 16, alpha: int = 32, targets: str = LoraTargets.ALL
):
    if targets == LoraTargets.ALL:
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    elif targets ==  LoraTargets.LM_HEAD:
        target_modules = [
            "lm_head",
        ]
    else:
        raise ValueError("Invalid lora targets")

    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )


def unwrap_gemma4_clippable_linear(model):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ClippableLinear

    for name, module in list(model.named_modules()):
        if isinstance(module, Gemma4ClippableLinear):
            parts = name.split(".")
            parent = model

            for part in parts[:-1]:
                parent = getattr(parent, part)

            setattr(parent, parts[-1], module.linear)

    return model


def load_train_model(
    model_name,
    lora_rank,
    lora_alpha,
    lora_targets,
    device="cuda:0"
):
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=get_quant_config(),
        dtype=torch.float16,
    ).to(device)

    model.config.use_cache = False

    if model_name == "google/gemma-4-E4B-it":
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

        model = unwrap_gemma4_clippable_linear(model)
    else:
        model = prepare_model_for_kbit_training(model)

    model = get_peft_model(
        model,
        get_lora_config(rank=lora_rank, alpha=lora_alpha, targets=lora_targets),
    )

    model.print_trainable_parameters()

    return model


def load_reference_model(model_name):

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=get_quant_config(),
        device_map="auto",
        dtype=torch.float16,
    )

    model.eval()

    for p in model.parameters():
        p.requires_grad = False

    return model


def load_models(model_name="mistralai/Mistral-7B-Instruct-v0.3"):
    tokenizer = load_tokenizer(model_name)

    train_model = load_train_model(model_name)

    reference_model = load_reference_model(model_name)

    return train_model, reference_model, tokenizer


def load_base_model(model_name, device="cuda:0"):
    """
    Load the base model without attaching a LoRA adapter.

    Used when loading a previously saved LoRA adapter.
    """

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=get_quant_config(),
        dtype=torch.float16,
    ).to(device)

    model.config.use_cache = False

    if model_name == "google/gemma-4-E4B-it":
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

        model = unwrap_gemma4_clippable_linear(model)
    else:
        model = prepare_model_for_kbit_training(model)

    return model


def load_lora(base_model, lora_dir):
    """
    Load a saved LoRA adapter onto a plain base model.
    """
    if hasattr(base_model, "peft_config"):
        del base_model.peft_config

    if isinstance(base_model, PeftModel):
        raise ValueError(
            "base_model is already a PeftModel. "
            "Expected a plain base model."
        )

    return PeftModel.from_pretrained(
        base_model,
        lora_dir,
        is_trainable=False,
    )


def load_checkpoint(
    base_model_name: str,
    checkpoint_path: str,
):
    """
    Load the base model and a LoRA checkpoint produced by DPOTrainer.
    """

    print(f"Loading base model: {base_model_name}")
    print(f"Loading LoRA checkpoint: {checkpoint_path}")

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        base_model_name,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    # --------------------------------------------------------
    # Base model
    # --------------------------------------------------------

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    # --------------------------------------------------------
    # Load LoRA adapter
    # --------------------------------------------------------

    model = PeftModel.from_pretrained(
        model,
        checkpoint_path,
    )

    # --------------------------------------------------------
    # Evaluation mode
    # --------------------------------------------------------

    model.eval()

    return model, tokenizer


def load_adapter(model, adapter_path):
    """
    Load a previously saved LoRA adapter into an existing PEFT model.

    The model must already be a PEFT model created with the same
    LoRA configuration.
    """
    if not hasattr(model, "load_adapter"):
        raise TypeError(
            "Expected a PEFT model with load_adapter(). "
            f"Got: {type(model)}"
        )

    model.load_adapter(
        adapter_path,
        adapter_name="default",
    )

    model.set_adapter("default")

    return model


def save_adapter(model, adapter_path):
    """
    Save the active LoRA adapter to adapter_path.

    The resulting directory can later be loaded by PEFT or vLLM.
    """

    # DDP -> underlying model
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model = model.module

    if not isinstance(model, PeftModel):
        raise TypeError(
            "save_adapter() expects a PEFT PeftModel, "
            f"but got {type(model)}"
        )

    os.makedirs(adapter_path, exist_ok=True)

    model.save_pretrained(
        adapter_path,
        safe_serialization=True,
    )

    print(f"Saved LoRA adapter to: {adapter_path}")