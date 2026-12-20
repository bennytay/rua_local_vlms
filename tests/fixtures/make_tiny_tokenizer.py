"""Regenerate tests/fixtures/tiny_qwen: a byte-level BPE tokenizer with Qwen's special tokens and a
small Qwen3.5-style chat template (tools, XML tool calls, reasoning, vision placeholders).

    python tests/fixtures/make_tiny_tokenizer.py
"""

from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
           "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"]

TEMPLATE = r"""{%- if tools %}<|im_start|>system
{%- if messages[0].role == 'system' %}
{{ messages[0].content }}{% endif %}
# Tools
{%- for tool in tools %}
{{ tool | tojson }}{%- endfor %}<|im_end|>
{%- elif messages[0].role == 'system' %}<|im_start|>system
{{ messages[0].content }}<|im_end|>
{%- endif %}
{%- macro render(content) %}{%- if content is string %}{{ content }}{%- else %}{%- for p in content %}{%- if p.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{%- elif p.type == 'text' %}{{ p.text }}{%- endif %}{%- endfor %}{%- endif %}{%- endmacro %}
{%- for m in messages %}
{%- if m.role == 'user' %}
<|im_start|>user
{{ render(m.content) }}<|im_end|>
{%- elif m.role == 'assistant' %}
<|im_start|>assistant
<think>
{{ m.reasoning_content or '' }}
</think>

{{ m.content or '' }}
{%- for c in (m.tool_calls or []) %}<tool_call>
<function={{ c.function.name }}>
{%- for k, v in c.function.arguments.items() %}
<parameter={{ k }}>
{{ v | tojson }}
</parameter>
{%- endfor %}
</function>
</tool_call>{%- endfor %}<|im_end|>
{%- elif m.role == 'tool' %}
<|im_start|>user
<tool_response>
{{ render(m.content) }}
</tool_response><|im_end|>
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
<|im_start|>assistant
<think>
{%- endif %}"""

CORPUS = ["pick up the black bowl and place it on the plate", "move_to eef_position set_gripper open close",
          "init get_observation task_success observation state images main wrist", '{"a": [0.1, -0.2, 0.3]}',
          "Lower the open gripper onto the bowl's rim. Close the gripper. Release it."] * 50


def main():
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=SPECIAL,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(CORPUS, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   additional_special_tokens=SPECIAL[1:])
    fast.chat_template = TEMPLATE
    out = Path(__file__).parent / "tiny_qwen"
    fast.save_pretrained(out)


if __name__ == "__main__":
    main()
