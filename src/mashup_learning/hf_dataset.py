from typing import Any, Callable, Optional

from datasets import load_dataset
from torchtune.modules.transforms import Transform
from torchtune.data import Message
from torchtune.data._messages import mask_messages
from torchtune.datasets import SFTDataset
from torchtune.modules.transforms.tokenizers import ModelTokenizer


format_data_templates = {
    "allenai/ai2_arc": {
        "template": "Answer the question below by choosing the correct choice.\n\nQuestion: {question}\n\nChoices: {choices}\n\nYou must respond with the letter corresponding to the correct choice (A,B,C,D) without any explanation. Answer:",
        "format_func": lambda x: {
            "question": x["question"],
            "choices": "\n".join(
                [
                    f"{label}: {text}"
                    for label, text in zip(x["choices"]["label"], x["choices"]["text"])
                ]
            ),
            "answer": x["answerKey"],
        },
        "answer": "{answer}",
    },
    "allenai/openbookqa": {
        "template": "Complete the following passage or answer the question by choosing the correct choice.\n\nQuestion: {question_stem}\n\nChoices: {choices}\n\nYou must respond with the letter corresponding to the correct choice (A,B,C,D) without any explanation. Answer:",
        "format_func": lambda x: {
            "question_stem": x["question_stem"],
            "choices": "\n".join(
                [
                    f"{label}: {text}"
                    for label, text in zip(x["choices"]["label"], x["choices"]["text"])
                ]
            ),
            "answer": x["answerKey"],
        },
        "answer": "{answer}",
    },
    "piqa": {
        # "template": "Choose the option that either answers the question, completes the sentence, or solves the problem. Pay attention to the properties of the objects in the question and how they interact with each other. If both options are correct, choose the one that is more convenient or more common.\n\n\Question: {goal}\n\n0: {sol1}\n1: {sol2}\n\nYou must respond with either `0` or `1` without any explanation.",
        "template": "Choose the option that either answers the question, completes the sentence, or solves the problem.\n\nQuestion: {goal}\n\n0: {sol1}\n1: {sol2}\n\nYou must respond with either `0` or `1` without any explanation.",
        "format_func": lambda x: {
            "goal": x["goal"],
            "sol1": x["sol1"],
            "sol2": x["sol2"],
            "answer": x["label"],
        },
        "answer": "{answer}",
    },
    "Rowan/hellaswag": {
        "template": "Choose the option that correctly completes the sentence.\n\nSentence: {ctx}\n\nChoices: {endings}\n\nYou must respond with the only number corresponding to the correct ending (0,1,2,3) without any explanation. Answer:",
        "format_func": lambda x: {
            "ctx": x["ctx"],
            "endings": "\n".join(
                [f"{i}: {ending}" for i, ending in enumerate(x["endings"])]
            ),
            "answer": x["label"],
        },
        "answer": "{answer}",
    },
    "google/boolq": {
        "template": "{passage}\n\nQuestion: {question}?\n\nAnswer with either `true` or `false` without any explanation.",
        "format_func": lambda x: {
            "passage": x["passage"],
            "question": x["question"],
            "answer": str(x["answer"]).lower(),
        },
        "answer": "{answer}",
    },
    "winogrande": {
        "template": "Answer the question below by choosing the correct choice.\n\nQuestion: {sentence}\n\nChoices: {choices}\n\nYou must respond with the number corresponding to the correct choice (0, 1) without any explanation.",
        "format_func": lambda x: {
            "sentence": x["sentence"],
            "choices": f"0: {x['option1']}\n1: {x['option2']}",
            "answer": str(int(x["answer"]) - 1),  # Convert 1,2 labels to 0,1
        },
        "answer": "{answer}",
    },
    "social_i_qa": {
        "template": "Answer the question below by choosing the correct choice.\n\nContext: {context}\n\nQuestion: {question}\n\nChoices: {choices}\n\nYou must respond with the number corresponding to the correct choice (1, 2, 3) without any explanation. Answer:",
        "format_func": lambda x: {
            "context": x["context"],
            "question": x["question"],
            "choices": "\n".join(
                [f"1: {x['answerA']}", f"2: {x['answerB']}", f"3: {x['answerC']}"]
            ),
            "answer": x["label"],
        },
        "answer": "{answer}",
    },
    "gsm8k": {
        "template": "{question}\nAnswer:",
        "format_func": lambda x: {"question": x["question"], "answer": x["answer"]},
        "answer": "{answer}",
    },
    "allenai/math_qa": {
        "template": "Answer the question below by choosing the correct choice.\n\nQuestion: {problem}\n\nChoices: {options}\n\nYou must respond with the letter corresponding to the correct choice (a, b, c, d, e) without any explanation.",
        "format_func": lambda x: {
            "problem": x["Problem"],
            "options": x["options"],
            "answer": x["correct"],
        },
        "answer": "{answer}",
    },
    "vicgalle/alpaca-gpt4": {
        "template": "{instruction}\n{input}\nAnswer:",
        "format_func": lambda x: {
            "instruction": x["instruction"],
            "input": x["input"] if x["input"].strip() else "",  # Handle empty inputs
            "output": x["output"],
        },
        "answer": "{output}",
    },
    "HuggingFaceH4/CodeAlpaca_20K": {
        "template": "{prompt}",
        "format_func": lambda x: {"prompt": x["prompt"], "completion": x["completion"]},
        "answer": "{completion}",
    },
    "WizardLMTeam/WizardLM_evol_instruct_70k": {
        "template": "{prompt}",
        "format_func": lambda x: {
            "prompt": x["instruction"],
            "completion": x["output"],
        },
        "answer": "{completion}",
    },
    "tau/commonsense_qa": {
        "template": "Answer the question below by choosing the correct choice.\n\nQuestion: {question}\n\nChoices: {choices}\n\nYou must respond with the letter corresponding to the correct choice (A,B,C,D,E) without any explanation. Answer:",
        "format_func": lambda x: {
            "question": x["question"],
            "choices": "\n".join(
                [
                    f"{label}: {text}"
                    for label, text in zip(x["choices"]["label"], x["choices"]["text"])
                ]
            ),
            "answer": x["answerKey"],
        },
        "answer": "{answer}",
    },
    "ise-uiuc/Magicoder-Evol-Instruct-110K": {
        "template": "{instruction}",
        "format_func": lambda x: {
            "instruction": x["instruction"],
            "response": x["response"],
        },
        "answer": "{response}",
    },
    "meta-math/MetaMathQA": {
        "template": "{query}",
        "format_func": lambda x: {"query": x["query"], "response": x["response"]},
        "answer": "{response}",
    },
}


class BenchmarkToMessages(Transform):
    def __init__(
        self,
        format_data_template: dict[str, str | Callable],
        masking_strategy: Optional[str] = "train_on_assistant",
        test: bool = False,
    ):
        self.masking_strategy = masking_strategy
        self.format_data_template = format_data_template
        self.test = test

    def __call__(self, sample: dict[str, Any]) -> dict[str, Any]:
        kwargs = self.format_data_template["format_func"](sample)
        input_text = self.format_data_template["template"].format(**kwargs)
        output_text = self.format_data_template["answer"].format(**kwargs)
        messages = [
            Message(
                role="user",
                content=input_text,
            ),
            Message(
                role="assistant",
                content=output_text,
            ),
        ]
        mask_messages(messages, self.masking_strategy)
        return {"messages": messages}


def hf_train_dataset(
    tokenizer: ModelTokenizer,
    dataset_repo_id: str,
    dataset_name: str | None = None,
    filter_fn: Optional[Callable] = None,
    split: str = "train",
    masking_strategy: Optional[str] = "train_on_assistant",
    **load_dataset_kwargs: dict[str, Any],
) -> SFTDataset:
    if dataset_repo_id not in format_data_templates.keys():
        raise ValueError(f"Source {dataset_repo_id} not found in format_data_templates")

    data = load_dataset(
        dataset_repo_id,
        trust_remote_code=True,
        name=dataset_name,
        **load_dataset_kwargs,
    )
    if split not in data.keys():
        raise ValueError(f"Split {split} not found in dataset {dataset_repo_id}")

    if split in ["validation", "val"]:
        if "validation" in data.keys():
            split = "validation"
        elif "val" in data.keys():
            split = "val"
        elif "validation_matched" in data.keys():
            split = "validation_matched"

    message_transform = BenchmarkToMessages(
        format_data_template=format_data_templates[dataset_repo_id],
        masking_strategy=masking_strategy,
    )

    ds = SFTDataset(
        source=dataset_repo_id,
        name=dataset_name,
        message_transform=message_transform,
        model_transform=tokenizer,
        filter_fn=filter_fn,
        split=split,
        trust_remote_code=True,
        **load_dataset_kwargs,
    )

    return ds
