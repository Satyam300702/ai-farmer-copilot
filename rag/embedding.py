
from functools import lru_cache

import numpy as np
import onnxruntime as ort

from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download
from langchain_core.embeddings import Embeddings


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"

MAX_SEQ_LENGTH = 256
BATCH_SIZE = 4


class OnnxSentenceEmbeddings(Embeddings):

    def __init__(self):
        print("Loading memory-optimized ONNX embedding model...")

        model_path = hf_hub_download(
            repo_id=MODEL_ID,
            filename="onnx/model.onnx"
        )

        tokenizer_path = hf_hub_download(
            repo_id=MODEL_ID,
            filename="tokenizer.json"
        )

        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_truncation(
            max_length=MAX_SEQ_LENGTH
        )

        options = ort.SessionOptions()

        # Reduce ONNX Runtime memory usage
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        )

        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False

        self.session = ort.InferenceSession(
            model_path,
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

        self.output_name = self.session.get_outputs()[0].name

        print("Memory-optimized ONNX model loaded successfully.")

    def _encode(self, texts):

        if not texts:
            return []

        all_embeddings = []

        for start in range(0, len(texts), BATCH_SIZE):

            batch = texts[start:start + BATCH_SIZE]

            encodings = self.tokenizer.encode_batch(batch)

            max_length = max(len(enc.ids) for enc in encodings)

            input_ids = np.zeros(
                (len(batch), max_length),
                dtype=np.int64
            )

            attention_mask = np.zeros(
                (len(batch), max_length),
                dtype=np.int64
            )

            token_type_ids = np.zeros(
                (len(batch), max_length),
                dtype=np.int64
            )

            for i, enc in enumerate(encodings):

                length = len(enc.ids)

                input_ids[i, :length] = enc.ids
                attention_mask[i, :length] = enc.attention_mask
                token_type_ids[i, :length] = enc.type_ids

            outputs = self.session.run(
                [self.output_name],
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "token_type_ids": token_type_ids
                }
            )[0]

            mask = attention_mask.astype(np.float32)
            mask = np.expand_dims(mask, axis=-1)

            embeddings = (
                (outputs * mask).sum(axis=1)
                / np.maximum(mask.sum(axis=1), 1e-9)
            )

            norms = np.linalg.norm(
                embeddings,
                axis=1,
                keepdims=True
            )

            embeddings = embeddings / np.maximum(norms, 1e-12)

            all_embeddings.extend(embeddings.tolist())

            # Release temporary batch arrays
            del input_ids
            del attention_mask
            del token_type_ids
            del outputs
            del mask
            del embeddings

        return all_embeddings

    def embed_documents(self, texts):
        return self._encode(texts)

    def embed_query(self, text):
        return self._encode([text])[0]


@lru_cache(maxsize=1)
def get_embeddings():

    print("Initializing memory-optimized ONNX embeddings...")

    return OnnxSentenceEmbeddings()
