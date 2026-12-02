import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from postprocess import RAG


class RAGBackendTests(unittest.TestCase):
    def test_parser_extracts_json_object_followed_by_extra_text(self):
        parsed = RAG.RAGPostProcessor._parse_json_object(
            'Here is the result:\n{"is_anomaly": 1, "reason": "unusual"}\nDone.'
        )

        self.assertEqual(
            parsed,
            {"is_anomaly": 1, "reason": "unusual"},
        )

    def test_parser_rejects_response_without_json_object(self):
        with self.assertRaisesRegex(ValueError, "No JSON object"):
            RAG.RAGPostProcessor._parse_json_object("No structured answer.")

    def test_model_response_parses_explicit_prose_classification(self):
        parsed, response_format = RAG.RAGPostProcessor._parse_model_response(
            "Therefore, we can classify the input log template as normal. "
            "The template matches known normal logs."
        )

        self.assertEqual(parsed["is_anomaly"], 0)
        self.assertIn("classify the input log template as normal", parsed["reason"])
        self.assertEqual(response_format, "explicit_text")

    def test_model_response_rejects_conflicting_prose_classifications(self):
        with self.assertRaisesRegex(ValueError, "No JSON object"):
            RAG.RAGPostProcessor._parse_model_response(
                "Classify the input log template as normal. "
                "The final classification is anomalous."
            )

    def test_model_response_normalizes_json_string_label(self):
        parsed, response_format = RAG.RAGPostProcessor._parse_model_response(
            '{"is_anomaly": "1", "reason": "error template"}'
        )

        self.assertEqual(parsed["is_anomaly"], 1)
        self.assertEqual(response_format, "json")

    def test_ollama_chat_uses_configured_model_and_server(self):
        processor = object.__new__(RAG.RAGPostProcessor)
        processor.llm_backend = "ollama"
        processor.ollama_base_url = "http://127.0.0.1:11434"
        processor.ollama_num_ctx = 4096
        processor.ollama_num_predict = 512

        with patch("postprocess.RAG.ChatOllama") as chat_ollama:
            result = processor.get_llm(
                "hf.co/TheBloke/Mistral-7B-Instruct-v0.1-GGUF:Q4_K_M"
            )

        chat_ollama.assert_called_once_with(
            model="hf.co/TheBloke/Mistral-7B-Instruct-v0.1-GGUF:Q4_K_M",
            base_url="http://127.0.0.1:11434",
            temperature=0,
            num_ctx=4096,
            num_predict=512,
        )
        self.assertIs(result, chat_ollama.return_value)

    def test_huggingface_embedding_backend_does_not_use_openai(self):
        processor = object.__new__(RAG.RAGPostProcessor)
        processor.embedding_backend = "huggingface"
        processor.embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
        processor.embedding_device = "cpu"
        processor.model_activity = {"embedded_documents": 0}
        processor.persist_directory = ""
        processor.prompt = "prompt5"
        processor.logger = Mock()

        with tempfile.TemporaryDirectory() as temporary_directory:
            processor.persist_directory = str(
                Path(temporary_directory) / "ragdb"
            )
            with (
                patch("postprocess.RAG.HuggingFaceEmbeddings") as embeddings,
                patch(
                    "postprocess.RAG.Chroma.from_texts",
                    return_value=object(),
                ) as from_texts,
                patch("postprocess.RAG.OpenAIEmbeddings") as openai_embeddings,
            ):
                processor.get_vectordb(["normal template"])

        embeddings.assert_called_once_with(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
        openai_embeddings.assert_not_called()
        self.assertEqual(processor.model_activity["embedded_documents"], 1)
        self.assertEqual(from_texts.call_args.kwargs["texts"], ["normal template"])

    def test_normal_log_entries_accept_shared_protocol_labels(self):
        processor = object.__new__(RAG.RAGPostProcessor)
        with tempfile.TemporaryDirectory() as temporary_directory:
            train_csv = Path(temporary_directory) / "train.csv"
            train_csv.write_text(
                "Label,EventTemplate\n"
                "Normal,normal template\n"
                "Anomaly,anomaly template\n"
                "-,dash normal template\n"
                "0,zero normal template\n",
                encoding="utf-8",
            )
            processor.train_data_path = str(train_csv)

            normal_templates = processor.get_normal_log_entries()

        self.assertEqual(
            set(normal_templates),
            {"normal template", "dash normal template", "zero normal template"},
        )


if __name__ == "__main__":
    unittest.main()
