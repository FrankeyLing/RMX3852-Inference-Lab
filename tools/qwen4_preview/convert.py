"""Run the pinned converter and record the preview's explicit zero next-token layers."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path("llama.cpp-b13171").resolve()))
import convert_hf_to_gguf as converter
from conversion.qwen4exp import Qwen4ExpTextModel

original = Qwen4ExpTextModel.set_gguf_parameters


def metadata(self):
    assert self.no_mtp and self.block_count == 40
    original(self)
    self.gguf_writer.add_nextn_predict_layers(0)


Qwen4ExpTextModel.set_gguf_parameters = metadata
converter.main()
