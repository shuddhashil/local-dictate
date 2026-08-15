"""Download and smoke-test the public models required by Local Dictate."""

import os
import sys


def add_cuda_dll_directories():
    roots = (
        os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "cublas", "bin"),
        os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "cudnn", "bin"),
        os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "cuda_runtime", "bin"),
    )
    os.environ["PATH"] = os.pathsep.join((*roots, os.environ.get("PATH", "")))
    if hasattr(os, "add_dll_directory"):
        for directory in roots:
            if os.path.isdir(directory):
                os.add_dll_directory(directory)


def main():
    add_cuda_dll_directories()

    from deepmultilingualpunctuation import PunctuationModel
    from faster_whisper import WhisperModel

    print("Downloading Distil-Whisper large-v3.5...")
    model = WhisperModel(
        "distil-large-v3.5",
        device="cuda",
        compute_type="int8_float16",
    )
    del model

    print("Downloading punctuation model...")
    punctuation = PunctuationModel()
    punctuation.restore_punctuation("local dictate is ready")

    print("Models loaded successfully on the NVIDIA GPU.")


if __name__ == "__main__":
    main()
