"""audio2sheet: audio -> MIDI / MusicXML / PDF."""
import logging
import os
import warnings

# keep TensorFlow / basic-pitch import chatter out of the CLI output
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
logging.getLogger("tensorflow").setLevel(logging.ERROR)
logging.getLogger().setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
try:
    from requests import RequestsDependencyWarning  # noqa
    warnings.filterwarnings("ignore", category=RequestsDependencyWarning)
except Exception:
    pass
