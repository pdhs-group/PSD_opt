"""Physical model outcomes shared without importing external model runtimes."""


class LMCLiveUnbreakable(RuntimeError):
    """A live-LMC event cannot yield valid fragments for this parent."""
