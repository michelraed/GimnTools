"""Command-line entry points (``reconstruct_petsys``, ``reconstruct_gate``)."""


def rays_per_bin_arg(text):
    """argparse type for --rays-per-bin: 'auto' or a positive integer."""
    if text == "auto":
        return text
    if not text.isdigit() or int(text) < 1:
        import argparse
        raise argparse.ArgumentTypeError("must be 'auto' or a positive integer")
    return int(text)
