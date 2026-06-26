"""Entry point for the unified observatory-control alpha GUI."""

from multiprocessing import freeze_support

from observatory_control.unified_gui import main


if __name__ == "__main__":
    freeze_support()
    main()

