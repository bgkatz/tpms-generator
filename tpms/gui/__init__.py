"""Interactive GUI for TPMS lattice generation."""


def launch_gui():
    """Launch the TPMS GUI application."""
    from tpms.gui.app import TPMSApp
    app = TPMSApp()
    app.run()
