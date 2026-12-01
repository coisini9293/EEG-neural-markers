"""Checks the installed Tk runtime without connecting to an EEG device."""
import tkinter as tk
root=tk.Tk()
root.withdraw()
root.update()
root.destroy()
print('PASS: Tk window creation')
