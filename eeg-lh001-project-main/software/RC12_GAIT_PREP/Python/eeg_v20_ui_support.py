"""Wheel routing to the nearest live scroll canvas; supports several scroll regions."""
import tkinter as tk
from tkinter import ttk

def route_wheel(canvas,event):
    try:
        if canvas is None or not canvas.winfo_exists():return None
        widget=event.widget
        while widget is not None and widget is not canvas:widget=getattr(widget,'master',None)
        if widget is not canvas:return None
        delta=getattr(event,'delta',0);num=getattr(event,'num',None)
        if not delta and num not in (4,5):return None
        canvas.yview_scroll((-1 if delta>0 or num==4 else 1)*3,'units');return 'break'
    except tk.TclError:return None

def install_scrolling(root,canvas):
    if not hasattr(root,'_scroll_canvases'):root._scroll_canvases=set()
    root._scroll_canvases.add(canvas)
    if not getattr(root,'_wheel_router_installed',False):
        root._wheel_router_installed=True
        def wheel(event):
            widget=event.widget
            while widget is not None:
                if widget in root._scroll_canvases:return route_wheel(widget,event)
                widget=getattr(widget,'master',None)
        for event in ('<MouseWheel>','<Button-4>','<Button-5>'):root.bind(event,wheel,add='+')
    canvas.bind('<Destroy>',lambda e:root._scroll_canvases.discard(canvas) if e.widget is canvas else None,add='+')

def scroll_content(root,parent):
    frame=tk.Frame(parent,bg='white');frame.pack(fill='both',expand=True)
    canvas=tk.Canvas(frame,bg='white',highlightthickness=0)
    bar=ttk.Scrollbar(frame,orient='vertical',command=canvas.yview)
    bar.pack(side='right',fill='y');canvas.pack(side='left',fill='both',expand=True)
    canvas.configure(yscrollcommand=bar.set)
    inner=tk.Frame(canvas,bg='white');item=canvas.create_window((0,0),window=inner,anchor='nw')
    inner.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
    canvas.bind('<Configure>',lambda e:canvas.itemconfigure(item,width=max(760,e.width)))
    install_scrolling(root,canvas)
    return inner,canvas
