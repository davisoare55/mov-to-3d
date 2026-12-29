"""Counts completed units only, including work in the isolated model runtime."""
import os


def report(label, done=0, total=0):
    if os.getenv("TRACK_STUDIO_PROGRESS") == "1" and 0 <= done <= total:
        print(f"STUDIO_WORK={label}|{done}|{total}",flush=True)


def measured(items,label):
    if os.getenv("TRACK_STUDIO_PROGRESS") != "1":
        yield from items
        return
    total=len(items)
    report(label,0,total)
    for i,item in enumerate(items,1):
        yield item
        if i==total or i%max(1,total//80)==0:
            report(label,i,total)
