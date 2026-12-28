"""Run with Python 3 and Tk. Uses precomputed predictions, never a live headset."""
import csv
from pathlib import Path
import tkinter as tk

ROOT = Path(__file__).resolve().parent
with (ROOT/'replay.csv').open() as f:
    rows=list(csv.reader(f))[1:]
scores=[float(r[1]) for r in rows]
cues=[int(r[0]) for r in rows]  # for evaluation and the dashed line only
waves=[[float(s) for s in r[2:]] for r in rows]

def decide(p_right):
    # YOUR FIRST EDIT: return 0 when the score is too close to 0.5.
    # -1 means left, 1 means right, 0 means skip this step.
    return 1 if p_right>0.5 else -1

def path(commands):
    # Each accepted step goes up one row and left/right one column.
    points=[(0,0)]
    for command in commands:
        x,y=points[-1]
        points.append((x+command,y+int(command!=0)))
    return points

ink='#173244'; teal='#007967'; orange='#b54b22'; paper='#faf9f5'
def main():
    app=tk.Tk();app.title('NeuroDraw | Cursor lab')
    app.geometry('880x610');app.minsize(740,540)
    canvas=tk.Canvas(app,bg=paper,highlightthickness=0);canvas.pack(fill='both',expand=True)
    mode='replay';history=[];playing=False
    def redraw(event=None):
        canvas.delete('all')
        w,h=canvas.winfo_width(),canvas.winfo_height()
        if w<400:return
        def label(x,y,s,size=11,color=ink,bold=False):
            canvas.create_text(x,y,text=s,fill=color,anchor='nw',font=('Helvetica',size,'bold' if bold else 'normal'))
        n=len(history);replay=mode=='replay'
        label(24,17,'NeuroDraw',22,ink,True)
        label(26,56,'S001  /  R08     •     RECORDED EEG     /     NOT LIVE' if replay else 'MANUAL INPUT     /     NO EEG',10,teal,True)
        left=w-285;bottom=h-85
        canvas.create_rectangle(22,88,left,bottom,outline='#d6dfdd',fill='white')
        reference=[2*q-1 for q in cues[:n]] if replay else []
        extent=max(8,max(abs(x) for x,y in path(history)+path(reference)))
        scale=min((left-60)/(extent*2),(bottom-145)/max(15,n))
        def points(cmd):
            return [((left+22)/2+x*scale,bottom-22-y*scale) for x,y in path(cmd)]
        for k in range(-extent,extent+1):
            x=(left+22)/2+k*scale
            canvas.create_line(x,120,x,bottom-10,fill='#edf1ef')
        for k in range(max(15,n)+1):
            y=bottom-22-k*scale
            canvas.create_line(33,y,left-10,y,fill='#edf1ef')
        label(36,98,'Solid: pen      Dashed: cue reference' if replay else 'Left / right arrow: draw a step',10)
        if reference:canvas.create_line(*points(reference),fill=orange,width=3,dash=(5,4))
        pts=points(history)
        if n:canvas.create_line(*pts,fill=teal,width=4,joinstyle='round')
        for x,y in pts:canvas.create_oval(x-3,y-3,x+3,y+3,fill=teal,outline='')
        x,y=pts[-1];canvas.create_oval(x-6,y-6,x+6,y+6,outline=ink,width=2)
        x=left+22
        if replay:
            label(x,93,f'Trial  {n} / {len(rows)}',16,ink,True)
            label(x,137,'C3   /   two seconds, µV',10,teal,True)
            if n:
                data=waves[n-1];limit=max(1,max(abs(v) for v in data))
                canvas.create_line(x,211,w-24,211,fill='#bbc9cc')
                canvas.create_line(*[(x+215*i/319,211-46*v/limit) for i,v in enumerate(data)],fill=ink)
                label(x,264,f'Auto range: ±{limit:.0f} µV',10)
                label(x,297,f'Right score: {scores[n-1]:.3f}')
                label(x,321,'Pen: '+{-1:'left',1:'right',0:'skip'}[history[-1]]+'    Cue: '+['left','right'][cues[n-1]])
            else:label(x,185,'Press Space to begin.\nN steps one trial at a time.')
            hits=sum(a==b for a,b in zip(history,reference))
            skipped=history.count(0)
            label(x,359,f'{hits} correct    {n-hits-skipped} wrong',12,ink,True)
            label(x,386,f'{skipped} skipped')
            label(x,415,'Sensor inputs: C3, Cz, C4',10)
        else:
            label(x,105,'Keyboard mode',16,ink,True)
            label(x,156,'Tap the arrow keys to\nmake a zigzag. Undo the\nlast stroke with Backspace.\n\nPress E for EEG replay.')
        label(24,h-62,'SPACE  Play / pause      N  Step      E  EEG replay      K  Keyboard      R  Reset',11,ink,True)
        label(24,h-33,'Left / right arrows: manual drawing      Backspace: undo      Switching modes clears the canvas.',10)
    def step():
        if len(history)<len(scores):history.append(decide(scores[len(history)]))
    def tick():
        nonlocal playing
        if playing:
            step();redraw()
            if len(history)==len(scores):playing=False
        app.after(810,tick)
    def key(e):
        nonlocal mode,playing
        k=e.keysym.lower()
        if k in ('k','e','r'):
            playing=False;history.clear()
            if k!='r':mode='manual' if k=='k' else 'replay'
        elif k=='backspace':
            playing=False
            if history:history.pop()
        elif mode=='manual' and k in ('left','right'):history.append(1 if k=='right' else -1)
        elif mode=='replay' and k=='n':playing=False;step()
        elif mode=='replay' and k=='space':
            if len(history)==len(scores):history.clear()
            playing=not playing
        redraw()
    app.bind('<KeyPress>',key);canvas.bind('<Configure>',redraw);tick();app.mainloop()

if __name__=='__main__':main()
