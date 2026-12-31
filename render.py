import pandas as pd,matplotlib.pyplot as plt
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.colors import HexColor as C
from xml.sax.saxutils import escape
from pathlib import Path
d=pd.read_csv('results/platform_robustness.csv');d=d[(d['sample']=='all')&(d.month!='mean_7months')]
fig,ax=plt.subplots(figsize=(8,2.65))
for (s,label,color,mark) in [('claude_ai','Chat and Cowork','#126861','o'),('claude_code','Claude Code','#42579a','s'),('1p_api','First-party API','#ae512c','^')]:
 ax.plot(['Apr','May','Jun','Jul','Aug','Sep','Oct'],d[d.source==s].rho,label=label,color=color,marker=mark)
ax.legend(ncol=3,frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01));ax.axhline(0,c='#83909a',lw=.9);ax.spines[:].set_visible(False);ax.grid(axis='y',alpha=.16);ax.set_ylabel('Spearman ρ');ax.set_ylim(-.37,.37);fig.tight_layout(pad=.4);fig.savefig('monthly.png',dpi=210)
for f,n in [('R','DejaVuSans'),('B','DejaVuSans-Bold'),('S','DejaVuSerif')]:fm.registerFont(TTFont(f,'/usr/share/fonts/truetype/dejavu/'+n+'.ttf'))
c=canvas.Canvas('Cognitive_Labor_Manuscript.pdf',pagesize=(612,792));c.setTitle('Who Does the Work, and Who Decides?')
ink='#172d3b';teal='#106b64';muted='#45616b'
def txt(x,y,v,f='R',size=9,col=ink):
 c.setFont(f,size);c.setFillColor(C(col));c.drawString(x,y,v)
def para(s,f,size,lh,col,pre=0,post=7):
 global y
 p=Paragraph(escape(s),ParagraphStyle('p',fontName=f,fontSize=size,leading=lh,textColor=C(col)));h=p.wrap(516,800)[1];y-=pre+h;p.drawOn(c,48,y);y-=post
for i,page in enumerate(Path('Cognitive_Labor_Manuscript.md').read_text().split('\n[monthly]:')[0].split('\n---\n'),1):
 txt(48,755,'COGNITIVE LABOR     /     HUMAN–AI INTERACTION','B',8,teal);txt(462,755,'DECEMBER 2026','R',8,muted)
 c.setStrokeColor(C('#b8cfce'));c.line(48,744,564,744);c.line(48,42,564,42);txt(48,26,'Independent secondary analysis','R',8,muted);txt(535,26,f'{i} / 5','B',8,teal)
 y=727;row=0
 for s in page.splitlines():
  if not s or s.startswith('|---'):continue
  if s.startswith('**'):s='~'+s[2:-2]
  elif s.startswith('*'):s=s[:-1]
  if s.startswith('# '):para(s[2:],'S',22,27,ink,0,8)
  elif s.startswith('~'):para(s[1:],'B',11,15,teal,0,10)
  elif s.startswith('## '):para(s[3:],'B',11.5,15,teal,6,5);row=0
  elif s.startswith('|'):
   vals=s.strip('|').split('|');w=([158,84,94,98,82] if len(vals)==5 else [201,115,100,100])
   y-=21;c.setFillColor(C(teal if row==0 else ('#eef4f3' if row%2 else '#f9fafb')));c.rect(48,y,516,21,fill=1,stroke=0)
   for j,v in enumerate(vals):
    f='B' if not row else 'R';assert fm.stringWidth(v,f,8.4)<w[j]-8,v
    txt(55+sum(w[:j]),y+7,v,f,8.4,'#ffffff' if not row else ink)
   row+=1
  elif s.startswith('*'):para(s[1:],'R',8.5,11.5,muted,5,8)
  elif s.startswith('!'):y-=171;c.drawImage('monthly.png',48,y,516,171)
  elif s.startswith('['):para(s,'R',7.9,10.3,ink,0,4)
  else:para(s,'R',10 if i!=5 else 9.4,14.3 if i!=5 else 13.1,ink)
 print(i,y);c.showPage()
c.save()
