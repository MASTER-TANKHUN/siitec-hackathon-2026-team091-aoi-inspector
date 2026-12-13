# rebuild entry/script.py from script_body.py + tmpl_block.txt + parts_block.txt (run from round2_gemini/)
python -c "
b=open('entry/script_body.py',encoding='utf-8').read(); t=open('entry/tmpl_block.txt',encoding='utf-8').read().strip(); p=open('entry/parts_block.txt',encoding='utf-8').read().strip()
open('entry/script.py','w',encoding='utf-8').write(b.replace('@@TEMPLATES@@',t).replace('@@PARTS@@',p))"
