python -c "
b=open('entry/script_body.py',encoding='utf-8').read(); t=open('tmpl_block.txt',encoding='utf-8').read().strip(); p=open('parts_block.txt',encoding='utf-8').read().strip()
open('entry/script.py','w',encoding='utf-8').write(b.replace('@@TEMPLATES@@',t).replace('@@PARTS@@',p))"
