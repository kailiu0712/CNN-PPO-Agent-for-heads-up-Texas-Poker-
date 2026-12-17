"""Render the reviewed Markdown and inline all three charts for offline use."""
from pathlib import Path
import base64
import re
import mistune

root = Path('analysis')
md = mistune.create_markdown(plugins=['table'])
body = md((root/'report.md').read_text(encoding='utf-8'))
for name in ['opening','performance','loss']:
    data = base64.b64encode((root/(name+'.png')).read_bytes()).decode()
    body = body.replace(f'src="{name}.png"',f'src="data:image/png;base64,{data}"')
for link in re.findall(r'href="([^"]+)"',body):
    assert (root/link).exists(),link
assert body.count('data:image/png')==3 and body.count('<table>')==6
page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AlphaHoldem at the table</title>
<style>
body{margin:0;background:#edf3f4;color:#182f41;font:17px/1.6 'Segoe UI',sans-serif}
main{max-width:940px;margin:auto;background:white;padding:4% 6%;border-top:8px solid #00786b}
h1,h2,h3{line-height:1.18;break-after:avoid}
h1{font: bold clamp(32px,5vw,54px)/1.1 Georgia,serif;margin:.35em 0}
h2{margin-top:2em;border-top:1px solid #aac5c8;padding-top:1em;font-size:1.8em}
h3{color:#00685e;margin-top:1.75em}a{color:#00685e}img{max-width:100%}
table{border-collapse:collapse;width:100%;font-size:.92em;break-inside:avoid}
th,td{text-align:left;padding:9px 12px;border-bottom:1px solid #d5e2e3}
th{background:#16394c;color:white}tr:nth-child(even){background:#f0f6f5}
pre{padding:1em;background:#edf4f5;overflow:auto}strong{color:#075e56}
header{letter-spacing:.16em;font-size:12px;font-weight:bold;color:#00786b}
@media(max-width:660px){table{display:block;overflow:auto}body{font-size:15px}}
@media print{body{font-size:11pt}main{padding:0}img{max-height:85vh;object-fit:contain}}
</style><main><header>HEADS-UP HOLD’EM &nbsp; / &nbsp; MODEL REVIEW</header>"""
(root/'report.html').write_text(page+body+'</main></html>',encoding='utf-8')
