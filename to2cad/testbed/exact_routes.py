"""Route of each to2cad out/real-cad/<name>/<name>_cadquery.py: revolve, 2.5D (extrude when every operation spans the full
height, else stepped; revolved or off-axis material marked "+ bosses"), a surface arrangement, or a special builder.
Usage: python -m to2cad.testbed.exact_routes out/real-cad > routes.json   (every out/real-cad/<name>/<name>_cadquery.py;
       JSON {name: [route, detail]})"""
import ast, glob, json, os, re, sys
out = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], '**', '*_cadquery.py'), recursive=True)):
    n = os.path.basename(f)[:-9]
    s = open(f).read()
    d = ' '.join((ast.get_docstring(ast.parse(s)) or '').split())
    if 'exact mode, revolve' in d:
        out[n] = ['revolve', 'one profile revolved']
    elif 'exact mode, 2.5D' in d:
        lv = {k: float(v) for k, v in re.findall(r'^([a-z]\d+) = ([-\d.e]+)\s+# level', s, re.M)}
        ops = [(k, float(a), float(b)) for k, a, b in
               re.findall(r'# ---- \d+\. (extrusion|cut): \w ([-\d.e]+) to ([-\d.e]+)', s)]
        for p in re.findall(r'\(([-\d.]+), ([-\d.]+), (\w+), ([a-z]\d+), ([a-z]\d+)\),', s):
            ops.append(('hole', lv[p[3]], lv[p[4]]))
        first = re.search(r'part = prism\(outline_1, (\w+), (\w+)\)', s)
        if first and not any(o[0] == 'extrusion' and o is ops[0] for o in ops[:1]):
            ops.insert(0, ('extrusion', lv[first.group(1)], lv[first.group(2)]))
        lo, hi = min(lv.values()), max(lv.values())
        full = all(abs(a - lo) < 1e-6 and abs(b - hi) < 1e-6 for _, a, b in ops)
        ne, nc = map(int, re.search(r'from (\d+) extrusion\(s\) and (\d+) cut', d).groups())
        ax = re.search(r'built along \+(\w)', d).group(1)
        rvb = sum(len(re.findall(r'\(-?[\d.]+, -?[\d.]+\)', l)) for l in
                  re.findall(r'# revolved boss.*\nfor a, b in \[(.*?)\]:', s))
        rvc = sum(len(re.findall(r'\(-?[\d.]+, -?[\d.]+\)', l)) for l in
                  re.findall(r'# revolved cut.*\nfor a, b in \[(.*?)\]:', s))
        m = re.search(r'off-axis bosses and holes.*?\n(?:for .*?\[)(.*?)\]:', s, re.S)
        oac = len(re.findall(r'"cut"', m.group(1))) if m else 0
        oaa = len(re.findall(r'"add"', m.group(1))) if m else 0
        extra = ''.join(', %d %s' % (k, w) for k, w in ((rvb, 'revolved boss(es)'), (rvc, 'revolved cut(s)'),
                        (oaa, 'off-axis boss(es)'), (oac, 'off-axis hole(s)')) if k)
        main = 'extrude' if full else 'stepped'
        out[n] = [main + (' + bosses' if rvb or oaa else ''),
                  '2.5D along %s: %d extrusion(s), %d cut(s)%s, %d levels' % (ax, ne, nc, ' all full height' if full else '', len(lv)) + extra]
    elif 'rebuilt from the surfaces' in d:
        out[n] = ['surfaces', 'surface arrangement (no feature route)']
    else:
        out[n] = ['special', d[:90]]
json.dump(out, sys.stdout, indent=0)
