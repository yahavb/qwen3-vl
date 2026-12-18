#!/usr/bin/env python3
"""mkjob.py TEMPLATE NAME HOST KEY=VAL ... -> the Job yaml on stdout, for this repo's job files (flow-style env).

Renames the Job and its app label, pins it to one node (kubernetes.io/hostname) and sets each KEY's env value in
place (`- {name: KEY, value: "..."}`), appending the ones the template does not have."""
import re
import sys

tpl, name, host, *kv = sys.argv[1:]
s = open(tpl).read()
s = re.sub(r"^(  name: )\S+", r"\g<1>" + name, s, count=1, flags=re.M)
s = re.sub(r"(app: )\S+", r"\g<1>" + name, s, count=1)
# a template made by this script already pins a node: replace that pin instead of adding a second key
s = re.sub(r"\n        kubernetes\.io/hostname: [^\n]*", "", s)
s = s.replace("      nodeSelector:\n", "      nodeSelector:\n        kubernetes.io/hostname: %s\n" % host, 1)
add = []
for item in kv:
    k, v = item.split("=", 1)
    v = v.replace("\\", "\\\\").replace('"', '\\"')
    pat = re.compile(r'(- \{name: %s, value: )"[^"\n]*"\}' % re.escape(k))
    if pat.search(s):
        s = pat.sub(lambda m: m.group(1) + '"%s"}' % v, s, count=1)
    else:
        add.append('            - {name: %s, value: "%s"}\n' % (k, v))
i = s.rindex("          env:\n") + len("          env:\n")
s = s[:i] + "".join(add) + s[i:]
sys.stdout.write(s)
