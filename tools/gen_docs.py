#!/usr/bin/env python3
"""Generate docs/documents.html — the complete reference for landlord.

Everything in the API section is parsed straight from the .mt sources, so the
page cannot drift from the code: every public function, class, method and
constant is listed with its real signature and docstring.

    python tools/gen_docs.py
"""
import html
import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
DOCS = os.path.join(ROOT, "docs")

MODULES = [
    ("core", "NDArray, constructors, shape, indexing, rendering"),
    ("ops", "broadcasting elementwise arithmetic (ufuncs)"),
    ("manip", "reshaping, joining, selection, ordering, padding"),
    ("indexing", "slicing, fancy indexing, boolean masks"),
    ("reduce", "N-D axis reduction engine"),
    ("linalg", "matrix algebra, decompositions, contractions"),
    ("stats", "descriptives, moments, correlation, NaN-aware, inference"),
    ("distributions", "15 families: pdf / pmf / cdf / quantile, special functions"),
    ("tests", "hypothesis tests, effect sizes, multiplicity, resampling"),
    ("timeseries", "autocorrelation, portmanteau tests, seasonality"),
    ("signal", "convolution, windows, moving median, peaks, detrend"),
    ("numerics", "FFT (any length), integration, roots, ODE, polynomials"),
    ("optimize", "minimisers and line searches"),
    ("ml", "split, scale, OLS / WLS / logistic, PCA, k-means, metrics, diagnostics"),
    ("nn", "initialisers, layers, losses, optimisers, data loading, metrics, model I/O"),
    ("rand", "xorshift128 PRNG and distributions"),
    ("format", "float formatting and aligned tables"),
    ("dataframe", "Series and DataFrame: reshape, join, group, roll, CSV / JSON"),
    ("mathf", "internal scalar-math wrappers (shadowing-free)"),
    ("creation", "diagflat, tri, triangle indices, coordinate grids, buffers, geomspace"),
    ("advanced", "along-axis gather / scatter, index meshes, mask writes, block assembly"),
    ("ufunc", "frexp, ldexp, modf, divmod, fmax / fmin, reduce / accumulate / outer / at"),
    ("aggx", "NaN-aware quantiles, running totals, weighted mean, histograms, search"),
    ("random", "SeedSequence, PCG32, MT19937, Generator, default_rng"),
    ("linalgx", "inner, vdot, matrix chains, general einsum"),
    ("fftx", "N-dimensional FFT, real transforms, Hermitian pair, frequency grids"),
    ("poly", "polynomial arithmetic, companion matrix, roots"),
    ("npyio", ".npy / .npz containers and text tables"),
]
INTERNAL = {"mathf"}


def read(path):
    with io.open(path, encoding="utf-8") as f:
        return f.read()


# --------------------------------------------------------------------------- parsing

def find_close(s, start):
    """Index of the ')' matching the '(' at s[start]; string-aware."""
    depth = 0
    in_str = False
    esc = False
    i = start
    while i < len(s):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return i
        i += 1
    return -1


def split_top(raw):
    parts, cur, depth, in_str, esc = [], "", 0, False, False
    for ch in raw:
        if in_str:
            cur += ch
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            cur += ch
            continue
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


DECL = re.compile(r"^(\s*)(public fn|fn new|public class|public const)\s+(\w+)")


def parse_module(name):
    lines = read(os.path.join(SRC, name + ".mt")).split("\n")
    header, doc = [], []
    items = []  # dicts: kind fn|cls|const
    cur_cls = None
    i = 0
    in_header = True
    while i < len(lines):
        line = lines[i]
        st = line.strip()
        if in_header:
            if st.startswith("//") and not st.startswith("///"):
                if not re.match(r"^//\s*-{5,}", st):
                    header.append(st[2:].strip())
                i += 1
                continue
            in_header = False
        if st.startswith("///"):
            doc.append(st[3:].strip())
            i += 1
            continue
        m = DECL.match(line)
        if not m:
            if st and not st.startswith("//"):
                doc = []
            i += 1
            continue
        indent, kind, ident = m.group(1), m.group(2), m.group(3)
        # gather a multi-line signature
        sig_line = line
        while "{" not in sig_line and kind != "public const" and i + 1 < len(lines):
            i += 1
            sig_line += " " + lines[i].strip()
        entry = {"kind": "const" if kind == "public const" else ("cls" if kind == "public class" else "fn"),
                 "name": ident, "doc": doc, "indent": len(indent)}
        if entry["kind"] == "const":
            cm = re.search(r"=\s*(.+?);\s*$", sig_line)
            tm = re.search(r"const\s+\w+\s*:\s*([\w\[\] ]+?)\s*=", sig_line)
            entry["value"] = cm.group(1).strip() if cm else ""
            entry["type"] = tm.group(1).strip() if tm else ""
        elif entry["kind"] == "fn":
            p0 = sig_line.index("(")
            p1 = find_close(sig_line, p0)
            entry["params"] = split_top(sig_line[p0 + 1:p1]) if p1 > p0 else []
            rest = sig_line[p1 + 1:]
            rm = re.search(r"->\s*([^{]+?)\s*\{", rest)
            entry["ret"] = rm.group(1).strip() if rm else ""
        if entry["kind"] == "cls":
            cur_cls = entry
            entry["methods"] = []
            items.append(entry)
        elif entry["kind"] == "fn" and entry["indent"] > 0 and cur_cls is not None:
            cur_cls["methods"].append(entry)
        else:
            items.append(entry)
        doc = []
        i += 1
    return header, items


# --------------------------------------------------------------------------- rendering

def md_inline(text):
    """Escape, then turn `code` spans into <code>."""
    out = html.escape(text, quote=False)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", out)


def render_doc(doc):
    if not doc:
        return ""
    paras, cur = [], []
    for ln in doc:
        if ln == "":
            if cur:
                paras.append(" ".join(cur))
                cur = []
        else:
            cur.append(ln)
    if cur:
        paras.append(" ".join(cur))
    return "".join("<p>%s</p>" % md_inline(p) for p in paras)


def render_fn(fn, in_class=False):
    ps = []
    for p in fn["params"]:
        m = re.match(r"(\w+)\s*:\s*([\w\[\] ]+?)\s*(=\s*(.+))?$", p)
        if m:
            name, typ, _, default = m.group(1), m.group(2), m.group(3), m.group(4)
            s = '<span class="pn">%s</span><span class="pt">: %s</span>' % (name, html.escape(typ))
            if default is not None:
                s += '<span class="pd"> = %s</span>' % html.escape(default)
        else:
            s = '<span class="pn">%s</span>' % html.escape(p)
        ps.append(s)
    ret = ""
    if fn.get("ret"):
        ret = ' <span class="ret">-&gt; %s</span>' % html.escape(fn["ret"])
    label = fn["name"] if fn["name"] != "new" else "new " + fn.get("cls", "")
    text = html.escape((fn["name"] + " " + " ".join(fn["doc"])).lower(), quote=True)
    return (
        '<div class="fn%s" data-t="%s" data-n="%s"><div class="sig"><span class="nm">%s</span>(%s)%s</div>%s</div>'
        % (" m" if in_class else "", text, fn["name"], html.escape(label), ", ".join(ps), ret, render_doc(fn["doc"]))
    )


def render_const(c):
    text = html.escape((c["name"] + " " + " ".join(c["doc"])).lower(), quote=True)
    return (
        '<div class="fn c" data-t="%s" data-n="%s"><div class="sig"><span class="kw">const</span> <span class="nm">%s</span>'
        '<span class="pt">: %s</span> <span class="pd">= %s</span></div>%s</div>'
        % (text, c["name"], c["name"], html.escape(c["type"]), html.escape(c["value"]), render_doc(c["doc"]))
    )


def render_module(name, blurb):
    header, items = parse_module(name)
    n_fn = sum(1 for it in items if it["kind"] == "fn")
    n_cls = sum(1 for it in items if it["kind"] == "cls")
    n_m = sum(len(it["methods"]) for it in items if it["kind"] == "cls")
    body = []
    for it in items:
        if it["kind"] == "fn":
            body.append(render_fn(it))
        elif it["kind"] == "const":
            body.append(render_const(it))
        else:
            for m in it["methods"]:
                m["cls"] = it["name"]
            body.append(
                '<div class="cls" data-n="%s"><div class="clsh"><span class="kw">class</span> <span class="nm">%s</span>'
                '<span class="cnt">%d methods</span></div>%s%s</div>'
                % (it["name"], it["name"], len(it["methods"]), render_doc(it["doc"]),
                   "".join(render_fn(m, True) for m in it["methods"]))
            )
    counts = []
    if n_fn:
        counts.append("%d functions" % n_fn)
    if n_cls:
        counts.append("%d classes" % n_cls)
    if n_m:
        counts.append("%d methods" % n_m)
    intro = md_inline(" ".join(h for h in header if h and not h.lower().startswith(name + ".mt")))
    return (n_fn + n_m + sum(1 for it in items if it["kind"] == "const"), n_cls,
            '<section class="mod%s" id="m-%s" data-mod="%s"><div class="mh"><span class="file">src/%s.mt</span>'
            '<h3>%s</h3><span class="mc">%s</span></div><p class="mdesc">%s</p>%s</section>'
            % (" internal" if name in INTERNAL else "", name, name, name, name, " · ".join(counts) or "—",
               md_inline(blurb) + (" " + intro if intro and name not in INTERNAL else ""), "".join(body)))


def count_all():
    fn = cls = meth = const = 0
    for name, _ in MODULES:
        _, items = parse_module(name)
        for it in items:
            if it["kind"] == "fn":
                fn += 1
            elif it["kind"] == "const":
                const += 1
            else:
                cls += 1
                meth += len(it["methods"])
    return fn, cls, meth, const


def example_list():
    out = []
    d = os.path.join(ROOT, "examples")
    for f in sorted(os.listdir(d)):
        if not f.endswith(".mt"):
            continue
        head = read(os.path.join(d, f)).split("\n")[:4]
        desc = " ".join(l.strip()[2:].strip() for l in head if l.strip().startswith("//") and not l.strip().startswith("// Run"))
        out.append('<li><a href="../examples/%s"><code>%s</code></a><span>%s</span></li>' % (f, f, html.escape(desc)))
    return "".join(out)


def numbers():
    v = re.search(r'version\s*=\s*"([^"]+)"', read(os.path.join(ROOT, "spider.toml"))).group(1)
    exports = len(re.findall(r"^public fn", read(os.path.join(SRC, "lib.mt")), re.M))
    readme = read(os.path.join(ROOT, "README.md"))
    m = re.search(r"\*\*(\d+) self-test checks \+ (\d+) differential checks", readme)
    total = 0
    for f in os.listdir(SRC):
        if f.endswith(".mt"):
            total += read(os.path.join(SRC, f)).count("\n")
    return {"version": v, "exports": exports, "selftest": m.group(1), "differential": m.group(2), "lines": total}


CSS = """
  :root{
    color-scheme: light;
    --paper:#f4f1e9; --card:#fbf9f4; --ink:#1a1713; --ink-2:#4b443a; --ink-3:#857c6d;
    --rule:#ddd5c5; --rule-2:#e9e3d6; --accent:#a83a1e; --accent-2:#7c2810; --tint:#f8ece7;
    --mono:"Cascadia Mono","Consolas","SF Mono",ui-monospace,monospace;
    --serif:"Iowan Old Style","Palatino Linotype","Book Antiqua",Georgia,serif;
    --sans:"Segoe UI",system-ui,-apple-system,"Helvetica Neue",sans-serif;
    --ease:cubic-bezier(.22,1,.36,1);
  }
  *{box-sizing:border-box}
  html{scroll-behavior:smooth; scroll-padding-top:74px}
  body{margin:0;background:var(--paper);color:var(--ink);font:400 15px/1.55 var(--sans)}
  a{color:var(--accent);text-decoration:none}
  a:hover{text-decoration:underline}
  code{font:500 12.5px/1.3 var(--mono);background:var(--rule-2);padding:1px 4px;border-radius:2px;color:var(--ink)}
  pre{background:#211d18;color:#ece6d8;padding:14px 16px;border-radius:3px;overflow:auto;font:400 12.5px/1.55 var(--mono)}
  pre code{background:none;color:inherit;padding:0}

  .bar{position:sticky;top:0;z-index:20;background:var(--paper);border-bottom:1px solid var(--rule)}
  .bar-in{max-width:1320px;margin:0 auto;padding:12px 24px;display:flex;align-items:center;gap:16px}
  .brand{font:400 18px/1 var(--serif);letter-spacing:-.01em;white-space:nowrap}
  .brand b{color:var(--accent);font-weight:400}
  .ver{font:600 10px/1 var(--mono);letter-spacing:.12em;color:var(--ink-3);text-transform:uppercase;border:1px solid var(--rule);padding:4px 6px;border-radius:2px}
  .search{margin-left:auto;position:relative}
  .search input{font:400 13px/1 var(--sans);color:var(--ink);background:var(--card);border:1px solid var(--rule);border-radius:2px;padding:9px 10px 9px 30px;width:min(340px,42vw);outline:none;transition:border-color .18s var(--ease)}
  .search input:focus{border-color:var(--accent)}
  .search::before{content:"/";position:absolute;left:10px;top:8px;font:600 13px/1 var(--mono);color:var(--ink-3);border:1px solid var(--rule);border-radius:2px;padding:1px 5px}
  .hits{font:500 11px/1 var(--mono);color:var(--ink-3);white-space:nowrap;font-variant-numeric:tabular-nums}

  .shell{max-width:1320px;margin:0 auto;padding:0 24px 90px;display:grid;grid-template-columns:214px minmax(0,1fr);gap:40px}
  nav{position:sticky;top:74px;align-self:start;max-height:calc(100vh - 90px);overflow:auto;padding:18px 0 30px;font-size:12.5px}
  nav h5{margin:16px 0 6px;font:600 9.5px/1 var(--mono);letter-spacing:.16em;text-transform:uppercase;color:var(--ink-3)}
  nav a{display:flex;justify-content:space-between;gap:8px;color:var(--ink-2);padding:4px 8px;border-left:2px solid transparent;margin-left:-9px}
  nav a:hover{color:var(--ink);text-decoration:none}
  nav a.on{border-left-color:var(--accent);color:var(--accent);background:var(--card)}
  nav a i{font:500 10.5px/1.4 var(--mono);color:var(--ink-3);font-style:normal}
  nav a.hide{display:none}
  main{min-width:0;padding-top:34px}

  .eyebrow{margin:0 0 10px;font:600 10.5px/1 var(--mono);letter-spacing:.16em;text-transform:uppercase;color:var(--accent)}
  h1{margin:0;font:400 clamp(2rem,4.6vw,3.6rem)/1 var(--serif);letter-spacing:-.025em}
  h1 em{font-style:italic;color:var(--accent)}
  .lede{margin:16px 0 0;max-width:62ch;font-size:16.5px;color:var(--ink-2)}
  .stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:10px;margin:28px 0 8px}
  .stat{background:var(--card);border:1px solid var(--rule);border-radius:2px;padding:12px 14px}
  .stat b{display:block;font:400 26px/1 var(--serif);font-variant-numeric:tabular-nums}
  .stat span{font:600 9.5px/1.3 var(--mono);letter-spacing:.12em;text-transform:uppercase;color:var(--ink-3)}

  h2{margin:64px 0 6px;padding-bottom:8px;border-bottom:1px solid var(--ink);font:400 clamp(1.3rem,2.4vw,1.7rem)/1.1 var(--serif);letter-spacing:-.012em;display:flex;align-items:baseline;gap:12px}
  h2 small{margin-left:auto;font:400 11px/1 var(--mono);color:var(--ink-3);letter-spacing:.04em}
  h3{margin:0;font:400 21px/1.1 var(--serif)}
  p{max-width:74ch}
  table{border-collapse:collapse;width:100%;font-size:13.5px;background:var(--card);border:1px solid var(--rule)}
  th,td{text-align:left;padding:8px 12px;border-bottom:1px solid var(--rule-2);vertical-align:top}
  th{font:600 10px/1.3 var(--mono);letter-spacing:.12em;text-transform:uppercase;color:var(--ink-3)}
  td code{white-space:nowrap}
  ul.plain{padding-left:18px;max-width:74ch}
  ul.plain li{margin:5px 0}
  .twocol{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px}
  .card{background:var(--card);border:1px solid var(--rule);border-radius:2px;padding:14px 16px}
  .card h4{margin:0 0 8px;font:600 10.5px/1 var(--mono);letter-spacing:.14em;text-transform:uppercase;color:var(--accent)}

  section.mod{margin-top:44px;scroll-margin-top:74px}
  .mh{display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;padding-bottom:8px;border-bottom:1px solid var(--rule)}
  .mh .file{font:500 11px/1 var(--mono);color:var(--ink-3)}
  .mh .mc{margin-left:auto;font:400 11px/1 var(--mono);color:var(--ink-3)}
  .mdesc{margin:10px 0 14px;font-size:13.5px;color:var(--ink-2);max-width:80ch}
  section.internal{opacity:.82}
  section.hide{display:none}

  .fn{background:var(--card);border:1px solid var(--rule);border-left:3px solid var(--rule);border-radius:2px;padding:10px 14px;margin-top:8px;transition:border-color .15s var(--ease)}
  .fn:hover{border-left-color:var(--ink-3)}
  .fn.hide{display:none}
  .sig{font:500 13px/1.45 var(--mono);color:var(--ink);word-break:break-word}
  .sig .nm{color:var(--accent-2);font-weight:700}
  .sig .kw{color:var(--ink-3)}
  .sig .pt{color:var(--ink-3)}
  .sig .pd{color:#6b6357}
  .sig .ret{color:#3f6b4f}
  .fn p{margin:6px 0 0;font-size:13.2px;color:var(--ink-2);max-width:80ch}
  .fn p code{font-size:11.8px}

  .cls{margin-top:14px;border:1px solid var(--ink);border-radius:2px;padding:2px 12px 12px;background:var(--paper)}
  .clsh{display:flex;align-items:baseline;gap:8px;padding:10px 2px 2px;font:500 15px/1 var(--mono)}
  .clsh .kw{color:var(--ink-3)}
  .clsh .nm{font:700 15px/1 var(--mono);color:var(--ink)}
  .clsh .cnt{margin-left:auto;font:400 11px/1 var(--mono);color:var(--ink-3)}
  .cls>p{margin:6px 2px 4px;font-size:13.2px;color:var(--ink-2);max-width:80ch}
  .fn.m{margin-left:14px;background:var(--card)}
  .cls.hide{display:none}

  footer{max-width:1320px;margin:0 auto;padding:22px 24px 60px;border-top:1px solid var(--rule);font-size:12.5px;color:var(--ink-3)}
  @media (max-width:900px){
    .shell{grid-template-columns:1fr;gap:0}
    nav{position:static;max-height:none;display:flex;flex-wrap:wrap;gap:4px;padding:14px 0 0}
    nav h5{width:100%;margin:10px 0 2px}
    nav a{border:1px solid var(--rule);border-radius:2px;padding:5px 8px;margin:0}
    .bar-in{flex-wrap:wrap}
    .hits{display:none}
  }
  @media (prefers-reduced-motion:reduce){*{transition:none !important}html{scroll-behavior:auto}}
"""

JS = """
(function(){
  var input=document.getElementById('q'), hits=document.getElementById('hits');
  var fns=[].slice.call(document.querySelectorAll('.fn'));
  var mods=[].slice.call(document.querySelectorAll('section.mod'));
  var navs=[].slice.call(document.querySelectorAll('nav a[data-mod]'));
  function filter(){
    var t=input.value.trim().toLowerCase(), n=0;
    fns.forEach(function(el){var ok=!t||el.getAttribute('data-t').indexOf(t)>=0;el.classList.toggle('hide',!ok);if(ok)n++;});
    mods.forEach(function(m){
      var vis=m.querySelectorAll('.fn:not(.hide)').length;
      m.classList.toggle('hide',vis===0);
      m.querySelectorAll('.cls').forEach(function(c){c.classList.toggle('hide',!c.querySelectorAll('.fn:not(.hide)').length);});
    });
    navs.forEach(function(a){var m=document.getElementById('m-'+a.getAttribute('data-mod'));a.classList.toggle('hide',!(!t||(m&&!m.classList.contains('hide'))));});
    hits.textContent=t?(n+' match'+(n===1?'':'es')):(fns.length+' entries');
  }
  input.addEventListener('input',filter); filter();
  document.addEventListener('keydown',function(e){
    if(e.key==='/'&&document.activeElement!==input){e.preventDefault();input.focus();input.select();}
    if(e.key==='Escape'&&document.activeElement===input){input.value='';filter();input.blur();}
  });
  if('IntersectionObserver' in window){
    var links={};navs.forEach(function(a){links['m-'+a.getAttribute('data-mod')]=a;});
    var io=new IntersectionObserver(function(es){
      es.forEach(function(en){if(en.isIntersecting){navs.forEach(function(a){a.classList.remove('on');});var a=links[en.target.id];if(a)a.classList.add('on');}});
    },{rootMargin:'-15% 0px -75% 0px'});
    mods.forEach(function(m){io.observe(m);});
  }
})();
"""


def build():
    fn, cls, meth, const = count_all()
    n = numbers()
    mods = [(name, blurb, render_module(name, blurb)) for name, blurb in MODULES]
    total_entries = sum(m[2][0] for m in mods)
    nav = "".join(
        '<a href="#m-%s" data-mod="%s"><span>%s</span><i>%d</i></a>' % (name, name, name, r[0])
        for name, blurb, r in mods)
    body = "".join(r[2] for name, blurb, r in mods)
    ex = example_list()
    n_ex = ex.count("<li>")

    doc = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>landlord %(version)s — complete reference</title>
<meta name="description" content="Every module, function, class and method in the landlord package for Spid3r, with signatures and docstrings generated from the source.">
<style>%(css)s</style>
</head>
<body>
<header class="bar"><div class="bar-in">
  <span class="brand">landlord<b>.</b></span><span class="ver">%(version)s</span>
  <div class="search"><input id="q" type="search" placeholder="Search %(entries)s functions, methods, docs…" autocomplete="off" aria-label="Search the API"></div>
  <span class="hits" id="hits"></span>
</div></header>

<div class="shell">
<nav aria-label="Sections">
  <h5>Guide</h5>
  <a href="#start"><span>Quick start</span></a>
  <a href="#modules"><span>Modules</span></a>
  <a href="#api"><span>API reference</span></a>
  <a href="#cli"><span>The binary</span></a>
  <a href="#examples"><span>Examples</span><i>%(n_ex)d</i></a>
  <a href="#testing"><span>Testing</span></a>
  <a href="#perf"><span>Performance</span></a>
  <a href="#scope"><span>Scope</span></a>
  <h5>Modules</h5>
  %(nav)s
</nav>
<main>

<p class="eyebrow">Spid3r · data manipulation &amp; scientific computing</p>
<h1>landlord <em>%(version)s</em></h1>
<p class="lede">A numerical core for Spid3r in pure Spid3r: N-dimensional arrays, linear algebra, a full
statistical test catalogue, data frames, optimisation and signal processing — with no dependencies, identical
output on the tree, VM and native backends. This page is generated from the sources, so every signature below
is the real one.</p>

<div class="stats">
  <div class="stat"><b>%(mods)d</b><span>modules</span></div>
  <div class="stat"><b>%(exports)d</b><span>facade exports</span></div>
  <div class="stat"><b>%(fn)d</b><span>functions</span></div>
  <div class="stat"><b>%(meth)d</b><span>class methods</span></div>
  <div class="stat"><b>%(cls)d</b><span>classes</span></div>
  <div class="stat"><b>%(const)d</b><span>constants</span></div>
  <div class="stat"><b>%(lines)s</b><span>lines of Spid3r</span></div>
  <div class="stat"><b>%(selftest)s</b><span>self-test checks</span></div>
</div>

<h2 id="start">Quick start <small>install &amp; first call</small></h2>
<div class="twocol">
<div class="card"><h4>Install</h4>
<pre><code>spkg install landlord</code></pre>
<p>Inside a project, one import re-exports all %(exports)d functions:</p>
<pre><code>import "landlord/lib" as ll;

fn main() {
    let a = ll.array(list(list(1, 2), list(3, 4)), null);
    println(a.str());                 // [[1, 2]
                                      //  [3, 4]]
    println(ll.mean(a, null));        // 2.5
}</code></pre></div>
<div class="card"><h4>Statistics in eight lines</h4>
<pre><code>let a = ll.array(list(72.0, 68.0, 75.0, 70.0, 74.0, 71.0), null);
let b = ll.array(list(85.0, 88.0, 84.0, 90.0, 87.0, 86.0), null);

let t = ll.t_test_ind(a, b).unwrap();          // Welch
println(t["t"]);                               // -10.91
println(ll.cohens_d(a, b));                    // -6.30
println(ll.mean_ci(a, 0.95).unwrap()["lo"]);   // 68.96</code></pre>
<p>Classes are imported directly for method-style code:</p>
<pre><code>import {{ NDArray }} from "landlord/core";
import {{ DataFrame }} from "landlord/dataframe";</code></pre></div>
</div>
<p>Two calling conventions run through the whole library. Reductions and most
functions take <code>axis</code> second (<code>sum(a, axis, keepdims)</code>); the historical pair keeps
<code>ddof</code> second (<code>var(a, ddof, axis, keepdims)</code>, <code>std</code> likewise). Anything that can
fail returns <code>ok(map(...))</code> / <code>err(string)</code> instead of throwing, and anything that uses
randomness takes a seed and restores the caller's RNG state.</p>

<h2 id="modules">Modules <small>what lives where</small></h2>
<table><tr><th>module</th><th>role</th><th>entries</th></tr>
%(table)s
</table>

<h2 id="api">API reference <small>%(entries)s entries · press / to search</small></h2>
<p>Signatures are shown with their defaults. Names in <span style="font:600 13px var(--mono);color:#7c2810">dark red</span>
are functions or methods; green is a declared return type. Most functions return an <code>NDArray</code> or a
<code>Result</code> without a declared type.</p>
%(body)s

<h2 id="cli">The binary <small>declared in spider.toml</small></h2>
<table><tr><th>command</th><th>what it does</th></tr>
<tr><td><code>landlord demo</code></td><td>Guided tour of every module — arrays, decompositions, statistics, modelling, data frames.</td></tr>
<tr><td><code>landlord selftest</code></td><td>%(selftest)s assertions; exits non-zero on any failure.</td></tr>
<tr><td><code>landlord bench</code></td><td>Micro-benchmarks of the hot paths plus a size sweep for the envelope.</td></tr>
<tr><td><code>landlord version</code></td><td>Version and module list.</td></tr>
<tr><td><code>landlord help</code></td><td>Usage.</td></tr></table>
<p>In the development tree the same commands run as <code>spid3r run src/cli.mt &lt;command&gt;</code>.</p>

<h2 id="examples">Examples <small>runnable, tested on all three backends</small></h2>
<p>Each file is executed by <code>spid3r test</code> on the tree, VM and native engines and must produce identical
output on all three. Run any of them with <code>spid3r run examples/&lt;name&gt;.mt</code>.</p>
<ul class="plain">%(ex)s</ul>

<h2 id="testing">Testing <small>three independent gates</small></h2>
<div class="twocal"><div class="card"><h4>Self-test</h4><p><code>spid3r run src/cli.mt selftest</code> —
%(selftest)s assertions covering every module, with distribution values pinned against published tables.</p></div>
<div class="card"><h4>Differential</h4><p><code>spid3r run tests/test_landlord.mt</code> —
%(differential)s checks, run on both the tree and the VM; both engines must agree exactly.</p></div></div>
<p><code>spid3r test</code> additionally runs the %(n_ex)d examples on tree, VM and native and requires byte-identical
output. The random stream is a fixed xorshift128 so seeded tests are reproducible across backends.</p>

<h2 id="perf">Performance <small>the envelope, measured</small></h2>
<p>Cost is linear at roughly <b>0.7&nbsp;µs per element</b>, because every kernel is a Spid3r loop. Plan around it:</p>
<table><tr><th>elements</th><th>add / mean</th><th>use it for</th></tr>
<tr><td>1e3</td><td>~1 ms</td><td>anything</td></tr>
<tr><td>1e4</td><td>~7 ms</td><td>interactive work</td></tr>
<tr><td>1e5</td><td>~70 ms</td><td>batch jobs</td></tr>
<tr><td>1e6</td><td>~0.7 s</td><td>one-off passes; prefer <code>chunked_apply</code> / <code>chunked_fold</code></td></tr>
<tr><td>1e7</td><td>~7 s</td><td>streaming only — never materialise a second copy</td></tr></table>
<p>Other measured points (tree interpreter): matmul 100×10·10×100 ≈ 90 ms · FFT 64K ≈ 1.1 s · sort 100K ≈ 3.2 s ·
SVD 40×40 ≈ 0.6 s · OLS 4000×4 ≈ 0.3 s · groupby 10K rows ≈ 40–100 ms. Run <code>landlord bench</code> for this machine.</p>

<h2 id="scope">Scope <small>what is deliberately not here</small></h2>
<table><tr><th>not implemented</th><th>why</th><th>use instead</th></tr>
<tr><td>Tukey HSD</td><td>needs the studentized range distribution</td><td><code>pairwise_t_test(groups, "holm")</code> controls the family-wise error rate</td></tr>
<tr><td>Shapiro-Wilk</td><td>the Royston algorithm is long and the alternatives agree</td><td><code>jarque_bera</code>, <code>anderson_darling</code>, <code>ks_test_1samp</code></td></tr>
<tr><td>Lilliefors correction</td><td>needs its own null tables</td><td><code>ks_test_1samp</code> gives an asymptotic p when the CDF is fitted</td></tr>
<tr><td>Array views, complex and string dtypes, operator overloading, binary formats</td><td>need Spid3r runtime primitives that do not exist yet</td><td>filed as LB-32 … LB-37 in <code>../../language_bugs.html</code>; workarounds are documented on each card</td></tr>
<tr><td>survival, mixed models, GAMs, MCMC</td><td>separate modelling libraries</td><td>—</td></tr></table>
<p>Exact p-values for rank tests are computed only for small untied samples (N ≤ 20 for Wilcoxon / Mann-Whitney,
n ≤ 12 for Kendall); the result's <code>method</code> field always says <code>"exact"</code> or <code>"normal"</code>.
Work in progress and what remains is tracked in <code>plan.html</code>.</p>

</main>
</div>
<footer>Generated by <code>tools/gen_docs.py</code> from the sources — regenerate after changing a docstring.
landlord %(version)s · MIT licence · NumPy, pandas, SciPy and statsmodels are trademarks of their respective projects.</footer>
<script>%(js)s</script>
</body>
</html>
"""
    table = "".join(
        '<tr><td><a href="#m-%s"><code>%s</code></a>%s</td><td>%s</td><td>%d</td></tr>'
        % (name, name, " · internal" if name in INTERNAL else "", md_inline(blurb), r[0])
        for name, blurb, r in mods)
    out = doc % {"css": CSS, "js": JS, "version": n["version"], "exports": n["exports"], "selftest": n["selftest"],
                 "differential": n["differential"], "lines": "{:,}".format(n["lines"]), "mods": len(MODULES),
                 "fn": fn, "meth": meth, "cls": cls, "const": const, "entries": total_entries,
                 "nav": nav, "body": body, "table": table, "ex": ex, "n_ex": n_ex}
    if not os.path.isdir(DOCS):
        os.makedirs(DOCS)
    with io.open(os.path.join(DOCS, "documents.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(out)
    print("wrote docs/documents.html — %d modules, %d functions, %d methods, %d classes, %d consts, %d bytes"
          % (len(MODULES), fn, meth, cls, const, len(out)))


if __name__ == "__main__":
    build()
