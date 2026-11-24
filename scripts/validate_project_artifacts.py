"""Validate delivered chart values against the frozen numerical summaries."""
import hashlib
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile
import numpy as np


def validate():
    core=json.loads(Path('report/m3_summary.json').read_text());comp=json.loads(Path('report/project_completion_summary.json').read_text());threshold=json.loads(Path('analysis/m5_thresholds.json').read_text())['thresholds']
    sw,fw=core['width']['synthetic'],core['width']['fmnist'];learn=core['learning'];ext=core['fmnist_learning']['points'];mem=comp['memorization'];cells=list(comp['regularization'])
    get=lambda rho,split:[next(r for r in mem['synthetic'] if r['width']==w and r['rho']==rho)['metrics'][split]['mean'] for w in (1,4,16,64,256)]
    expected=[
      [[p['train']['mean'] for p in sw['network']],[p['test']['mean'] for p in sw['network']],[p['test']['mean'] for p in sw['linear']],[core['noise_variance']]*5],
      [[p[s]['mean'] for p in fw[m]] for m,s in [('network','train'),('network','test'),('random_features','test'),('linear','test')]],
      [[p[m]['mean'] for p in learn] for m in ('network','random_features','linear')]+[[core['noise_variance']]*3],
      [[p[m]['test']['accuracy']['mean'] for p in ext] for m in ('network','random_features','linear')],
      [get(0,'train'),get(0,'test'),get(1,'train'),get(1,'test')],
      [[r['metrics']['accuracy']['test']['mean'] for r in mem['fashion']]],
      [[next(r for r in mem['regularized_random_targets'] if r['cell']==cell and r['arm']==arm)['fit']['fit_count']/6 for cell in cells] for arm in ('A','B')],
      [[sum(r['threshold_bracket'])/2 for r in threshold],[r['n']/22 for r in threshold]],
      [[r[key]['mean'] for r in core['m2_budget_context']['rows']] for key in ('M2_sgd_low','M2_sgd_high','M2_gd_convergence')]
    ]
    ns={'c':'http://schemas.openxmlformats.org/drawingml/2006/chart','a':'http://schemas.openxmlformats.org/drawingml/2006/main'};points=0
    deck=Path('report/slides/project9_final.pptx')
    with ZipFile(deck) as z:
        for i,groups in enumerate(expected,1):
            root=ET.fromstring(z.read(f'ppt/slides/charts/chart{i}.xml'));series=root.findall('.//c:ser',ns)
            assert len(series)==len(groups),f'Chart {i} series count'
            for j,(s,values) in enumerate(zip(series,groups)):
                actual=[float(v.text) for v in s.findall('c:val/c:numRef/c:numCache/c:pt/c:v',ns)]
                assert len(actual)==len(values) and np.allclose(actual,values,rtol=1e-9,atol=1e-10),f'Chart {i}, series {j}'
                points+=len(actual)
        assert sum(n.startswith('ppt/slides/slide') and n.endswith('.xml') for n in z.namelist())==22
    from pypdf import PdfReader
    pdf=Path('report/project9_final_report.pdf');reader=PdfReader(pdf);text='\n'.join(p.extract_text() for p in reader.pages)
    assert 'unregularized models reach fit' in text and 'Full hyperparameters' in text
    assert all(word not in text for word in ('TODO','NotImplementedError','Report source goes here'))
    import csv
    with Path('report/project_run_index.csv').open(encoding='utf-8') as f:rows=list(csv.DictReader(f))
    assert len(rows)==816 and len({r['path'] for r in rows})==816
    return dict(charts_checked=9,native_chart_points_checked=points,slides=22,pdf_pages=len(reader.pages),indexed_final_runs=len(rows),
                pptx_sha256=hashlib.sha256(deck.read_bytes()).hexdigest(),pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest())

if __name__=='__main__':print(json.dumps(validate(),indent=2))
