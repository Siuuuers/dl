#!/usr/bin/env python3
"""Check exact HTML payload and prepare its parsed DOM for executed-JS checks."""
import argparse
import base64
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path


class Parser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root={'tag':'document','attrs':{},'children':[],'text':''}
        self.stack=[self.root]
    def handle_starttag(self,tag,attrs):
        node={'tag':tag,'attrs':dict(attrs),'children':[],'text':''}
        self.stack[-1]['children'].append(node)
        if tag not in {'meta','link','br','img','input','hr','source','wbr'}:
            self.stack.append(node)
    def handle_endtag(self,tag):
        for i in range(len(self.stack)-1,0,-1):
            if self.stack[i]['tag']==tag:
                self.stack=self.stack[:i]
                break
    def handle_data(self,data):
        self.stack[-1]['text']+=data


def walk(n):
    yield n
    for child in n['children']:
        yield from walk(child)


def main():
    p=argparse.ArgumentParser();p.add_argument('html',type=Path);p.add_argument('--images',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    raw=a.html.read_bytes();s=raw.decode();parser=Parser();parser.feed(s);nodes=list(walk(parser.root));ids={n['attrs']['id']:n for n in nodes if 'id' in n['attrs']}
    assert len(ids)==sum('id' in n['attrs'] for n in nodes)
    d=json.loads(ids['report-data']['text']);scripts=[n['text'] for n in nodes if n['tag']=='script' and n['attrs'].get('id')!='report-data'];assert len(scripts)==1
    assert len(d['cases'])==47 and len(d['per_image'])==20
    assert {k:sum(k in c['categories'] for c in d['cases']) for k in ['changed','candidate-misses','candidate-extras','reference-extras']}=={'changed':6,'candidate-misses':12,'candidate-extras':14,'reference-extras':19}
    assert len(ids['image-counts']['children'])==20
    checked=[]
    for image,v in d['images'].items():
        data=base64.b64decode(v['data'].split(',',1)[1],validate=True)
        assert data==(a.images/(image+'.png')).read_bytes()
        assert hashlib.sha256(data).hexdigest()==v['sha256']
        assert len(data)==v['bytes']
        checked.append(image)
    assert len(checked)==13
    assert '/workspace/' not in s and 'drive.google' not in s and 'libfile_' not in s
    for row,node in zip(d['per_image'],ids['image-counts']['children']):
        cells=node['children'];assert len(cells)==6
        def content(n):return n['text']+''.join(content(c) for c in n['children'])
        expected=[row['image'],str(row['fronts'])]+[str(row['reference'][k])+' → '+str(row['candidate'][k]) for k in ['fn','fp','duplicate_fp','within5']]
        assert [content(c) for c in cells]==expected
    assert sum(r['reference']['fn'] for r in d['per_image'])==10
    assert sum(r['candidate']['fn'] for r in d['per_image'])==12
    assert sum(r['reference']['fp'] for r in d['per_image'])==19
    assert sum(r['candidate']['fp'] for r in d['per_image'])==14
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'parsed-dom.json').write_text(json.dumps(parser.root,separators=(',',':')))
    (a.out/'inline.js').write_text(scripts[0])
    receipt={'schema':'r141-report-source-audit-v1','html_sha256':hashlib.sha256(raw).hexdigest(),'html_bytes':len(raw),'byte_identical_pngs':checked,'all20table_rows_verified':True,'all47case_records_present':True,'case_categories':{'changed':6,'candidate_misses':12,'candidate_extras':14,'reference_extras':19},'no_private_locations':True,'source_hashes':d['source_hashes'],'native_browser_rendering_verified':False}
    (a.out/'source-audit.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['source_hashes','byte_identical_pngs']}))


if __name__=='__main__':main()
