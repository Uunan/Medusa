"""Record category-level accuracy and latency without pooling different systems."""
import json
import csv
import sys
from statistics import mean
with open('reports/categories.csv','w',newline='') as out:
    w=csv.writer(out)
    w.writerow(['system','category','count','accuracy','mean_ttft_s','decode_steps_per_s','mean_elapsed_s','process_high_water_mib','error_rate','truncation_rate'])
    for n in sys.argv[1:]:
        rows=list(map(json.loads,open(f'reports/{n}.jsonl')))
        assert [r['id'] for r in rows]==list(range(60))
        for c in dict.fromkeys(r['category'] for r in rows):
            rs=[r for r in rows if r['category']==c]
            assert len(rs)==6
            rate=sum(r['tokens']-r['truncated'] for r in rs)/sum(r['seconds']-r['ttft'] for r in rs)
            w.writerow([n,c,len(rs),mean(r['correct'] for r in rs),mean(r['ttft'] for r in rs),rate,mean(r['seconds'] for r in rs),max(r['peak_rss'] for r in rs)/2**20,mean(r['error'] for r in rs),mean(r['truncated'] for r in rs)])
