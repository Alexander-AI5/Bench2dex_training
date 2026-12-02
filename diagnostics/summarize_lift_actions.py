"""Summarize model, hold and paired image ablation at sustained lift onset."""
from pathlib import Path
import csv
import statistics

def main():
    root=Path(__file__).resolve().parent
    with (root/'heldout_lift_actions.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    summaries=[]
    for offset in (-8,0,6):
        for obj in ('any','chef','meat','milk','msg'):
            for part in ('arm','hand'):
                subset=[r for r in rows if int(r['offset'])==offset and r['part']==part and
                        (obj=='any' or r['object']==obj)]
                if not subset:
                    continue
                result={'offset':offset,'object':obj,'part':part,'n':len(subset),
                        'n_model_beats_hold':sum(float(r['model_mae_rad'])<float(r['hold_mae_rad']) for r in subset)}
                for key in ('model_mae_rad','hold_mae_rad','model_motion_rad','swapped_mae_rad','swap_change_rad'):
                    result[key]=statistics.mean(float(r[key]) for r in subset)
                if obj=='any':print(offset,obj,part,len(subset),*[round(float(v),4) for v in list(result.values())[4:]])
                summaries.append(result)
    with (root/'heldout_lift_summary.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(summaries[0]),lineterminator='\n')
        w.writeheader();w.writerows(summaries)

if __name__=='__main__':
    main()
