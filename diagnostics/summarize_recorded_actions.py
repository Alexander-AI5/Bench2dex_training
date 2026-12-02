"""Aggregate recorded action discrepancies in radians for each balanced split."""
import csv
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent


def main():
    with (OUT / 'recorded_action_errors.csv').open() as fp:
        records = list(csv.DictReader(fp))
    summaries = []
    for split in ('train','eval'):
        for position in ('six_quantiles','five_noninitial_quantiles','start','q20','q40','q60','q80','end','peak_arm_motion'):
            for group in ('all','arms','hands','left_arm','right_arm','left_hand','right_hand'):
                rows=[r for r in records if r['split']==split and r['group']==group and
                      (r['position'] != 'peak_arm_motion' if position=='six_quantiles' else
                       r['position'] not in ('peak_arm_motion','start') if position=='five_noninitial_quantiles' else
                       r['position']==position)]
                def total(key):
                    return sum(float(r[key]) for r in rows)
                expert=total('sum_expert_squared')
                pred=total('sum_model_squared')
                summaries.append(dict(split=split,position=position,group=group,windows=len(rows),
                                      n_model_beats_hold=sum(float(r['sum_absolute_error'])<float(r['sum_hold_error']) for r in rows),
                                      model_mae_rad=total('sum_absolute_error')/total('n'),
                                      hold_mae_rad=total('sum_hold_error')/total('n'),
                                      model_motion_mae_rad=total('sum_absolute_pred_motion')/total('n'),
                                      projection_gain=total('sum_dot')/expert,
                                      cosine_motion=total('sum_dot')/math.sqrt(expert*pred),
                                      endpoint_model_mae_rad=total('end_abs_error')/len(rows),
                                      endpoint_hold_mae_rad=total('end_hold_error')/len(rows)))
    with (OUT/'recorded_action_summary.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(summaries[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(summaries)
    for r in summaries:
        if r['group'] in ('all','arms','hands') and r['position'] in ('start','peak_arm_motion','six_quantiles','q40'):
            print(r['split'],r['position'],r['group'],r['windows'],*[round(r[k],4) for k in ('model_mae_rad','hold_mae_rad','model_motion_mae_rad','projection_gain','cosine_motion')])

if __name__=='__main__':
    main()
