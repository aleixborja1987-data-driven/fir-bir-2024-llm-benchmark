"""Study calculations on scored items and request telemetry, extracted from the original analysis.

The historical efficiency signature retains its unused runs argument.
"""
from pathlib import Path

import numpy as np
import pandas as pd


def aggregate(df:pd.DataFrame):
    groups=['condition_id','model','exam','strategy','replicate']
    rep=df.groupby(groups,sort=True).agg(n_items=('question_number','size'),correct=('is_correct','sum'),score=('score','sum'),blank=('is_blank','sum'),incorrect=('rescored_status',lambda x:(x=='incorrect').sum()),missing_or_invalid=('rescored_status',lambda x:(x=='missing_or_invalid').sum())).reset_index()
    rep['accuracy_pct']=100*rep.correct/rep.n_items
    mean=rep.groupby(groups[:-1],sort=True).agg(n_replicates=('replicate','size'),mean_correct=('correct','mean'),mean_accuracy_pct=('accuracy_pct','mean'),mean_score=('score','mean'),mean_blank=('blank','mean'),mean_incorrect=('incorrect','mean'),accuracy_sd=('accuracy_pct','std')).reset_index()
    return rep,mean


def agreement(df:pd.DataFrame):
    rep_rows=[];pair_rows=[]
    for (cid,model,exam,strategy),g in df.groupby(['condition_id','model','exam','strategy'],sort=True):
        a=g.pivot(index='question_number',columns='replicate',values='rescored_answer').fillna('INVALID')
        rep_rows.append({'condition_id':cid,'model':model,'exam':exam,'strategy':strategy,'n_items':len(a),'n_discordant':int((a[1]!=a[2]).sum()),'exact_answer_agreement_pct':100*(a[1]==a[2]).mean()})
    for (model,exam),g in df.groupby(['model','exam'],sort=True):
        a=g.pivot(index=['question_number','replicate'],columns='strategy',values='is_correct').astype(int)
        observed=(a['item-wise']==a['whole-exam']).mean()
        pi=a.to_numpy().mean();expected=2*pi*(1-pi);ac1=(observed-expected)/(1-expected)
        pair_rows.append({'model':model,'exam':exam,'n_question_replicate_pairs':len(a),'correctness_agreement_pct':100*observed,'gwet_ac1_binary_two_raters':ac1,'interpretation':'descriptive; paired replicates retained; no superiority testing'})
    return pd.DataFrame(rep_rows),pd.DataFrame(pair_rows)


def efficiency(attempts:pd.DataFrame,runs:pd.DataFrame,scored:pd.DataFrame,root:Path):
    final=attempts[attempts.is_final_record].copy()
    numeric=['input_tokens','output_tokens','total_tokens','reasoning_tokens','cached_input_tokens','cache_creation_input_tokens','final_attempt_latency_seconds','elapsed_including_retries_seconds','logged_latency_seconds']
    for c in numeric:final[c]=pd.to_numeric(final[c],errors='coerce')
    group=['condition_id','model','exam','strategy','replicate']
    result=final.groupby(group)[numeric].sum(min_count=1).reset_index()
    complete=final.groupby(group)[['input_tokens','output_tokens','reasoning_tokens']].count().reset_index().rename(columns={x:x+'_n_observed' for x in ['input_tokens','output_tokens','reasoning_tokens']})
    result=result.merge(complete,on=group)
    result['retained_calls']=result.strategy.map({'item-wise':210,'whole-exam':1})
    result['total_tokens_per_scored_question']=result.total_tokens/200
    result['final_attempt_latency_per_scored_question']=result.final_attempt_latency_seconds/200
    result['output_tokens_per_end_to_end_second']=result.output_tokens/result.final_attempt_latency_seconds
    counts=scored.groupby(['condition_id','replicate']).agg(correct=('is_correct','sum'),exam_score=('score','sum')).reset_index()
    result=result.merge(counts,on=['condition_id','replicate'])
    result['total_tokens_per_correct_answer']=result.total_tokens/result.correct
    result['total_tokens_per_exam_point']=result.total_tokens/result.exam_score
    # Missing dated unit prices must not be inferred from rounded cost totals.
    rates=pd.read_csv(root/'config/api_prices.csv',keep_default_na=False)
    prices={r.model:(r.input_usd_per_million,r.output_usd_per_million,r.status) for r in rates.itertuples()}
    costs=[]
    for r in result.itertuples():
        pi,po,status=prices[r.model]
        costs.append((r.input_tokens*float(pi)+r.output_tokens*float(po))/1e6 if pi!='' and po!='' and status=='author_verified' else np.nan)
    result['estimated_api_cost_usd']=costs
    result['estimated_api_cost_per_scored_question_usd']=result.estimated_api_cost_usd/200
    result['cost_status']=np.where(result.estimated_api_cost_usd.isna(),'historical_unit_prices_not_supplied','standard_uncached_list_price_estimate')
    means=result.groupby(group[:-1])[numeric+['total_tokens_per_scored_question','total_tokens_per_correct_answer','total_tokens_per_exam_point','output_tokens_per_end_to_end_second','estimated_api_cost_usd','estimated_api_cost_per_scored_question_usd']].mean().reset_index()
    return result,means
