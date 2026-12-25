const $=id=>document.getElementById(id);
const pct=n=>(n*100).toFixed(1)+'%';
const money=n=>new Intl.NumberFormat('en-US',{style:'currency',currency:'USD'}).format(n);
const names={amount:'Payment amount',account_age_days:'Account age',transactions_24h:'24h payment count',failed_attempts_24h:'Failed attempts',distance_km:'Distance',hour:'Hour',new_device:'New device',international:'International',is_card_present:'Card present'};
let history=[];
const routine={amount:48.5,account_age_days:900,transactions_24h:2,failed_attempts_24h:0,distance_km:5,hour:14,new_device:false,international:false,is_card_present:true};
const elevated={amount:1800,account_age_days:12,transactions_24h:18,failed_attempts_24h:5,distance_km:2200,hour:2,new_device:true,international:true,is_card_present:false};
function preset(values){for(const [k,v] of Object.entries(values)){const el=$('predict-form').elements[k];if(el.type==='checkbox')el.checked=v;else el.value=v;}}
$('routine').onclick=()=>preset(routine);$('elevated').onclick=()=>preset(elevated);
async function load(){
 try{
  const response=await fetch('/api/metrics');if(!response.ok)throw Error('Model unavailable');
  const data=await response.json();const m=data.selected_metrics;
  $('connection').textContent='Model online';$('model').textContent=data.selected_model;$('pr').textContent=pct(m.pr_auc);$('recall').textContent=pct(m.recall);
  $('rows').textContent=data.rows.toLocaleString();$('baseline').textContent='Test fraud prevalence: '+pct(data.test_positive_rate);$('split').textContent=Object.values(data.split).map(x=>x.toLocaleString()).join(' / ');
  for(const item of data.models){const winner=item.name===data.selected_model;
   const bar=document.createElement('div');bar.className='bar-row'+(winner?' winner':'');
   const label=document.createElement('span');label.textContent=item.name;
   const track=document.createElement('div');track.className='bar';const fill=document.createElement('span');fill.style.width=pct(item.test.pr_auc);track.append(fill);
   const value=document.createElement('strong');value.textContent=pct(item.test.pr_auc);bar.append(label,track,value);$('bars').append(bar);
   const tr=document.createElement('tr');if(winner)tr.className='selected-row';
   [item.name+(winner?' ★':''),pct(item.test.precision),pct(item.test.recall),pct(item.test.f1),pct(item.test.roc_auc)].forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td)});$('model-rows').append(tr);
  }
  for(const [k,v] of Object.entries(m.confusion_matrix))$(k).textContent=v.toLocaleString();
  $('selection').textContent=data.selection+' Test threshold: '+pct(m.threshold)+'.';
 }catch(e){$('connection').textContent='Model unavailable';$('error').textContent='Unable to load model metrics. Check server.';}
}
function renderHistory(){const body=$('history-rows');body.replaceChildren();if(!history.length){const row=body.insertRow();const td=row.insertCell();td.colSpan=4;td.className='empty';td.textContent='No transactions analyzed.';return;}
 for(const item of history){const row=body.insertRow();[item.time,money(item.amount),pct(item.risk_score),item.decision].forEach(v=>row.insertCell().textContent=v);}
}
$('clear').onclick=()=>{history=[];renderHistory()};
$('predict-form').onsubmit=async e=>{
 e.preventDefault();$('error').textContent='';$('submit').disabled=true;
 const values={};for(const el of e.target.elements){if(!el.name)continue;values[el.name]=el.type==='checkbox'?el.checked:Number(el.value);}
 try{
  const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(values)});
  if(!response.ok){const err=await response.json();throw Error(typeof err.detail==='string'?err.detail:'Please check transaction values.');}
  const data=await response.json();$('score').textContent=pct(data.risk_score);$('decision').textContent=data.decision;$('decision').className='status'+(data.flagged?' high':'');
  $('ring').style.background='conic-gradient('+(data.flagged?'#cb655a':'#087f78')+' '+pct(data.risk_score)+', #e8edef 0)';
  $('result-text').textContent=data.flagged?'Score is at or above the validation-selected review threshold.':'Score is below the validation-selected review threshold.';
  $('threshold').textContent='Threshold: '+pct(data.threshold);$('effects').replaceChildren();
  for(const item of data.explanations){const div=document.createElement('div');div.className='effect';const label=document.createElement('span');label.textContent=names[item.feature]+' (ref '+Number(item.baseline.toFixed(2))+')';
   const val=document.createElement('strong');val.textContent=(item.delta>=0?'+':'')+(item.delta*100).toFixed(1)+' pp';
   const track=document.createElement('div');track.className='track';const fill=document.createElement('div');fill.className='fill'+(item.delta>0?' pos':'');fill.style.width=Math.abs(item.delta*100)+'%';track.append(fill);div.append(label,val,track);$('effects').append(div);}
  history.unshift({time:new Date().toLocaleTimeString(),amount:values.amount,risk_score:data.risk_score,decision:data.decision});history=history.slice(0,30);renderHistory();
 }catch(error){$('error').textContent=error.message||'Could not score transaction.';}finally{$('submit').disabled=false;}
};
document.querySelectorAll('.navlink[href^="#"]').forEach(link=>link.addEventListener('click',()=>{document.querySelectorAll('.navlink').forEach(x=>x.classList.remove('active'));link.classList.add('active')}));
load();
