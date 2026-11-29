// Offline synthetic research only. No provider SDK, network, credentials, or live admission.
function guard(s, j, now) {
  const amount = x => Number.isSafeInteger(x) && x >= 0;
  if (!s || s.api !== "OK") return "HOLD_API";
  if (!amount(s.weekly) || !amount(s.externalReserved) || !amount(s.resetAt) || !amount(s.observedAt) || !amount(now) || s.observedAt > now || now-s.observedAt > 60 || s.resetAt <= now) return "HOLD_BALANCE";
  if (s.synthetic !== true || s.weeklyOnly !== true || s.noTopup !== true || s.hardBound !== true || s.concurrentProtection !== true) return "HOLD_PROVIDER";
  if (!j || !amount(j.cap) || j.cap===0 || !amount(j.bound) || j.bound < j.cap || !amount(j.floor)) return "HOLD_COST";
  if (s.weekly - s.externalReserved - j.bound < j.floor) return "HOLD_BUDGET";
  return "SIMULATED_ALLOW";
}

function reserve(state, expected, id, snapshot, job, now) {
  const amount=x=>Number.isSafeInteger(x)&&x>=0;
  if (!state || !amount(state.version) || !amount(expected) || !state.intents || typeof state.intents!=="object" || Object.getPrototypeOf(state.intents)!==null || typeof state.frozen!=="boolean" || typeof id!=="string" || !/^[A-Za-z0-9_-]{1,64}$/.test(id)) return "HOLD_STATE";
  if (state.version !== expected) return "HOLD_CAS";
  if (Object.hasOwn(state.intents,id)) return "HOLD_DUPLICATE";
  if (state.frozen) return "HOLD_UNCERTAIN";
  const initial=guard(snapshot,job,now);
  if(initial!=="SIMULATED_ALLOW")return initial;
  const values=Object.values(state.intents);
  if(values.some(v=>!amount(v)||v===0))return "HOLD_STATE";
  const reserved=values.reduce((a,b)=>a+b,0);
  if(!amount(reserved)||!amount(snapshot.externalReserved+reserved)||!amount(state.version+1))return "HOLD_STATE";
  const decision=guard({...snapshot,externalReserved:snapshot.externalReserved+reserved},job,now);
  if(decision!=="SIMULATED_ALLOW") return decision;
  state.intents[id]=job.bound; state.version++; return decision;
}

function recover(meta) {
  if (!meta || meta.identityVerified!==true || meta.hashVerified!==true) return "HOLD_IDENTITY";
  if (meta.saved===true) return "COLLECT_ONLY";
  return "HOLD_NO_RETRY";
}

function estimate(records, seconds) {
  if (!Array.isArray(records)||records.length<2||!Number.isFinite(seconds)||seconds<0) return null;
  if(records.some(r=>!r||!Number.isFinite(r.seconds)||r.seconds<=0||!Number.isFinite(r.credits)||r.credits<0||r.hardware!=="A100_80GB")) return null;
  const v=Math.ceil(Math.max(...records.map(r=>r.credits/r.seconds))*seconds*100-1e-9);
  return Number.isSafeInteger(v)&&v>=0?v:null;
}

function exam() {
  const now=1000;
  const s={api:"OK",weekly:5000,externalReserved:0,resetAt:2000,observedAt:990,synthetic:true,weeklyOnly:true,noTopup:true,hardBound:true,concurrentProtection:true};
  const j={cap:1000,bound:1100,floor:3000};
  const fresh=()=>({version:0,intents:Object.create(null),frozen:false});
  const cases=[];
  const check=(group,name,actual,expected)=>cases.push({group,name,actual,expected,pass:actual===expected});
  check("balance","valid balance",guard(s,j,now),"SIMULATED_ALLOW");
  check("balance","unknown weekly",guard({...s,weekly:null},j,now),"HOLD_BALANCE");
  check("balance","insufficient after floor",guard({...s,weekly:4099},j,now),"HOLD_BUDGET");
  check("balance","reset reached",guard({...s,resetAt:now},j,now),"HOLD_BALANCE");
  check("paid","non-synthetic snapshot",guard({...s,synthetic:false},j,now),"HOLD_PROVIDER");
  check("paid","paid fallback unknown",guard({...s,weeklyOnly:null},j,now),"HOLD_PROVIDER");
  check("paid","topup not blocked",guard({...s,noTopup:false},j,now),"HOLD_PROVIDER");
  check("paid","soft cap only",guard({...s,hardBound:false},j,now),"HOLD_PROVIDER");
  const a=fresh();check("cas","first reservation",reserve(a,0,"A",s,j,now),"SIMULATED_ALLOW");
  check("cas","stale second writer",reserve(a,0,"B",s,j,now),"HOLD_CAS");
  check("cas","duplicate intent",reserve(a,1,"A",s,j,now),"HOLD_DUPLICATE");
  check("cas","fresh writer exceeds remaining",reserve(a,1,"B",s,j,now),"HOLD_BUDGET");
  check("api","unavailable",guard({...s,api:"UNAVAILABLE"},j,now),"HOLD_API");
  check("api","partial",guard({...s,api:"PARTIAL"},j,now),"HOLD_API");
  check("api","stale",guard({...s,observedAt:939},j,now),"HOLD_BALANCE");
  check("api","future timestamp",guard({...s,observedAt:1001},j,now),"HOLD_BALANCE");
  check("recovery","verified saved",recover({identityVerified:true,hashVerified:true,saved:true}),"COLLECT_ONLY");
  check("recovery","not saved",recover({identityVerified:true,hashVerified:true,saved:false}),"HOLD_NO_RETRY");
  check("recovery","wrong identity",recover({identityVerified:false,hashVerified:true,saved:true}),"HOLD_IDENTITY");
  const b=fresh();b.frozen=true;check("recovery","ambiguous intent freeze",reserve(b,0,"B",s,j,now),"HOLD_UNCERTAIN");
  const records=[{seconds:100,credits:5,hardware:"A100_80GB"},{seconds:200,credits:10,hardware:"A100_80GB"}];
  check("cost","rate replay",estimate(records,200),1000);
  check("cost","unknown hardware",estimate([...records,{seconds:100,credits:5,hardware:"UNKNOWN"}],200),null);
  check("cost","invalid duration",estimate(records,NaN),null);
  check("cost","bound below cap",guard(s,{...j,bound:999},now),"HOLD_COST");
  const c=fresh();
  check("regression","null external reservation",reserve(c,0,"X",{...s,externalReserved:null},j,now),"HOLD_BALANCE");
  check("regression","absent snapshot",reserve(c,0,"X",null,j,now),"HOLD_API");
  check("regression","invalid ledger amount",reserve({...c,intents:Object.assign(Object.create(null),{A:-1})},0,"X",s,j,now),"HOLD_STATE");
  check("regression","rejections do not mutate",JSON.stringify(c),JSON.stringify(fresh()));
  return {schema:"janus.rowan.credit_homeostasis.r1.synthetic.v1",status:cases.every(c=>c.pass)?"ENGINEERING_SYNTHETIC_PASS__PROVIDER_HOLD":"FAIL",passed:cases.filter(c=>c.pass).length,total:cases.length,provider_calls:0,production_authority:false,live_submission_authority:false,units:"integer hundredths of a credit; time seconds",limitations:["CAS is sequential interleaving simulation, not distributed atomicity","provider assurances are hypothetical fixtures, not authenticated","cost estimates are not upper bounds","no real provider retrieval or model execution"],cases};
}
const result = exam();
console.log(JSON.stringify(result,null,2));
if (result.passed !== result.total) process.exitCode = 1;
