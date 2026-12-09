(function(){
const CSRF=document.querySelector('meta[name=csrf]').content;
// ---- upload with progress (files or whole folders) -------------------------------------
const form=document.getElementById('upload-form');
if(form){
  const drop=document.getElementById('drop'),fin=document.getElementById('file-input'),din=document.getElementById('dir-input'),
        list=document.getElementById('picked'),bar=document.getElementById('upbar'),msg=document.getElementById('upmsg');
  let picked=[];
  function show(){list.textContent=picked.length?picked.length+' file(s) selected, '+(picked.reduce((a,p)=>a+p.f.size,0)/1048576).toFixed(2)+' MB':'';}
  function add(files,useRel){for(const f of files){picked.push({f:f,p:useRel&&f.webkitRelativePath?f.webkitRelativePath:f.name});}show();}
  fin.onchange=()=>add(fin.files,false);din.onchange=()=>add(din.files,true);
  drop.ondragover=e=>{e.preventDefault();drop.classList.add('over')};drop.ondragleave=()=>drop.classList.remove('over');
  drop.ondrop=e=>{e.preventDefault();drop.classList.remove('over');add(e.dataTransfer.files,false)};
  form.onsubmit=e=>{
    e.preventDefault();if(!picked.length){msg.textContent='Choose files or a folder first.';return;}
    const fd=new FormData();fd.append('prefix',form.prefix.value);fd.append('extract_zip',form.extract_zip.checked?'1':'0');
    // batches keep each request small
    let i=0,ok=0,fail=[];const B=20;
    const next=()=>{
      if(i>=picked.length){msg.textContent='Uploaded '+ok+' object(s)'+(fail.length?'; failed: '+fail.join(' | '):'');setTimeout(()=>location.reload(),700);return;}
      const part=picked.slice(i,i+B),b=new FormData();
      b.append('prefix',form.prefix.value);b.append('extract_zip',form.extract_zip.checked?'1':'0');
      part.forEach(x=>{b.append('files',x.f,x.f.name);b.append('paths',x.p)});
      const xhr=new XMLHttpRequest();xhr.open('POST',form.action);
      xhr.setRequestHeader('X-CSRF-Token',CSRF);xhr.setRequestHeader('X-Requested-With','fetch');
      xhr.upload.onprogress=ev=>{if(ev.lengthComputable){const done=i+part.length*(ev.loaded/ev.total);bar.style.width=(100*done/picked.length)+'%';}};
      xhr.onload=()=>{try{const r=JSON.parse(xhr.responseText);ok+=r.uploaded||0;fail=fail.concat(r.failed||[]);}catch(_){fail.push('HTTP '+xhr.status)}i+=B;next();};
      xhr.onerror=()=>{msg.textContent='Network error';};xhr.send(b);
    };bar.parentElement.style.display='block';next();
  };
}
// ---- job wizard -----------------------------------------------------------------------------
const wz=document.getElementById('wizard');
if(wz){
  const steps=[...wz.querySelectorAll('.step')],pills=[...document.querySelectorAll('.steps span')];let cur=0;
  function go(n){cur=Math.max(0,Math.min(steps.length-1,n));steps.forEach((s,i)=>s.classList.toggle('on',i===cur));
    pills.forEach((p,i)=>{p.classList.toggle('on',i===cur);p.classList.toggle('done',i<cur)});
    document.getElementById('prev').style.display=cur?'':'none';
    document.getElementById('next').style.display=cur<steps.length-1?'':'none';
    document.getElementById('submit').style.display=cur===steps.length-1?'':'none';
    if(cur===steps.length-1)review();}
  function review(){const b=[...wz.querySelectorAll('input[name=bucket]:checked')].map(x=>x.value),
      t=[...wz.querySelectorAll('input[name=types]:checked')].length;
    document.getElementById('review').innerHTML='<b>Buckets:</b> '+(b.join(', ')||'<i>none</i>')+'<br><b>Identifiers:</b> '+t+
      ' selected<br><b>Mode:</b> '+wz.mode.value+'<br><b>Sampling:</b> '+wz.sampling.value+'%<br><b>Max object size:</b> '+wz.max_mb.value+' MB';}
  document.getElementById('next').onclick=()=>{if(cur===0&&!wz.querySelector('input[name=bucket]:checked')){alert('Select at least one bucket');return;}go(cur+1)};
  document.getElementById('prev').onclick=()=>go(cur-1);
  wz.querySelectorAll('[data-all]').forEach(a=>a.onclick=e=>{e.preventDefault();wz.querySelectorAll('input[name=types]').forEach(c=>c.checked=a.dataset.all==='1')});
  go(0);
}
// ---- live polling (job detail / learn status) -------------------------------------------------
const poll=document.querySelector('[data-poll]');
if(poll){
  const url=poll.dataset.poll,kind=poll.dataset.kind;
  const tick=()=>fetch(url).then(r=>r.json()).then(j=>{
    if(kind==='job'){
      const pct=j.objects_total?Math.round(100*(j.objects_scanned+j.objects_skipped)/j.objects_total):(j.status==='COMPLETE'?100:0);
      document.getElementById('pbar').style.width=pct+'%';document.getElementById('pct').textContent=pct+'%';
      document.getElementById('cur').textContent=j.current_object||'';
      for(const k of ['objects_scanned','objects_skipped','findings_high','findings_medium','findings_low'])document.getElementById(k).textContent=j[k];
      const tb=document.getElementById('by-type');
      if(tb&&j.by_identifier&&j.by_identifier.length)tb.innerHTML=j.by_identifier.map(t=>'<tr><td><b>'+t.label+'</b> <span class="muted mono">'+t.type+'</span></td><td><b>'+t.total+'</b></td><td>'+t.high+'</td><td>'+t.medium+'</td><td>'+t.low+'</td><td>'+t.objects+'</td></tr>').join('');
      const st=document.getElementById('status');st.textContent=j.status;st.className='badge b-'+j.status;
      if(!['QUEUED','RUNNING'].includes(j.status)){location.reload();return;}
    }else{
      document.getElementById('log').textContent=j.log||'';const l=document.getElementById('log');l.scrollTop=l.scrollHeight;
      if(j.status!=='RUNNING'){location.reload();return;}
    }
    setTimeout(tick,1200);}).catch(()=>setTimeout(tick,3000));
  tick();
}
// ---- regex preview in identifier form ------------------------------------------------------------
const pv=document.getElementById('preview-btn');
if(pv)pv.onclick=()=>{const ex=document.getElementById('examples').value.split('\n').filter(x=>x.trim());
  fetch(pv.dataset.url,{method:'POST',headers:{'Content-Type':'application/json','X-CSRF-Token':CSRF},body:JSON.stringify({examples:ex})})
   .then(r=>r.json()).then(j=>{document.getElementById('preview-out').textContent=j.regex||j.error});};
})();
