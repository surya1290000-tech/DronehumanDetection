// Clock
function tick(){
  const el=document.getElementById('clock');
  if(!el)return;
  const n=new Date();
  el.textContent=n.toLocaleTimeString('en-US',{hour12:false})+' | '+
    n.toLocaleDateString('en-US',{day:'2-digit',month:'short',year:'numeric'}).toUpperCase();
}
setInterval(tick,1000);tick();

// Animate stat counters
document.querySelectorAll('.sc-v').forEach(el=>{
  const t=parseInt(el.textContent);
  if(isNaN(t)||t<2)return;
  let c=0;const s=Math.ceil(t/25);
  const iv=setInterval(()=>{c=Math.min(c+s,t);el.textContent=c;if(c>=t)clearInterval(iv);},50);
});

// Animate bars on load
window.addEventListener('load',()=>{
  document.querySelectorAll('.bar').forEach(b=>{
    const w=b.style.width;b.style.width='0';
    setTimeout(()=>{b.style.width=w;},500);
  });
});

// Poll model status
function pollModels(){
  fetch('/api/ms').then(r=>r.json()).then(d=>{
    ['yolo','ssd'].forEach(k=>{
      const dot=document.getElementById('dot-'+k);
      const tag=document.getElementById('tag-'+k);
      if(!dot||!tag)return;
      if(d[k]){dot.className='smd ok';tag.className='smt ok';tag.textContent='READY';}
      else{dot.className='smd loading';tag.className='smt';tag.textContent='LOADING…';}
    });
  }).catch(()=>{});
}
setInterval(pollModels,3000);
pollModels();
