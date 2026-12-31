'use strict'
const $=id=>document.getElementById(id)
const text=(id,v)=>{$(id).textContent=v}
const fmt=(n,s='',d=2)=>n==null?'—':Number(n).toFixed(d)+s
const cap=(n,min,max)=>Math.max(min,Math.min(max,n))
const cam={yaw:0,pitch:.115,zoom:1,pan:0,rings:true}
let items=[],item=null,data=null,render=null,index=0,playing=false,progress=0,tick=0,request=0,received
const tags=Array.from(new Set(library.map(m=>m.tag)))
for(const tag of tags) $('category').add(new Option(tag+'　'+library.filter(m=>m.tag===tag).length,tag))
function stopFrame(){return item.end+($('skip').checked?0:60)}
function paint(){if(render&&data) render(data,index,cam)}
function front(){
  const j=index*245+3,[x,y,z,w]=data.poses.subarray(j,j+4)
  return Math.atan2(2*(w*z-x*y),1-2*(x*x+z*z))
}
function reset(){ Object.assign(cam,{yaw:front()+.30,pitch:.115,zoom:1,pan:0});paint() }
function controls(enabled){
  for(const id of ['prev','back','play','forward','next','seek','front','side','reset','plus','minus']) $(id).disabled=!enabled
}
function info(){
  const q=item.quality
  text('identity',item.id)
  text('title',item.title)
  text('source',item.dataset+'　/　'+item.source+'　·　'+item.tag+'　·　'+(item.historic?'既有':'新增'))
  text('desc',item.desc)
  const stats=[
    ['逆动力学可行',fmt(q.id_feasible*100,'%',1),'≥ 80%'],
    ['近地滑速',fmt(q.slip_mps*100,' cm/s'),'≤ 10'],
    ['足高 RMS',fmt(q.sole_rms_cm,' cm'),'≤ 2'],
    ['自碰深度峰值',fmt(q.max_depth_mm,' mm',3),'≤ 1'],
    ['手腕 RMS',fmt(q.wrist_rms_cm,' cm'),'≤ 8'],
    ['根节点偏移',fmt(q.root_shift_cm,' cm'),'≤ 10'],
    ['关节速度 / 限值',fmt(q.velocity_fraction*100,'%',1),'≤ 100%'],
    ['结束速度',fmt(q.end_mps,' m/s'),'≤ 0.55']
  ]
  $('metrics').replaceChildren()
  for(const [name,value,limit] of stats){
    const row=document.createElement('div')
    row.className='row'
    const label=document.createElement('span'),hint=document.createElement('small'),val=document.createElement('b')
    label.textContent=name+' ';hint.textContent=limit;label.append(hint);val.textContent=value
    row.append(label,val);$('metrics').append(row)
  }
  $('meta').replaceChildren()
  for(const [name,value] of [
    ['源文件',item.source+'.bvh'],['源帧范围',item.first+' – '+item.last+' · '+item.fps+' Hz'],
    ['原动作',fmt(item.native/30,' s')],['合成制动',fmt((item.end-item.native)/30,' s')],
    ['末帧保持','2.00 s'],['原段可行帧',fmt(q.native_id*100,'%',1)],
    ['骨盆倾角峰值',fmt(q.tilt_deg,'°',1)],['前臂扭转峰值',fmt(q.twist_deg,'°',1)]
  ]){
    const key=document.createElement('dt'),v=document.createElement('dd')
    key.textContent=name;v.textContent=value;$('meta').append(key,v)
  }
}
function drawBars(){
  if(!data)return
  const c=$('bars'),end=stopFrame(),r=Math.min(devicePixelRatio||1,2)
  c.width=Math.round(c.clientWidth*r);c.height=Math.round(c.clientHeight*r)
  const g=c.getContext('2d'),dx=c.width/(end+1),dy=c.height/3
  for(let i=0;i<=end;i++){
    const state=i>0&&i<item.end?data.dyn[i-1]:null
    for(let k=0;k<3;k++){
      g.fillStyle=k==2?(state==null?'#303a50':state?'#498a84':'#ffb650'):
        data.contact[2*i+k]?(k?'#fa819f':'#3fcab6'):'#303a50'
      g.fillRect(Math.floor(dx*i),k*dy+2*r,Math.ceil(dx*(i+1))-Math.floor(dx*i),dy-4*r)
    }
  }
  for(const n of new Set([item.native,item.end])){
    g.fillStyle='#c4b8ff';g.fillRect(dx*(n+1),0,1*r,c.height)
  }
}
function display(i){
  if(!data)return
  index=cap(Math.round(i),0,stopFrame())
  const end=stopFrame()
  $('seek').max=end;$('seek').value=index
  text('clock',fmt(index/30)+' / '+fmt(end/30,' s'))
  text('frame',index+' / '+end+' 帧')
  text('phase',!index?'初始姿态':index<=item.native?'原动作':index<=item.end?'合成制动':'末帧保持')
  $('cursor').style.left=((index+.5)/(end+1)*100)+'%'
  for(let k=0;k<2;k++){
    const foot=k?'r':'l'
    text(foot+'f',data.contact[index*2+k]?'接触':'离地')
    const h=data.soles[index*6+k*3+2]*100
    text(foot+'h',fmt(Math.abs(h)<.005?0:h,' cm'))
  }
  const ok=index>0&&index<item.end?data.dyn[index-1]:null
  text('idok',ok==null?'未评估':ok?'可行':'未满足')
  $('idok').className=ok===0?'warn':''
  text('penetration',index<=item.end?fmt(data.depth[index],' mm',3):'未评估')
  paint()
}
function pause(){playing=false;text('play','播放')}
function start(){
  if(!data)return
  if(index===stopFrame())jump(0)
  playing=true;tick=performance.now();text('play','暂停')
}
function jump(i){if(data){progress=cap(Math.round(i),0,stopFrame());tick=performance.now();display(progress)}}
function toggle(){if(playing)pause();else start()}
function advance(dir,play=playing){
  if(items.length)select(items[(items.indexOf(item)+dir+items.length)%items.length],play)
}
function animate(now){
  if(playing&&data){
    progress+=Math.max(0,now-tick)*.03*Number($('speed').value);tick=now
    if(progress>=stopFrame()+1){
      const mode=$('mode').value
      if(mode==='repeat')jump(0)
      else if(mode==='all'||(mode==='next'&&item!==items.at(-1)))advance(1,true)
      else {pause();jump(stopFrame())}
    }else if(Math.floor(progress)!==index)display(Math.floor(progress))
  }
  requestAnimationFrame(animate)
}
function notice(s){$('notice').hidden=!s;text('notice',s)}
function loadReference(id,blob){
  if(item?.id!==id||document.currentScript.dataset.ticket!==String(request))return
  received=blob
}
function select(m,play=false){
  if(!m||!render)return
  const ticket=++request
  pause();data=null;item=m;received=null;controls(false);notice('正在读取 '+m.id+'…')
  info()
  for(const b of $('list').children)b.setAttribute('aria-current',b.dataset.id===m.id)
  const selected=$('list').querySelector('[aria-current=true]')
  if(selected){
    const area=$('list'),r=selected.getBoundingClientRect(),box=area.getBoundingClientRect()
    if(r.top<box.top||r.bottom>box.bottom) area.scrollTop+=r.top-box.top-8
  }
  if(location.hash!=='#'+m.id)try{history.replaceState(null,'','#'+m.id)}catch{}
  const s=document.createElement('script')
  s.src='clips/'+m.id+'.js';s.dataset.ticket=ticket
  s.onerror=()=>{s.remove();if(ticket===request)notice('缺少 '+m.id+' 的数据，请保留完整的 clips 目录。')}
  s.onload=()=>{
    s.remove()
    if(ticket!==request)return
    try{
      const blob=received;received=null
      data={poses:unpack(blob.poses),contact:unpack(blob.contact,Uint8Array),soles:unpack(blob.soles),
            dyn:unpack(blob.dyn,Uint8Array),depth:unpack(blob.depth)}
      const count=m.end+61
      if(data.poses.length!==count*245||data.soles.length!==count*6||data.contact.length!==count*2||
         data.dyn.length!==m.end-1||data.depth.length!==m.end+1)throw Error('时间轴不匹配')
      index=0;Object.assign(cam,{yaw:front()+.30,pitch:.115,zoom:1,pan:0})
      drawBars();jump(0);controls(true);notice('')
      if(play)start()
    }catch(err){data=null;notice('加载失败 · '+err.message);console.error(err)}
  }
  document.body.append(s)
}
function filter(){
  const term=$('query').value.trim().toLowerCase(),tag=$('category').value,origin=$('origin').value,batch=$('batch').value
  items=library.filter(m=>(!term||[m.title,m.id,m.source,m.desc,m.tag,m.dataset].join(' ').toLowerCase().includes(term))
    &&(!tag||tag===m.tag)&&(!origin||origin===m.dataset)&&(!batch||(batch==='old')===m.historic))
  text('count',items.length+' / '+library.length)
  $('list').replaceChildren()
  for(const m of items){
    const b=document.createElement('button'),key=document.createElement('b'),name=document.createElement('span'),meta=document.createElement('small')
    b.dataset.id=key.textContent=m.id
    name.textContent=m.title
    meta.textContent=m.dataset+' · '+(m.historic?m.tag:m.source)+' · '+fmt(m.end/30,' s',1)
    name.append(meta);b.append(key,name);b.title=m.title+' · '+m.desc
    b.onclick=()=>select(m,playing);b.setAttribute('aria-current',m===item)
    $('list').append(b)
  }
  if(!items.length){
    const msg=document.createElement('p');msg.textContent='没有匹配结果'
    const btn=document.createElement('button');btn.textContent='清除筛选';btn.onclick=clearFilters
    $('list').append(msg,btn);pause();$('prev').disabled=$('next').disabled=true
  }else if(!items.includes(item))select(items.find(m=>'#'+m.id===location.hash)||items[0])
  else if(data)controls(true)
}
function clearFilters(){for(const id of ['query','category','origin','batch'])$(id).value='';filter()}
function changeZoom(f){cam.zoom=cap(cam.zoom*f,.48,3.8);paint()}
$('plus').onclick=()=>changeZoom(1.15);$('minus').onclick=()=>changeZoom(1/1.15)
$('front').onclick=()=>{cam.yaw=front();cam.pitch=.08;paint()}
$('side').onclick=()=>{cam.yaw=front()+Math.PI/2;cam.pitch=.08;paint()}
$('reset').onclick=reset
$('rings').onchange=()=>{cam.rings=$('rings').checked;paint()}
$('wide').onclick=()=>text('wide',document.body.classList.toggle('wide')?'还原':'宽屏')
$('keys').onclick=()=>{$('help').showModal();pause()}
$('dismiss').onclick=()=>$('help').close()
const view=$('view'),pointers=new Map()
const span=()=>{const [a,b]=pointers.values();return Math.hypot(a.x-b.x,a.y-b.y)}
view.oncontextmenu=e=>e.preventDefault()
view.onpointerdown=e=>{view.setPointerCapture(e.pointerId);pointers.set(e.pointerId,{x:e.clientX,y:e.clientY})}
view.onlostpointercapture=e=>pointers.delete(e.pointerId)
view.onpointermove=e=>{
  if(!pointers.has(e.pointerId))return
  const p=pointers.get(e.pointerId),dx=e.clientX-p.x,dy=e.clientY-p.y
  const gap=pointers.size===2?span():0
  p.x=e.clientX;p.y=e.clientY
  if(gap>0)changeZoom(span()/gap)
  else if(e.shiftKey||e.buttons===2)cam.pan=cap(cam.pan+dy*.003/cam.zoom,-.82,.82)
  else{cam.yaw-=dx*.009;cam.pitch=cap(cam.pitch+dy*.006,.025,1.36)}
  paint()
}
view.addEventListener('wheel',e=>{e.preventDefault();changeZoom(Math.exp(-e.deltaY*.0012))},{passive:false})
view.onwebglcontextlost=e=>{e.preventDefault();pause();notice('图形设备已断开，请刷新此页恢复。')}
$('prev').onclick=()=>advance(-1);$('next').onclick=()=>advance(1)
$('play').onclick=toggle
$('forward').onclick=()=>{pause();jump(index+1)}
$('back').onclick=()=>{pause();jump(index-1)}
$('seek').oninput=e=>{pause();jump(e.target.value)}
$('skip').onchange=()=>{if(data){jump(index);drawBars()}}
function scrub(e){pause();jump(e.offsetX/$('bars').clientWidth*stopFrame())}
$('bars').onpointerdown=e=>{if(data){$('bars').setPointerCapture(e.pointerId);scrub(e)}}
$('bars').onpointermove=e=>{if(data&&$('bars').hasPointerCapture(e.pointerId))scrub(e)}
for(const id of ['category','origin','batch'])$(id).onchange=filter
$('query').oninput=filter
window.onkeydown=e=>{
  if(e.ctrlKey||e.altKey||e.metaKey||$('help').open||e.target.matches('input,select'))return
  const action={'ArrowLeft':'back','ArrowRight':'forward','[':'prev',']':'next',f:'wide',' ':'play'}[e.key]
  if(action){e.preventDefault();$(action).click()}
}
window.onhashchange=()=>{
  const m=library.find(c=>'#'+c.id===location.hash.toUpperCase())
  if(m){if(!items.includes(m))clearFilters();if(m!==item)select(m)}
}
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()})
new ResizeObserver(()=>{drawBars();paint()}).observe(view)
controls(false)
scene(view).then(draw=>{render=draw;filter();requestAnimationFrame(animate)})
.catch(e=>{notice('无法显示模型 · '+e.message);console.error(e)})
