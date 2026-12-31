// Local-only UI smoke and full motion sweep. No existing browser or profile is attached.
import fs from 'node:fs'
import path from 'node:path'
import os from 'node:os'
import {spawn} from 'node:child_process'
import {pathToFileURL,fileURLToPath} from 'node:url'
const root=fileURLToPath(new URL('../../../',import.meta.url))
const out=path.join(root,'output/anon_reference1200_checks')
fs.mkdirSync(out,{recursive:true})
const base=path.join(root,'media/recordings/Anon_H1_U46')
const profile=fs.mkdtempSync(path.join(os.tmpdir(),'ref1200-'))
const edge=spawn(process.env.EDGE_BIN||'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',[
 '--headless=new','--no-first-run','--no-default-browser-check','--disable-extensions','--disable-sync',
 '--disable-background-networking','--disable-component-update','--user-data-dir='+profile,
 '--remote-debugging-pipe','--use-angle=swiftshader','--enable-unsafe-swiftshader','about:blank'
],{windowsHide:true,stdio:['ignore','ignore','pipe','pipe','pipe']})
let buffer='',sequence=0,sessionId,errors=[],stderr=''
const requests=new Map()
edge.stderr.on('data',d=>{stderr=(stderr+d).slice(-1100)})
edge.on('exit',()=>{for(const {reject,timer} of requests.values()){clearTimeout(timer);reject(Error('Edge exited: '+stderr))}})
function call(method,params={},session=sessionId){
 if(edge.exitCode!==null)return Promise.reject(Error('Edge exited '+edge.exitCode+' '+stderr))
 return new Promise((resolve,reject)=>{
   const id=++sequence
   const timer=setTimeout(()=>reject(Error(method+' timed out '+stderr)),60000)
   requests.set(id,{resolve,reject,timer})
   edge.stdio[3].write(JSON.stringify({id,method,params,sessionId:session||undefined})+'\0')
 })
}
edge.stdio[4].setEncoding('utf8')
edge.stdio[4].on('data',s=>{
 buffer+=s
 for(let j;(j=buffer.indexOf('\0'))!==-1;){
   const m=JSON.parse(buffer.slice(0,j));buffer=buffer.slice(j+1)
   if(m.method==='Runtime.exceptionThrown')errors.push(m.params.exceptionDetails.exception?.description)
   if(m.method==='Runtime.consoleAPICalled'&&m.params.type==='error')errors.push(m.params.args.map(a=>a.description||a.value).join(' '))
   const r=requests.get(m.id)
   if(r){clearTimeout(r.timer);requests.delete(m.id);if(m.error)r.reject(Error(m.error.message));else r.resolve(m.result)}
 }
})
async function test(expression){
 const r=await call('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true})
 if(r.exceptionDetails)throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text)
 return r.result.value
}
const delay=ms=>new Promise(r=>setTimeout(r,ms))
async function shot(name){
 await delay(250)
 const png=await call('Page.captureScreenshot',{format:'png'})
 fs.writeFileSync(path.join(out,name+'.png'),Buffer.from(png.data,'base64'))
}
async function size(width,height){
 await call('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:false})
}
try{
 const {targetId}=await call('Target.createTarget',{url:'about:blank'})
 sessionId=(await call('Target.attachToTarget',{targetId,flatten:true})).sessionId
 await call('Page.enable');await call('Runtime.enable')
 await size(1420,880)
 await call('Page.navigate',{url:pathToFileURL(path.join(base,'index.html')).href+'#S01'})
 for(let n=0;n<120;n++){
   if(await test('typeof data!=="undefined" && !!data'))break
   if(errors.length)break
   await delay(100)
 }
 console.log('page',await test('document.title+" "+document.getElementById("notice")?.textContent'),errors)
 await shot('open')
 if(!await test('!!data && item.id==="S01"'))throw Error('invalid landing')
 await test("jump(45);$('front').click()")
 await shot('front')
 await test("select(library.find(x=>x.id==='A17'))")
 await delay(240);await test("jump(75);$('side').click()")
 await shot('side');await test("$('actual').click()");await shot('measured');await test("$('actual').click()")
 await size(390,844);await shot('mobile')
 if(process.argv.includes('--sweep')){
  await size(1024,780)
  const run=fn=>test('('+fn.toString()+')()')
  console.log('controls',await run(async()=>{
    const assert=(ok,k)=>{if(!ok)throw Error(k)}
    const wait=async()=>{for(let i=0;i<200&&!data;i++)await new Promise(r=>setTimeout(r,10));assert(!!data,'load')}
    const change=(k,v)=>{$(k).value=v;$(k).dispatchEvent(new Event('change'))}
    let n=0
    for(const t of tags){change('category',t);await wait();n+=items.length;assert(items.every(i=>i.tag===t),'filter')}
    assert(n===1200,'sum')
    clearFilters();for(const [g,n] of Object.entries({C1:327,train:673,validation:100,blind:100})){change('batch',g);await wait();assert(items.length===n,'batch '+g)}
    clearFilters();change('origin','CMU');await wait();assert(items.length===library.filter(m=>m.dataset==='CMU').length,'dataset')
    clearFilters();$('query').value='A17';filter();await wait()
    assert(items.length===1&&item.id==='A17','search')
    $('forward').click();assert(index===1,'next');$('back').click();assert(index===0,'prev')
    jump(item.native+1);assert($('phase').textContent==='合成制动','brake')
    jump(item.end+1);assert($('phase').textContent==='末帧保持','hold')
    $('skip').click();assert(index===item.end,'skip')
    $('skip').click()
    clearFilters();const k=item.id;$('next').click();await wait();assert(k!==item.id,'next clip')
    $('prev').click();await wait();assert(item.id===k,'prev clip')
    $('speed').value='.25';$('play').click()
    await new Promise(r=>setTimeout(r,900));pause()
    assert(index>0&&index<14,'slow '+index)
    $('speed').value='1'
    for(const mode of ['repeat','once','next','all']){
      if(mode==='all'){select(items.at(-1));await wait()}
      $('mode').value=mode
      jump(stopFrame()-1);start()
      await new Promise(r=>setTimeout(r,450));await wait()
      if(mode==='once')assert(!playing&&index===stopFrame(),'stop')
      else assert(playing&&index<stopFrame(),'loop '+mode)
      if(mode==='next')assert(item.id!==k,'sequence')
      if(mode==='all')assert(item===items[0],'all')
      pause()
    }
    return 'pass'
  }))
  await size(840,680)
  const checked=[]
  for(let offset=0;offset<1200;offset+=20){
    const chunk=await test(`(async()=>{
      const result=[]
      for(const m of library.slice(${offset},${offset+20})){
        select(m)
        for(let i=0;i<300&&!data;i++)await new Promise(r=>setTimeout(r,5))
        if(!data||item!==m||$('identity').textContent!==m.id||$('metrics').children.length!==8)throw Error('load '+m.id)
        jump(Math.round(item.native/2))
        $('actual').click()
        if(!measuredMode||!$('runlabel').textContent.includes('首位置'))throw Error('measured '+m.id)
        jump(item.end);$('actual').click()
        const gl=view.getContext('webgl2')
        if(gl.getError()!==gl.NO_ERROR||gl.isContextLost())throw Error('WebGL '+item.id)
        result.push(m.id)
      }
      return result
    })()`)
    checked.push(...chunk);console.log('checked',checked.length)
  }
  if(new Set(checked).size!==1200||errors.length)throw Error('invalid sweep '+JSON.stringify(errors))
  await size(1380,880)
  await call('Page.navigate',{url:pathToFileURL(path.join(base,'dashboard.html')).href})
  await delay(1100)
  if(!await test("document.querySelectorAll('#body tr').length===200 && document.querySelectorAll('#tiles button').length===4"))throw Error('Dashboard default')
  await shot('dashboard')
  if(!await test("document.querySelector('#tblind').click();document.querySelectorAll('#body tr').length===100"))throw Error('Dashboard filter')
  if(!await test("document.querySelector('#ttrain').click();document.querySelectorAll('#body tr').length===673"))throw Error('Training filter')
  fs.writeFileSync(path.join(out,'ui.json'),JSON.stringify({checked,errors,controls:true,dashboard:true}))
 }
}finally{
 if(edge.exitCode===null)await Promise.race([call('Browser.close',{},null).catch(()=>{}),delay(1500)])
 for(const q of requests.values())clearTimeout(q.timer)
 if(edge.exitCode===null)await Promise.race([new Promise(r=>edge.once('exit',r)),delay(3000)])
 if(edge.exitCode===null){edge.kill();await Promise.race([new Promise(r=>edge.once('exit',r)),delay(2000)])}
 if(edge.exitCode!==null&&path.dirname(profile)===path.resolve(os.tmpdir())&&path.basename(profile).startsWith('ref1200-')){
   try{fs.rmSync(profile,{recursive:true,force:true,maxRetries:2})}catch{console.warn('test profile in temp',profile)}
 }
 console.log('test Edge PID',edge.pid,'exit',edge.exitCode)
}
