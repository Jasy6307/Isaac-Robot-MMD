// Offline viewer for the V4 weighted rigid skin. Coordinates and quaternions use USD order.
function unpack(s, type=Float32Array){
  const bytes=atob(s), raw=new Uint8Array(bytes.length)
  for(let i=0;i<bytes.length;i++) raw[i]=bytes.charCodeAt(i)
  return new type(raw.buffer)
}
async function scene(canvas){
  const gl=canvas.getContext("webgl2",{alpha:false,antialias:true,preserveDrawingBuffer:true})
  if(!gl) throw Error("需要 WebGL 2，请在 Edge 或 Chrome 中开启图形加速后重试。")
  function program(v,f){
    const program=gl.createProgram()
    for(const [kind,src] of [[gl.VERTEX_SHADER,v],[gl.FRAGMENT_SHADER,f]]){
      const shader=gl.createShader(kind)
      gl.shaderSource(shader,'#version 300 es\nprecision highp float;\n'+src)
      gl.compileShader(shader)
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader))
      gl.attachShader(program,shader)
    }
    gl.linkProgram(program)
    if(!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program))
    return program
  }
  const camera=`
    uniform vec3 eye,rightV,topV,viewV;
    uniform vec2 lens;
  `
  const model=program(camera+`
    layout(location=0) in vec3 vertex;
    layout(location=1) in vec3 normal;
    layout(location=2) in vec2 st;
    layout(location=3) in vec4 link;
    layout(location=4) in vec4 weight;
    uniform vec3 origins[35],positions[35];
    uniform vec4 rotations[35];
    uniform float outline;
    out vec3 N;
    out vec2 uv;
    vec3 rotateQ(vec4 q,vec3 v){return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);}
    void main(){
      vec3 pos=vec3(0);N=vec3(0);
      for(int j=0;j<4;j++){
        int k=int(link[j]);
        pos+=weight[j]*(positions[k]+rotateQ(rotations[k],vertex-origins[k]));
        N+=weight[j]*rotateQ(rotations[k],normal);
      }
      uv=st;
      vec3 rel=pos+outline*N-eye;
      float z=dot(rel,viewV);
      gl_Position=vec4(vec2(dot(rel,rightV),dot(rel,topV))/lens,1.004*z-.2004,z);
    }`,`
    uniform sampler2D tex;
    uniform float outline;
    in vec3 N;
    in vec2 uv;
    out vec4 pixel;
    void main(){
      vec4 t=texture(tex,uv);
      if(t.a<.15) discard;
      vec3 normal=normalize(N);
      float d=dot(normal,normalize(vec3(-.45,-.52,.78)));
      vec3 lit=mix(vec3(.84,.79,.86),vec3(.975,.954,.996),smoothstep(-.26,-.14,d));
      lit+=.047*smoothstep(.38,.5,d);
      vec3 color=t.rgb*lit;
      pixel=vec4(outline>0.?vec3(.22,.15,.29):color,1.);
    }`)
  const ground=program(`
    out vec2 screen;
    void main(){
      screen=vec2((gl_VertexID<<1)&2,gl_VertexID&2)*2.-1.;
      gl_Position=vec4(screen,0.,1.);
    }`,camera+`
    in vec2 screen;
    out vec4 pixel;
    uniform vec3 feet[2];
    uniform vec2 touch;
    uniform float markers;
    uniform vec2 center;
    void main(){
      vec3 D=viewV+rightV*screen.x*lens.x+topV*screen.y*lens.y;
      vec3 base=mix(vec3(.175,.22,.30),vec3(.07,.09,.15),.44+.48*screen.y);
      base+=vec3(.092,.107,.143)*(1.-smoothstep(.0,1.38,length(screen)));
      vec2 p=eye.xy-D.xy*eye.z/min(-.0001,D.z);
      float fade=1.-smoothstep(1.2,5.7,length(p-center));
      vec2 uv=p*2.;
      vec2 grid=abs(fract(uv-.5)-.5)/max(fwidth(uv),vec2(.00001));
      float line=1.-min(min(grid.x,grid.y),1.);
      base+=vec3(.095,.106,.136)*line*fade;
      base-=vec3(.103,.119,.15)*exp(-dot(p-center,p-center)*4.7);
      for(int i=0;i<2;i++){
        float dist=distance(p,feet[i].xy);
        base-=vec3(.12,.14,.18)*exp(-dist*dist*62.-max(feet[i].z,0.)*14.);
        float ring=1.-smoothstep(.005,.011,abs(dist-.139));
        vec3 color=i==0?vec3(.23,.94,.81):vec3(1.,.45,.62);
        base=mix(base,color,markers*touch[i]*(.83*ring+.13*(1.-smoothstep(.11,.14,dist))));
      }
      pixel=vec4(base,1.);
    }`)
  const textures={}
  await Promise.all(Object.entries(avatar.textures).map(async([name,url])=>{
    const img=new Image();img.src=url;await img.decode()
    const t=gl.createTexture()
    gl.bindTexture(gl.TEXTURE_2D,t)
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL,true)
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,img)
    gl.generateMipmap(gl.TEXTURE_2D)
    textures[name]=t
  }))
  const vao=gl.createVertexArray()
  gl.bindVertexArray(vao)
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer())
  gl.bufferData(gl.ARRAY_BUFFER,unpack(avatar.mesh),gl.STATIC_DRAW)
  let off=0
  ;[3,3,2,4,4].forEach((n,i)=>{
    gl.vertexAttribPointer(i,n,gl.FLOAT,false,64,off*4)
    gl.enableVertexAttribArray(i)
    off+=n
  })
  let start=0
  const ids=new Uint16Array(avatar.triangles*3)
  const parts=avatar.groups.map(([tex,data])=>{
    const a=unpack(data,Uint16Array),p={tex:textures[tex],at:start*2,count:a.length}
    ids.set(a,start);start+=a.length;return p
  })
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer())
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,ids,gl.STATIC_DRAW)
  gl.bindVertexArray(null)
  const location=(p,n)=>gl.getUniformLocation(p,n)
  gl.useProgram(model)
  gl.uniform3fv(location(model,'origins[0]'),unpack(avatar.origins))
  const pos=new Float32Array(105),rot=new Float32Array(140)
  function draw(data,i,cam){
    const ratio=Math.min(devicePixelRatio||1,2)
    const w=Math.max(1,Math.round(canvas.clientWidth*ratio)),h=Math.max(1,Math.round(canvas.clientHeight*ratio))
    if(w!==canvas.width||h!==canvas.height){canvas.width=w;canvas.height=h}
    gl.viewport(0,0,w,h)
    gl.clear(gl.DEPTH_BUFFER_BIT)
    const a=cam.yaw,b=cam.pitch,c=Math.cos(a),s=Math.sin(a),t=Math.cos(b),u=Math.sin(b)
    const view=[-s*t,c*t,-u],right=[c,s,0],top=[-s*u,c*u,t]
    const distance=5.8,scale=1.126/Math.min(1,w/h*1.18)/cam.zoom
    const j=i*245
    for(let k=0;k<35;k++){
      const at=j+k*7
      for(let m=0;m<3;m++) pos[3*k+m]=data.poses[at+m]
      for(let m=0;m<4;m++) rot[4*k+m]=data.poses[at+3+m]
    }
    const eye=[pos[0]-distance*view[0],pos[1]-distance*view[1],.89+cam.pan-distance*view[2]]
    function setCamera(p){
      gl.useProgram(p)
      gl.uniform3fv(location(p,'eye'),eye)
      gl.uniform3fv(location(p,'rightV'),right)
      gl.uniform3fv(location(p,'topV'),top)
      gl.uniform3fv(location(p,'viewV'),view)
      gl.uniform2f(location(p,'lens'),scale*w/h/distance,scale/distance)
    }
    setCamera(ground)
    gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE)
    gl.uniform3fv(location(ground,'feet[0]'),data.soles.subarray(6*i,6*i+6))
    gl.uniform2f(location(ground,'touch'),data.contact[2*i],data.contact[2*i+1])
    gl.uniform1f(location(ground,'markers'),cam.rings?1:0)
    gl.uniform2f(location(ground,'center'),pos[0],pos[1])
    gl.drawArrays(gl.TRIANGLES,0,3)
    setCamera(model)
    gl.enable(gl.DEPTH_TEST)
    gl.depthFunc(gl.LEQUAL)
    gl.uniform3fv(location(model,'positions[0]'),pos)
    gl.uniform4fv(location(model,'rotations[0]'),rot)
    gl.bindVertexArray(vao)
    for(const stroke of [.003,0]){
      if(stroke){gl.enable(gl.CULL_FACE);gl.cullFace(gl.FRONT)}
      else gl.disable(gl.CULL_FACE)
      gl.uniform1f(location(model,'outline'),stroke)
      for(const p of parts){
        gl.bindTexture(gl.TEXTURE_2D,p.tex)
        gl.drawElements(gl.TRIANGLES,p.count,gl.UNSIGNED_SHORT,p.at)
      }
    }
    gl.bindVertexArray(null)
  }
  return draw
}
