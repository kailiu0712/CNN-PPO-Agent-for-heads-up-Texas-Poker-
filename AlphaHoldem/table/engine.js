// Pure browser inference for the project's two-stream Policy. Float32 weights.
const memo = new Map()
function policy(key, obs) {
  if(!memo.has(key)){
    const binary=atob(models[key].weights)
    const w=new Float32Array(Uint8Array.from(binary,c=>c.charCodeAt(0)).buffer)
    memo.set(key,w)
  }
  const w=memo.get(key), {cards,history,mask}=obs
  let pos=0
  function layer(x,ic,oc,h,width,kh,kw) {
    const pad=kw>>1,oh=h-kh+1,out=new Float32Array(oc*oh*width)
    const b=pos+ic*oc*kh*kw
    for(let o=0;o<oc;o++)for(let i=0;i<oh;i++)for(let j=0;j<width;j++){
      let y=w[b+o], k=pos+o*ic*kh*kw
      for(let c=0;c<ic;c++)for(let r=0;r<kh;r++)for(let d=-pad;d<=pad;d++,k++)
        if(j+d>=0 && j+d<width)y+=w[k]*x[(c*h+i+r)*width+j+d]
      out[(o*oh+i)*width+j]=Math.max(0,y)
    }
    pos=b+oc
    return out
  }
  function dense(x,n,last=false){
    let out=new Float32Array(n),b=pos+n*x.length
    for(let i=0;i<n;i++){
      let v=w[b+i]
      for(let j=0;j<x.length;j++)v+=w[pos++]*x[j]
      out[i]=last?v:Math.max(v,0)
    }
    pos+=n
    return out
  }
  const m=models[key].width
  const suit=layer(layer(cards,6,12,4,13,1,3),12,8,4,13,1,1)
  const combo=new Float32Array(14*13)
  for(let i=0;i<14;i++)for(let j=0;j<13;j++)for(let s=0;s<4;s++)
    combo[i*13+j]+=i<6?cards[i*52+s*13+j]:suit[(i-6)*52+s*13+j]
  const ranks=dense(layer(combo,14,24,1,13,1,3),64*m)
  const hist=dense(layer(history,24,16,4,9,4,1),48*m)
  const logits=dense(dense(dense([...ranks,...hist],96*m),64*m),9,true)
  if(pos!==w.length)throw Error('Weight layout mismatch')
  const z=Array.from(logits,(v,i)=>mask[i]?v:-Infinity)
  const max=Math.max(...z),p=z.map(x=>Math.exp(x-max)),sum=p.reduce((a,b)=>a+b)
  return p.map(x=>x/sum)
}
const STACK=20000, publicCount=[0,3,4,5], streets=['Preflop','Flop','Turn','River']
const categories=['High card','One pair','Two pair','Three of a kind','Straight','Flush','Full house','Four of a kind','Straight flush']
function best(cards){
  let result=-1
  for(let m=0;m<(1<<cards.length);m++){
    let five=cards.filter((c,i)=>m&(1<<i))
    if(five.length!==5)continue
    const flush=five.every(c=>Math.floor(c/13)===Math.floor(five[0]/13))
    const ranks=five.map(c=>c%13+2).sort((a,b)=>b-a)
    let cnt={}
    for(let r of ranks)cnt[r]=(cnt[r]||0)+1
    let ordered=Object.keys(cnt).map(Number).sort((a,b)=>cnt[b]-cnt[a]||b-a)
    let straight=ordered.length===5?(ranks[0]-ranks[4]===4?ranks[0]:ranks.join()==='14,5,4,3,2'?5:0):0
    let n=cnt[ordered[0]],p=cnt[ordered[1]]
    let cat=flush&&straight?8:n===4?7:n===3&&p===2?6:flush?5:straight?4:n===3?3:n===2&&p===2?2:n===2?1:0
    let tie=straight?[straight]:ordered
    let v=cat
    for(let i=0;i<5;i++)v=v*15+(tie[i]||0)
    result=Math.max(result,v)
  }
  return result
}
function handName(cards){return categories[Math.floor(best(cards)/15**5)]}
function shuffle(){
  const a=Array.from({length:52},(_,i)=>i)
  for(let i=51;i>0;i--){
    let j=Math.floor(Math.random()*(i+1))
    ;[a[i],a[j]]=[a[j],a[i]]
  }
  return a.slice(0,9)
}
function evenRound(x){return x%1===.5?Math.floor(x)+Math.floor(x)%2:Math.round(x)}
class Hand {
  constructor(deck=shuffle()){
    this.deck=deck;this.put=[50,100];this.base=0;this.actor=0;this.street=0;this.slot=0
    this.minimum=100;this.history=new Uint8Array(864);this.done=false;this.fold=false;this.log=[]
  }
  hole(p){return this.deck.slice(2*p,2*p+2)}
  board(){return this.deck.slice(4,4+publicCount[this.street])}
  options(){
    const p=this.actor,o=this.put[1-p],cost=o-this.put[p]
    const sizes=[.5,.75,1,1.5,2].map(f=>o+evenRound(2*o*f))
    let mask=[cost>0,!cost,cost>0,...sizes.map(s=>s<STACK&&s>=o+this.minimum),o<STACK]
    return {sizes,mask,cost,min:Math.min(STACK,o+this.minimum)}
  }
  observe(){
    const cards=new Uint8Array(312),history=this.history.slice(),{mask}=this.options()
    this.hole(this.actor).forEach(c=>{cards[c]=cards[260+c]=1})
    this.board().forEach((c,i)=>{cards[52*Math.max(1,i-1)+c]=cards[208+c]=cards[260+c]=1})
    history.set(mask,(this.street*6+Math.min(this.slot,5))*36+27)
    return {cards,history,mask}
  }
  act(a,exact=null){
    const {mask,sizes,cost,min}=this.options(),p=this.actor,o=1-p
    if(this.done||!mask[a])throw Error('Illegal action')
    let target=a===8?STACK:a>=3?sizes[a-3]:a===0?this.put[p]:this.put[o]
    if(exact!==null){
      if(!Number.isInteger(exact)||exact<min||exact>STACK||a<3)throw Error('Illegal size')
      target=exact
    }
    let start=this.street*216, idx=start+Math.min(this.slot,5)*36
    if(this.slot>=6){this.history.copyWithin(start,start+36,start+216);this.history.fill(0,idx,idx+36)}
    this.history.set(mask,idx+27);this.history[idx+9*p+a]=this.history[idx+18+a]=1
    let amount=a===2?cost:a>=3?target-this.base:0
    const verb=a===0?'Fold':a===1?'Check':a===2?'Call':target===STACK?'All-in':cost?'Raise to':'Bet'
    const event={street:this.street,p,verb,amount,pot:this.put[0]+this.put[1],a}
    this.log.push(event)
    if(a>=3)this.minimum=target-this.put[o]
    this.put[p]=target
    if(a===0){
      this.fold=true;this.done=true;this.pay=(p===0?-1:1)*target
    } else if(a<3&&this.slot>0){
      if(target===STACK||this.street===3){
        this.done=true;this.street=3
        this.pay=Math.sign(best([...this.hole(0),...this.board()])-best([...this.hole(1),...this.board()]))*target
      }else{
        this.street++;this.actor=1;this.base=target;this.minimum=100;this.slot=0
      }
    }else{this.slot++;this.actor=o}
    return event
  }
  raiseTo(target){
    const {mask,sizes}=this.options()
    let a=8,d=Infinity
    sizes.forEach((s,i)=>{if(mask[i+3]&&Math.abs(s-target)<d){a=i+3;d=Math.abs(s-target)}})
    return this.act(target===STACK?8:a,target)
  }
}
