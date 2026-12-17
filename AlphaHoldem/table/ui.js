const $=id=>document.getElementById(id)
const chips=x=>Math.abs(x).toLocaleString('en-US')
const signed=x=>(x>0?'+':x<0?'−':'')+chips(x)
const cardText=c=>'23456789TJQKA'[c%13]+'♣♦♥♠'[Math.floor(c/13)]
function card(c){
  if(c===-1)return '<div class="card back" aria-label="Hidden card"><i>♠</i></div>'
  if(c==null)return '<div class="slot"></div>'
  const [r,s]=cardText(c)
  return '<div class="card '+('♥♦'.includes(s)?'red':'')+'" aria-label="'+r+s+'"><b>'+r+'</b><i>'+s+'</i><em>'+r+'</em></div>'
}
function avatar(tone){
  return '<svg viewBox="0 0 64 64"><circle cx="32" cy="32" r="32" fill="'+tone+'"/><path fill="#1c2633" d="M8 8 23 16 32 14 41 16 56 8 52 31 56 39 32 58 8 39 12 31Z"/><path fill="#f3e7d6" d="M10 38 26 39 32 49 38 39 54 38 32 58Z"/><path fill="'+tone+'" d="M9 12 24 20 32 17 40 20 55 12 45 29 34 46 30 46 19 29Z"/><path fill="#fff" d="m16 29 10 4 1 4-7-2zm32 0-10 4-1 4 7-2z"/><path fill="#131b22" d="M27 45h10l-5 6Z"/></svg>'
}
let model=Object.keys(models)[0],hand,human=0,hands=[],net=0,wins=0,timer,sound=false,ctx,choice,showing=0
for(let [id,m] of Object.entries(models))$('model').add(new Option(m.name,id))
function ping(hz=630){
  if(!sound)return
  ctx=ctx||new AudioContext()
  const o=ctx.createOscillator(),g=ctx.createGain()
  o.frequency.value=hz;o.connect(g);g.connect(ctx.destination)
  g.gain.setValueAtTime(.06,ctx.currentTime);g.gain.exponentialRampToValueAtTime(.0001,ctx.currentTime+.14)
  o.start();o.stop(ctx.currentTime+.15)
}
function speaker(){
  $('sound').innerHTML='<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9h4l5-5v16l-5-5H3z"/><path d="'+(sound?'M16 8q4 4 0 8M19 5q7 7 0 14':'M16 9l6 6m-6 0 6-6')+'"/></svg>'
  $('sound').setAttribute('aria-pressed',sound)
}
$('sound').onclick=()=>{sound=!sound;speaker();ping()}
function ask(title,info,button,fn){
  $('dialogTitle').textContent=title;$('info').innerHTML=info
  $('cancel').hidden=!fn;$('confirm').textContent=button
  $('confirm').onclick=()=>{$('dialog').close();if(fn)fn()}
  $('dialog').showModal()
}
$('cancel').onclick=$('close').onclick=()=>$('dialog').close()
$('help').onclick=()=>ask('Heads-up Hold’em','<p>Play for practice chips against a local neural network. Use the opponent menu to switch models. A new session clears the score and hand history.</p><p>Each hand starts with 20,000 chips per seat. Blinds are 50 / 100. The dealer posts the small blind and acts first before the flop. The big blind acts first after the flop.</p><p>Bet amounts are street totals. Pot shortcuts include the cost of calling. Each bot sees only its own cards and public information. Folded cards stay hidden.</p><p><b>Keys</b> &nbsp; F fold · C check/call · R bet/raise · Space next hand</p>','Got it')
function reset(key){
  clearTimeout(timer);model=key;$('model').value=key;hands=[];wins=net=0
  $('botName').textContent=models[key].name;$('portrait').innerHTML=avatar(models[key].tone)
  $('bio').textContent=models[key].bio;start()
}
$('reset').onclick=()=>ask('Reset session?','<p>Clear all hands and start again with '+models[model].name+'?</p>','Reset',()=>reset(model))
$('model').onchange=()=>{
  const k=$('model').value;$('model').value=model
  if(k===model)return
  if(!hands.length&&!hand.log.length)return reset(k)
  ask('Switch to '+models[k].name+'?','<p>'+models[k].bio+'</p><p>This starts a new session and clears the current hand history.</p>','Switch',()=>reset(k))
}
function start(){
  clearTimeout(timer);human=hands.length%2;hand=new Hand();hand.human=human
  showing=hands.length;ping();update()
}
$('next').onclick=start
function logLine(e,h){
  const me=e.p===h.human
  return '<div class="line '+(me?'mine':'')+'"><span>'+(me?'You':models[model].name)+'</span><span>'+e.verb+(e.amount?' '+chips(e.amount):'')+'</span></div>'
}
function historyLog(){
  const h=hands[showing]||hand,el=$('log')
  let html='<div class="line"><span>Your cards</span><b>'+h.hole(h.human).map(cardText).join(' ')+'</b></div>'
  html+='<h3>Preflop</h3>'+logLine({p:0,verb:'Small blind',amount:50},h)+logLine({p:1,verb:'Big blind',amount:100},h)
  for(let st=0;st<=h.street;st++){
    if(st)html+='<h3>'+streets[st]+' &nbsp; '+h.board().slice(0,publicCount[st]).map(cardText).join(' ')+'</h3>'
    for(const e of h.log.filter(e=>e.street===st))html+=logLine(e,h)
  }
  if(h.done){
    if(!h.fold)html+='<div class="line"><span>'+models[model].name+'</span><b>'+h.hole(1-h.human).map(cardText).join(' ')+'</b></div>'
    html+='<p>'+h.result+'</p>'
  }
  el.innerHTML=html;el.scrollTop=el.scrollHeight
}
$('handSelect').onchange=()=>{showing=Number($('handSelect').value);historyLog()}
function bet(p){
  const n=hand.put[p]-hand.base
  return n&&!hand.done?'<span class="chip"></span>'+chips(n):''
}
function render(){
  const h=hand,bot=1-human,turn=!h.done&&h.actor===human
  $('myCards').innerHTML=h.hole(human).map(card).join('')
  $('botCards').innerHTML=(h.done&&!h.fold?h.hole(bot):[-1,-1]).map(card).join('')
  const board=$('board')
  if(!board.children.length)board.innerHTML=card().repeat(5)
  for(let i=0;i<5;i++){
    const id=h.board()[i]
    if(board.children[i].dataset.id!==String(id)){
      board.children[i].outerHTML=card(id)
      board.children[i].dataset.id=String(id)
      if(id!==undefined)board.children[i].classList.add('dealt')
    }
  }
  $('dealer').style.top=human===0?'73%':'22%'
  $('myStack').textContent=chips(h.done?STACK+h.profit:STACK-h.put[human])
  $('botStack').textContent=chips(h.done?STACK-h.profit:STACK-h.put[bot])
  document.querySelector('.hero').classList.toggle('active',turn)
  document.querySelector('.opponent').classList.toggle('active',!h.done&&!turn)
  $('myBet').innerHTML=bet(human);$('botBet').innerHTML=bet(bot)
  $('pot').innerHTML=(h.fold?'Matched pot':'Pot')+' &nbsp;<b>'+chips(h.fold?2*Math.min(...h.put):h.put[0]+h.put[1])+'</b>'
  const last=h.log.at(-1)
  const detail=last&&last.p===bot?models[model].name+' · '+last.verb+(last.amount?' '+chips(last.amount):''):''
  $('message').textContent=h.done?h.result:turn?(detail||streets[h.street]+' · Your turn'):models[model].name+' is thinking…'
  $('myStack').title=!h.done&&h.street?handName([...h.hole(human),...h.board()]):'Chips in your stack'
  $('count').textContent=hands.length;$('wins').textContent=wins;$('net').textContent=signed(net)
  $('net').style.color=net<0?'#ffa5ab':net>0?'var(--mint)':''
  $('handSelect').replaceChildren()
  for(let j=hands.length-(h.done?1:0);j>=0;j--)$('handSelect').add(new Option('Hand '+(j+1),j))
  $('handSelect').value=showing;historyLog()
  $('betting').hidden=h.done;$('settled').hidden=!h.done
  if(h.done){
    $('outcome').textContent=h.result
    $('outcome').style.color=h.profit<0?'#ffa5ab':'var(--mint)'
    $('reason').textContent=h.fold?(last.p===bot?models[model].name:'You')+' folded':
      (h.profit===0?'Split pot':handName([...h.board(),...h.hole(h.profit>0?human:bot)]))+' · '+signed(h.profit)+' chips'
    return
  }
  const {mask,sizes,cost,min}=h.options()
  $('fold').disabled=!turn||!mask[0]
  $('call').disabled=!turn
  $('call').textContent=cost?'Call '+chips(cost):'Check'
  const enabled=turn&&mask[8]
  for(let id of ['raise','size','amount'])$(id).disabled=!enabled
  for(let id of ['size','amount']){
    $(id).min=min-h.base;$(id).max=STACK-h.base
  }
  const presets=$('presets')
  presets.replaceChildren()
  for(let [text,target] of [['Min',min],['½ pot',sizes[0]],['¾ pot',sizes[1]],['Pot',sizes[2]],['All-in',STACK]]){
    const b=document.createElement('button')
    b.textContent=text;b.disabled=!enabled||target<min||target>STACK
    b.onclick=()=>choose(target);b.dataset.target=target;presets.append(b)
  }
  choose(min)
}
function choose(target,typing=false){
  const h=hand,{min,cost}=h.options()
  choice=Math.min(STACK,Math.max(min,Math.round(target)||min))
  $('size').value=choice-h.base
  if(!typing)$('amount').value=choice-h.base
  $('raise').textContent=choice===STACK?'All-in':(cost?'Raise to ':'Bet ')+chips(choice-h.base)
  let matched=false
  for(const b of $('presets').children){
    const on=Number(b.dataset.target)===choice&&!matched&&!b.disabled
    b.classList.toggle('chosen',on);matched||=on
  }
}
$('size').oninput=()=>choose(Number($('size').value)+hand.base)
$('amount').oninput=()=>choose(Number($('amount').value)+hand.base,true)
$('amount').onchange=()=>choose(choice)
function humanAct(a){
  if(hand.done||hand.actor!==human)return
  if(a==='raise')hand.raiseTo(choice)
  else hand.act(a)
  showing=hands.length;ping(480);update()
}
$('fold').onclick=()=>humanAct(0)
$('call').onclick=()=>humanAct(hand.options().cost?2:1)
$('raise').onclick=()=>humanAct('raise')
function update(){
  if(hand.done){
    const h=hand
    h.profit=human===0?h.pay:-h.pay;net+=h.profit;wins+=Number(h.profit>0)
    h.result=h.profit===0?'Split pot':h.profit>0?'You win '+chips(h.profit):models[model].name+' wins '+chips(h.profit)
    hands.push(h);ping(h.profit>0?930:270)
  }
  render()
  if(!hand.done&&hand.actor!==human){
    timer=setTimeout(()=>{
      const pr=policy(model,hand.observe())
      let roll=Math.random(),a=pr.findIndex(x=>(roll-=x)<0)
      hand.act(a<0?pr.findLastIndex(x=>x>0):a);ping(360);update()
    },580+Math.random()*420)
  }
}
document.addEventListener('keydown',e=>{
  if(e.repeat||e.ctrlKey||e.metaKey||e.altKey||$('dialog').open||['INPUT','SELECT'].includes(e.target.tagName))return
  const id={f:'fold',c:'call',r:'raise',' ':'next'}[e.key.toLowerCase()]
  if(id&&hand.done===(id==='next')){e.preventDefault();$(id).click()}
})
speaker();reset(model)
