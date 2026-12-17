from pathlib import Path
from playwright.sync_api import sync_playwright
from build_table import BOT
from evaluate import load
from game import Table,deal,winners
import numpy as np
import torch

@torch.inference_mode()
def verify(page):
    torch.set_num_threads(1)
    rng=np.random.default_rng(777)
    deals=deal(rng,2000)
    py=winners(deals)
    js=page.evaluate('''ds=>ds.map(d=>Math.sign(best([...d.slice(0,2),...d.slice(4)])-best(d.slice(2))))''',deals.tolist())
    np.testing.assert_array_equal(py,js)
    maxerr=0
    all_bots={k:load(p) for k,(_,p,_,_) in BOT.items()}
    for i,d in enumerate(deals[:35]):
        t=Table(d[None])
        page.evaluate('d=>{window.testHand=new Hand(d)}',d.tolist())
        while len(t.live):
            mask,sizes=t.options()
            obs=tuple(map(torch.from_numpy,t.observe(mask)))
            a=rng.choice(np.flatnonzero(mask[0])) if i%3 else (1 if mask[0,1] else 2)
            out=page.evaluate('''a=>{
                const h=testHand,obs=h.observe()
                const prob=Object.keys(models).map(k=>policy(k,obs))
                h.act(a)
                return [prob,h.done,h.pay,obs.mask]
            }''',int(a))
            np.testing.assert_array_equal(mask[0],out[3])
            for j,net in enumerate(all_bots.values()):
                pr=net(*obs)[0].softmax(1).numpy()[0]
                maxerr=max(maxerr,float(np.max(np.abs(pr-out[0][j]))))
            t.step(np.array([a]),mask,sizes)
            assert out[1]==(not len(t.live))
        assert out[2]==t.pay[0]
    assert maxerr<.00005,maxerr
    print('2000 showdowns, 35 games, max policy error',maxerr)

if __name__=='__main__':
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        page=browser.new_page(viewport=dict(width=1360,height=860))
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(Path('RiverRoom.html').resolve().as_uri())
        for name,w,h in [('desktop',1360,860),('mobile',390,844),('tablet',920,760)]:
            page.set_viewport_size(dict(width=w,height=h))
            page.screenshot(path='table/'+name+'.png',full_page=True)
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
        print(errors,flush=True)
        verify(page)
        page.set_viewport_size(dict(width=1360,height=860))
        for k in BOT:
            page.select_option('#model',k)
            if page.locator('#dialog').is_visible():
                page.click('#confirm')
            page.fill('#amount','375')
            page.click('#raise')
            page.wait_for_function('hand.done||hand.actor===human')
            while not page.evaluate('hand.done'):
                page.click('#call')
                page.wait_for_function('hand.done||hand.actor===human')
            assert page.evaluate('hands.length===1&&hand.put[0]<=20000&&hand.put[1]<=20000')
            page.click('#next')
            page.wait_for_function('hand.done||hand.actor===human')
            assert page.evaluate('human===1')
        page.click('#reset');page.click('#confirm');page.click('#fold')
        assert page.evaluate('net===-50')
        page.click('#help');page.click('#confirm')
        assert not errors,errors
        print('UI interactions passed')
        browser.close()
