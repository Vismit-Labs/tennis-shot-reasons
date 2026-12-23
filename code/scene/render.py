"""python3 code/scene/render.py code/scene/jobs.json, from the top folder: stills of the author's 3D figure at the moment of the hit, without any controls, and the camera that took them. The web app must be running at http://localhost:4173"""
import sys, json, base64
from playwright.sync_api import sync_playwright
jobs = json.load(open(sys.argv[1]))      # [{out, w, h, dense, shot, dt, eye:[x,y,z], to:[x,y,z], fov}]
JS = """(o) => { const a = Replay.at, S = a.stage(); a.show(o.shot); const s = a.shots()[a.state.n - 1], h = S.rally(s.rally).plan.hits.find(x => x.shot === s.n); a.state.playing = false; const V = S.camera.position.constructor;
  S.size(o.w, o.h, o.dense); S.pad = { top: 0, right: 0, bottom: 0 }; S.turn = { yaw: 0, pitch: 0, near: 1 }; S.coach = () => {}; for (const l of Object.values(S.lines || {})) if (l.mesh) l.mesh.visible = false;
  const root = { x: h.at?.[0] ?? 0 }; S.aim0 = S.aim0 || S.aim; S.aim = () => ({ eye: new V(...o.eye), to: new V(...o.to), fov: o.fov }); S.eye = null; S.now = null; a.seek(s.rally, h.t + o.dt); /* no smear of the racket in a still */ S.trail.mesh.visible = false; for (const w of ['me', 'opp']) S.marks[w].visible = false; S.gl.render(S.scene, S.camera);
  const url = S.gl.domElement.toDataURL('image/jpeg', 0.95), c = S.camera; c.updateMatrixWorld(); const legs = h.flight ? h.flight.path.map(p => p.slice ? p.slice(0, 3) : [p.x, p.y, p.z]) : null; const i = S.now.r.plan.hits.indexOf(h), prev = S.now.r.plan.hits[i - 1]; const come = []; if (prev) for (let u = prev.t; u <= h.t; u += 0.01) { const p = S.flying(S.now.r, u); come.push([p.x, p.y, p.z]); }
  return { url, pv: c.projectionMatrix.clone().multiply(c.matrixWorldInverse).elements.slice ? Array.from(c.projectionMatrix.clone().multiply(c.matrixWorldInverse).elements) : null, ball: [S.now.ball.x, S.now.ball.y, S.now.ball.z], come, legs, size: [S.gl.domElement.width, S.gl.domElement.height] }; }"""
with sync_playwright() as p:
    b = p.chromium.launch(args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist']); c = b.new_context(viewport=dict(width=1280, height=720), device_scale_factor=1, reduced_motion='reduce', bypass_csp=True); g = c.new_page(); g.on('pageerror', lambda e: print('ERR', str(e)[:600]))
    g.goto('http://localhost:4173/#tennis'); g.wait_for_function("typeof relive==='function' && !!S.data", timeout=30000); g.evaluate("relive('film')"); g.wait_for_function("window.Replay&&Replay.at&&Replay.at.shots()&&Replay.at.stage()?.now&&!Replay.at.state.busy", timeout=240000)
    for o in jobs:
        r = g.evaluate(JS, o); open(o['out'], 'wb').write(base64.b64decode(r.pop('url').split(',')[1])); json.dump(dict(r, **o), open(o['out'].rsplit('.', 1)[0] + '.json', 'w')); print(o['out'], r['size'], 'ball', [round(v, 2) for v in r['ball']], 'way in', len(r['come']), flush=True)
    b.close()
